"""
Optional post-hoc injury FOPC adjustments on model predictions (GP / MPG / FPM).

XGB training includes injury FOPC in ``MODEL_FEATURE_COLS`` (same as ``FEATURE_COLS``).
Use this module only for experiments (e.g. ``experiments/ablations/backtest_injury_posthoc.py``), not production train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nbafantasy.modeling.build_dataset import TARGET_COLS

GP_COL = "games_played"
MPG_COL = "minutes_per_game"
FPM_COL = "fantasy_pts_per_minute"

PRED_GP = f"pred_{GP_COL}"
PRED_MPG = f"pred_{MPG_COL}"
PRED_FPM = f"pred_{FPM_COL}"

# If set, GP -= injury_extra_miss * scale (additive). Default: multiplicative GP * (1 - extra_miss).
DEFAULT_GP_MISS_SCALE: float | None = None


def _col_series(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        return pd.Series(0.0, index=df.index, dtype=float)
    return pd.to_numeric(df[name], errors="coerce").fillna(0.0)


def apply_injury_fopc_to_predictions(
    pred_df: pd.DataFrame,
    *,
    gp_miss_scale: float | None = DEFAULT_GP_MISS_SCALE,
    keep_raw: bool = True,
) -> pd.DataFrame:
    """
    Adjust ``pred_games_played``, ``pred_minutes_per_game``, ``pred_fantasy_pts_per_minute``.

    - GP: ``pred_GP * (1 - injury_extra_miss)`` clipped to [0, 82], or subtractive if ``gp_miss_scale`` set
    - MPG / FPM: multiply by ``(1 + injury_*_delta)`` (deltas are negative for headwinds)

    Requires injury FOPC columns on ``pred_df`` (from ``modeling_predict`` merge).
    """
    out = pred_df.copy()
    for pred_col in (PRED_GP, PRED_MPG, PRED_FPM):
        if pred_col not in out.columns:
            raise KeyError(f"Missing {pred_col}; run model predict first.")

    prod = _col_series(out, "injury_production_delta")
    mins = _col_series(out, "injury_minutes_delta")
    miss = _col_series(out, "injury_extra_miss")

    gp = out[PRED_GP].astype(float).to_numpy()
    mpg = out[PRED_MPG].astype(float).to_numpy()
    fpm = out[PRED_FPM].astype(float).to_numpy()

    if keep_raw:
        out["pred_games_played_before_injury"] = gp
        out["pred_minutes_per_game_before_injury"] = mpg
        out["pred_fantasy_pts_per_minute_before_injury"] = fpm

    miss_arr = np.clip(miss.to_numpy(), 0.0, 1.0)
    if gp_miss_scale is not None:
        gp_adj = np.clip(gp - miss_arr * float(gp_miss_scale), 0.0, 82.0)
    else:
        gp_adj = np.clip(gp * (1.0 - miss_arr), 0.0, 82.0)
    mpg_adj = np.clip(mpg * (1.0 + mins.to_numpy()), 0.0, None)
    fpm_adj = np.clip(fpm * (1.0 + prod.to_numpy()), 0.0, None)

    out[PRED_GP] = gp_adj
    out[PRED_MPG] = mpg_adj
    out[PRED_FPM] = fpm_adj
    out["pred_total_fantasy"] = gp_adj * mpg_adj * fpm_adj
    out["injury_posthoc_applied"] = (
        prod.ne(0) | mins.ne(0) | miss.ne(0)
    ).astype(int)
    return out


def fantasy_total_from_preds(df: pd.DataFrame) -> pd.Series:
    """GP * MPG * FPM from prediction columns (after or before post-hoc)."""
    return (
        df[PRED_GP].astype(float)
        * df[PRED_MPG].astype(float)
        * df[PRED_FPM].astype(float)
    )


def rank_within_cohort(df: pd.DataFrame, total_col: str = "pred_total_fantasy") -> pd.Series:
    return df[total_col].rank(method="first", ascending=False).astype(int)
