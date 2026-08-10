"""The paper's best configuration: RF trained without injury deltas, adjusted after.

Injury FOPC can enter the model at two points. In-model injection puts the
injury deltas in the training matrix; post-hoc injection holds them out of
training and applies them to the finished predictions via
``apply_injury_fopc_to_predictions``. Holding the architecture constant (RF),
post-hoc wins: rank MAE 49.86 vs 51.76 on the 170-player common set.

This module was ``scripts/_rf_posthoc_test.py`` — the best model in the paper
living as an underscore-prefixed scratch file. PRD-0 FR-10 promotes it to
supported code reachable as ``nbafantasy predict --posthoc-injury``. The
training and adjustment logic is carried over unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from nbafantasy.modeling.build_dataset import FOPC_FEATURE_COLS, LAG_COLS
from nbafantasy.modeling.posthoc import apply_injury_fopc_to_predictions
from nbafantasy.paths import DATA_PROCESSED

TARGET_COLS = ["games_played", "minutes_per_game", "fantasy_pts_per_minute"]
GP_PRIOR_COL = "gp_prior_blended"

# Features held OUT of training and applied post-hoc instead.
INJURY_DELTA_COLS = ["injury_production_delta", "injury_minutes_delta", "injury_extra_miss"]

# Training features: lags plus all FOPC except the injury deltas.
POSTHOC_FEATURES = LAG_COLS + [c for c in FOPC_FEATURE_COLS if c not in INJURY_DELTA_COLS]

DEFAULT_OUTPUT = "rf_posthoc_predictions_2024.csv"


def train_rf_posthoc(
    train_df: pd.DataFrame,
    predict_df: pd.DataFrame,
    *,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit one RF per target on POSTHOC_FEATURES and predict, GP as prior+residual.

    The injury delta columns are copied onto the output frame untouched so
    ``apply_injury_fopc_to_predictions`` can consume them downstream.
    """
    X_train = train_df[POSTHOC_FEATURES].copy()
    gp_prior_train = train_df[GP_PRIOR_COL].to_numpy(dtype=float)
    models = {}

    for col in TARGET_COLS:
        mdl = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
        y = train_df[col].to_numpy(dtype=float)
        y_fit = (y - gp_prior_train) if col == "games_played" else y
        mdl.fit(X_train, y_fit)
        models[col] = mdl

    X_pred = predict_df[POSTHOC_FEATURES].copy()
    gp_prior_pred = predict_df[GP_PRIOR_COL].to_numpy(dtype=float)

    out = predict_df[["PLAYER_ID", "PLAYER_NAME"]].copy()
    for c in INJURY_DELTA_COLS:
        out[c] = predict_df[c].values if c in predict_df.columns else 0.0

    for col in TARGET_COLS:
        raw = models[col].predict(X_pred)
        if col == "games_played":
            out[f"pred_{col}"] = np.clip(np.round(gp_prior_pred + raw), 0.0, 82.0)
        else:
            out[f"pred_{col}"] = raw

    return out


def load_modeling_frames(processed_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    processed = processed_dir or DATA_PROCESSED
    train_path = processed / "modeling_training_data.csv"
    predict_path = processed / "modeling_predict_2024.csv"
    for path in (train_path, predict_path):
        if not path.exists():
            raise FileNotFoundError(f"Run `nbafantasy build-dataset` first: {path}")
    return pd.read_csv(train_path), pd.read_csv(predict_path)


def predict_posthoc(
    processed_dir: Path | None = None,
    *,
    apply_injury: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """Base RF predictions, optionally with the post-hoc injury adjustment applied.

    With ``apply_injury=True`` the frame carries ``pred_total_fantasy`` and
    ``rank``; without it, ``total_base`` and ``rank``.
    """
    train_df, predict_df = load_modeling_frames(processed_dir)

    missing = [c for c in POSTHOC_FEATURES if c not in train_df.columns]
    if missing:
        raise KeyError(f"Missing training columns: {missing}. Rebuild with `nbafantasy build-dataset`.")

    pred = train_rf_posthoc(train_df, predict_df, random_state=random_state)

    if not apply_injury:
        pred["total_base"] = (
            pred["pred_games_played"]
            * pred["pred_minutes_per_game"]
            * pred["pred_fantasy_pts_per_minute"]
        )
        pred["rank"] = pred["total_base"].rank(ascending=False, method="min").astype(int)
        return pred

    adjusted = apply_injury_fopc_to_predictions(pred, keep_raw=True)
    adjusted["rank"] = adjusted["pred_total_fantasy"].rank(ascending=False, method="min").astype(int)
    return adjusted


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--no-posthoc-injury",
        action="store_true",
        help="Skip the post-hoc injury adjustment (scores the 51.68 base configuration)",
    )
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None, help=f"default: <processed>/{DEFAULT_OUTPUT}")
    p.add_argument("--random-state", type=int, default=42)
    args = p.parse_args(argv)

    processed = (args.processed_dir or DATA_PROCESSED).resolve()
    pred = predict_posthoc(
        processed,
        apply_injury=not args.no_posthoc_injury,
        random_state=args.random_state,
    )

    out_path = (args.output or (processed / DEFAULT_OUTPUT)).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(pred)} players)")

    if not args.no_posthoc_injury:
        print(f"Post-hoc injury adjustment applied to {int(pred['injury_posthoc_applied'].sum())} players")


if __name__ == "__main__":
    main()
