"""
Backtest optional post-hoc injury FOPC on top of in-model injury features (experiment only).

For each validation season in 2021–2023:
  - Train on all prior ``target_season`` rows
  - Predict validation season from ``modeling_training_data.csv``
  - Compare MAE with vs without ``apply_injury_fopc_to_predictions``

Also reports within-season rank correlation (proxy for draft ordering).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error

_MODEL_DIR = Path(__file__).resolve().parent
if str(_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(_MODEL_DIR))

from build_modeling_dataset import (  # noqa: E402
    MODEL_FEATURE_COLS,
    TARGET_COLS,
)
from injury_fopc_postprocess import (  # noqa: E402
    apply_injury_fopc_to_predictions,
    fantasy_total_from_preds,
    rank_within_cohort,
)
from train_xgb_model import (  # noqa: E402
    GAMES_PLAYED_USE_PRIOR_RESIDUAL,
    GP_COL,
    GP_PRIOR_COL,
    SEASON_COL,
    _reconstruct_gp,
    build_xgb,
    train_models,
)

VALIDATION_SEASONS = [2021, 2022, 2023]


def _predict_frame(
    models: dict,
    df: pd.DataFrame,
) -> pd.DataFrame:
    X = df[MODEL_FEATURE_COLS].copy()
    context = df[[GP_PRIOR_COL]].copy()
    out = df[["PLAYER_ID", "PLAYER_NAME", "target_season"]].copy()
    for col in TARGET_COLS:
        raw = models[col].predict(X)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            out[f"pred_{col}"] = _reconstruct_gp(context, raw)
        else:
            out[f"pred_{col}"] = raw
    inj_cols = [c for c in df.columns if c.startswith("injury_") or c in (
        "days_missed_total",
        "days_missed_max",
        "games_missed_total",
        "games_missed_max",
    )]
    for c in inj_cols:
        out[c] = df[c].values
    return out


def _component_mae(pred: pd.DataFrame, actual: pd.DataFrame) -> dict[str, float]:
    rows: dict[str, float] = {}
    for col in TARGET_COLS:
        rows[col] = float(
            mean_absolute_error(actual[col], pred[f"pred_{col}"])
        )
    rows["total_fantasy"] = float(
        mean_absolute_error(
            actual[TARGET_COLS[0]] * actual[TARGET_COLS[1]] * actual[TARGET_COLS[2]],
            fantasy_total_from_preds(pred),
        )
    )
    return rows


def _rank_corr(pred: pd.DataFrame, actual: pd.DataFrame) -> float:
    p = pred.copy()
    a = actual.copy()
    if "pred_total_fantasy" not in p.columns:
        p["pred_total_fantasy"] = fantasy_total_from_preds(p)
    p["pred_rank"] = rank_within_cohort(p)
    actual_total = (
        a[TARGET_COLS[0]] * a[TARGET_COLS[1]] * a[TARGET_COLS[2]]
    )
    a["actual_rank"] = actual_total.rank(method="first", ascending=False).astype(int)
    m = p[["PLAYER_ID", "pred_rank"]].merge(
        a[["PLAYER_ID", "actual_rank"]], on="PLAYER_ID", how="inner"
    )
    if len(m) < 3:
        return float("nan")
    return float(m["pred_rank"].corr(m["actual_rank"], method="spearman"))


def main() -> None:
    root = _MODEL_DIR.parents[1]
    processed = root / "data" / "processed"
    path = processed / "modeling_training_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run build_modeling_dataset.py first: {path}")

    df = pd.read_csv(path)
    summary_rows: list[dict] = []

    for val_season in VALIDATION_SEASONS:
        train_mask = df[SEASON_COL].astype(int) < val_season
        val_mask = df[SEASON_COL].astype(int) == val_season
        train_df = df.loc[train_mask].copy()
        val_df = df.loc[val_mask].copy()
        if train_df.empty or val_df.empty:
            continue

        X_train = train_df[MODEL_FEATURE_COLS]
        y_train = train_df[TARGET_COLS]
        context_train = train_df[[GP_PRIOR_COL]]
        with tempfile.TemporaryDirectory() as tmp:
            models = train_models(
                X_train, y_train, context_train, Path(tmp)
            )
            pred_raw = _predict_frame(models, val_df)
        pred_adj = apply_injury_fopc_to_predictions(pred_raw, keep_raw=True)

        actual = val_df[["PLAYER_ID"] + TARGET_COLS].copy()
        mae_raw = _component_mae(pred_raw, actual)
        mae_adj = _component_mae(pred_adj, actual)
        rc_raw = _rank_corr(pred_raw, actual)
        rc_adj = _rank_corr(pred_adj, actual)

        summary_rows.append(
            {
                "validation_season": val_season,
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "gp_mae_raw": mae_raw[GP_COL],
                "gp_mae_posthoc": mae_adj[GP_COL],
                "total_fantasy_mae_raw": mae_raw["total_fantasy"],
                "total_fantasy_mae_posthoc": mae_adj["total_fantasy"],
                "rank_spearman_raw": rc_raw,
                "rank_spearman_posthoc": rc_adj,
            }
        )
        print(f"\n=== Validation season {val_season} ({len(val_df)} players) ===")
        print(f"  GP MAE   raw {mae_raw[GP_COL]:.2f}  -> post-hoc {mae_adj[GP_COL]:.2f}")
        print(f"  Total fantasy MAE  raw {mae_raw['total_fantasy']:.1f}  -> post-hoc {mae_adj['total_fantasy']:.1f}")
        print(f"  Rank Spearman      raw {rc_raw:.3f}  -> post-hoc {rc_adj:.3f}")

    if summary_rows:
        out_path = _MODEL_DIR.parents[1] / "reports" / "injury_posthoc_backtest_2021_2023.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summary_rows).to_csv(out_path, index=False)
        print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
