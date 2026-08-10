"""Compare GP MAE: prior-only vs direct regression vs residual head (XGB + RF)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "model"))

from build_modeling_dataset import MODEL_FEATURE_COLS, TARGET_COLS  # noqa: E402
from train_xgb_model import (  # noqa: E402
    GP_COL,
    GP_PRIOR_COL,
    SEASON_COL,
    _reconstruct_gp,
    build_xgb,
    temporal_cv_splits,
)


def build_rf() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)


def gp_metrics(
    algo: str,
    use_residual: bool,
    df: pd.DataFrame,
) -> dict[str, float]:
    X = df[MODEL_FEATURE_COLS]
    y_gp = df[GP_COL]
    prior = df[GP_PRIOR_COL]
    ctx = df[[GP_PRIOR_COL]]

    factory = build_xgb if algo == "xgb" else build_rf
    reg = factory()
    if use_residual:
        reg.fit(X, y_gp - prior)
        raw = reg.predict(X)
        pred = _reconstruct_gp(ctx, raw)
    else:
        reg.fit(X, y_gp)
        pred = reg.predict(X)

    ins_mae = float(mean_absolute_error(y_gp, pred))
    ins_r2 = float(r2_score(y_gp, pred))

    splits = temporal_cv_splits(df[[SEASON_COL, GP_PRIOR_COL]], season_col=SEASON_COL)
    cv_maes: list[float] = []
    prior_cv: list[float] = []
    for train_idx, val_idx in splits:
        reg = factory()
        if use_residual:
            reg.fit(X.loc[train_idx], y_gp.loc[train_idx] - prior.loc[train_idx])
            raw = reg.predict(X.loc[val_idx])
            pred = _reconstruct_gp(ctx.loc[val_idx], raw)
        else:
            reg.fit(X.loc[train_idx], y_gp.loc[train_idx])
            pred = reg.predict(X.loc[val_idx])
        cv_maes.append(float(mean_absolute_error(y_gp.loc[val_idx], pred)))
        prior_cv.append(float(mean_absolute_error(y_gp.loc[val_idx], prior.loc[val_idx])))

    return {
        "in_sample_mae": ins_mae,
        "in_sample_r2": ins_r2,
        "cv_mae_mean": float(np.mean(cv_maes)),
        "cv_mae_std": float(np.std(cv_maes)),
        "prior_cv_mae_mean": float(np.mean(prior_cv)),
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data/processed/modeling_training_data.csv")
    prior_ins = float(mean_absolute_error(df[GP_COL], df[GP_PRIOR_COL]))

    print("GP residual head study — games_played MAE (training set, 797 rows)\n")
    print(f"Prior-only baseline (gp_prior_blended, no ML):")
    print(f"  In-sample GP MAE: {prior_ins:.2f} games\n")

    rows: list[tuple[str, str, dict[str, float]]] = []
    for algo in ("xgb", "rf"):
        for mode, residual in [("direct", False), ("residual", True)]:
            m = gp_metrics(algo, residual, df)
            rows.append((algo.upper(), mode, m))

    print(f"{'Model':<6} {'Head':<10} {'In-sample MAE':>14} {'CV MAE':>10} {'CV R² proxy':>12}")
    print("-" * 56)
    for algo, mode, m in rows:
        print(
            f"{algo:<6} {mode:<10} {m['in_sample_mae']:>11.2f} gp  "
            f"{m['cv_mae_mean']:>7.2f} gp  {m['in_sample_r2']:>10.3f}"
        )

    xgb_d = next(m for a, mo, m in rows if a == "XGB" and mo == "direct")
    xgb_r = next(m for a, mo, m in rows if a == "XGB" and mo == "residual")
    rf_d = next(m for a, mo, m in rows if a == "RF" and mo == "direct")
    rf_r = next(m for a, mo, m in rows if a == "RF" and mo == "residual")

    print("\nResidual vs direct (GP MAE lift, negative = residual better):")
    print(f"  XGB in-sample: {xgb_d['in_sample_mae'] - xgb_r['in_sample_mae']:+.2f} games")
    print(f"  XGB temporal CV: {xgb_d['cv_mae_mean'] - xgb_r['cv_mae_mean']:+.2f} games")
    print(f"  RF  in-sample: {rf_d['in_sample_mae'] - rf_r['in_sample_mae']:+.2f} games")
    print(f"  RF  temporal CV: {rf_d['cv_mae_mean'] - rf_r['cv_mae_mean']:+.2f} games")
    print(f"\nResidual vs prior-only (XGB temporal CV):")
    print(f"  {xgb_r['prior_cv_mae_mean']:.2f} -> {xgb_r['cv_mae_mean']:.2f} games "
          f"({xgb_r['prior_cv_mae_mean'] - xgb_r['cv_mae_mean']:+.2f} lift from ML residual)")


if __name__ == "__main__":
    main()
