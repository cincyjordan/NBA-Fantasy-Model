"""
Truly vanilla baseline models — RF and XGBoost using only raw prior-season stats.

Purpose: establishes the cleanest possible control point before any improvements are
applied. Uses the three most natural inputs a simple model would receive — what did
this player do last season — with all 797 available training rows (2019-2024).

Feature set (3 features):
    gp_lag1   — prior season games played (raw, no weighting)
    mpg_lag1  — prior season minutes per game (raw, no weighting)
    fpm_lag1  — prior season fantasy points per minute (raw, no weighting)

Deliberately excluded:
    - Recency decay              (RECENCY_DECAY=0.7 blended priors — an improvement)
    - Multi-year lag structure   (lag2, lag3 — an improvement)
    - Trend features             (gp_trend, gp_std_3yr, mpg_trend, fpm_trend — an improvement)
    - GP prior + residual head   (direct GP regression instead)
    - All FOPC features          (injury, age, role deltas and raw injury burden)

Outputs:
    data/processed/vanilla_rf_predictions_2024.csv
    data/processed/vanilla_xgb_predictions_2024.csv
    data/processed/vanilla_baseline_report.json

Run from repo root:
    python scripts/train_vanilla_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

# ── Paths ─────────────────────────────────────────────────────────────────────
from nbafantasy.paths import REPO_ROOT as ROOT
PROCESSED = ROOT / "data" / "processed"
XLSX = ROOT / "data" / "benchmarks" / "Draft_Projection_Accuracy.xlsx"

TRAIN_CSV   = PROCESSED / "modeling_training_data.csv"
PREDICT_CSV = PROCESSED / "modeling_predict_2024.csv"

OUT_RF  = PROCESSED / "vanilla_rf_predictions_2024.csv"
OUT_XGB = PROCESSED / "vanilla_xgb_predictions_2024.csv"
OUT_RPT = PROCESSED / "vanilla_baseline_report.json"

# ── Feature / target config ───────────────────────────────────────────────────
VANILLA_FEATURES = [
    "gp_lag1",
    "mpg_lag1",
    "fpm_lag1",
]
TARGET_COLS = ["games_played", "minutes_per_game", "fantasy_pts_per_minute"]
GP_COL = "games_played"


# ── Model factories ───────────────────────────────────────────────────────────
def build_rf() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)


def build_xgb() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=600, learning_rate=0.03, max_depth=5,
        min_child_weight=3, subsample=0.9, colsample_bytree=0.85,
        reg_lambda=1.0, random_state=42, n_jobs=-1,
    )


# ── Training / CV ─────────────────────────────────────────────────────────────
def train_and_evaluate(train_df: pd.DataFrame, model_factory):
    X = train_df[VANILLA_FEATURES].copy()
    models, in_sample, cv_results = {}, {}, {}

    for col in TARGET_COLS:
        mdl = model_factory()
        y = train_df[col].to_numpy(dtype=float)

        # Direct regression — no residual head
        mdl.fit(X, y)
        y_hat = mdl.predict(X)

        in_sample[col] = {
            "r2":  round(float(r2_score(y, y_hat)), 4),
            "mae": round(float(mean_absolute_error(y, y_hat)), 4),
        }

        # 5-fold CV
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2, cv_mae = [], []
        for tr_idx, val_idx in kf.split(X):
            m2 = model_factory()
            m2.fit(X.iloc[tr_idx], y[tr_idx])
            y_val_hat = m2.predict(X.iloc[val_idx])
            cv_r2.append(r2_score(y[val_idx], y_val_hat))
            cv_mae.append(mean_absolute_error(y[val_idx], y_val_hat))

        cv_results[col] = {
            "cv_r2_mean":  round(float(np.mean(cv_r2)),  4),
            "cv_mae_mean": round(float(np.mean(cv_mae)), 4),
        }
        models[col] = mdl

    return models, in_sample, cv_results


# ── 2024 prediction ───────────────────────────────────────────────────────────
def predict_2024(predict_df: pd.DataFrame, models: dict) -> pd.DataFrame:
    X = predict_df[VANILLA_FEATURES].copy()
    out = predict_df[["PLAYER_ID", "PLAYER_NAME"]].copy()

    for col in TARGET_COLS:
        # Direct prediction — no residual reconstruction
        out[f"pred_{col}"] = models[col].predict(X)

    out["pred_total_fantasy"] = (
        out["pred_games_played"]
        * out["pred_minutes_per_game"]
        * out["pred_fantasy_pts_per_minute"]
    )
    out["rank"] = out["pred_total_fantasy"].rank(ascending=False, method="min").astype(int)
    return out


# ── Scoring on the 170-player common set ─────────────────────────────────────
def load_common_set():
    def _sheet(name, cols):
        raw = pd.read_excel(XLSX, sheet_name=name, header=None, skiprows=2)
        raw.columns = cols
        raw = raw.dropna(subset=["Player"])
        raw["Player"] = raw["Player"].astype(str).str.strip()
        return raw

    old  = _sheet("Old Projections",           ["Player","Proj_Rank","Actual_Rank","Rank_Diff","Abs_Diff"])
    fopc = _sheet("New Projections with FOPC", ["Player","Proj_Rank","Actual_Rank","Rank_Diff","Abs_Diff"])
    xgbv2 = _sheet("XGBoost Model v2",         ["Player","Proj_Rank","Actual_Rank","Rank_Diff","Abs_Diff"])
    xgbv2 = xgbv2.dropna(subset=["Actual_Rank"])

    common = set(old["Player"]) & set(fopc["Player"]) & set(xgbv2["Player"])
    actual_ranks = old.set_index("Player")["Actual_Rank"].to_dict()
    return common, actual_ranks


def score_predictions(pred_df: pd.DataFrame, common: set, actual_ranks: dict) -> dict:
    pred_df = pred_df.copy()
    pred_df["PLAYER_NAME"] = pred_df["PLAYER_NAME"].astype(str).str.strip()
    sub = pred_df[pred_df["PLAYER_NAME"].isin(common)].copy()
    sub["actual"] = sub["PLAYER_NAME"].map(actual_ranks)
    sub = sub.dropna(subset=["actual"])
    sub["abs_diff"] = (sub["rank"] - sub["actual"]).abs()
    return {
        "n_common_players": len(sub),
        "rank_mae_170_common": round(float(sub["abs_diff"].mean()), 2),
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading training and prediction data...")
    train_df   = pd.read_csv(TRAIN_CSV)
    predict_df = pd.read_csv(PREDICT_CSV)

    missing = [c for c in VANILLA_FEATURES if c not in train_df.columns]
    if missing:
        sys.exit(f"Missing columns in training data: {missing}. Re-run `nbafantasy build-dataset`.")

    common, actual_ranks = load_common_set()
    print(f"Common player set: {len(common)} players\n")

    report = {
        "feature_set": "vanilla_lags_only",
        "n_features": len(VANILLA_FEATURES),
        "feature_cols": VANILLA_FEATURES,
        "n_training_rows": len(train_df),
        "games_played_head": "direct_regression",
        "note": "Prior season raw stats only (gp_lag1, mpg_lag1, fpm_lag1). No recency decay, no multi-year lag structure, no trend features, no residual head, no FOPC. Truly vanilla control baseline.",
    }

    for label, factory, out_path in [
        ("Random Forest", build_rf,  OUT_RF),
        ("XGBoost",       build_xgb, OUT_XGB),
    ]:
        print(f"Training vanilla {label}...")
        models, in_sample, cv_results = train_and_evaluate(train_df, factory)

        pred_df = predict_2024(predict_df, models)
        pred_df.to_csv(out_path, index=False)

        scores = score_predictions(pred_df, common, actual_ranks)

        key = label.lower().replace(" ", "_")
        report[key] = {
            "in_sample":  in_sample,
            "cv_5fold":   cv_results,
            "predictions_file": str(out_path),
            **scores,
        }

        print(f"  In-sample  GP R²={in_sample['games_played']['r2']:.3f}  "
              f"MPG R²={in_sample['minutes_per_game']['r2']:.3f}  "
              f"FPM R²={in_sample['fantasy_pts_per_minute']['r2']:.3f}")
        print(f"  CV 5-fold  GP R²={cv_results['games_played']['cv_r2_mean']:.3f}  "
              f"MPG R²={cv_results['minutes_per_game']['cv_r2_mean']:.3f}  "
              f"FPM R²={cv_results['fantasy_pts_per_minute']['cv_r2_mean']:.3f}")
        print(f"  Rank MAE (170 common): {scores['rank_mae_170_common']}\n")

    OUT_RPT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ── Summary comparison table ──────────────────────────────────────────────
    print("=" * 62)
    print("VANILLA BASELINE vs FULL MODELS — Rank MAE (170-player common set)")
    print("=" * 62)
    rows = [
        ("Old Projections (manual baseline)",                    50.02, "Excel — Old Projections sheet"),
        ("Vanilla RF  (prior season stats only, no decay/lags/FOPC)",
            report["random_forest"]["rank_mae_170_common"], str(OUT_RF.name)),
        ("Vanilla XGB (prior season stats only, no decay/lags/FOPC)",
            report["xgboost"]["rank_mae_170_common"],       str(OUT_XGB.name)),
        ("XGBoost canonical (lags + FOPC + residual head)",      53.01, "xgb_model_predictions_2024.csv"),
        ("RF full model     (lags + FOPC + residual head)",      51.76, "rf_model_predictions_2024.csv"),
    ]
    print(f"  {'MAE':>6}  Model")
    print(f"  {'------':>6}  {'-----'}")
    for label, mae, _ in rows:
        print(f"  {mae:6.2f}  {label}")
    print()
    rf_lift  = report["random_forest"]["rank_mae_170_common"] - 51.76
    xgb_lift = report["xgboost"]["rank_mae_170_common"] - 53.01
    print(f"  Total improvement over vanilla — RF:  {rf_lift:+.2f} MAE points")
    print(f"  Total improvement over vanilla — XGB: {xgb_lift:+.2f} MAE points")
    print(f"\nReport saved: {OUT_RPT}")


if __name__ == "__main__":
    main()
