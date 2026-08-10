"""
FOPC module ablation — RF only, residual head on, 170-player common set.
Prints results only; does not write any files.
Run from repo root:
    $env:PYTHONPATH = "src\model"; python scripts\_ablate_fopc_modules.py
"""
from __future__ import annotations
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

ROOT      = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
XLSX      = ROOT / "data" / "benchmarks" / "Draft_Projection_Accuracy.xlsx"

sys.path.insert(0, str(ROOT / "src" / "model"))
from build_modeling_dataset import LAG_COLS, FOPC_FEATURE_COLS

# ── Feature group definitions ─────────────────────────────────────────────────
INJURY_COLS  = ["injury_production_delta", "injury_minutes_delta",
                "injury_extra_miss", "days_missed_total", "games_missed_max"]
AGE_COLS     = ["age_production_delta", "age_minutes_delta"]
ROLE_COLS    = ["mv_prod_delta", "mv_mins_delta", "rotation_certainty"]

# add any remaining FOPC cols not in the above three groups
ACCOUNTED   = set(INJURY_COLS + AGE_COLS + ROLE_COLS)
EXTRA_COLS  = [c for c in FOPC_FEATURE_COLS if c not in ACCOUNTED]

CONFIGS = [
    ("Lags only (no FOPC)",               LAG_COLS),
    ("Lags + Injury FOPC",                LAG_COLS + INJURY_COLS),
    ("Lags + Age + Role FOPC (no injury)",LAG_COLS + AGE_COLS + ROLE_COLS),
    ("Lags + All FOPC (full model)",      LAG_COLS + FOPC_FEATURE_COLS),
]

TARGET_COLS  = ["games_played", "minutes_per_game", "fantasy_pts_per_minute"]
GP_PRIOR_COL = "gp_prior_blended"

# ── Common set ────────────────────────────────────────────────────────────────
def load_common_set():
    def _sheet(name, cols):
        raw = pd.read_excel(XLSX, sheet_name=name, header=None, skiprows=2)
        raw.columns = cols
        raw = raw.dropna(subset=["Player"])
        raw["Player"] = raw["Player"].astype(str).str.strip()
        return raw
    old   = _sheet("Old Projections",           ["Player","Proj_Rank","Actual_Rank","Rank_Diff","Abs_Diff"])
    fopc  = _sheet("New Projections with FOPC", ["Player","Proj_Rank","Actual_Rank","Rank_Diff","Abs_Diff"])
    xgbv2 = _sheet("XGBoost Model v2",          ["Player","Proj_Rank","Actual_Rank","Rank_Diff","Abs_Diff"])
    xgbv2 = xgbv2.dropna(subset=["Actual_Rank"])
    common = set(old["Player"]) & set(fopc["Player"]) & set(xgbv2["Player"])
    actual = old.set_index("Player")["Actual_Rank"].to_dict()
    return common, actual

def score(pred_df, common, actual_ranks):
    pred_df = pred_df.copy()
    pred_df["PLAYER_NAME"] = pred_df["PLAYER_NAME"].astype(str).str.strip()
    sub = pred_df[pred_df["PLAYER_NAME"].isin(common)].copy()
    sub["actual"] = sub["PLAYER_NAME"].map(actual_ranks)
    sub = sub.dropna(subset=["actual"])
    sub["abs_diff"] = (sub["rank"] - sub["actual"]).abs()
    return round(float(sub["abs_diff"].mean()), 2), len(sub)

# ── Run one config ─────────────────────────────────────────────────────────────
def run(features, train_df, predict_df, common, actual_ranks):
    X_train = train_df[features].copy()
    gp_prior_train = train_df[GP_PRIOR_COL].to_numpy(dtype=float)
    models = {}
    for col in TARGET_COLS:
        mdl = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        y = train_df[col].to_numpy(dtype=float)
        y_fit = (y - gp_prior_train) if col == "games_played" else y
        mdl.fit(X_train, y_fit)
        models[col] = mdl

    X_pred = predict_df[features].copy()
    gp_prior_pred = predict_df[GP_PRIOR_COL].to_numpy(dtype=float)
    out = predict_df[["PLAYER_ID", "PLAYER_NAME"]].copy()
    for col in TARGET_COLS:
        raw = models[col].predict(X_pred)
        if col == "games_played":
            out[f"pred_{col}"] = np.clip(np.round(gp_prior_pred + raw), 0.0, 82.0)
        else:
            out[f"pred_{col}"] = raw
    out["pred_total"] = (out["pred_games_played"]
                         * out["pred_minutes_per_game"]
                         * out["pred_fantasy_pts_per_minute"])
    out["rank"] = out["pred_total"].rank(ascending=False, method="min").astype(int)
    return score(out, common, actual_ranks)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    train_df   = pd.read_csv(PROCESSED / "modeling_training_data.csv")
    predict_df = pd.read_csv(PROCESSED / "modeling_predict_2024.csv")
    common, actual_ranks = load_common_set()

    if EXTRA_COLS:
        print(f"Note: extra FOPC cols included in full config: {EXTRA_COLS}\n")

    print("=" * 68)
    print("RF FOPC Module Ablation — 170-player common set, residual head on")
    print("=" * 68)
    print(f"  {'MAE':>6}  {'n':>4}  Config")
    print(f"  {'------':>6}  {'----':>4}  ------")

    results = []
    for label, features in CONFIGS:
        missing = [c for c in features if c not in train_df.columns]
        if missing:
            print(f"  {'N/A':>6}  {'N/A':>4}  {label}  [MISSING: {missing}]")
            continue
        mae, n = run(features, train_df, predict_df, common, actual_ranks)
        results.append((label, mae, n, len(features)))
        print(f"  {mae:6.2f}  {n:4d}  {label}  ({len(features)} features)")

    if len(results) >= 2:
        print()
        base = results[0][1]
        full = results[-1][1]
        print(f"  Total FOPC lift (lags-only -> full): {base - full:+.2f} MAE points")

if __name__ == "__main__":
    main()
