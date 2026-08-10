"""
RF post-hoc injection test.
Trains RF WITHOUT injury delta features, then applies them post-hoc using the
same apply_injury_fopc_to_predictions() function used for XGBoost.

This isolates injection timing from architecture — the missing comparison in the paper.

Results printed to console. No files written.
Run from repo root:
    $env:PYTHONPATH = "src\model"; python scripts\_rf_posthoc_test.py
"""
from __future__ import annotations
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

ROOT      = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
XLSX      = ROOT / "data" / "benchmarks" / "Draft_Projection_Accuracy.xlsx"

sys.path.insert(0, str(ROOT / "src" / "model"))
from build_modeling_dataset import LAG_COLS, FOPC_FEATURE_COLS
from injury_fopc_postprocess import apply_injury_fopc_to_predictions

TARGET_COLS  = ["games_played", "minutes_per_game", "fantasy_pts_per_minute"]
GP_PRIOR_COL = "gp_prior_blended"

# Features that stay OUT of training — applied post-hoc instead
INJURY_DELTA_COLS = ["injury_production_delta", "injury_minutes_delta", "injury_extra_miss"]

# Training features: all FOPC except injury deltas
POSTHOC_FEATURES = LAG_COLS + [c for c in FOPC_FEATURE_COLS if c not in INJURY_DELTA_COLS]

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

def score(pred_df, rank_col, common, actual_ranks):
    pred_df = pred_df.copy()
    pred_df["PLAYER_NAME"] = pred_df["PLAYER_NAME"].astype(str).str.strip()
    sub = pred_df[pred_df["PLAYER_NAME"].isin(common)].copy()
    sub["actual"] = sub["PLAYER_NAME"].map(actual_ranks)
    sub = sub.dropna(subset=["actual"])
    sub["abs_diff"] = (sub[rank_col] - sub["actual"]).abs()
    return round(float(sub["abs_diff"].mean()), 2), len(sub)

# ── Train RF (no injury deltas) ───────────────────────────────────────────────
def train_rf_posthoc(train_df, predict_df):
    X_train = train_df[POSTHOC_FEATURES].copy()
    gp_prior_train = train_df[GP_PRIOR_COL].to_numpy(dtype=float)
    models = {}

    for col in TARGET_COLS:
        mdl = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        y = train_df[col].to_numpy(dtype=float)
        y_fit = (y - gp_prior_train) if col == "games_played" else y
        mdl.fit(X_train, y_fit)
        models[col] = mdl

    X_pred = predict_df[POSTHOC_FEATURES].copy()
    gp_prior_pred = predict_df[GP_PRIOR_COL].to_numpy(dtype=float)

    out = predict_df[["PLAYER_ID", "PLAYER_NAME"]].copy()

    # carry injury delta cols onto output so apply_injury_fopc_to_predictions can use them
    for c in INJURY_DELTA_COLS:
        out[c] = predict_df[c].values if c in predict_df.columns else 0.0

    for col in TARGET_COLS:
        raw = models[col].predict(X_pred)
        if col == "games_played":
            out[f"pred_{col}"] = np.clip(np.round(gp_prior_pred + raw), 0.0, 82.0)
        else:
            out[f"pred_{col}"] = raw

    return out

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    train_df   = pd.read_csv(PROCESSED / "modeling_training_data.csv")
    predict_df = pd.read_csv(PROCESSED / "modeling_predict_2024.csv")
    common, actual_ranks = load_common_set()

    missing = [c for c in POSTHOC_FEATURES if c not in train_df.columns]
    if missing:
        sys.exit(f"Missing training columns: {missing}")

    print(f"RF post-hoc feature set: {len(POSTHOC_FEATURES)} features")
    print(f"Injury delta cols excluded from training, applied post-hoc: {INJURY_DELTA_COLS}\n")

    # Train and get base predictions
    pred_base = train_rf_posthoc(train_df, predict_df)

    # Rank on base predictions
    pred_base["total_base"] = (pred_base["pred_games_played"]
                               * pred_base["pred_minutes_per_game"]
                               * pred_base["pred_fantasy_pts_per_minute"])
    pred_base["rank_base"] = pred_base["total_base"].rank(ascending=False, method="min").astype(int)

    mae_base, n = score(pred_base, "rank_base", common, actual_ranks)

    # Apply post-hoc injury adjustment (same function used for XGBoost)
    pred_adj = apply_injury_fopc_to_predictions(pred_base, keep_raw=True)
    pred_adj["rank_adj"] = pred_adj["pred_total_fantasy"].rank(ascending=False, method="min").astype(int)

    mae_adj, _ = score(pred_adj, "rank_adj", common, actual_ranks)

    n_adjusted = int(pred_adj["injury_posthoc_applied"].sum())

    print("=" * 68)
    print("RF POST-HOC INJECTION TEST — 170-player common set")
    print("=" * 68)
    print(f"  {'MAE':>6}  {'n':>4}  Config")
    print(f"  {'------':>6}  {'----':>4}  ------")
    print(f"  {mae_base:6.2f}  {n:4d}  RF post-hoc — base (no injury adjustment)")
    print(f"  {mae_adj:6.2f}  {n:4d}  RF post-hoc — after injury adjustment ({n_adjusted} players adjusted)")

    print()
    print("=" * 68)
    print("INJECTION TIMING COMPARISON — architecture held constant (RF)")
    print("=" * 68)
    print(f"  {'MAE':>6}  Config")
    print(f"  {'------':>6}  ------")
    print(f"  {mae_adj:6.2f}  RF — post-hoc injection  (injury deltas applied after prediction)")
    print(f"  {'51.76':>6}  RF — in-model injection  (injury deltas as training features)")
    rf_lift = mae_adj - 51.76
    print(f"\n  In-model lift over post-hoc (RF only): {rf_lift:+.2f} MAE points")

    print()
    print("=" * 68)
    print("FULL INJECTION COMPARISON TABLE")
    print("=" * 68)
    print(f"  {'MAE':>6}  Config")
    print(f"  {'------':>6}  ------")
    rows = [
        (mae_base,  "RF   — post-hoc base (no adjustment)"),
        (mae_adj,   "RF   — post-hoc after injury adjustment"),
        (51.76,     "RF   — in-model FOPC  [rf_model_predictions_2024.csv]"),
        (54.69,     "XGB  — post-hoc base (no adjustment)  [xgb_model_predictions_2024-posthoc-injury.csv]"),
        (53.01,     "XGB  — post-hoc after injury adjustment"),
        (53.01,     "XGB  — in-model canonical  [xgb_model_predictions_2024.csv]"),
    ]
    for mae, label in rows:
        print(f"  {mae:6.2f}  {label}")

if __name__ == "__main__":
    main()
