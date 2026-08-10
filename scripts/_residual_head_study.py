"""
Isolate the GP residual head contribution by training the full feature set
(lags + FOPC) with direct GP regression instead of prior + residual.
Scored on the 170-player common set so the result is directly comparable
to the full production models.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT      = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
XLSX      = ROOT / "data" / "benchmarks" / "Draft_Projection_Accuracy.xlsx"

from build_modeling_dataset import LAG_COLS, FOPC_FEATURE_COLS
FULL_FEATURES = LAG_COLS + FOPC_FEATURE_COLS
TARGET_COLS   = ["games_played", "minutes_per_game", "fantasy_pts_per_minute"]
GP_PRIOR_COL  = "gp_prior_blended"

def _reconstruct_gp(prior, delta):
    return np.clip(np.round(prior + delta), 0.0, 82.0)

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

def run(label, model_factory, use_residual, train_df, predict_df, common, actual_ranks):
    X_train = train_df[FULL_FEATURES].copy()
    gp_prior_train = train_df[GP_PRIOR_COL].to_numpy(dtype=float)
    models = {}
    in_sample_gp_r2 = None

    for col in TARGET_COLS:
        mdl = model_factory()
        y = train_df[col].to_numpy(dtype=float)
        y_fit = (y - gp_prior_train) if (col == "games_played" and use_residual) else y
        mdl.fit(X_train, y_fit)
        raw = mdl.predict(X_train)
        y_hat = _reconstruct_gp(gp_prior_train, raw) if (col == "games_played" and use_residual) else raw
        if col == "games_played":
            in_sample_gp_r2 = round(float(r2_score(y, y_hat)), 4)
        models[col] = mdl

    X_pred = predict_df[FULL_FEATURES].copy()
    gp_prior_pred = predict_df[GP_PRIOR_COL].to_numpy(dtype=float)
    out = predict_df[["PLAYER_ID", "PLAYER_NAME"]].copy()
    for col in TARGET_COLS:
        raw = models[col].predict(X_pred)
        out[f"pred_{col}"] = _reconstruct_gp(gp_prior_pred, raw) if (col == "games_played" and use_residual) else raw
    out["pred_total"] = out["pred_games_played"] * out["pred_minutes_per_game"] * out["pred_fantasy_pts_per_minute"]
    out["rank"] = out["pred_total"].rank(ascending=False, method="min").astype(int)

    mae, n = score(out, common, actual_ranks)
    print(f"  {label}")
    print(f"    GP in-sample R²: {in_sample_gp_r2}  |  Rank MAE (170 common): {mae}  (n={n})")
    return mae, in_sample_gp_r2

def main():
    import sys
    sys.path.insert(0, str(ROOT / "src" / "model"))

    train_df   = pd.read_csv(PROCESSED / "modeling_training_data.csv")
    predict_df = pd.read_csv(PROCESSED / "modeling_predict_2024.csv")
    common, actual_ranks = load_common_set()

    print("=== GP Residual Head Study (full feature set: lags + FOPC) ===\n")
    print("XGBoost:")
    mae_xgb_no_res, r2_xgb_no_res = run(
        "XGBoost — direct GP regression (no residual head)",
        lambda: XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5,
                             min_child_weight=3, subsample=0.9, colsample_bytree=0.85,
                             reg_lambda=1.0, random_state=42, n_jobs=-1),
        use_residual=False, train_df=train_df, predict_df=predict_df,
        common=common, actual_ranks=actual_ranks)

    mae_xgb_res = 53.01
    r2_xgb_res  = 0.905
    print(f"  XGBoost — with residual head (existing canonical)")
    print(f"    GP in-sample R²: {r2_xgb_res}  |  Rank MAE (170 common): {mae_xgb_res}")

    print("\nRandom Forest:")
    mae_rf_no_res, r2_rf_no_res = run(
        "RF — direct GP regression (no residual head)",
        lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        use_residual=False, train_df=train_df, predict_df=predict_df,
        common=common, actual_ranks=actual_ranks)

    mae_rf_res = 51.76
    r2_rf_res  = 0.863
    print(f"  RF — with residual head (existing full model)")
    print(f"    GP in-sample R²: {r2_rf_res}  |  Rank MAE (170 common): {mae_rf_res}")

    print("\n" + "=" * 62)
    print("RESIDUAL HEAD STUDY SUMMARY")
    print("=" * 62)
    print(f"{'Model':<45} {'GP R²':>7}  {'MAE':>6}")
    print(f"{'-'*45} {'-'*7}  {'-'*6}")
    rows = [
        ("XGBoost — no residual head (direct GP)",  r2_xgb_no_res, mae_xgb_no_res),
        ("XGBoost — with residual head",            r2_xgb_res,    mae_xgb_res),
        ("RF      — no residual head (direct GP)",  r2_rf_no_res,  mae_rf_no_res),
        ("RF      — with residual head",            r2_rf_res,     mae_rf_res),
    ]
    for label, r2, mae in rows:
        print(f"  {label:<43} {r2:>7.3f}  {mae:>6.2f}")
    print()
    print(f"  Residual head lift — XGB: {mae_xgb_no_res - mae_xgb_res:+.2f} MAE  |  GP R² gain: {r2_xgb_res - r2_xgb_no_res:+.3f}")
    print(f"  Residual head lift — RF:  {mae_rf_no_res  - mae_rf_res:+.2f} MAE  |  GP R² gain: {r2_rf_res  - r2_rf_no_res:+.3f}")

if __name__ == "__main__":
    main()
