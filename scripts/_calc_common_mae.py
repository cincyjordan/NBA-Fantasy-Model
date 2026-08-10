import pandas as pd
import numpy as np
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

XLSX = 'data/benchmarks/Draft_Projection_Accuracy.xlsx'
LATEST_XGB = 'data/processed/xgb_model_predictions_2024.csv'

def load_sheet(sheet, col_names):
    raw = pd.read_excel(XLSX, sheet_name=sheet, header=None, skiprows=2)
    raw.columns = col_names
    raw = raw.dropna(subset=['Player'])
    raw['Player'] = raw['Player'].astype(str).str.strip()
    return raw

old_df   = load_sheet('Old Projections',           ['Player','Proj_Rank','Actual_Rank','Rank_Diff','Abs_Diff'])
fopc_df  = load_sheet('New Projections with FOPC', ['Player','Proj_Rank','Actual_Rank','Rank_Diff','Abs_Diff'])
xgbv2_df = load_sheet('XGBoost Model v2',          ['Player','Proj_Rank','Actual_Rank','Rank_Diff','Abs_Diff'])
xgbv2_matched = xgbv2_df.dropna(subset=['Actual_Rank'])

old_names  = set(old_df['Player'])
fopc_names = set(fopc_df['Player'])
xgb_names  = set(xgbv2_matched['Player'])

# The common set used in the Summary tab
common = old_names & fopc_names & xgb_names
print(f"Common players across Old+FOPC+XGBv2: {len(common)}")

# Verify existing models on the common set
for label, df in [('Old Projections', old_df), ('New FOPC', fopc_df), ('XGBoost v2', xgbv2_matched)]:
    sub = df[df['Player'].isin(common)].copy()
    sub['Abs_Diff'] = pd.to_numeric(sub['Abs_Diff'], errors='coerce')
    mae = sub['Abs_Diff'].mean()
    print(f"  {label}: n={len(sub)}, MAE={mae:.2f}")

# ── Latest XGBoost run ──────────────────────────────────────────────────────
latest = pd.read_csv(LATEST_XGB)
latest['PLAYER_NAME'] = latest['PLAYER_NAME'].astype(str).str.strip()
latest = latest.dropna(subset=['actual'])   # only matched players
latest['abs_diff'] = (latest['rank'] - latest['actual']).abs()

print(f"\nLatest XGBoost predictions file: {LATEST_XGB}")
print(f"  Total players with actual rank: {len(latest)}")
print(f"  MAE (all matched): {latest['abs_diff'].mean():.2f}")

# Match to common player names
# Try direct name match first
latest_in_common = latest[latest['PLAYER_NAME'].isin(common)]
print(f"  Players matching common set by name: {len(latest_in_common)}")

if len(latest_in_common) < len(common):
    # Show which common players are missing from latest predictions
    missing = common - set(latest['PLAYER_NAME'])
    print(f"\n  Common players NOT in latest XGB ({len(missing)}):")
    for p in sorted(missing):
        print(f"    - {p}")
    extra = set(latest['PLAYER_NAME']) - common
    print(f"\n  Latest XGB players not in common set: {len(extra)} (sample: {list(extra)[:5]})")

mae_common = latest_in_common['abs_diff'].mean()
print(f"\n  MAE on {len(latest_in_common)} common players: {mae_common:.2f}")

# Also show rank distribution for the matched common players
print(f"\n  Rank MAE breakdown for latest XGB on common players:")
latest_in_common = latest_in_common.copy()
latest_in_common['rank_bucket'] = pd.cut(latest_in_common['actual'], bins=[0,50,100,150,200,300], labels=['1-50','51-100','101-150','151-200','201+'])
print(latest_in_common.groupby('rank_bucket', observed=True)['abs_diff'].agg(['mean','count']).to_string())
