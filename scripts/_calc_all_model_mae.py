import pandas as pd
import numpy as np
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

XLSX = 'data/benchmarks/Draft_Projection_Accuracy.xlsx'

# ── Rebuild the 170-player common set ────────────────────────────────────────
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

common = set(old_df['Player']) & set(fopc_df['Player']) & set(xgbv2_matched['Player'])
actual_ranks = old_df.set_index('Player')['Actual_Rank'].to_dict()

print(f"Common player set: {len(common)} players")
print(f"Actual ranks sourced from: Old Projections sheet (2023-24 season)\n")

# ── Score a file that already has a rank column ───────────────────────────────
def score_with_rank(path, label, name_col='PLAYER_NAME', rank_col='rank'):
    df = pd.read_csv(path)
    df[name_col] = df[name_col].astype(str).str.strip()
    sub = df[df[name_col].isin(common)].copy()
    sub['actual'] = sub[name_col].map(actual_ranks)
    sub = sub.dropna(subset=['actual'])
    sub['abs_diff'] = (sub[rank_col] - sub['actual']).abs()
    return label, len(sub), round(sub['abs_diff'].mean(), 2)

# ── Score a file that only has raw predictions (compute rank from total_fantasy) ─
def score_raw_predictions(path, label, name_col='PLAYER_NAME',
                          gp_col='pred_games_played',
                          mpg_col='pred_minutes_per_game',
                          fpm_col='pred_fantasy_pts_per_minute',
                          total_col=None):
    df = pd.read_csv(path)
    df[name_col] = df[name_col].astype(str).str.strip()
    if total_col and total_col in df.columns:
        df['pred_total'] = df[total_col]
    else:
        df['pred_total'] = df[gp_col] * df[mpg_col] * df[fpm_col]
    # Rank descending (higher fantasy = lower rank number)
    df['computed_rank'] = df['pred_total'].rank(ascending=False, method='min').astype(int)
    sub = df[df[name_col].isin(common)].copy()
    sub['actual'] = sub[name_col].map(actual_ranks)
    sub = sub.dropna(subset=['actual'])
    sub['abs_diff'] = (sub['computed_rank'] - sub['actual']).abs()
    return label, len(sub), round(sub['abs_diff'].mean(), 2)

# ── Posthoc file: score both before and after injury adjustment ───────────────
def score_posthoc(path):
    df = pd.read_csv(path)
    df['PLAYER_NAME'] = df['PLAYER_NAME'].astype(str).str.strip()

    # Before posthoc: use pre-injury component predictions
    df['total_before'] = (df['pred_games_played_before_injury']
                          * df['pred_minutes_per_game_before_injury']
                          * df['pred_fantasy_pts_per_minute_before_injury'])
    df['rank_before'] = df['total_before'].rank(ascending=False, method='min').astype(int)

    # After posthoc: use adjusted totals
    df['total_after'] = df['pred_total_fantasy']
    df['rank_after'] = df['total_after'].rank(ascending=False, method='min').astype(int)

    rows = []
    for label, rank_col in [('XGBoost posthoc — BEFORE injury adjustment (in-model)', 'rank_before'),
                             ('XGBoost posthoc — AFTER injury adjustment (post-hoc)',  'rank_after')]:
        sub = df[df['PLAYER_NAME'].isin(common)].copy()
        sub['actual'] = sub['PLAYER_NAME'].map(actual_ranks)
        sub = sub.dropna(subset=['actual'])
        sub['abs_diff'] = (sub[rank_col] - sub['actual']).abs()
        rows.append((label, len(sub), round(sub['abs_diff'].mean(), 2)))
    return rows

# ── Run all ───────────────────────────────────────────────────────────────────
results = []

# Excel-based
for label, df in [('Old Projections (manual baseline)', old_df),
                  ('New FOPC (manual + FOPC rules)',    fopc_df)]:
    sub = df[df['Player'].isin(common)].copy()
    sub['Abs_Diff'] = pd.to_numeric(sub['Abs_Diff'], errors='coerce')
    results.append((label, len(sub), round(sub['Abs_Diff'].mean(), 2)))

xgbv2_c = xgbv2_matched[xgbv2_matched['Player'].isin(common)].copy()
xgbv2_c['Abs_Diff'] = pd.to_numeric(xgbv2_c['Abs_Diff'], errors='coerce')
results.append(('XGBoost v2 — first ML run (Excel)', len(xgbv2_c), round(xgbv2_c['Abs_Diff'].mean(), 2)))

# Raw prediction files (compute rank from components)
results.append(score_raw_predictions(
    'data/processed/model_predictions_2024.csv',
    'XGBoost legacy — raw components only (early run)'))
results.append(score_raw_predictions(
    'data/processed/xgb_model_predictions_2024-Updated-InjuryFOPC.csv',
    'XGBoost Updated-InjuryFOPC — raw components'))
results.append(score_raw_predictions(
    'data/processed/rf_model_predictions_2024.csv',
    'Random Forest — full feature set'))

# Posthoc experiment
results += score_posthoc('data/processed/xgb_model_predictions_2024-posthoc-injury.csv')

# Files with rank column
results.append(score_with_rank(
    'data/processed/xgb_model_predictions_2024-NEW.csv',
    'XGBoost 2024-NEW (intermediate)'))
results.append(score_with_rank(
    'data/processed/xgb_model_predictions_2024.csv',
    'XGBoost 2024 canonical — latest (in-model FOPC + residual head)'))
results.append(score_with_rank(
    'data/processed/vanilla_rf_predictions_2024.csv',
    'Vanilla RF (lags only, no FOPC, no residual head)'))
results.append(score_with_rank(
    'data/processed/vanilla_xgb_predictions_2024.csv',
    'Vanilla XGBoost (lags only, no FOPC, no residual head)'))

# ── Print summary ─────────────────────────────────────────────────────────────
print(f"{'MAE':>6}  {'n':>4}  Model")
print("-" * 72)
for label, n, mae in results:
    print(f"{mae:6.2f}  {n:4d}  {label}")
