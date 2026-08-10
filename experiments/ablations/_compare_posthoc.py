import pandas as pd
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from nbafantasy.paths import BENCHMARK_XLSX as XLSX, DATA_PROCESSED

def load_sheet(sheet, col_names):
    raw = pd.read_excel(XLSX, sheet_name=sheet, header=None, skiprows=2)
    raw.columns = col_names
    raw = raw.dropna(subset=['Player'])
    raw['Player'] = raw['Player'].astype(str).str.strip()
    return raw

old_df   = load_sheet('Old Projections', ['Player','Proj_Rank','Actual_Rank','Rank_Diff','Abs_Diff'])
fopc_df  = load_sheet('New Projections with FOPC', ['Player','Proj_Rank','Actual_Rank','Rank_Diff','Abs_Diff'])
xgbv2_df = load_sheet('XGBoost Model v2', ['Player','Proj_Rank','Actual_Rank','Rank_Diff','Abs_Diff'])
xgbv2_matched = xgbv2_df.dropna(subset=['Actual_Rank'])
common = set(old_df['Player']) & set(fopc_df['Player']) & set(xgbv2_matched['Player'])
actual_ranks = old_df.set_index('Player')['Actual_Rank'].to_dict()

# ── Check the NEW file ────────────────────────────────────────────────────────
new_df = pd.read_csv(DATA_PROCESSED / 'xgb_model_predictions_2024-NEW.csv')
print('NEW file — injury_posthoc_applied:',
      new_df['injury_posthoc_applied'].value_counts().to_dict() if 'injury_posthoc_applied' in new_df.columns else 'column not present')
print()

# ── Canonical: with vs without posthoc ───────────────────────────────────────
canon = pd.read_csv(DATA_PROCESSED / 'xgb_model_predictions_2024.csv')
canon['PLAYER_NAME'] = canon['PLAYER_NAME'].str.strip()
print('Canonical — injury_posthoc_applied:', canon['injury_posthoc_applied'].value_counts().to_dict())

# With posthoc (existing rank column)
sub = canon[canon['PLAYER_NAME'].isin(common)].copy()
sub['actual'] = sub['PLAYER_NAME'].map(actual_ranks)
sub = sub.dropna(subset=['actual'])
mae_with = (sub['rank'] - sub['actual']).abs().mean()
print(f'Canonical WITH posthoc (8 players adjusted): MAE = {mae_with:.2f}')

# Without posthoc (re-rank using before-injury predictions)
canon['total_no_posthoc'] = (canon['pred_games_played_before_injury']
                             * canon['pred_minutes_per_game_before_injury']
                             * canon['pred_fantasy_pts_per_minute_before_injury'])
canon['rank_no_posthoc'] = canon['total_no_posthoc'].rank(ascending=False, method='min').astype(int)
sub2 = canon[canon['PLAYER_NAME'].isin(common)].copy()
sub2['actual'] = sub2['PLAYER_NAME'].map(actual_ranks)
sub2 = sub2.dropna(subset=['actual'])
mae_without = (sub2['rank_no_posthoc'] - sub2['actual']).abs().mean()
print(f'Canonical WITHOUT posthoc (pure model output): MAE = {mae_without:.2f}')

# Show the 8 affected players
print()
print('8 players where posthoc was applied:')
affected = canon[canon['injury_posthoc_applied'] == 1][['PLAYER_NAME', 'rank', 'rank_no_posthoc']].copy()
affected['actual'] = affected['PLAYER_NAME'].map(actual_ranks)
affected['abs_with']    = (affected['rank'] - affected['actual']).abs()
affected['abs_without'] = (affected['rank_no_posthoc'] - affected['actual']).abs()
affected['posthoc_helped'] = affected['abs_with'] < affected['abs_without']
print(affected.to_string())
