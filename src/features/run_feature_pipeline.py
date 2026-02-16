import pandas as pd
from build_features import preprocess_dates, add_fantasy_points, add_rest_features, add_rolling_stats


df = pd.read_csv("data/raw/player_game_logs_2019.csv")
df = preprocess_dates(df)
df = add_fantasy_points(df)
df = add_rest_features(df)
df = add_rolling_stats(df)

df.to_csv("data/processed/game_level_dataset_2019.csv", index=False)