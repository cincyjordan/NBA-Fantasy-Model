# src/process/process_rotowire_by_season.py

import pandas as pd
from datetime import datetime

df = pd.read_csv("data/raw/rotowire_injury_news.csv")

# parse dates
df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")

# define seasons (regular season ranges)
seasons = {
    "2020-21": (datetime(2020, 12, 22), datetime(2021, 7, 20)),
    "2021-22": (datetime(2021, 10, 19), datetime(2022, 4, 10)),
    "2022-23": (datetime(2022, 10, 18), datetime(2023, 4, 9)),
    "2023-24": (datetime(2023, 10, 17), datetime(2024, 4, 10))
}

def assign_season(row):
    if pd.isna(row["report_date"]):
        return "unknown"
    for season, (start, end) in seasons.items():
        if start <= row["report_date"] <= end:
            return season
    return "offseason"

df["season"] = df.apply(assign_season, axis=1)

# save processed
df.to_csv("data/processed/rotowire_by_season.csv", index=False)
print("Saved rotowire_by_season.csv")
