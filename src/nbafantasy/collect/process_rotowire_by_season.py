"""Tag Rotowire injury-news rows with the NBA season their report date falls in.

Structural note (PRD-0 FR-8): this module used to run at import time. Inside a
package that makes every `import nbafantasy.collect` fail, so the body moved
under `main()` behind a `__main__` guard and the two hard-coded relative paths
now come from `nbafantasy.paths`. The computation is unchanged.
"""

from datetime import datetime

import pandas as pd

from nbafantasy.paths import DATA_PROCESSED, DATA_RAW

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


def main():
    df = pd.read_csv(DATA_RAW / "rotowire_injury_news.csv")

    # parse dates
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")

    df["season"] = df.apply(assign_season, axis=1)

    # save processed
    out_path = DATA_PROCESSED / "rotowire_by_season.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
