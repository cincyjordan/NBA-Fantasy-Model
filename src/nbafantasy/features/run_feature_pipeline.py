"""Build processed game-level features from raw player_game_logs_<suffix>.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from nbafantasy.features.build_features import (
    add_fantasy_points,
    add_rest_features,
    add_rolling_stats,
    preprocess_dates,
)
from nbafantasy.paths import DATA_PROCESSED, DATA_RAW


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suffix",
        default="2024",
        help="Season file tag, e.g. 2024 -> data/raw/player_game_logs_2024.csv and "
        "data/processed/game_level_dataset_2024.csv (default: 2024)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    suffix = str(args.suffix).strip()

    raw_path = DATA_RAW / f"player_game_logs_{suffix}.csv"
    out_path = DATA_PROCESSED / f"game_level_dataset_{suffix}.csv"

    if not raw_path.is_file():
        raise SystemExit(f"Raw game logs not found: {raw_path}")

    df = pd.read_csv(raw_path)
    df = preprocess_dates(df)
    df = add_fantasy_points(df)
    df = add_rest_features(df)
    df = add_rolling_stats(df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
