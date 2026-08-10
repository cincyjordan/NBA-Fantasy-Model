"""
Report writer×season jobs with zero articles in the output CSV.

Use this to find Forsberg-style gaps without collecting failed URLs manually.
Then retry with:
  python src/data/beat_writer_scraper.py --from-gaps data/processed/beat_writer_gaps_2023.csv --seasons 2023
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src" / "data"))

from beat_writer_scraper import build_writer_season_gap_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Beat writer writer×season gap report")
    parser.add_argument(
        "--articles-csv",
        default="data/raw/beat_writer_articles.csv",
        help="Scraped articles CSV",
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=[2023],
        help="Season keys to include (same as scraper --seasons)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV (default: data/processed/beat_writer_gaps_<min>_<max>.csv)",
    )
    args = parser.parse_args()

    df = build_writer_season_gap_report(
        _REPO / args.articles_csv,
        seasons=args.seasons,
    )
    out = args.output
    if not out:
        smin, smax = min(args.seasons), max(args.seasons)
        out = f"data/processed/beat_writer_gaps_{smin}_{smax}.csv"
    out_path = _REPO / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    zero = df[df["status"] == "zero_articles"]
    print(f"Wrote {len(df)} writer×season rows to {out_path}")
    print(f"  zero_articles: {len(zero)}")
    print(f"  has_articles:  {(df['status'] == 'has_articles').sum()}")
    if not zero.empty:
        print("\nSample gaps (first 20):")
        cols = ["team", "writer", "outlet_type", "season", "article_count"]
        print(zero[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
