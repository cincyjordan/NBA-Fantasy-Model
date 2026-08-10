"""
Coverage table: registry vs scraped articles CSV.

Example:
  python scripts/beat_writer_coverage_report.py \\
    --articles-csv data/raw/beat_writer_articles_2023_24.csv \\
    --seasons 2023 \\
    --output data/processed/beat_writer_coverage_2023_24.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src" / "data"))

from beat_writer_scraper import build_coverage_report, ensure_http_tls  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Beat writer coverage report")
    parser.add_argument("--articles-csv", default="data/raw/beat_writer_articles.csv")
    parser.add_argument("--seasons", nargs="+", type=int, default=[2023])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    ensure_http_tls(insecure_requested=False)
    df = build_coverage_report(_REPO / args.articles_csv, seasons=args.seasons)
    smin, smax = min(args.seasons), max(args.seasons)
    out = args.output or f"data/processed/beat_writer_coverage_{smin}_{smax}.csv"
    out_path = _REPO / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    ok = df[df["status"] == "has_articles"]
    zero = df[df["status"] == "zero_articles"]
    print(f"Wrote {out_path}")
    print(f"  has_articles: {len(ok)}  |  zero: {len(zero)}  |  total articles: {int(df['article_count'].sum())}")
    if not ok.empty:
        print("\nTop writers:")
        print(
            ok.sort_values("article_count", ascending=False)[
                ["team", "writer", "outlet_type", "article_count"]
            ].head(15).to_string(index=False)
        )


if __name__ == "__main__":
    main()
