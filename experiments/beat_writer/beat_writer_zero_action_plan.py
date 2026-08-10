"""
Map each zero-article writer to a fix strategy (from diagnosis + registry).

Writes: data/processed/beat_writer_zero_action_plan.csv

Does not scrape — instant analysis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from nbafantasy.paths import REPO_ROOT as _REPO

from nbafantasy.collect.beat_writer.scraper import build_writer_season_gap_report  # noqa: E402
from nbafantasy.collect.beat_writer.sources import BEAT_WRITER_SOURCES  # noqa: E402

DIAG_PATH = _REPO / "data/processed/beat_writer_zero_diagnosis_quick.csv"

STRATEGY_RULES = [
    (
        "A_unreachable",
        "fast_discovery",
        "Live site blocked. Use: --fast-discovery (Wayback author + CDX only).",
    ),
    (
        "B_no_article_links_in_html",
        "substack_or_js",
        "Page loads but no article URLs in HTML. Substack: /feed; others: Playwright.",
    ),
    (
        "C_has_listing_links_likely_date_or_fetch",
        "fast_discovery_cdx",
        "Has links on live/Wayback but wrong year. Use: --fast-discovery + CDX slug wildcard.",
    ),
]


def _strategy(row: pd.Series) -> tuple[str, str]:
    bucket = row.get("bucket", "")
    for b, tier, note in STRATEGY_RULES:
        if bucket == b:
            return tier, note
    return "manual", "Review author_url or add outlet-specific handler."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--articles-csv", default="data/raw/beat_writer_articles_2023_24.csv")
    parser.add_argument("--seasons", nargs="+", type=int, default=[2023])
    parser.add_argument(
        "--output",
        default="data/processed/beat_writer_zero_action_plan.csv",
    )
    args = parser.parse_args()

    gap = build_writer_season_gap_report(_REPO / args.articles_csv, seasons=args.seasons)
    zeros = gap[gap["status"] == "zero_articles"].copy()

    diag = None
    if DIAG_PATH.exists():
        diag = pd.read_csv(DIAG_PATH)
        zeros = zeros.merge(
            diag[
                [
                    "writer",
                    "bucket",
                    "author_html_bytes",
                    "loose_listing_links",
                    "wayback_loose_links",
                    "cdx_links",
                ]
            ],
            on="writer",
            how="left",
        )

    tiers: list[str] = []
    notes: list[str] = []
    for _, row in zeros.iterrows():
        t, n = _strategy(row)
        tiers.append(t)
        notes.append(n)

    zeros["retry_tier"] = tiers
    zeros["fix_note"] = notes
    zeros["retry_command"] = (
        "python -m nbafantasy.collect.beat_writer.scraper --ssl-insecure --fast-discovery "
        f'--writer "{zeros["writer"]}" --seasons {args.seasons[0]} '
        f"--output {args.articles_csv}"
    )

    out = _REPO / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    zeros.to_csv(out, index=False)

    print(f"Wrote {out} ({len(zeros)} zero writers)\n")
    print("Retry tier counts:")
    print(zeros["retry_tier"].value_counts().to_string())
    print("\nRun ALL zeros fast (stop your slow full scrape first):")
    print(
        f"  python -m nbafantasy.collect.beat_writer.scraper --ssl-insecure --fast-discovery "
        f"--from-gaps data/processed/beat_writer_gaps_{args.seasons[0]}_{args.seasons[0]}.csv "
        f"--seasons {args.seasons[0]} --output {args.articles_csv}"
    )


if __name__ == "__main__":
    main()
