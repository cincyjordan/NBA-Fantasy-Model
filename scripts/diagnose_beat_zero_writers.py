"""
Diagnose why writer×season jobs have zero articles.

Usage:
  python scripts/diagnose_beat_zero_writers.py --seasons 2023 \\
    --articles-csv data/raw/beat_writer_articles_2023_24.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src" / "data"))

from beat_writer_scraper import (  # noqa: E402
    _collect_author_page_links,
    _collect_cdx_author_links,
    _collect_nbc_regional_links,
    _collect_team_site_links,
    _extract_links_from_html,
    _fetch_html,
    _fetch_wayback_snapshot_html,
    _resolve_and_filter_links,
    build_writer_season_gap_report,
    ensure_http_tls,
)
from beat_writer_sources import BEAT_WRITER_SOURCES  # noqa: E402


def _stage_counts(source: dict, season: int) -> dict:
    """Break discovery into stages without fetching full article text."""
    out: dict = str | int = {
        "outlet_type": source["outlet_type"],
        "author_url": source["author_url"],
    }
    html = _fetch_html(source["author_url"]) or ""
    out["author_html_bytes"] = len(html)
    loose = _extract_links_from_html(
        html, source["author_url"], source, season, require_date=False
    )
    out["loose_listing_links"] = len(loose)
    archived = _fetch_wayback_snapshot_html(source["author_url"], season)
    out["wayback_author_bytes"] = len(archived or "")
    if archived:
        out["wayback_loose_links"] = len(
            _extract_links_from_html(
                archived, source["author_url"], source, season, require_date=False
            )
        )
    else:
        out["wayback_loose_links"] = 0
    out["cdx_links"] = len(_collect_cdx_author_links(source, season, limit=30))

    ot = source["outlet_type"]
    if ot == "team_site":
        raw = _collect_team_site_links(source, season)
    elif ot == "nbc_regional":
        raw = _collect_nbc_regional_links(source, season)
    else:
        raw = _collect_author_page_links(source, season)
    out["collector_raw_links"] = len(raw)
    resolved = _resolve_and_filter_links(raw, source, season)
    out["preseason_resolved_links"] = len(resolved)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="+", type=int, default=[2023])
    parser.add_argument("--articles-csv", default="data/raw/beat_writer_articles_2023_24.csv")
    parser.add_argument("--output", default="data/processed/beat_writer_zero_diagnosis_2023.csv")
    parser.add_argument("--only-zero", action="store_true", default=True)
    parser.add_argument("--sample", type=int, default=0, help="Limit to N zero writers (0=all)")
    args = parser.parse_args()

    ensure_http_tls(insecure_requested=True)
    gap = build_writer_season_gap_report(_REPO / args.articles_csv, seasons=args.seasons)
    season = args.seasons[0]
    targets = gap[gap["status"] == "zero_articles"]
    if args.sample:
        targets = targets.head(args.sample)

    rows: list[dict] = []
    for _, g in targets.iterrows():
        src = next(s for s in BEAT_WRITER_SOURCES if s["writer"] == g["writer"])
        print(f"Diagnosing {g['writer']} ({g['outlet_type']})...", flush=True)
        diag = _stage_counts(src, season)
        diag["team"] = g["team"]
        diag["writer"] = g["writer"]
        diag["season"] = season

        if diag["preseason_resolved_links"] == 0:
            if diag["author_html_bytes"] == 0:
                diag["failure_stage"] = "author_page_unreachable"
            elif diag["loose_listing_links"] == 0 and diag["wayback_loose_links"] == 0 and diag["cdx_links"] == 0:
                diag["failure_stage"] = "no_links_on_page"
            elif diag["collector_raw_links"] > 0 and diag["preseason_resolved_links"] == 0:
                diag["failure_stage"] = "date_filter_or_resolve"
            elif diag["loose_listing_links"] > 0 or diag["wayback_loose_links"] > 0 or diag["cdx_links"] > 0:
                diag["failure_stage"] = "listing_match_or_resolve"
            else:
                diag["failure_stage"] = "collector_empty"
        else:
            diag["failure_stage"] = "discovery_ok_fetch_maybe_failed"

        rows.append(diag)

    out_df = pd.DataFrame(rows)
    out_path = _REPO / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print(f"\nWrote {out_path}")
    print("\nFailure stage counts:")
    print(out_df["failure_stage"].value_counts().to_string())
    print("\nBy outlet_type:")
    print(
        out_df.groupby(["outlet_type", "failure_stage"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )


if __name__ == "__main__":
    main()
