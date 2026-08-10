"""Fast diagnosis (no per-article resolve)."""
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
    _extract_links_from_html,
    _fetch_html,
    _fetch_wayback_snapshot_html,
    build_writer_season_gap_report,
    ensure_http_tls,
)
from beat_writer_sources import BEAT_WRITER_SOURCES  # noqa: E402


def diagnose(source: dict, season: int) -> dict:
    html = _fetch_html(source["author_url"]) or ""
    loose = len(
        _extract_links_from_html(
            html, source["author_url"], source, season, require_date=False
        )
    )
    archived = _fetch_wayback_snapshot_html(source["author_url"], season)
    wb_loose = 0
    if archived:
        wb_loose = len(
            _extract_links_from_html(
                archived, source["author_url"], source, season, require_date=False
            )
        )
    cdx = len(_collect_cdx_author_links(source, season, limit=25))
    # Skip full _collect_author_page_links (slow); quick only
    return {
        "author_html_bytes": len(html),
        "loose_listing_links": loose,
        "wayback_author_ok": bool(archived),
        "wayback_loose_links": wb_loose,
        "cdx_links": cdx,
    }


def classify(d: dict) -> str:
    if d["author_html_bytes"] == 0:
        return "A_unreachable"
    if d["loose_listing_links"] == 0 and d["wayback_loose_links"] == 0 and d["cdx_links"] == 0:
        return "B_no_article_links_in_html"
    if d["loose_listing_links"] > 0 or d["wayback_loose_links"] > 0:
        return "C_has_listing_links_likely_date_or_fetch"
    if d["cdx_links"] > 0:
        return "D_cdx_only_likely_resolve_or_fetch"
    return "E_other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="+", type=int, default=[2023])
    parser.add_argument("--articles-csv", default="data/raw/beat_writer_articles_2023_24.csv")
    parser.add_argument("--output", default="data/processed/beat_writer_zero_diagnosis_quick.csv")
    args = parser.parse_args()

    ensure_http_tls(insecure_requested=True)
    gap = build_writer_season_gap_report(_REPO / args.articles_csv, seasons=args.seasons)
    targets = gap[gap["status"] == "zero_articles"]

    rows = []
    for i, (_, g) in enumerate(targets.iterrows(), 1):
        src = next(s for s in BEAT_WRITER_SOURCES if s["writer"] == g["writer"])
        print(f"[{i}/{len(targets)}] {g['writer']}", flush=True)
        d = diagnose(src, args.seasons[0])
        d.update(
            team=g["team"],
            writer=g["writer"],
            outlet_type=g["outlet_type"],
            author_url=g["author_url"],
            bucket=classify(d),
        )
        rows.append(d)

    df = pd.DataFrame(rows)
    out = _REPO / args.output
    df.to_csv(out, index=False)
    print(f"\nWrote {out}\n")
    print(df["bucket"].value_counts().to_string())
    print("\nBy outlet_type:")
    print(pd.crosstab(df["outlet_type"], df["bucket"]).to_string())


if __name__ == "__main__":
    main()
