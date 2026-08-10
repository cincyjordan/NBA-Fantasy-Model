"""Quick probe: why do author pages return 0 preseason links?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from beat_writer_scraper import (
    _extract_links_from_html,
    _fetch_html,
    _fetch_wayback_snapshot_html,
    collect_article_links,
    ensure_http_tls,
)
from beat_writer_sources import BEAT_WRITER_SOURCES

ensure_http_tls(insecure_requested=True)
SEASON = 2023
WRITERS = [
    "Brian Lewis",
    "Erik Slater",
    "Rick Bonnell",
    "Joe Cowley",
    "Chris Fedor",
    "Ira Winderman",
    "Chris Forsberg",
]

for name in WRITERS:
    src = next(s for s in BEAT_WRITER_SOURCES if s["writer"] == name)
    html = _fetch_html(src["author_url"]) or ""
    loose = _extract_links_from_html(
        html, src["author_url"], src, SEASON, require_date=False
    )
    strict = _extract_links_from_html(html, src["author_url"], src, SEASON)
    links = collect_article_links(src, SEASON)
    print(f"\n=== {name} ({src['outlet_type']}) ===")
    print("url:", src["author_url"][:70])
    print("html bytes:", len(html), "loose:", len(loose), "strict:", len(strict), "final:", len(links))
    for it in loose[:3]:
        print(" ", it.get("date"), (it.get("headline") or "")[:45])
