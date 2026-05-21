import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))

from beat_writer_scraper import (
    _author_matches_source,
    _viewlift_article_meta,
    _viewlift_search,
    ensure_http_tls,
)
from beat_writer_sources import BEAT_WRITER_SOURCES

ensure_http_tls(insecure_requested=True)
src = next(s for s in BEAT_WRITER_SOURCES if s["writer"] == "KC Johnson")
site, gql = "chsn", "https://chsn-cached.api.viewlift.com/graphql"

oldest = None
newest = None
author_hits = 0
for offset in range(0, 200, 50):
    recs = _viewlift_search(gql, site, "Bulls", offset)
    if not recs:
        print("stop at offset", offset)
        break
    for rec in recs:
        path = (rec.get("gist") or {}).get("permalink")
        if not path:
            continue
        meta = _viewlift_article_meta(gql, site, path)
        if not meta:
            continue
        author, dt, title = meta
        if dt:
            oldest = dt if oldest is None or dt < oldest else oldest
            newest = dt if newest is None or dt > newest else newest
        if _author_matches_source(author, src):
            author_hits += 1
            if dt and date(2022, 8, 1) <= dt <= date(2022, 10, 20):
                print("2022 preseason", dt, title[:50])

print("oldest", oldest, "newest", newest, "author_hits", author_hits)
