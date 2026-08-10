import sys
from pathlib import Path


from nbafantasy.collect.beat_writer.scraper import collect_article_links, ensure_http_tls
from nbafantasy.collect.beat_writer.sources import BEAT_WRITER_SOURCES

ensure_http_tls(insecure_requested=True)
src = next(s for s in BEAT_WRITER_SOURCES if s["writer"] == "Joe Cowley")
for season in (2022, 2023):
    links = collect_article_links(src, season)
    print(f"Joe Cowley {season}: {len(links)} links")
    for L in links[:3]:
        print(" ", L.get("date"), L.get("headline", "")[:50])
