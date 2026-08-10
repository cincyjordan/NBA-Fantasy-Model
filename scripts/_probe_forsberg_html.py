import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from beat_writer_scraper import _fetch_html, _extract_links_from_html, ensure_http_tls
from beat_writer_sources import BEAT_WRITER_SOURCES

ensure_http_tls(insecure_requested=True)
src = next(s for s in BEAT_WRITER_SOURCES if s["writer"] == "Chris Forsberg")
html = _fetch_html(src["author_url"]) or ""
items = _extract_links_from_html(html, src["author_url"], src, 2023, require_date=False)
print("extract_links count", len(items))
for it in items[:15]:
    print(it.get("date"), it.get("headline", "")[:55], it.get("url", "")[:70])

# raw article-ish hrefs
from bs4 import BeautifulSoup
from urllib.parse import urljoin

soup = BeautifulSoup(html, "lxml")
base = src["author_url"]
seen = set()
for a in soup.find_all("a", href=True):
    u = urljoin(base, a["href"]).split("#")[0].rstrip("/")
    if "nbcsportsboston.com" not in u or u in seen:
        continue
    if "/author/" in u and u != base.rstrip("/"):
        continue
    if re.search(r"/(celtics|nba|news|story)/", u, re.I) or re.search(r"/\d{4}/", u):
        seen.add(u)
        print("href", u[:90], "|", a.get_text(" ", strip=True)[:40])
