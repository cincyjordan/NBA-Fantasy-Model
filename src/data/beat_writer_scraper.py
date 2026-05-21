"""
Scrape NBA beat writer preseason articles (Aug 1 – Oct 20) for seasons 2019-2024.

Raw text collection only — no LLM extraction or feature engineering.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import ssl
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

from beat_writer_sources import BEAT_WRITER_SOURCES, TEAM_TO_NBA_TRICODE

PRESEASON_START_MM_DD = "08-01"
PRESEASON_END_MM_DD = "10-20"
REQUEST_DELAY_SECONDS = 2.5
MIN_ARTICLE_WORD_COUNT = 150
MAX_LISTING_PAGES = 40

OUTPUT_COLS = [
    "writer",
    "outlet",
    "team",
    "season",
    "date",
    "headline",
    "url",
    "full_text",
    "fetch_method",
    "word_count",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
}

VIEWLIFT_SEARCH_QUERY = """
query Search(
  $site: String!
  $keyword: String!
  $limit: Int
  $offset: Int
  $types: [String!]
) {
  search(site: $site, keyword: $keyword, limit: $limit, offset: $offset, types: $types) {
    records {
      id
      title
      gist { title permalink contentType }
    }
  }
}
"""

VIEWLIFT_PAGE_QUERY = """
query Page($site: String!, $path: String!, $device: Device!) {
  page(site: $site, path: $path, device: $device) {
    modules {
      __typename
      ... on ArticleDetailModule {
        contentData {
          ... on Article {
            publishDate
            author { name }
            gist { title permalink }
            metadata { name value }
          }
        }
      }
    }
  }
}
"""

_domain_last_request: dict[str, float] = {}
_http_session: requests.Session | None = None
_tls_insecure: bool = False


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _http_session_get() -> requests.Session:
    global _http_session
    if _http_session is None:
        configure_http_session(insecure=_tls_insecure)
    return _http_session  # type: ignore[return-value]


def configure_http_session(*, insecure: bool) -> None:
    """Configure shared requests session (certifi verify, or insecure fallback)."""
    global _http_session, _tls_insecure
    _tls_insecure = insecure
    if insecure:
        ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]
        try:
            import urllib3

            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        except Exception:
            pass

    sess = requests.Session()
    sess.headers.update(HEADERS)
    sess.verify = False if insecure else True
    if not insecure:
        try:
            import certifi

            sess.verify = certifi.where()
        except Exception:
            sess.verify = True
    _http_session = sess


def _tls_probe_ok() -> bool:
    try:
        _http_session_get().head("https://www.nba.com/", timeout=20)
        return True
    except requests.exceptions.SSLError:
        return False
    except requests.RequestException:
        return True


def ensure_http_tls(*, insecure_requested: bool) -> None:
    """Auto-fallback to unverified TLS when certificate verification fails (common on Windows)."""
    configure_http_session(insecure=insecure_requested)
    if insecure_requested:
        return
    if _tls_probe_ok():
        return
    print(
        "HTTPS: certificate verification failed; switching to unverified TLS "
        "(same as --ssl-insecure).",
        file=sys.stderr,
    )
    configure_http_session(insecure=True)


def preseason_window(season: int) -> tuple[date, date]:
    start = datetime.strptime(f"{season}-{PRESEASON_START_MM_DD}", "%Y-%m-%d").date()
    end = datetime.strptime(f"{season}-{PRESEASON_END_MM_DD}", "%Y-%m-%d").date()
    return start, end


def in_preseason_window(d: date, season: int) -> bool:
    start, end = preseason_window(season)
    return start <= d <= end


def _sleep_for_domain(url: str) -> None:
    domain = urlparse(url).netloc.lower()
    now = time.time()
    last = _domain_last_request.get(domain, 0.0)
    wait = REQUEST_DELAY_SECONDS - (now - last)
    if wait > 0:
        time.sleep(wait)
    _domain_last_request[domain] = time.time()


def _fetch_html(url: str, timeout: int = 25, extra_headers: dict[str, str] | None = None) -> str | None:
    _sleep_for_domain(url)
    try:
        resp = _http_session_get().get(url, headers=extra_headers, timeout=timeout)
        if resp.status_code != 200:
            return None
        return resp.text
    except requests.RequestException:
        return None


def _post_json(url: str, payload: dict, timeout: int = 25) -> dict | None:
    _sleep_for_domain(url)
    headers = {"Content-Type": "application/json"}
    try:
        resp = _http_session_get().post(url, json=payload, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return None
        return resp.json()
    except (requests.RequestException, ValueError):
        return None


def _parse_date(value: str | int | float | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc).date()
        except (OSError, OverflowError, ValueError):
            return None
    if not str(value).strip():
        return None
    text = str(value).strip()
    for fmt in (
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S%z",
        "%B %d, %Y",
        "%b %d, %Y",
        "%m/%d/%Y",
    ):
        try:
            return datetime.strptime(text[: len(fmt) + 5], fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", text)
    if m:
        return date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
    return None


def _normalize_url(base: str, href: str) -> str | None:
    if not href or href.startswith(("#", "javascript:", "mailto:")):
        return None
    return urljoin(base, href).split("#")[0].rstrip("/")


def _dedupe_links(items: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for item in items:
        url = item.get("url")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append(item)
    return out


def _team_nickname(team: str) -> str:
    return team.split()[-1]


def _author_matches_source(
    author: str | None, source: dict, *, headline: str = "", url: str = ""
) -> bool:
    author_l = (author or "").lower()
    url_l = url.lower()
    headline_l = headline.lower()
    writer_l = source["writer"].lower()
    url_src = source["author_url"].lower()
    slug_m = re.search(r"/author/([^/]+)/?", url_src)
    if slug_m:
        slug = slug_m.group(1)
        if slug in url_l:
            return True
        slug_parts = [p for p in slug.replace("-", " ").split() if p]
        if slug_parts and all(p in author_l for p in slug_parts):
            return True
    tokens = [t for t in re.split(r"\s+", writer_l) if len(t) > 1]
    if tokens and all(t in author_l for t in tokens):
        return True
    if tokens and all(t in headline_l for t in tokens):
        return True
    # NBC "Bulls Report" / similar columns are typically by the listed beat writer.
    nickname = _team_nickname(source["team"])
    if source["outlet_type"] == "nbc_regional" and f"{nickname.lower()} report" in headline_l:
        return True
    return False


def _viewlift_config(html: str) -> tuple[str, str] | None:
    site_m = re.search(r'"site"\s*:\s*"([^"]+)"', html)
    gql_m = re.search(r"https://[a-z0-9-]+\.api\.viewlift\.com/graphql", html)
    if site_m and gql_m:
        return site_m.group(1), gql_m.group(0)
    return None


def _viewlift_search(
    gql_url: str, site_id: str, keyword: str, offset: int, limit: int = 50
) -> list[dict]:
    payload = {
        "query": VIEWLIFT_SEARCH_QUERY,
        "variables": {
            "site": site_id,
            "keyword": keyword,
            "limit": limit,
            "offset": offset,
            "types": ["Article"],
        },
    }
    data = _post_json(gql_url, payload)
    if not data or data.get("errors"):
        return []
    return (data.get("data") or {}).get("search", {}).get("records") or []


def _viewlift_article_meta(
    gql_url: str, site_id: str, path: str
) -> tuple[str | None, date | None, str] | None:
    payload = {
        "query": VIEWLIFT_PAGE_QUERY,
        "variables": {"site": site_id, "path": path, "device": "WEB"},
    }
    data = _post_json(gql_url, payload)
    if not data or data.get("errors"):
        return None
    modules = ((data.get("data") or {}).get("page") or {}).get("modules") or []
    for mod in modules:
        content = mod.get("contentData")
        if not content:
            continue
        for art in content:
            if not isinstance(art, dict):
                continue
            gist = art.get("gist") or {}
            author = ((art.get("author") or {}).get("name")) or ""
            for meta in art.get("metadata") or []:
                if not isinstance(meta, dict):
                    continue
                name = str(meta.get("name") or "").lower()
                value = str(meta.get("value") or "")
                if name in ("author", "byline", "writer") and value:
                    author = value
                    break
            dt = _parse_date(art.get("publishDate"))
            title = (gist.get("title") or art.get("title") or "")[:300]
            return author, dt, title
    return None


def _extract_next_data_articles(
    html: str, base_url: str, source: dict, season: int
) -> list[dict]:
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []

    items: list[dict] = []
    seen: set[str] = set()

    def walk(obj: Any, depth: int = 0) -> None:
        if depth > 16:
            return
        if isinstance(obj, dict):
            title = obj.get("title") or obj.get("headline")
            slug = obj.get("permalink") or obj.get("slug") or obj.get("url")
            dt_raw = (
                obj.get("date")
                or obj.get("publishedOn")
                or obj.get("published")
                or obj.get("pubDate")
            )
            if title and slug and isinstance(slug, str):
                if "/videos/" in slug.lower():
                    pass
                elif "/news/" in slug.lower() or slug.lower().endswith("/news"):
                    dt = _parse_date(dt_raw)
                    if slug.startswith("/"):
                        url = f"https://www.nba.com{slug}"
                    elif slug.startswith("http"):
                        url = slug.split("#")[0].rstrip("/")
                    else:
                        url = _normalize_url(base_url, slug)
                    if url and url not in seen and dt and in_preseason_window(dt, season):
                        seen.add(url)
                        items.append(
                            {
                                "url": url,
                                "headline": str(title)[:300],
                                "date": dt.isoformat(),
                                "writer": source["writer"],
                                "team": source["team"],
                                "season": season,
                            }
                        )
            for v in obj.values():
                walk(v, depth + 1)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, depth + 1)

    walk(data)
    return items


def _fetch_wayback_snapshot_html(url: str, season: int) -> str | None:
    for stamp in (f"{season}1001120000", f"{season}0901120000", f"{season}0815120000"):
        api = f"http://archive.org/wayback/available?url={url}&timestamp={stamp}"
        _sleep_for_domain("archive.org")
        try:
            resp = _http_session_get().get(api, timeout=15)
            resp.raise_for_status()
            closest = resp.json().get("archived_snapshots", {}).get("closest")
            if not closest or not closest.get("available"):
                continue
            snap_url = closest["url"]
        except (requests.RequestException, ValueError, KeyError):
            continue
        _sleep_for_domain(snap_url)
        try:
            snap = _http_session_get().get(snap_url, timeout=25)
            if snap.status_code == 200:
                return snap.text
        except requests.RequestException:
            continue
    return None


def _collect_nbc_regional_links(source: dict, season: int) -> list[dict]:
    html = _fetch_html(source["author_url"])
    if not html:
        return []
    cfg = _viewlift_config(html)
    if not cfg:
        return []

    site_id, gql_url = cfg
    base = source["author_url"]
    nickname = _team_nickname(source["team"])
    keywords = [
        f"{nickname} preseason {season}",
        f"{nickname} training camp {season}",
        f"{source['writer']} {nickname} {season}",
    ]

    candidates: dict[str, str] = {}
    nick_l = nickname.lower()
    for keyword in keywords:
        for offset in range(0, 250, 50):
            records = _viewlift_search(gql_url, site_id, keyword, offset)
            if not records:
                break
            for rec in records:
                gist = rec.get("gist") or {}
                path = gist.get("permalink")
                if not path:
                    continue
                headline = (rec.get("title") or gist.get("title") or "")[:300]
                path_l = path.lower()
                head_l = headline.lower()
                if nick_l not in path_l and nick_l not in head_l and f"{nick_l} report" not in head_l:
                    continue
                full_url = urljoin(base, path).split("#")[0].rstrip("/")
                candidates[full_url] = headline

    items: list[dict] = []
    for url, headline in candidates.items():
        path = urlparse(url).path
        meta = _viewlift_article_meta(gql_url, site_id, path)
        if not meta:
            continue
        author, dt, title = meta
        if not _author_matches_source(author, source, headline=title or headline, url=url):
            continue
        if dt is None or not in_preseason_window(dt, season):
            continue
        items.append(
            {
                "url": url,
                "headline": title or headline,
                "date": dt.isoformat(),
                "writer": source["writer"],
                "team": source["team"],
                "season": season,
            }
        )
    return _dedupe_links(items)


def _extract_links_from_html(
    html: str,
    base_url: str,
    source: dict,
    season: int,
    *,
    require_date: bool = True,
) -> list[dict]:
    items = _extract_next_data_articles(html, base_url, source, season)
    soup = BeautifulSoup(html, "lxml")
    base_host = urlparse(base_url).netloc
    writer_slug = source["writer"].lower().split()[-1]

    for tag in soup.find_all(["article", "li", "motion-div", "div"]):
        anchor = tag.find("a", href=True)
        if anchor is None:
            continue
        url = _normalize_url(base_url, anchor["href"])
        if not url or urlparse(url).netloc != base_host:
            continue
        if not re.search(r"/(news|story|article|sports|nba|celtics|bulls|knicks|author)/", url, re.I):
            if not re.search(r"\d{4}/\d{2}/\d{2}|/\d{6,}/", url):
                continue

        headline = anchor.get_text(" ", strip=True)
        if not headline or len(headline) < 12:
            headline = tag.get_text(" ", strip=True)[:200]

        dt = None
        time_tag = tag.find("time")
        if time_tag and time_tag.get("datetime"):
            dt = _parse_date(time_tag["datetime"])
        if dt is None:
            dt = _parse_date(tag.get_text(" ", strip=True))

        if dt is not None and not in_preseason_window(dt, season):
            continue
        if require_date and dt is None:
            continue

        items.append(
            {
                "url": url,
                "headline": headline[:300],
                "date": dt.isoformat() if dt else "",
                "writer": source["writer"],
                "team": source["team"],
                "season": season,
            }
        )

    for anchor in soup.find_all("a", href=True):
        url = _normalize_url(base_url, anchor["href"])
        if not url or urlparse(url).netloc != base_host:
            continue
        headline = anchor.get_text(" ", strip=True)
        if len(headline) < 15:
            continue
        if writer_slug not in url.lower() and writer_slug not in headline.lower():
            if source["outlet_type"] not in ("team_site",):
                continue
        dt = _parse_date(url)
        if dt is not None and not in_preseason_window(dt, season):
            continue
        if require_date and dt is None:
            continue
        items.append(
            {
                "url": url,
                "headline": headline[:300],
                "date": dt.isoformat() if dt else "",
                "writer": source["writer"],
                "team": source["team"],
                "season": season,
            }
        )

    if source["outlet_type"] == "substack":
        for tag in soup.find_all("a", href=True):
            url = _normalize_url(base_url, tag["href"])
            if not url or urlparse(url).netloc != base_host:
                continue
            if "/p/" not in url:
                continue
            headline = tag.get_text(" ", strip=True) or url.rsplit("/", 1)[-1]
            parent = tag.find_parent()
            dt = None
            if parent:
                t = parent.find("time")
                if t and t.get("datetime"):
                    dt = _parse_date(t["datetime"])
            if dt is None or not in_preseason_window(dt, season):
                continue
            items.append(
                {
                    "url": url,
                    "headline": headline[:300],
                    "date": dt.isoformat(),
                    "writer": source["writer"],
                    "team": source["team"],
                    "season": season,
                }
            )

    return _dedupe_links(items)


def _paginate_urls(author_url: str, outlet_type: str) -> list[str]:
    urls = [author_url.rstrip("/")]
    if outlet_type == "local_newspaper" and "/posts.html" in author_url:
        for page in range(2, MAX_LISTING_PAGES + 1):
            urls.append(f"{author_url.split('?')[0]}?page={page}")
        return urls
    if outlet_type in ("nbc_regional", "free_sports_site", "local_newspaper"):
        for page in range(2, MAX_LISTING_PAGES + 1):
            urls.append(f"{author_url.rstrip('/')}/page/{page}/")
    if outlet_type == "substack":
        archive = author_url.rstrip("/")
        if not archive.endswith("/archive"):
            archive = f"{archive}/archive"
        urls = [f"{archive}?sort=new"]
    return urls


def _collect_team_site_links(source: dict, season: int) -> list[dict]:
    team = source["team"]
    tricode = TEAM_TO_NBA_TRICODE.get(team)
    items: list[dict] = []

    if tricode:
        api_url = f"https://cdn.nba.com/static/json/staticData/teamHomepageNews/{tricode}.json"
        _sleep_for_domain(api_url)
        try:
            resp = _http_session_get().get(
                api_url,
                headers={"Referer": "https://www.nba.com/"},
                timeout=25,
            )
            if resp.status_code == 200:
                data = resp.json()
                articles = data.get("articles") or data.get("items") or []
                if isinstance(data, dict) and "results" in data:
                    articles = data["results"].get("articles", articles)
                for art in articles:
                    if not isinstance(art, dict):
                        continue
                    dt = _parse_date(art.get("date") or art.get("published") or art.get("pubDate"))
                    if dt is None or not in_preseason_window(dt, season):
                        continue
                    slug = art.get("permalink") or art.get("slug") or art.get("url")
                    if not slug:
                        continue
                    if slug.startswith("/"):
                        url = f"https://www.nba.com{slug}"
                    elif slug.startswith("http"):
                        url = slug
                    else:
                        url = urljoin(source["author_url"] + "/", slug)
                    items.append(
                        {
                            "url": url,
                            "headline": (art.get("title") or art.get("headline") or "")[:300],
                            "date": dt.isoformat(),
                            "writer": source["writer"],
                            "team": team,
                            "season": season,
                        }
                    )
        except (requests.RequestException, json.JSONDecodeError, ValueError):
            pass

    html = _fetch_html(
        source["author_url"],
        extra_headers={"Referer": "https://www.nba.com/"},
    )
    if html:
        items.extend(_extract_links_from_html(html, source["author_url"], source, season))

    if not any(in_preseason_window(_parse_date(x["date"]), season) for x in items if x.get("date")):
        archived = _fetch_wayback_snapshot_html(source["author_url"], season)
        if archived:
            items.extend(_extract_links_from_html(archived, source["author_url"], source, season))

    return _dedupe_links(items)


def collect_article_links(source: dict, season: int) -> list[dict]:
    """
    Collect article URLs from an author page for a given season's preseason window.

    Returns list of {url, headline, date, writer, team, season}.
    Filters to August 1 – October 20 of the given season year.
    """
    if season not in source["seasons_active"]:
        return []

    outlet_type = source["outlet_type"]
    if outlet_type == "team_site":
        return _collect_team_site_links(source, season)
    if outlet_type == "nbc_regional":
        return _collect_nbc_regional_links(source, season)

    all_items: list[dict] = []
    window_start, _ = preseason_window(season)
    stop_early = False

    for page_url in _paginate_urls(source["author_url"], outlet_type):
        if stop_early:
            break
        html = _fetch_html(page_url, extra_headers={"Referer": page_url})
        if not html:
            continue
        page_items = _extract_links_from_html(
            html, page_url, source, season, require_date=False
        )
        if not page_items:
            continue
        all_items.extend(page_items)

        dates = [_parse_date(x["date"]) for x in page_items]
        dates = [d for d in dates if d is not None]
        if dates and min(dates) < window_start:
            stop_early = True

    return _resolve_and_filter_links(_dedupe_links(all_items), season)


def _date_from_article_html(html: str) -> date | None:
    soup = BeautifulSoup(html, "lxml")
    for prop in ("article:published_time", "og:published_time"):
        tag = soup.find("meta", property=prop)
        if tag and tag.get("content"):
            dt = _parse_date(tag["content"])
            if dt:
                return dt
    for script in soup.find_all("script", type="application/ld+json"):
        if not script.string:
            continue
        try:
            data = json.loads(script.string)
        except json.JSONDecodeError:
            continue
        nodes = data if isinstance(data, list) else [data]
        for node in nodes:
            if not isinstance(node, dict):
                continue
            for key in ("datePublished", "dateCreated", "uploadDate"):
                dt = _parse_date(node.get(key))
                if dt:
                    return dt
    return None


def _resolve_and_filter_links(items: list[dict], season: int) -> list[dict]:
    out: list[dict] = []
    for item in items:
        dt = _parse_date(item.get("date"))
        if dt is None or not in_preseason_window(dt, season):
            html = _fetch_html(item["url"], extra_headers={"Referer": item["url"]})
            if not html:
                continue
            dt = _date_from_article_html(html)
            if dt is None or not in_preseason_window(dt, season):
                continue
            item = {**item, "date": dt.isoformat()}
        out.append(item)
    return _dedupe_links(out)


def _extract_text_bs4(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "aside", "header"]):
        tag.decompose()
    selectors = [
        "article",
        "[itemprop='articleBody']",
        ".article-body",
        ".story-body",
        ".entry-content",
        ".post-content",
    ]
    for sel in selectors:
        node = soup.select_one(sel)
        if node:
            text = node.get_text("\n", strip=True)
            if len(text.split()) >= 50:
                return text
    return soup.get_text("\n", strip=True)


def _extract_text_newspaper(html: str, url: str) -> str | None:
    try:
        from newspaper import Article  # type: ignore

        article = Article(url)
        article.set_html(html)
        article.parse()
        return article.text
    except Exception:
        return None


def _try_wayback(url: str, year: int) -> str | None:
    api = f"http://archive.org/wayback/available?url={url}&timestamp={year}1001120000"
    _sleep_for_domain("archive.org")
    try:
        resp = _http_session_get().get(api, timeout=15)
        resp.raise_for_status()
        snapshots = resp.json().get("archived_snapshots", {})
        closest = snapshots.get("closest")
        if not closest or not closest.get("available"):
            return None
        snapshot_url = closest["url"]
    except (requests.RequestException, ValueError, KeyError):
        return None

    _sleep_for_domain(snapshot_url)
    try:
        snap_resp = _http_session_get().get(snapshot_url, timeout=25)
        if snap_resp.status_code != 200:
            return None
        text = _extract_text_newspaper(snap_resp.text, snapshot_url) or _extract_text_bs4(snap_resp.text)
        return text if text and len(text.split()) >= MIN_ARTICLE_WORD_COUNT else None
    except requests.RequestException:
        return None


def fetch_article_text(url: str, season: int | None = None) -> tuple[str | None, str]:
    """
    Fetch and clean full article text.

    Returns (text, fetch_method) where fetch_method is 'direct', 'wayback', or 'failed'.
    """
    html = _fetch_html(url)
    if html:
        text = _extract_text_newspaper(html, url) or _extract_text_bs4(html)
        if text and len(text.split()) >= MIN_ARTICLE_WORD_COUNT:
            return text, "direct"

    year = season or datetime.now().year
    wayback_text = _try_wayback(url, year)
    if wayback_text:
        return wayback_text, "wayback"

    return None, "failed"


def _load_seen_urls(output_csv: Path) -> set[str]:
    if not output_csv.exists():
        return set()
    try:
        df = pd.read_csv(output_csv, usecols=["url"])
        return set(df["url"].astype(str))
    except (ValueError, FileNotFoundError, pd.errors.EmptyDataError):
        return set()


def _append_row(output_csv: Path, row: dict) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_csv.exists() or output_csv.stat().st_size == 0
    with output_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in OUTPUT_COLS})


def scrape_beat_writer_articles(
    seasons: list[int] | None = None,
    output_csv: str = "data/raw/beat_writer_articles.csv",
    team_filter: str | None = None,
    writer_filter: str | None = None,
    resume: bool = True,
) -> None:
    """Main pipeline. Writes one CSV row per article as it is fetched."""
    seasons = seasons or [2019, 2020, 2021, 2022, 2023, 2024]
    out_path = _repo_root() / output_csv
    seen_urls = _load_seen_urls(out_path) if resume else set()

    sources = BEAT_WRITER_SOURCES
    if team_filter:
        sources = [s for s in sources if s["team"].lower() == team_filter.lower()]
    if writer_filter:
        sources = [s for s in sources if s["writer"].lower() == writer_filter.lower()]

    for source in sources:
        for season in seasons:
            if season not in source["seasons_active"]:
                continue

            links = collect_article_links(source, season)
            fetched = 0
            failed = 0

            for link in links:
                url = link["url"]
                if url in seen_urls:
                    continue
                text, method = fetch_article_text(url, season=season)
                word_count = len(text.split()) if text else 0
                if text is None or word_count < MIN_ARTICLE_WORD_COUNT:
                    failed += 1
                    seen_urls.add(url)
                    continue

                row = {
                    "writer": source["writer"],
                    "outlet": source["outlet"],
                    "team": source["team"],
                    "season": season,
                    "date": link["date"],
                    "headline": link.get("headline", ""),
                    "url": url,
                    "full_text": text,
                    "fetch_method": method,
                    "word_count": word_count,
                }
                _append_row(out_path, row)
                seen_urls.add(url)
                fetched += 1

            print(
                f"[{source['team']} | {source['writer']} | {season}] "
                f"Found {len(links)} links, fetched {fetched} articles ({failed} failed/paywalled)"
            )


def validate_output(csv_path: str) -> None:
    """Print summary stats for a collected articles CSV."""
    path = _repo_root() / csv_path
    if not path.exists():
        print(f"No file: {path}")
        return

    df = pd.read_csv(path)
    print(f"Total rows: {len(df)}")
    if df.empty:
        return

    print("\nBy team:")
    print(df.groupby("team").size().sort_values(ascending=False).to_string())

    print("\nBy season:")
    print(df.groupby("season").size().sort_values().to_string())

    print("\nBy fetch_method:")
    print(df.groupby("fetch_method").size().to_string())

    short = df[df["word_count"].fillna(0) < MIN_ARTICLE_WORD_COUNT]
    print(f"\nRows with word_count < {MIN_ARTICLE_WORD_COUNT}: {len(short)}")

    expected: dict[tuple[str, int], bool] = {}
    for src in BEAT_WRITER_SOURCES:
        for season in src["seasons_active"]:
            expected[(src["team"], season)] = False

    if {"team", "season"}.issubset(df.columns):
        for (team, season), _ in df.groupby(["team", "season"]).size().items():
            expected[(team, int(season))] = True

    missing = [k for k, ok in expected.items() if not ok]
    if missing:
        print("\nTeam-season pairs with zero articles:")
        for team, season in sorted(missing)[:30]:
            print(f"  {team} | {season}")
        if len(missing) > 30:
            print(f"  ... and {len(missing) - 30} more")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape NBA beat writer articles for preseason windows 2019-2024"
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=[2019, 2020, 2021, 2022, 2023, 2024],
    )
    parser.add_argument("--team", type=str, default=None, help="Filter to one team")
    parser.add_argument("--writer", type=str, default=None, help="Filter to one writer")
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/beat_writer_articles.csv",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh, ignore existing output file",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation report on existing output CSV only",
    )
    parser.add_argument(
        "--ssl-insecure",
        action="store_true",
        help="Disable TLS certificate verification (or set BEAT_WRITER_INSECURE_SSL=1)",
    )
    args = parser.parse_args()

    insecure = args.ssl_insecure or _env_truthy("BEAT_WRITER_INSECURE_SSL")
    ensure_http_tls(insecure_requested=insecure)

    if args.validate:
        validate_output(args.output)
    else:
        scrape_beat_writer_articles(
            seasons=args.seasons,
            output_csv=args.output,
            team_filter=args.team,
            writer_filter=args.writer,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
