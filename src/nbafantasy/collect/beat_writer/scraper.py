"""
Scrape NBA beat writer preseason articles (Aug 1 – Oct 20) for the 2023-24 season window.

Focused single-season collection (default season 2023). Raw text only — no feature engineering.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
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
import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from nbafantasy.collect.beat_writer.sources import BEAT_WRITER_SOURCES, TEAM_TO_NBA_TRICODE

# Team path segment on NBC regional sites (author pages often lack Viewlift config).
NBC_TEAM_SLUG: dict[str, str] = {
    "Boston Celtics": "boston-celtics",
    "Chicago Bulls": "chicago-bulls",
    "Sacramento Kings": "sacramento-kings",
}

NBC_SKIP_PATH_RE = re.compile(
    r"live-updates|where-to-watch|mobile-app|/videos/|/podcasts/",
    re.I,
)

SKIP_LISTING_PATH_RE = re.compile(
    r"/(tag|tags|category|categories|search|video|videos|podcast|newsletter|"
    r"subscribe|login|register|about|contact|privacy|terms|shop|feeds?)(/|$)",
    re.I,
)
ARTICLE_PATH_HINT_RE = re.compile(
    r"/(news|story|stories|article|articles|sports|nba|post|posts)(\b|/)",
    re.I,
)
DATE_IN_PATH_RE = re.compile(r"/\d{4}/\d{2}/\d{2}/")
NUMERIC_ID_PATH_RE = re.compile(r"/\d{6,}(/|$)")
SUBSTACK_POST_RE = re.compile(r"/p/[a-z0-9-]+", re.I)
SUBSTACK_POST_URL_RE = re.compile(
    r"https?://[a-z0-9.-]+\.substack\.com/p/[a-z0-9-]+", re.I
)
CLUTCH_NBA_ARTICLE_URL_RE = re.compile(
    r"https?://(?:www\.)?clutchpoints\.com/nba/[a-z0-9-]{12,}", re.I
)

PRESEASON_START_MM_DD = "08-01"
PRESEASON_END_MM_DD = "10-20"
REQUEST_DELAY_SECONDS = 2.5
MIN_ARTICLE_WORD_COUNT = 150
MAX_LISTING_PAGES = 40
AUTHOR_LISTING_PAGES = 12
MAX_RESOLVE_CANDIDATES = 40
CDX_PER_PREFIX_LIMIT = 35
MIN_LIVE_HTML_BYTES = 500

WAYBACK_JUNK_INDICATORS = [
    "archive team",
    "archiveteam.org",
    "rogue archivist",
    "dying or deleted websites",
    "digital heritage",
    "internet archive collection",
    "archive-it team",
]

# Prefer Wayback for article body when live sites are paywalled.
WAYBACK_FIRST_HOSTS = frozenset(
    {
        "nypost.com",
        "nydailynews.com",
        "charlotteobserver.com",
        "chicago.suntimes.com",
        "cleveland.com",
        "freep.com",
        "detroitnews.com",
        "jsonline.com",
        "inquirer.com",
        "orlandosentinel.com",
        "sun-sentinel.com",
        "dallasnews.com",
        "houstonchronicle.com",
        "sfchronicle.com",
        "sacbee.com",
        "expressnews.com",
        "startribune.com",
        "azcentral.com",
        "commercialappeal.com",
        "oregonlive.com",
        "sltrib.com",
        "newsday.com",
        "thestar.com",
        "nola.com",
        "bostonglobe.com",
        "miamiherald.com",
        "indystar.com",
    }
)

# Cloudflare / bot-protected newspapers — skip requests, use stealth Playwright.
STEALTH_REQUIRED_HOSTS = frozenset(
    {
        "nypost.com",
        "nydailynews.com",
        "dallasnews.com",
        "sfchronicle.com",
        "sun-sentinel.com",
        "miamiherald.com",
        "inquirer.com",
        "jsonline.com",
        "charlotteobserver.com",
        "bostonglobe.com",
        "startribune.com",
        "azcentral.com",
        "sltrib.com",
        "commercialappeal.com",
        "oregonlive.com",
        "expressnews.com",
        "indystar.com",
        "detroitnews.com",
        "freep.com",
        "sacbee.com",
        "houstonchronicle.com",
        "thestar.com",
        "newsday.com",
    }
)

_PLAYWRIGHT_STEALTH_INIT_SCRIPT = """
    Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
    Object.defineProperty(navigator, 'plugins', {get: () => [1,2,3,4,5]});
    Object.defineProperty(navigator, 'languages', {get: () => ['en-US', 'en']});
    window.chrome = {runtime: {}};
    Object.defineProperty(navigator, 'permissions', {
        get: () => ({query: () => Promise.resolve({state: 'granted'})})
    });
"""

# Sites that put stories under /YYYY/MM/DD/ (CDX prefix per season year).
DATE_TREE_HOSTS = frozenset(
    {
        "nypost.com",
        "chicago.suntimes.com",
        "dallasnews.com",
        "houstonchronicle.com",
        "sfchronicle.com",
    }
)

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
_playwright_enabled: bool = False
_playwright_cm: Any = None
_playwright_browser: Any = None
_playwright_context: Any = None
_active_scrape_source: dict | None = None
_last_fetch_via_playwright: bool = False

# Outlets that usually need a real browser (bot wall or client-rendered listings).
PLAYWRIGHT_FIRST_OUTLETS = frozenset({"free_sports_site", "substack"})

_nba_team_hub_slugs: frozenset[str] | None = None


def _repo_root() -> Path:
    from nbafantasy.paths import REPO_ROOT

    return REPO_ROOT


def _is_wayback_junk(text: str) -> bool:
    """Detect archive.org collection pages returned instead of actual articles."""
    if not isinstance(text, str) or len(text) < 50:
        return True
    t = text.lower()
    return any(indicator in t for indicator in WAYBACK_JUNK_INDICATORS)


def _host_clean(url: str) -> str:
    return urlparse(url).netloc.lower().replace("www.", "")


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


def configure_playwright(*, enabled: bool) -> None:
    global _playwright_enabled
    _playwright_enabled = enabled


def _playwright_import_ok() -> bool:
    try:
        import playwright  # noqa: F401

        return True
    except ImportError:
        return False


def _playwright_ensure() -> bool:
    """Start headless Chromium once per scrape run."""
    global _playwright_cm, _playwright_browser, _playwright_context
    if not _playwright_enabled or not _playwright_import_ok():
        return False
    if _playwright_context is not None:
        return True
    try:
        from playwright.sync_api import sync_playwright

        _playwright_cm = sync_playwright().start()
        _playwright_browser = _playwright_cm.chromium.launch(
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-infobars",
                "--window-position=0,0",
                "--ignore-certificate-errors",
                "--ignore-certificate-errors-spki-list",
            ],
        )
        _playwright_context = _playwright_browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            locale="en-US",
            timezone_id="America/Chicago",
            viewport={"width": 1366, "height": 768},
            device_scale_factor=1,
            java_script_enabled=True,
            accept_downloads=False,
            extra_http_headers={
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
                "Accept-Encoding": "gzip, deflate, br",
                "DNT": "1",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
                "Sec-Fetch-Dest": "document",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Site": "none",
                "Sec-Fetch-User": "?1",
            },
        )
        _playwright_context.add_init_script(_PLAYWRIGHT_STEALTH_INIT_SCRIPT)
        try:
            from playwright_stealth import stealth_sync

            stealth_sync(_playwright_context)
            print("playwright-stealth: active")
        except ImportError:
            pass
        return True
    except Exception as exc:
        print(f"Playwright: could not start browser ({exc}). Run: playwright install chromium", file=sys.stderr)
        return False


def _playwright_shutdown() -> None:
    global _playwright_cm, _playwright_browser, _playwright_context
    if _playwright_context is not None:
        try:
            _playwright_context.close()
        except Exception:
            pass
        _playwright_context = None
    if _playwright_browser is not None:
        try:
            _playwright_browser.close()
        except Exception:
            pass
        _playwright_browser = None
    if _playwright_cm is not None:
        try:
            _playwright_cm.stop()
        except Exception:
            pass
        _playwright_cm = None


def _playwright_humanize_page(page: Any) -> None:
    """Mouse/scroll delays for bot-protected newspaper pages."""
    page.wait_for_timeout(random.randint(1500, 3500))
    page.mouse.move(random.randint(100, 800), random.randint(100, 600))
    page.wait_for_timeout(random.randint(500, 1500))
    for _ in range(random.randint(2, 5)):
        page.mouse.wheel(0, random.randint(300, 800))
        page.wait_for_timeout(random.randint(300, 800))


def _should_try_playwright(requests_html_len: int) -> bool:
    if not _playwright_enabled:
        return False
    src = _active_scrape_source
    if src is None:
        return requests_html_len < MIN_LIVE_HTML_BYTES
    outlet = src.get("outlet_type", "")
    if outlet in PLAYWRIGHT_FIRST_OUTLETS:
        return True
    return requests_html_len < MIN_LIVE_HTML_BYTES


def _fetch_html_playwright(url: str, *, timeout_ms: int = 45000) -> str | None:
    global _last_fetch_via_playwright
    if not _playwright_ensure():
        return None
    src = _active_scrape_source
    nav_url = _playwright_listing_url(url, src)
    stealth = _host_clean(nav_url) in STEALTH_REQUIRED_HOSTS
    _sleep_for_domain(nav_url)
    page = _playwright_context.new_page()
    try:
        try:
            from playwright_stealth import stealth_sync

            stealth_sync(page)
        except ImportError:
            pass
        page.goto(nav_url, wait_until="domcontentloaded", timeout=timeout_ms)
        if stealth:
            _playwright_humanize_page(page)
        elif src and src.get("outlet_type") == "substack":
            try:
                page.wait_for_selector('a[href*="/p/"]', timeout=12000)
            except Exception:
                pass
            for _ in range(5):
                page.mouse.wheel(0, 1800)
                page.wait_for_timeout(500)
        else:
            for _ in range(5):
                page.mouse.wheel(0, 1800)
                page.wait_for_timeout(500)
        html = page.content()
        if html and len(html) >= MIN_LIVE_HTML_BYTES and not _html_looks_like_error_page(html):
            _last_fetch_via_playwright = True
            return html
        return None
    except Exception:
        return None
    finally:
        page.close()


def _fetch_html(url: str, timeout: int = 25, extra_headers: dict[str, str] | None = None) -> str | None:
    global _last_fetch_via_playwright
    _last_fetch_via_playwright = False
    host = _host_clean(url)
    if host in STEALTH_REQUIRED_HOSTS and _playwright_enabled:
        html = _fetch_html_playwright(url, timeout_ms=max(timeout * 1000, 45000))
        if html and not _html_looks_like_error_page(html):
            return html
    src = _active_scrape_source
    outlet = (src or {}).get("outlet_type", "")
    if _playwright_enabled and outlet in PLAYWRIGHT_FIRST_OUTLETS:
        html = _fetch_html_playwright(url, timeout_ms=max(timeout * 1000, 30000))
        if html:
            return html

    _sleep_for_domain(url)
    header_sets: list[dict[str, str]] = []
    if extra_headers:
        header_sets.append({**HEADERS, **extra_headers})
    else:
        header_sets.append(HEADERS)
        header_sets.append({**HEADERS, "Referer": "https://www.google.com/"})
    best: str | None = None
    for headers in header_sets:
        try:
            resp = _http_session_get().get(url, headers=headers, timeout=timeout)
            if resp.status_code == 200 and len(resp.text) >= 100:
                best = resp.text
                break
        except requests.RequestException:
            continue

    if (
        best
        and len(best) >= MIN_LIVE_HTML_BYTES
        and not _html_looks_like_error_page(best)
    ):
        return best
    if _should_try_playwright(len(best or "")):
        pw = _fetch_html_playwright(url, timeout_ms=max(timeout * 1000, 30000))
        if pw:
            return pw
    return best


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
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", text)
    if m:
        a, b, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1990 <= year <= 2035:
            for month, day in ((a, b), (b, a)):
                if 1 <= month <= 12 and 1 <= day <= 31:
                    try:
                        return date(year, month, day)
                    except ValueError:
                        continue
    return None


def _parse_date_from_url(url: str | None) -> date | None:
    """Parse dates embedded in URL paths (ISO segments only — avoids Wayback noise)."""
    if not url:
        return None
    m = re.search(r"/(\d{4})/(\d{1,2})/(\d{1,2})(?:/|$)", url)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    return None


def _parse_listing_month_day(text: str, season: int) -> date | None:
    """Parse 'Aug 15' / 'September 3' style dates on listing pages (preseason months only)."""
    m = re.search(
        r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?)\s+(\d{1,2})\b",
        text,
        re.I,
    )
    if not m:
        return None
    try:
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%b %d").date()
        month = dt.month
        day = dt.day
    except ValueError:
        try:
            dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%B %d").date()
            month = dt.month
            day = dt.day
        except ValueError:
            return None
    if month not in (8, 9, 10):
        return None
    return date(season, month, day)


def _unwrap_wayback_url(url: str) -> str:
    """Strip archive.org or inline /web/TIMESTAMP/ wrappers."""
    if "archive.org/web/" in url:
        m = re.search(r"archive\.org/web/\d+(?:[a-z]{3}_)?/(https?://.+)$", url, re.I)
        if m:
            return m.group(1).split("#")[0].rstrip("/")
    m = re.search(r"/web/\d+(?:[a-z]{3}_)?/(https?://.+)$", url, re.I)
    if m:
        return m.group(1).split("#")[0].rstrip("/")
    return url.split("#")[0].rstrip("/")


def _normalize_url(base: str, href: str) -> str | None:
    if not href or href.startswith(("#", "javascript:", "mailto:")):
        return None
    return _unwrap_wayback_url(urljoin(base, href))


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


def _nba_team_hub_slugs() -> frozenset[str]:
    global _nba_team_hub_slugs
    if _nba_team_hub_slugs is None:
        _nba_team_hub_slugs = frozenset(
            team.lower().replace(" ", "-") for team in {s["team"] for s in BEAT_WRITER_SOURCES}
        )
    return _nba_team_hub_slugs


def _is_clutchpoints_team_hub_url(url: str) -> bool:
    path = urlparse(url).path.lower().rstrip("/")
    m = re.match(r"/nba/([^/]+)$", path)
    return bool(m and m.group(1) in _nba_team_hub_slugs())


def _html_looks_like_error_page(html: str) -> bool:
    head = html[:12000].lower()
    return ("404" in head and "not found" in head) or "page not found" in head


def _playwright_listing_url(url: str, source: dict | None) -> str:
    if source and source.get("outlet_type") == "substack":
        base = url.rstrip("/").split("?")[0]
        if not base.endswith("/archive"):
            base = f"{base}/archive"
        return f"{base}?sort=new"
    return url


def _author_slug_from_source(source: dict) -> str:
    for pat in (r"/author/([^/]+)", r"/staff/([^/]+)", r"/people/([^/]+)"):
        m = re.search(pat, source["author_url"], re.I)
        if m:
            return m.group(1).lower().replace("_", "-")
    return source["writer"].split()[-1].lower()


def _is_team_hub_author_url(author_url: str) -> bool:
    lower = author_url.lower()
    return "/author/" not in lower and "/staff/" not in lower and "/people/" not in lower


def _looks_like_article_url(url: str, source: dict) -> bool:
    if SKIP_LISTING_PATH_RE.search(url) or NBC_SKIP_PATH_RE.search(url):
        return False
    path = urlparse(url).path.rstrip("/")
    hub = urlparse(source["author_url"]).path.rstrip("/")
    if path == hub or not path:
        return False
    if DATE_IN_PATH_RE.search(url) or NUMERIC_ID_PATH_RE.search(url):
        return True
    if ARTICLE_PATH_HINT_RE.search(url):
        return True
    if source["outlet_type"] == "substack" and SUBSTACK_POST_RE.search(url):
        return True
    if "clutchpoints.com" in url:
        segments = [s for s in path.split("/") if s]
        return len(segments) >= 2 and segments[0] in ("nba", "author")
    segments = [s for s in path.split("/") if s]
    return len(segments) >= 2 and len(segments[-1]) >= 10


def _listing_matches_source(
    url: str,
    headline: str,
    blob: str,
    source: dict,
    *,
    from_author_listing: bool = False,
) -> bool:
    slug = _author_slug_from_source(source)
    text_l = f"{headline} {blob}".lower()
    url_l = url.lower()
    if from_author_listing and source.get("outlet_type") == "free_sports_site":
        if "clutchpoints.com" in url_l and "/nba/" in url_l:
            return not _is_clutchpoints_team_hub_url(url)
    if slug and slug in url_l:
        return True
    tokens = [t for t in source["writer"].lower().split() if len(t) > 2]
    if tokens and all(t in text_l for t in tokens):
        return True
    if _author_matches_source(None, source, headline=headline, url=url):
        return True
    if _is_team_hub_author_url(source["author_url"]):
        nick = _team_nickname(source["team"]).lower()
        return nick in url_l or nick in text_l
    return False


def _cdx_path_prefix(author_url: str) -> str:
    path = urlparse(author_url).path
    if not path or path == "/":
        return "/"
    return path if path.endswith("/") else f"{path}/"


def _cdx_prefixes_for_source(source: dict, season: int) -> list[str]:
    """Multiple CDX path prefixes: author dir, team hub, and /YYYY/ trees."""
    host = urlparse(source["author_url"]).netloc.lower()
    path = urlparse(source["author_url"]).path
    nick = _team_nickname(source["team"]).lower()
    slug = _author_slug_from_source(source)

    prefixes: list[str] = []
    auth_prefix = _cdx_path_prefix(source["author_url"])
    if auth_prefix != "/":
        prefixes.append(auth_prefix)

    if slug and f"/author/{slug}" not in path.lower() and f"/staff/{slug}" not in path.lower():
        prefixes.append(f"/author/{slug}/")
        prefixes.append(f"/staff/{slug}/")

    parts = [p for p in path.lower().split("/") if p]
    for i, part in enumerate(parts):
        if nick in part or part in ("nba", "basketball", "sports"):
            prefixes.append("/" + "/".join(parts[: i + 1]) + "/")

    # Broad /YYYY/ only for team hubs; named author pages use author/* paths only.
    if host in DATE_TREE_HOSTS and _is_team_hub_author_url(source["author_url"]):
        prefixes.append(f"/{season}/")

    if "clutchpoints.com" in host:
        prefixes.append(f"/author/{slug}/")
        prefixes.append("/nba/")

    seen: set[str] = set()
    out: list[str] = []
    for p in prefixes:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out or ["/"]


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


def _nbc_section_urls(source: dict) -> list[str]:
    host = urlparse(source["author_url"]).netloc
    urls = [source["author_url"].rstrip("/") + "/"]
    slug = NBC_TEAM_SLUG.get(source["team"])
    if slug:
        urls.append(f"https://{host}/nba/{slug}/")
    return urls


def _nbc_url_ok(url: str, source: dict) -> bool:
    if NBC_SKIP_PATH_RE.search(url):
        return False
    path = urlparse(url).path.lower()
    nick = _team_nickname(source["team"]).lower()
    slug = (NBC_TEAM_SLUG.get(source["team"]) or "").lower()
    if slug and slug in path:
        return True
    if f"/nba/{nick}" in path or f"/{nick}/" in path:
        return True
    if "/article/" in path and nick in path:
        return True
    if re.search(rf"/nba/[^/]+/{nick}", path):
        return True
    return False


def _extract_nbc_listing_links(
    html: str, base_url: str, source: dict, season: int
) -> list[dict]:
    """Parse NBC author/team listing HTML when Viewlift is unavailable."""
    soup = BeautifulSoup(html, "lxml")
    base_host = urlparse(base_url).netloc
    writer_last = source["writer"].split()[-1].lower()
    items: list[dict] = []
    seen: set[str] = set()

    for tag in soup.find_all(["article", "li", "div"]):
        anchor = tag.find("a", href=True)
        if anchor is None:
            continue
        url = _normalize_url(base_url, anchor["href"])
        if not url or urlparse(url).netloc != base_host or url in seen:
            continue
        if not _nbc_url_ok(url, source):
            continue
        blob = tag.get_text(" ", strip=True)
        if writer_last not in blob.lower() and writer_last not in url.lower():
            if f"{_team_nickname(source['team']).lower()} report" not in blob.lower():
                continue
        seen.add(url)
        headline = anchor.get_text(" ", strip=True) or blob[:200]
        dt = None
        time_tag = tag.find("time")
        if time_tag and time_tag.get("datetime"):
            dt = _parse_date(time_tag["datetime"])
        if dt is None:
            dt = _parse_listing_month_day(blob, season)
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

    return _dedupe_links(items)


def _fetch_cdx_wildcard_urls(
    host: str, slug: str, season: int, *, limit: int = 40
) -> list[str]:
    """CDX search for *slug* anywhere on host (e.g. nypost.com/*brian-lewis*)."""
    if not slug or len(slug) < 4:
        return []
    from_y = f"{season}08"
    to_y = f"{season}10"
    cdx_url = (
        "http://web.archive.org/cdx/search/cdx"
        f"?url={host}/*{slug}*&from={from_y}&to={to_y}"
        f"&output=json&limit={limit}&filter=statuscode:200&collapse=urlkey"
    )
    _sleep_for_domain("archive.org")
    try:
        resp = _http_session_get().get(cdx_url, timeout=45)
        resp.raise_for_status()
        rows = resp.json()
    except (requests.RequestException, ValueError, json.JSONDecodeError):
        return []
    if not rows or len(rows) < 2:
        return []

    out: list[str] = []
    seen: set[str] = set()
    for row in rows[1:]:
        if len(row) < 3:
            continue
        original = _unwrap_wayback_url(str(row[2]))
        if not original.startswith("http"):
            original = f"https://{original}"
        original = original.split("#")[0].rstrip("/")
        if original in seen:
            continue
        seen.add(original)
        out.append(original)
    return out


def _cdx_url_matches_source(url: str, source: dict) -> bool:
    if not _looks_like_article_url(url, source):
        return False
    url_l = url.lower()
    if _is_team_hub_author_url(source["author_url"]):
        nick = _team_nickname(source["team"]).lower()
        return nick in url_l
    if (
        source.get("outlet_type") == "free_sports_site"
        and "/author/" in source["author_url"].lower()
        and "clutchpoints.com" in url_l
        and "/nba/" in url_l
        and not _is_clutchpoints_team_hub_url(url)
    ):
        nick = _team_nickname(source["team"]).lower()
        if nick in url_l:
            return True
    slug = _author_slug_from_source(source)
    if slug and slug in url_l:
        return True
    tokens = [t for t in source["writer"].lower().split() if len(t) > 2]
    return bool(tokens and all(t in url_l for t in tokens))


def _fetch_cdx_preseason_urls(host: str, path_prefix: str, season: int, *, limit: int = 150) -> list[str]:
    """Discover archived article URLs via Wayback CDX (http API)."""
    from_y = f"{season}08"
    to_y = f"{season}10"
    cdx_url = (
        "http://web.archive.org/cdx/search/cdx"
        f"?url={host}{path_prefix}*&from={from_y}&to={to_y}"
        f"&output=json&limit={limit}&filter=statuscode:200&collapse=urlkey"
    )
    _sleep_for_domain("archive.org")
    try:
        resp = _http_session_get().get(cdx_url, timeout=45)
        resp.raise_for_status()
        rows = resp.json()
    except (requests.RequestException, ValueError, json.JSONDecodeError):
        return []
    if not rows or len(rows) < 2:
        return []

    out: list[str] = []
    seen: set[str] = set()
    for row in rows[1:]:
        if len(row) < 3:
            continue
        original = _unwrap_wayback_url(str(row[2]))
        if not original.startswith("http"):
            original = f"https://{original}"
        original = original.split("#")[0].rstrip("/")
        if original in seen or NBC_SKIP_PATH_RE.search(original):
            continue
        seen.add(original)
        out.append(original)
    return out


def _byline_from_article_html(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for prop in ("article:author",):
        tag = soup.find("meta", property=prop)
        if tag and tag.get("content"):
            return str(tag["content"])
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
            author = node.get("author")
            if isinstance(author, dict):
                return str(author.get("name") or "")
            if isinstance(author, str):
                return author
            if isinstance(author, list) and author:
                first = author[0]
                if isinstance(first, dict):
                    return str(first.get("name") or "")
                return str(first)
    return ""


def _collect_nbc_viewlift_links(source: dict, season: int, site_id: str, gql_url: str) -> list[dict]:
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


def _collect_nbc_author_html_links(source: dict, season: int, initial_html: str | None = None) -> list[dict]:
    items: list[dict] = []
    for seed in _nbc_section_urls(source):
        for page_url in _paginate_urls(seed, "nbc_regional"):
            html = initial_html if page_url.rstrip("/") == seed.rstrip("/") and initial_html else None
            if html is None:
                html = _fetch_html(page_url, extra_headers={"Referer": page_url})
            if not html:
                continue
            items.extend(_extract_nbc_listing_links(html, page_url, source, season))

    has_preseason = any(
        in_preseason_window(_parse_date(x["date"]), season) for x in items if x.get("date")
    )
    if not has_preseason:
        for seed in _nbc_section_urls(source):
            archived = _fetch_wayback_snapshot_html(seed, season)
            if archived:
                items.extend(_extract_nbc_listing_links(archived, seed, source, season))

    items.extend(_collect_nbc_cdx_links(source, season))
    return _dedupe_links(items)


def _collect_nbc_cdx_links(source: dict, season: int) -> list[dict]:
    host = urlparse(source["author_url"]).netloc
    slug = NBC_TEAM_SLUG.get(source["team"])
    if not slug:
        return []
    prefix = f"/nba/{slug}/"
    urls = _fetch_cdx_preseason_urls(host, prefix, season)
    items: list[dict] = []
    for url in urls:
        if not _nbc_url_ok(url, source):
            continue
        items.append(
            {
                "url": url,
                "headline": "",
                "date": "",
                "writer": source["writer"],
                "team": source["team"],
                "season": season,
            }
        )
    return _dedupe_links(items)


def _collect_nbc_regional_links(source: dict, season: int) -> list[dict]:
    html = _fetch_html(source["author_url"])
    if not html:
        return []

    cfg = _viewlift_config(html)
    if cfg:
        items = _collect_nbc_viewlift_links(source, season, cfg[0], cfg[1])
        if items:
            return items

    items = _collect_nbc_author_html_links(source, season, initial_html=html)
    if not items:
        items.extend(_collect_nbc_cdx_links(source, season))
    return _dedupe_links(items)


def _extract_regex_listing_urls(
    html: str, source: dict, season: int, *, require_date: bool = True
) -> list[dict]:
    """Pull article URLs embedded in JSON/scripts (common on Substack + SPAs)."""
    items: list[dict] = []
    seen: set[str] = set()
    patterns: list[re.Pattern[str]] = []
    if source["outlet_type"] == "substack":
        patterns.append(SUBSTACK_POST_URL_RE)
    if "clutchpoints.com" in source["author_url"].lower():
        patterns.append(CLUTCH_NBA_ARTICLE_URL_RE)
    for pat in patterns:
        for raw in pat.findall(html):
            url = raw.split("#")[0].rstrip("/")
            if url in seen:
                continue
            seen.add(url)
            if "clutchpoints.com" in url and _is_clutchpoints_team_hub_url(url):
                continue
            if not _looks_like_article_url(url, source):
                continue
            if not _listing_matches_source(
                url, "", html[:8000], source, from_author_listing=True
            ):
                continue
            dt = _parse_date_from_url(url)
            if dt is not None and not in_preseason_window(dt, season):
                continue
            if require_date and dt is None:
                continue
            slug_title = url.rsplit("/", 1)[-1].replace("-", " ")
            items.append(
                {
                    "url": url,
                    "headline": slug_title[:300],
                    "date": dt.isoformat() if dt else "",
                    "writer": source["writer"],
                    "team": source["team"],
                    "season": season,
                }
            )
    return items


def _extract_links_from_html(
    html: str,
    base_url: str,
    source: dict,
    season: int,
    *,
    require_date: bool = True,
) -> list[dict]:
    items = _extract_next_data_articles(html, base_url, source, season)
    items.extend(
        _extract_regex_listing_urls(html, source, season, require_date=require_date)
    )
    soup = BeautifulSoup(html, "lxml")
    base_host = urlparse(base_url).netloc
    from_author_listing = "/author/" in base_url.lower()

    def _maybe_add(url: str, headline: str, blob: str, dt: date | None) -> None:
        if not url or urlparse(url).netloc != base_host:
            return
        if not _looks_like_article_url(url, source):
            return
        if not _listing_matches_source(
            url, headline, blob, source, from_author_listing=from_author_listing
        ):
            return
        if dt is not None and not in_preseason_window(dt, season):
            return
        if require_date and dt is None:
            return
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

    for tag in soup.find_all(["article", "li", "motion-div", "div"]):
        anchor = tag.find("a", href=True)
        if anchor is None:
            continue
        url = _normalize_url(base_url, anchor["href"])
        if not url:
            continue
        blob = tag.get_text(" ", strip=True)
        headline = anchor.get_text(" ", strip=True) or blob[:200]
        if not headline or len(headline) < 8:
            continue
        dt = None
        time_tag = tag.find("time")
        if time_tag and time_tag.get("datetime"):
            dt = _parse_date(time_tag["datetime"])
        if dt is None:
            dt = _parse_listing_month_day(blob, season) or _parse_date(blob)
        _maybe_add(url, headline, blob, dt)

    for anchor in soup.find_all("a", href=True):
        url = _normalize_url(base_url, anchor["href"])
        if not url:
            continue
        headline = anchor.get_text(" ", strip=True)
        if len(headline) < 8:
            continue
        dt = (
            _parse_listing_month_day(headline, season)
            or _parse_date_from_url(url)
            or _parse_date(headline)
        )
        _maybe_add(url, headline, headline, dt)

    if source["outlet_type"] == "substack":
        for tag in soup.find_all("a", href=True):
            url = _normalize_url(base_url, tag["href"])
            if not url or "/p/" not in url:
                continue
            headline = tag.get_text(" ", strip=True) or url.rsplit("/", 1)[-1]
            parent = tag.find_parent()
            dt = None
            if parent:
                t = parent.find("time")
                if t and t.get("datetime"):
                    dt = _parse_date(t["datetime"])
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

    return _dedupe_links(items)


def _collect_cdx_author_links(source: dict, season: int, *, limit: int = 120) -> list[dict]:
    host = urlparse(source["author_url"]).netloc
    seen_urls: set[str] = set()
    items: list[dict] = []
    for prefix in _cdx_prefixes_for_source(source, season):
        if len(items) >= limit:
            break
        urls = _fetch_cdx_preseason_urls(
            host, prefix, season, limit=CDX_PER_PREFIX_LIMIT
        )
        for url in urls:
            if url in seen_urls or not _cdx_url_matches_source(url, source):
                continue
            seen_urls.add(url)
            items.append(
                {
                    "url": url,
                    "headline": "",
                    "date": "",
                    "writer": source["writer"],
                    "team": source["team"],
                    "season": season,
                }
            )
    slug = _author_slug_from_source(source)
    if (
        len(items) < limit
        and "clutchpoints.com" in host
        and source.get("outlet_type") == "free_sports_site"
    ):
        nick = _team_nickname(source["team"]).lower()
        for url in _fetch_cdx_wildcard_urls(host, nick, season, limit=CDX_PER_PREFIX_LIMIT):
            if url in seen_urls or not _cdx_url_matches_source(url, source):
                continue
            seen_urls.add(url)
            items.append(
                {
                    "url": url,
                    "headline": "",
                    "date": "",
                    "writer": source["writer"],
                    "team": source["team"],
                    "season": season,
                }
            )
    if len(items) < limit and slug:
        for url in _fetch_cdx_wildcard_urls(host, slug, season, limit=CDX_PER_PREFIX_LIMIT):
            if url in seen_urls or not _cdx_url_matches_source(url, source):
                continue
            seen_urls.add(url)
            items.append(
                {
                    "url": url,
                    "headline": "",
                    "date": "",
                    "writer": source["writer"],
                    "team": source["team"],
                    "season": season,
                }
            )
    return _dedupe_links(items)


def _collect_substack_feed_links(source: dict, season: int) -> list[dict]:
    """Substack /feed RSS often lists /p/ URLs when the archive page is JS-heavy."""
    base = source["author_url"].rstrip("/")
    feed_url = f"{base}/feed"
    xml = _fetch_html(feed_url, extra_headers={"Referer": base})
    if (not xml or len(xml) < 200) and _playwright_enabled:
        xml = _fetch_html_playwright(feed_url) or xml
    if not xml:
        return []
    items: list[dict] = []
    for m in re.finditer(r"<link>(https?://[^<]+/p/[^<]+)</link>", xml, re.I):
        url = _normalize_url(base, m.group(1))
        if not url:
            continue
        pub = None
        chunk = xml[max(0, m.start() - 400) : m.start()]
        pub_m = re.search(r"<pubDate>([^<]+)</pubDate>", chunk, re.I)
        if pub_m:
            pub = _parse_date(pub_m.group(1))
        if pub is not None and not in_preseason_window(pub, season):
            continue
        items.append(
            {
                "url": url,
                "headline": "",
                "date": pub.isoformat() if pub else "",
                "writer": source["writer"],
                "team": source["team"],
                "season": season,
            }
        )
    return _dedupe_links(items)


def _collect_author_page_links(source: dict, season: int) -> list[dict]:
    """Universal collector: paginated author/team hub + Wayback listing + CDX."""
    all_items: list[dict] = []
    window_start, _ = preseason_window(season)
    stop_early = False
    outlet_type = source["outlet_type"]

    if outlet_type == "substack":
        all_items.extend(_collect_substack_feed_links(source, season))

    seed = _fetch_html(
        source["author_url"], extra_headers={"Referer": source["author_url"]}
    )
    any_live_html = bool(
        seed and len(seed) >= MIN_LIVE_HTML_BYTES and not _html_looks_like_error_page(seed)
    )

    if any_live_html:
        page_urls = _paginate_urls(
            source["author_url"], outlet_type, max_pages=AUTHOR_LISTING_PAGES
        )
        for i, page_url in enumerate(page_urls):
            if stop_early:
                break
            html = seed if i == 0 else _fetch_html(page_url, extra_headers={"Referer": page_url})
            if not html:
                break
            page_items = _extract_links_from_html(
                html, page_url, source, season, require_date=False
            )
            if not page_items:
                break
            all_items.extend(page_items)
            dates = [_parse_date(x["date"]) for x in page_items]
            dates = [d for d in dates if d is not None]
            if dates and min(dates) < window_start:
                stop_early = True

    has_preseason_listing = any(
        in_preseason_window(_parse_date(x["date"]), season) for x in all_items if x.get("date")
    )
    if not any_live_html or not all_items or not has_preseason_listing:
        archived = _fetch_wayback_snapshot_html(source["author_url"], season)
        if archived:
            all_items.extend(
                _extract_links_from_html(
                    archived, source["author_url"], source, season, require_date=False
                )
            )

    # CDX preseason discovery (always; critical for stealth/paywalled newspapers).
    all_items.extend(_collect_cdx_author_links(source, season, limit=120))

    return _dedupe_links(all_items)


def _collect_author_page_links_fast(source: dict, season: int) -> list[dict]:
    """Wayback author listing + CDX only (skip slow live pagination)."""
    all_items: list[dict] = []
    if source["outlet_type"] == "substack":
        all_items.extend(_collect_substack_feed_links(source, season))
    if source["outlet_type"] in PLAYWRIGHT_FIRST_OUTLETS and _playwright_enabled:
        live = _fetch_html(
            source["author_url"], extra_headers={"Referer": source["author_url"]}
        )
        if live and not _html_looks_like_error_page(live):
            all_items.extend(
                _extract_links_from_html(
                    live, source["author_url"], source, season, require_date=False
                )
            )
    archived = _fetch_wayback_snapshot_html(source["author_url"], season)
    if archived:
        all_items.extend(
            _extract_links_from_html(
                archived, source["author_url"], source, season, require_date=False
            )
        )
    all_items.extend(_collect_cdx_author_links(source, season, limit=120))
    return _dedupe_links(all_items)


def _paginate_urls(
    author_url: str, outlet_type: str, *, max_pages: int = MAX_LISTING_PAGES
) -> list[str]:
    base = author_url.rstrip("/")
    urls = [author_url if author_url.endswith("/") else f"{author_url}/"]
    if outlet_type == "substack":
        archive = base
        if not archive.endswith("/archive"):
            archive = f"{archive}/archive"
        return [f"{archive}?sort=new"]
    if "/posts.html" in author_url:
        root = author_url.split("?")[0]
        for page in range(2, max_pages + 1):
            urls.append(f"{root}?page={page}")
        return urls
    for page in range(2, max_pages + 1):
        urls.append(f"{base}/page/{page}/")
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


def collect_article_links(
    source: dict, season: int, *, fast_discovery: bool = False
) -> list[dict]:
    """
    Collect article URLs from an author page for a given season's preseason window.

    Returns list of {url, headline, date, writer, team, season}.
    Filters to August 1 – October 20 of the given season year.
    """
    if season not in source["seasons_active"]:
        return []

    outlet_type = source["outlet_type"]
    items: list[dict] = []
    if fast_discovery and outlet_type not in ("team_site", "nbc_regional"):
        items = _collect_author_page_links_fast(source, season)
    elif outlet_type == "team_site":
        items = _collect_team_site_links(source, season)
    elif outlet_type == "nbc_regional":
        items = _collect_nbc_regional_links(source, season)
    else:
        items = _collect_author_page_links(source, season)

    if not items and not fast_discovery:
        items = _collect_author_page_links_fast(source, season)

    return _resolve_and_filter_links(items, source, season)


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


def _fetch_wayback_html(url: str, season: int) -> str | None:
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


def _article_preseason_date(url: str, season: int) -> date | None:
    html = _fetch_html(url, extra_headers={"Referer": url})
    if html:
        dt = _date_from_article_html(html)
        if dt and in_preseason_window(dt, season):
            return dt
    archived = _fetch_wayback_html(url, season)
    if archived:
        dt = _date_from_article_html(archived)
        if dt and in_preseason_window(dt, season):
            return dt
    return None


def _prioritize_link_candidates(
    items: list[dict], source: dict, season: int
) -> list[dict]:
    slug = _author_slug_from_source(source)

    def score(item: dict) -> tuple[int, str]:
        u = item["url"].lower()
        dt = _parse_date(item.get("date"))
        s = 0
        if dt and in_preseason_window(dt, season):
            s -= 200
        if f"/{season}/" in u:
            s -= 100
        if DATE_IN_PATH_RE.search(u):
            s -= 50
        if slug and slug in u:
            s -= 40
        nick = _team_nickname(source["team"]).lower()
        if nick in u:
            s -= 20
        return (s, u)

    ranked = sorted(items, key=score)
    return ranked[:MAX_RESOLVE_CANDIDATES]


def _url_trusts_author_without_body_check(url: str, source: dict) -> bool:
    url_l = url.lower()
    slug = _author_slug_from_source(source)
    if slug and slug in url_l:
        return True
    if _is_team_hub_author_url(source["author_url"]):
        return _team_nickname(source["team"]).lower() in url_l
    return False


def _article_author_confirmed(html: str, source: dict, item: dict) -> bool:
    if _url_trusts_author_without_body_check(item["url"], source):
        return True
    if not html:
        return False
    byline = _byline_from_article_html(html)
    if byline and _author_matches_source(
        byline, source, headline=item.get("headline", ""), url=item["url"]
    ):
        return True
    return _listing_matches_source(
        item["url"], item.get("headline", ""), html[:12000], source
    )


def _resolve_and_filter_links(
    items: list[dict], source: dict, season: int
) -> list[dict]:
    out: list[dict] = []
    need_author_check = source["outlet_type"] in (
        "local_newspaper",
        "free_sports_site",
        "nbc_regional",
    )
    for item in _prioritize_link_candidates(items, source, season):
        dt = _parse_date(item.get("date"))
        html_for_auth = ""
        if dt is None or not in_preseason_window(dt, season):
            dt = _article_preseason_date(item["url"], season)
            if dt is None:
                continue
            item = {**item, "date": dt.isoformat()}
        if need_author_check and not _url_trusts_author_without_body_check(
            item["url"], source
        ):
            html_for_auth = (
                _fetch_html(item["url"], extra_headers={"Referer": item["url"]}) or ""
            )
            if not _article_author_confirmed(html_for_auth, source, item):
                archived = _fetch_wayback_html(item["url"], season)
                if archived and _article_author_confirmed(archived, source, item):
                    pass
                else:
                    continue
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
    html = _fetch_wayback_html(url, year)
    if not html:
        return None
    text = _extract_text_newspaper(html, url) or _extract_text_bs4(html)
    return text if text and len(text.split()) >= MIN_ARTICLE_WORD_COUNT else None


def fetch_article_text(url: str, season: int | None = None) -> tuple[str | None, str]:
    """
    Fetch and clean full article text.

    Returns (text, fetch_method) where fetch_method is 'direct', 'wayback', 'playwright', or 'failed'.
    """
    year = season or datetime.now().year
    host_clean = _host_clean(url)
    if host_clean in WAYBACK_FIRST_HOSTS:
        wayback_text = _try_wayback(url, year)
        if wayback_text and not _is_wayback_junk(wayback_text):
            return wayback_text, "wayback"

    html = _fetch_html(url, extra_headers={"Referer": url})
    if html:
        text = _extract_text_newspaper(html, url) or _extract_text_bs4(html)
        if text and len(text.split()) >= MIN_ARTICLE_WORD_COUNT:
            method = "playwright" if _last_fetch_via_playwright else "direct"
            return text, method

    if _playwright_enabled:
        pw_html = _fetch_html_playwright(url)
        if pw_html:
            text = _extract_text_newspaper(pw_html, url) or _extract_text_bs4(pw_html)
            if text and len(text.split()) >= MIN_ARTICLE_WORD_COUNT:
                return text, "playwright"

    wayback_text = _try_wayback(url, year)
    if wayback_text and not _is_wayback_junk(wayback_text):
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
    gaps_csv: str | None = None,
    fast_discovery: bool = False,
) -> None:
    """Main pipeline. Writes one CSV row per article as it is fetched."""
    seasons = seasons or [2023]
    out_path = _repo_root() / output_csv
    seen_urls = _load_seen_urls(out_path) if resume else set()

    sources = BEAT_WRITER_SOURCES
    if team_filter:
        sources = [s for s in sources if s["team"].lower() == team_filter.lower()]
    if writer_filter:
        sources = [s for s in sources if s["writer"].lower() == writer_filter.lower()]

    gap_jobs: list[tuple[dict, int]] = []
    if gaps_csv:
        for row in load_gaps_for_retry(gaps_csv, seasons=seasons):
            src = next(
                (s for s in BEAT_WRITER_SOURCES if s["writer"] == row["writer"]),
                None,
            )
            if src is None:
                continue
            gap_jobs.append((src, int(row["season"])))
        print(f"Retrying {len(gap_jobs)} writer×season jobs from {gaps_csv}")
    else:
        for source in sources:
            for season in seasons:
                if season not in source["seasons_active"]:
                    continue
                gap_jobs.append((source, season))

    try:
        for source, season in gap_jobs:
            global _active_scrape_source
            _active_scrape_source = source
            links = collect_article_links(source, season, fast_discovery=fast_discovery)
            fetched = 0
            failed = 0

            for link in links:
                url = link["url"]
                if url in seen_urls:
                    continue
                text, method = fetch_article_text(url, season=season)
                if text and _is_wayback_junk(text):
                    text = None
                    method = "failed"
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
    finally:
        _active_scrape_source = None
        _playwright_shutdown()


def build_coverage_report(
    articles_csv: str | Path,
    seasons: list[int] | None = None,
) -> pd.DataFrame:
    """
    Writer×season coverage merged with registry (for papers / gap retries).

    Columns include article_count, status, and pct of max writer count in file.
    """
    gap = build_writer_season_gap_report(articles_csv, seasons=seasons)
    active = gap[gap["status"] != "inactive"].copy()
    max_n = active["article_count"].max() if not active.empty else 0
    if max_n > 0:
        active["pct_of_top_writer"] = (
            active["article_count"] / max_n * 100
        ).round(1)
    else:
        active["pct_of_top_writer"] = 0.0
    return active.sort_values(
        ["status", "article_count", "team"], ascending=[True, False, True]
    )


def build_writer_season_gap_report(
    articles_csv: str | Path,
    seasons: list[int] | None = None,
) -> pd.DataFrame:
    """
    Compare BEAT_WRITER_SOURCES to scraped CSV by writer and season.

    status:
      - has_articles: at least one row in articles CSV
      - zero_articles: job ran but no rows (or never scraped)
      - inactive: season not in writer's seasons_active
    """
    seasons = seasons or [2023]
    path = _repo_root() / articles_csv if not isinstance(articles_csv, Path) else articles_csv
    counts: dict[tuple[str, int], int] = {}
    if path.exists():
        df = pd.read_csv(path, usecols=["writer", "season"])
        if not df.empty:
            grouped = df.groupby(["writer", "season"]).size()
            for (writer, season), n in grouped.items():
                counts[(str(writer), int(season))] = int(n)

    rows: list[dict] = []
    for src in BEAT_WRITER_SOURCES:
        for season in seasons:
            if season not in src["seasons_active"]:
                status = "inactive"
            else:
                n = counts.get((src["writer"], season), 0)
                status = "has_articles" if n > 0 else "zero_articles"
            rows.append(
                {
                    "team": src["team"],
                    "writer": src["writer"],
                    "outlet": src["outlet"],
                    "outlet_type": src["outlet_type"],
                    "author_url": src["author_url"],
                    "season": season,
                    "article_count": counts.get((src["writer"], season), 0),
                    "status": status,
                }
            )
    return pd.DataFrame(rows)


def load_gaps_for_retry(gaps_csv: str | Path, seasons: list[int] | None = None) -> list[dict]:
    """Writers with zero_articles for the requested seasons."""
    path = _repo_root() / gaps_csv if not isinstance(gaps_csv, Path) else gaps_csv
    df = pd.read_csv(path)
    if seasons:
        df = df[df["season"].isin(seasons)]
    df = df[df["status"] == "zero_articles"]
    return df.to_dict("records")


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
    parser.add_argument(
        "--from-gaps",
        type=str,
        default=None,
        metavar="CSV",
        help="Retry only writer×season rows with status=zero_articles in gap report CSV",
    )
    parser.add_argument(
        "--gap-report",
        action="store_true",
        help="Write writer×season gap CSV and exit (use with --output path for report)",
    )
    parser.add_argument(
        "--coverage-report",
        type=str,
        default=None,
        metavar="CSV",
        help="Write coverage summary CSV and exit (defaults to data/processed/beat_writer_coverage.csv)",
    )
    parser.add_argument(
        "--fast-discovery",
        action="store_true",
        help="Wayback+CDX only (skip live author pagination) — use for gap retries",
    )
    parser.add_argument(
        "--playwright",
        action="store_true",
        help="Use headless Chromium for JS/bot-blocked outlets (default: on if installed)",
    )
    parser.add_argument(
        "--no-playwright",
        action="store_true",
        help="Disable Playwright even when installed",
    )
    args = parser.parse_args()

    insecure = args.ssl_insecure or _env_truthy("BEAT_WRITER_INSECURE_SSL")
    ensure_http_tls(insecure_requested=insecure)

    use_pw = not args.no_playwright and (
        args.playwright or _env_truthy("BEAT_WRITER_PLAYWRIGHT") or _playwright_import_ok()
    )
    configure_playwright(enabled=use_pw)
    if use_pw and not _playwright_import_ok():
        print("Playwright not installed; pip install playwright && playwright install chromium", file=sys.stderr)
    elif use_pw:
        print(
            "Playwright: enabled for substack/free_sports_site listings, "
            "thin newspaper author pages, and paywalled article fetch."
        )

    if args.gap_report:
        report = build_writer_season_gap_report(args.output, seasons=args.seasons)
        gap_path = _repo_root() / "data/processed/beat_writer_gaps.csv"
        gap_path.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(gap_path, index=False)
        zero = (report["status"] == "zero_articles").sum()
        print(f"Wrote gap report ({len(report)} rows, {zero} zero_articles) to {gap_path}")
        return

    if args.coverage_report is not None:
        out = (
            Path(args.coverage_report)
            if args.coverage_report
            else _repo_root() / "data/processed/beat_writer_coverage.csv"
        )
        if not out.is_absolute():
            out = _repo_root() / out
        report = build_coverage_report(args.output, seasons=args.seasons)
        out.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(out, index=False)
        ok = (report["status"] == "has_articles").sum()
        zero = (report["status"] == "zero_articles").sum()
        print(f"Wrote coverage report to {out} ({ok} ok, {zero} zero)")
        return

    if args.validate:
        validate_output(args.output)
    else:
        scrape_beat_writer_articles(
            seasons=args.seasons,
            output_csv=args.output,
            team_filter=args.team,
            writer_filter=args.writer,
            resume=not args.no_resume,
            gaps_csv=args.from_gaps,
            fast_discovery=args.fast_discovery,
        )


if __name__ == "__main__":
    main()
