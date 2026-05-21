import json
import re
import requests
from bs4 import BeautifulSoup
from datetime import date

VERIFY = False
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"}


def preseason(season):
    return date(season, 8, 1), date(season, 10, 20)


def parse_dt(v):
    if not v:
        return None
    from datetime import datetime

    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).date()
    except ValueError:
        return None


def nbc_author(url, season):
    r = requests.get(url, verify=VERIFY, headers=HDR, timeout=20)
    print("NBC", url, r.status_code, len(r.text))
    soup = BeautifulSoup(r.text, "lxml")
    start, end = preseason(season)
    hits = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/author/" in href and href.count("/") > 4:
            continue
        text = a.get_text(" ", strip=True)
        if len(text) < 20:
            continue
        parent = a.find_parent(["article", "li", "motion-div"])
        dt = None
        if parent:
            t = parent.find("time")
            if t and t.get("datetime"):
                dt = parse_dt(t["datetime"])
        if dt and start <= dt <= end:
            hits.append((dt, text[:50], href[:80]))
    print(f"  season {season} preseason hits", len(hits))
    for h in hits[:5]:
        print("   ", h)


def nba_next(url, season):
    r = requests.get(url, verify=VERIFY, headers=HDR, timeout=20)
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.S)
    if not m:
        print("no next data", url)
        return
    start, end = preseason(season)
    found = []

    def walk(obj, depth=0):
        if depth > 14:
            return
        if isinstance(obj, dict):
            title = obj.get("title") or obj.get("headline")
            slug = obj.get("permalink") or obj.get("slug")
            dt = parse_dt(
                obj.get("date")
                or obj.get("publishedOn")
                or obj.get("published")
                or obj.get("pubDate")
            )
            if title and slug and isinstance(slug, str) and "/news/" in slug and dt:
                if start <= dt <= end:
                    found.append((dt, str(title)[:50], slug[:90]))
            for v in obj.values():
                walk(v, depth + 1)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, depth + 1)

    walk(json.loads(m.group(1)))
    print(f"NBA next preseason {season}:", len(found))
    for row in found[:5]:
        print("   ", row)


if __name__ == "__main__":
    nbc_author("https://www.nbcsportschicago.com/author/k-c-johnson/", 2022)
    nbc_author("https://www.nbcsportschicago.com/author/k-c-johnson/", 2023)
    nba_next("https://www.nba.com/hawks/news", 2023)
