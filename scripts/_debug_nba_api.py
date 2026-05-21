import json
import re
import requests
from datetime import date

VERIFY = False
HDR = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}

url = "https://www.nba.com/hawks/news"
r = requests.get(url, verify=VERIFY, headers=HDR, timeout=25)
m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.S)
data = json.loads(m.group(1))

# find api urls in next data
text = json.dumps(data)
apis = sorted(set(re.findall(r"https://[a-zA-Z0-9._/-]+nba[a-zA-Z0-9._/-]*", text)))
print("nba urls in next data", len(apis))
for u in apis[:25]:
    print(" ", u)

# try common content api patterns
tri = "hawks"
team_id = "1610612737"  # ATL
candidates = [
    f"https://content-api-prod.nba.com/public/1/leagues/nba/teams/{team_id}/news",
    f"https://cdn.nba.com/static/json/liveData/team/team_{team_id}.json",
    "https://core-api.nba.com/cp/api/v1.9/feeds/teamnews?teamId=1610612737",
    "https://www.nba.com/hawks/news.json",
]
for api in candidates:
    try:
        rr = requests.get(api, verify=VERIFY, headers=HDR, timeout=15)
        print(api[:70], rr.status_code, len(rr.text))
        if rr.status_code == 200 and rr.text.startswith("{"):
            d = rr.json()
            print("  keys", list(d.keys())[:10])
    except Exception as e:
        print(api[:70], "ERR", e)

# preseason 2023 from next data walk
start, end = date(2023, 8, 1), date(2023, 10, 20)
found = []


def walk(obj, depth=0):
    if depth > 14:
        return
    if isinstance(obj, dict):
        title = obj.get("title") or obj.get("headline")
        slug = obj.get("permalink") or obj.get("slug")
        dt_raw = obj.get("date") or obj.get("publishedOn") or obj.get("published")
        if title and slug and dt_raw:
            from datetime import datetime

            try:
                dt = datetime.fromisoformat(str(dt_raw).replace("Z", "+00:00")).date()
            except ValueError:
                dt = None
            if dt and start <= dt <= end and isinstance(slug, str) and "/news/" in slug:
                found.append((dt, str(title)[:50], slug[:90]))
        for v in obj.values():
            walk(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            walk(v, depth + 1)


walk(data)
print("preseason 2023 in current page", len(found))
for row in found[:10]:
    print(" ", row)
