import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

url = "https://www.nbcsportschicago.com/author/k-c-johnson/"
for stamp in ("20220915120000", "20221001120000", "20230915120000"):
    api = f"http://archive.org/wayback/available?url={url}&timestamp={stamp}"
    r = requests.get(api, timeout=20)
    snap = r.json().get("archived_snapshots", {}).get("closest")
    print(stamp, snap.get("available") if snap else None, (snap or {}).get("url", "")[:80])
    if not snap or not snap.get("available"):
        continue
    html = requests.get(snap["url"], timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    print("  len", len(html), "article paths", len(re.findall(r"/article/[a-z0-9-]+", html)))
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.find_all("a", href=True):
        full = urljoin(url, a["href"])
        if "/article/" in full:
            links.append(full)
    print("  unique article links", len(set(links)))
    for u in sorted(set(links))[:8]:
        print("   ", u[:90])
