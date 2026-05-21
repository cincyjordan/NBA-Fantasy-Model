import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

VERIFY = False
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"}


def probe(name, url):
    r = requests.get(url, verify=VERIFY, headers=HDR, timeout=25)
    soup = BeautifulSoup(r.text, "lxml")
    anchors = []
    for a in soup.find_all("a", href=True):
        full = urljoin(url, a["href"])
        anchors.append(full)
    uniq = sorted(set(anchors))
    articleish = [
        u
        for u in uniq
        if any(x in u.lower() for x in ["/story/", "/news/", "/nba/", "/sports/", "/20"])
        and "author" not in u.lower()
        and "#" not in u
    ]
    print(f"\n=== {name} === status {r.status_code} len {len(r.text)} anchors {len(uniq)} articleish {len(articleish)}")
    for u in articleish[:8]:
        print(" ", u[:100])
    m = re.search(r'<script id="__NEXT_DATA__"', r.text)
    print(" next_data", bool(m))
    times = soup.find_all("time")
    print(" time tags", len(times))
    if times:
        print("  sample", times[0].get("datetime"))


urls = [
    ("gannett cleveland", "https://www.cleveland.com/staff/cfedor/posts.html"),
    ("masslive celtics", "https://www.masslive.com/celtics/"),
    ("nba hawks news", "https://www.nba.com/hawks/news"),
    ("substack", "https://scottagness.substack.com/archive"),
]
for name, url in urls:
    try:
        probe(name, url)
    except Exception as e:
        print(name, "ERR", e)

# NBA sitemap hint
for u in [
    "https://www.nba.com/sitemap.xml",
    "https://www.nba.com/sitemap-news.xml",
    "https://www.nba.com/hawks/sitemap.xml",
]:
    try:
        r = requests.get(u, verify=VERIFY, headers=HDR, timeout=15)
        print("\nsitemap", u, r.status_code, r.text[:200].replace("\n", " "))
    except Exception as e:
        print("sitemap", u, e)
