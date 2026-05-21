import re
import requests

VERIFY = False
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"}
base = "https://www.nbcsportschicago.com/author/k-c-johnson/"
r = requests.get(base, verify=VERIFY, headers=HDR, timeout=20)
html = r.text

for pat in [
    r"https?://[a-zA-Z0-9._/-]+graphql[a-zA-Z0-9._/-]*",
    r"https?://api\.[a-zA-Z0-9._/-]+",
    r'"url"\s*:\s*"[^"]+nbcsports[^"]+"',
    r"/author/k-c-johnson/[^\"']+",
]:
    hits = re.findall(pat, html)
    if hits:
        print("PATTERN", pat[:40], "count", len(hits))
        for h in hits[:8]:
            print(" ", h[:120])

# clutchpoints author
cp = "https://clutchpoints.com/author/erik-slater"
r2 = requests.get(cp, verify=VERIFY, headers=HDR, timeout=20)
from bs4 import BeautifulSoup
from urllib.parse import urljoin

soup = BeautifulSoup(r2.text, "lxml")
links = []
for a in soup.find_all("a", href=True):
    full = urljoin(cp, a["href"])
    if "clutchpoints.com" in full and "/author/" not in full:
        links.append(full)
print("clutchpoints links", len(set(links)))
for u in sorted(set(links))[:10]:
    print(" ", u[:90])

# wordpress daily thunder
dt = "https://www.dailythunder.com/author/brandon-rahim/"
r3 = requests.get(dt, verify=VERIFY, headers=HDR, timeout=20)
soup3 = BeautifulSoup(r3.text, "lxml")
links3 = []
for a in soup3.find_all("a", href=True):
    full = urljoin(dt, a["href"])
    if "dailythunder.com" in full and "/author/" not in full and full != dt:
        links3.append(full)
print("dailythunder links", len(set(links3)))
for u in sorted(set(links3))[:10]:
    print(" ", u[:90])
