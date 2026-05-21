import json
import requests

VERIFY = False
url = "https://www.nbcsportschicago.com/author/k-c-johnson/"
api = f"http://archive.org/wayback/available?url={url}&timestamp=20220915000000"
r = requests.get(api, timeout=15)
print("wayback available", r.json())

# CDX search for snapshots in Aug-Oct 2022
cdx = (
    "http://web.archive.org/cdx/search/cdx"
    f"?url=www.nbcsportschicago.com/author/k-c-johnson/*"
    "&from=202208&to=202210&output=json&limit=5"
)
r2 = requests.get(cdx, timeout=20)
print("cdx status", r2.status_code)
if r2.status_code == 200:
    rows = r2.json()
    print("cdx rows", len(rows))
    for row in rows[:6]:
        print(row)
