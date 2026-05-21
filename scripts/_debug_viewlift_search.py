import json
import requests
from datetime import date, datetime

VERIFY = False
HDR = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}
GQL = "https://chsn-cached.api.viewlift.com/graphql"

query = """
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


def search(keyword, offset=0):
    payload = {
        "query": query,
        "variables": {
            "site": "chsn",
            "keyword": keyword,
            "limit": 50,
            "offset": offset,
            "types": ["Article"],
        },
    }
    r = requests.post(GQL, json=payload, verify=VERIFY, headers=HDR, timeout=20)
    r.raise_for_status()
    return (r.json().get("data") or {}).get("search", {}).get("records") or []


for kw in ["KC Johnson Bulls", "Bulls preseason", "Bulls training camp"]:
    recs = search(kw)
    print("\nkeyword", kw, "records", len(recs))
    for rec in recs[:8]:
        gist = rec.get("gist") or {}
        print(" ", gist.get("permalink", "")[:90], "|", (rec.get("title") or gist.get("title") or "")[:55])
