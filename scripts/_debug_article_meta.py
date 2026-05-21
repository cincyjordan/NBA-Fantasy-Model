import json
import requests

VERIFY = False
HDR = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}
GQL = "https://chsn-cached.api.viewlift.com/graphql"
path = "/article/bulls-report-its-back-to-work-for-the-bulls"

query = """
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
          }
        }
      }
    }
  }
}
"""

for device in ["WEB", "web", "DESKTOP", "desktop", "MOBILE", "mobile"]:
    payload = {
        "query": query,
        "variables": {"site": "chsn", "path": path, "device": device},
    }
    r = requests.post(GQL, json=payload, verify=VERIFY, headers=HDR, timeout=20)
    print("device", device, r.status_code)
    if r.status_code == 200 and not r.json().get("errors"):
        print(json.dumps(r.json(), indent=2)[:1200])
        break
    else:
        print(r.text[:200])
