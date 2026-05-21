import json
import re
import requests
from urllib.parse import urljoin

VERIFY = False
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"}
base = "https://www.nbcsportschicago.com/author/k-c-johnson/"
r = requests.get(base, verify=VERIFY, headers=HDR, timeout=25)
html = r.text

scripts = re.findall(r'<script[^>]+src="([^"]+)"', html)
print("external scripts", len(scripts))
for s in scripts[:12]:
    print(" ", s[:100])

# pull one app bundle and search for query strings
bundles = [s for s in scripts if s.endswith(".js") and ("main" in s or "app" in s or "chunk" in s)]
for rel in bundles[:3]:
    js_url = urljoin(base, rel)
    jr = requests.get(js_url, verify=VERIFY, headers=HDR, timeout=30)
    print("bundle", js_url[:80], "len", len(jr.text))
    for pat in ["articlesByAuthor", "authorPosts", "getAuthor", "AuthorPage", "k-c-johnson", "query "]:
        if pat in jr.text:
            print("  contains", pat)
    # extract graphql operation names
    ops = set(re.findall(r'operationName:"([A-Za-z0-9_]+)"', jr.text))
    ops |= set(re.findall(r'name:"([A-Za-z0-9_]+)",query:', jr.text))
    print("  operation names sample", sorted(ops)[:20])
