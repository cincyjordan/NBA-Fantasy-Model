import requests

patterns = [
    "nbcsportschicago.com/article/bulls*",
    "nbcsportschicago.com/article/*bulls*",
    "www.nbcsportschicago.com/article/*",
]
for pat in patterns:
    u = (
        "http://web.archive.org/cdx/search/cdx"
        f"?url={pat}&from=202208&to=202210&output=json&limit=10&filter=statuscode:200"
    )
    r = requests.get(u, timeout=30)
    print(pat, r.status_code, r.text[:200])
