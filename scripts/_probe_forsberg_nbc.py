import re
import sys
from pathlib import Path

from nbafantasy.collect.beat_writer.scraper import _fetch_html, _viewlift_config, ensure_http_tls

ensure_http_tls(insecure_requested=True)
for label, url in [
    ("Boston Forsberg", "https://www.nbcsportsboston.com/author/chris-forsberg/"),
    ("Chicago KC Johnson", "https://www.nbcsportschicago.com/author/k-c-johnson/"),
]:
    html = _fetch_html(url) or ""
    print(f"\n=== {label} ===")
    print("HTML len", len(html))
    print("viewlift_config", _viewlift_config(html))
