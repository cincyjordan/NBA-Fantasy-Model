"""Quick debug: what hrefs Playwright HTML contains for JS-heavy authors."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
import beat_writer_scraper as bws  # noqa: E402
from beat_writer_scraper import _extract_links_from_html, configure_playwright, ensure_http_tls  # noqa: E402
from beat_writer_sources import BEAT_WRITER_SOURCES  # noqa: E402

HREF_RE = re.compile(r"""href=["']([^"']+)["']""", re.I)


def main() -> None:
    ensure_http_tls(insecure_requested=True)
    configure_playwright(enabled=True)
    for name in ("Erik Slater", "Scott Agness"):
        s = next(x for x in BEAT_WRITER_SOURCES if x["writer"] == name)
        bws._active_scrape_source = s
        h = bws._fetch_html(s["author_url"]) or ""
        print(f"\n=== {name} html_len={len(h)}")
        hrefs = HREF_RE.findall(h)
        print(f"total hrefs: {len(hrefs)}")
        for u in hrefs[:20]:
            print(f"  {u[:120]}")
        p_links = [u for u in hrefs if "/p/" in u]
        nba = [u for u in hrefs if "/nba/" in u.lower() or "clutchpoints.com/nba" in u.lower()]
        print(f"/p/ links: {len(p_links)}")
        print(f"nba links: {len(nba)}")
        if s["outlet_type"] == "substack":
            feed = bws._collect_substack_feed_links(s, 2023)
            print(f"feed items: {len(feed)}")
        loose = _extract_links_from_html(h, s["author_url"], s, 2023, require_date=False)
        print(f"extract_links require_date=False: {len(loose)}")
        if "clutchpoints" in s["author_url"]:
            print("__NEXT_DATA__", "__NEXT_DATA__" in h)
            import json as _json

            m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', h, re.S)
            if m:
                data = _json.loads(m.group(1))
                text = _json.dumps(data)
                print("json len", len(text), "erik-slater", text.lower().count("erik-slater"))
                posts = re.findall(r"/nba/[a-z0-9-]{15,}", text.lower())
                print("nba slugs in json", len(set(posts)), list(sorted(set(posts)))[:8])
            cdx = bws._collect_cdx_author_links(s, 2023, limit=20)
            print("cdx items", len(cdx))
            apis = re.findall(r"https?://[^\"'\\s]+(?:api|graphql|author)[^\"'\\s]*", h, re.I)
            print("api-like strings", len(apis))
            for a in sorted(set(apis))[:12]:
                print(" ", a[:100])
            # capture XHR JSON from author page
            if bws._playwright_ensure():
                captured: list[str] = []

                def on_resp(resp) -> None:
                    ct = (resp.headers.get("content-type") or "").lower()
                    if "json" not in ct:
                        return
                    u = resp.url.lower()
                    if "clutchpoints" not in u and "wp.clutchpoints" not in u:
                        return
                    try:
                        captured.append(resp.text())
                    except Exception:
                        pass

                page = bws._playwright_context.new_page()
                page.on("response", on_resp)
                try:
                    page.goto(s["author_url"], wait_until="domcontentloaded", timeout=45000)
                    page.wait_for_timeout(5000)
                    for _ in range(6):
                        page.mouse.wheel(0, 2000)
                        page.wait_for_timeout(600)
                    h2 = page.content()
                    print("captured json bodies", len(captured))
                    for i, body in enumerate(captured[:5]):
                        print(f" body[{i}] len={len(body)}")
                        slugs = re.findall(r"/nba/[a-z0-9-]{20,}", body.lower())
                        print(f"  long nba slugs: {len(set(slugs))}", list(sorted(set(slugs)))[:4])
                    hrefs2 = HREF_RE.findall(h2)
                    art = [
                        u
                        for u in hrefs2
                        if re.search(r"/nba/[a-z0-9-]{18,}", u, re.I)
                    ]
                    print("after scroll article-ish hrefs", len(art), art[:5])
                finally:
                    page.close()
                bws._playwright_shutdown()


if __name__ == "__main__":
    main()
