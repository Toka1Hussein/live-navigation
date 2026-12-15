"""Why does a bank page come back empty: the site, or our Fetcher?

Opens each homepage three ways and compares them:
    1. plain      requests.get, no browser
    2. bare       Playwright with NO project code (no request blocking, no
                  readiness checks), sampled every 2 s
    3. fetcher    the project's own browsing.fetcher.Fetcher

Put this file in scripts/ and run it from the project root:

    python scripts/probe_browser.py                        # CIB and NBE
    python scripts/probe_browser.py --url https://...      # another page
    python scripts/probe_browser.py --channel msedge       # another browser
    python scripts/probe_browser.py --headless             # hide the bare window

Saves the HTML and a screenshot of the bare load, and the Fetcher's HTML when
it exposes it, in reports/probe/.
It does not solve CAPTCHAs or hide that it is an automated browser.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time
from urllib.parse import urlsplit

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_URLS = ["https://www.cibeg.com/", "https://www.nbe.com.eg/NBE/E/#/EN/Home"]
MARKERS = {
    "Imperva/Incapsula": ("_incapsula_resource", "incapsula incident"),
    "F5": ("the requested url was rejected", "request rejected"),
    "Cloudflare": ("just a moment...", "cf-chl"),
}
ENOUGH_TEXT = 300
JS_COUNTS = """() => ({
    text: (document.body ? document.body.innerText : "").trim().length,
    links: document.querySelectorAll("a[href]").length,
})"""


def marker(html: str) -> str:
    low = html.lower()
    return next((name for name, keys in MARKERS.items() if any(k in low for k in keys)), "-")


def plain(url: str) -> None:
    import requests

    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    except requests.RequestException as exc:
        print(f"  plain    ERROR {type(exc).__name__}: {str(exc)[:120]}")
        return
    print(f"  plain    status={r.status_code} bytes={len(r.content)} block_marker={marker(r.text)}")


def bare(url: str, channel: str, headed: bool, seconds: int, out: pathlib.Path) -> int:
    from playwright.sync_api import Error, sync_playwright

    best = 0
    failed: list[str] = []
    with sync_playwright() as p:
        options = {"headless": not headed}
        if channel != "chromium":
            options["channel"] = channel
        browser = p.chromium.launch(**options)
        try:
            page = browser.new_page()
            page.on("requestfailed", lambda q: failed.append(f"{q.method} {q.url[:90]} ({q.failure})"))
            started = time.monotonic()
            try:
                response = page.goto(url, wait_until="commit", timeout=30_000)
                print(f"  bare     first response status={response.status if response else '-'}")
            except Error as exc:
                print(f"  bare     goto ERROR {str(exc).splitlines()[0][:140]}")
            while time.monotonic() - started < seconds:
                page.wait_for_timeout(2000)
                try:
                    n = page.evaluate(JS_COUNTS)
                except Error:  # the page is reloading, e.g. after a JavaScript check
                    print(f"  bare     {time.monotonic() - started:4.0f}s  (navigating)")
                    continue
                best = max(best, n["text"])
                print(f"  bare     {time.monotonic() - started:4.0f}s  text={n['text']} links={n['links']} url={page.url[:80]}")
                if n["text"] >= ENOUGH_TEXT and n["links"] >= 5:
                    break
            try:
                html = page.content()
                out.with_suffix(".bare.html").write_text(html, encoding="utf-8")
                page.screenshot(path=str(out.with_suffix(".bare.png")))
                print(f"  bare     final block_marker={marker(html)}")
                if marker(html) != "-" and best < ENOUGH_TEXT * 2:
                    best = 0  # a block page has some text too; do not count it as content
            except Error as exc:
                print(f"  bare     could not save page: {str(exc).splitlines()[0][:120]}")
        finally:
            browser.close()
    for line in failed[:8]:
        print(f"  bare     failed request: {line}")
    return best


def project_fetcher(url: str, out: pathlib.Path) -> int:
    from browsing import config as browsing_config
    from browsing.extract_links import extract_links
    from browsing.fetcher import Fetcher

    host = urlsplit(url).hostname or ""
    fetcher = Fetcher(
        allow_playwright=True,
        allowed_domain=host.removeprefix("www."),
        language=browsing_config.LANGUAGE_ANY,
        respect_robots=True,
    )
    started = time.monotonic()
    page = fetcher.fetch(url)
    text = page.get("text") or ""
    count = len(extract_links(page.get("raw_html") or "", page["url"], language=browsing_config.LANGUAGE_ANY,
                              allowed_domain=host.removeprefix("www.")))
    print(f"  fetcher  ok={page.get('ok')} status={page.get('status')} render={page.get('render_mode')} "
          f"text={len(text)} links={count} {time.monotonic() - started:.0f}s")
    print(f"  fetcher  error={page.get('error') or '-'} stats={fetcher.stats}")
    if page.get("raw_html"):
        out.with_suffix(".fetcher.html").write_text(page["raw_html"], encoding="utf-8")
    return len(text) if page.get("ok") else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", nargs="+", default=DEFAULT_URLS)
    parser.add_argument("--channel", default="chrome", choices=["chrome", "msedge", "chromium"])
    parser.add_argument("--headless", action="store_true", help="hide the bare browser window (default: visible, like the Fetcher)")
    parser.add_argument("--seconds", type=int, default=40, help="longest wait for the bare browser")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="    %(levelname)s %(name)s: %(message)s")

    folder = ROOT / "reports" / "probe"
    folder.mkdir(parents=True, exist_ok=True)
    for index, url in enumerate(args.url):
        if index:
            time.sleep(10)
        print(f"\n== {url}")
        out = folder / (urlsplit(url).hostname or "page").replace(".", "_")
        plain(url)
        time.sleep(3)
        try:
            bare_text = bare(url, args.channel, not args.headless, args.seconds, out)
        except Exception as exc:  # browser missing, wrong channel, ...
            print(f"  bare     could not run: {str(exc).splitlines()[0][:160]}")
            bare_text = None
        time.sleep(5)
        try:
            fetcher_text = project_fetcher(url, out)
        except Exception as exc:
            print(f"  fetcher  crashed: {type(exc).__name__}: {str(exc)[:160]}")
            fetcher_text = 0

        if bare_text is None:
            verdict = "bare browser did not run; fix that first (try --channel chromium)"
        elif bare_text >= ENOUGH_TEXT and fetcher_text < ENOUGH_TEXT:
            verdict = "FETCHER BUG: a plain browser opens the page here, our Fetcher does not"
        elif bare_text < ENOUGH_TEXT and fetcher_text < ENOUGH_TEXT:
            verdict = "SITE/NETWORK: this machine's automated browser gets no content either"
        elif fetcher_text >= ENOUGH_TEXT:
            verdict = "Fetcher works now: the failure is intermittent or after this step"
        print(f"  >>> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
