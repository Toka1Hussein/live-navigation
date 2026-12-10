"""Live check: can the fetcher open the bank sites that used to be blocked?

Run from the project root (the folder that holds browsing/, agent/, tests/):

    python scripts/check_blocked_sites.py

Needs the browser extras: pip install -r requirements-browser.txt
and: python -m playwright install chromium
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from browsing.fetcher import Fetcher, is_blocked_result  # noqa: E402

SITES = [
    ("CIB", "https://www.cibeg.com/", "cibeg.com"),
    ("NBE", "https://www.nbe.com.eg/NBE/E/#/EN/Home", "nbe.com.eg"),
    ("QNB", "https://www.qnb.com.eg/", "qnb.com.eg"),
    ("AAIB", "https://www.aaib.com/eg", "aaib.com"),
]


def main() -> None:
    for name, url, domain in SITES:
        fetcher = Fetcher(allow_playwright=True, allowed_domain=domain)
        page = fetcher.fetch(url)
        if page["ok"]:
            status = "OK"
        elif is_blocked_result(page):
            status = "BLOCKED"
        else:
            status = "FAILED"
        stats = {k: fetcher.stats[k] for k in ("blocked", "unblocked_by_browser", "escalations", "browser_retries")}
        print(f"{name:5} {status:8} render={page['render_mode']:10} text={len(page['text'] or ''):6} "
              f"error={page['error']}")
        print(f"      {stats}")


if __name__ == "__main__":
    main()
