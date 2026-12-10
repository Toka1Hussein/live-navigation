"""Which bank websites can the agent open right now?

Opens each bank's homepage from agent/bank_sites.json ONCE, the same way the
agent does (plain request first, then one real-browser load if the site
refuses it), and writes a report. It is a health check, not a crawl: one page
per bank, robots.txt respected, and a pause between banks so no site sees a
burst of traffic.

Run from the project root (the folder that holds agent/, browsing/, tests/):

    python scripts/check_all_banks.py                 # all banks
    python scripts/check_all_banks.py --only CIB QNB  # some banks (name or alias)
    python scripts/check_all_banks.py --delay 20      # longer pause between banks

Output
    A table in the terminal, and reports/bank_access_<date>_<time>.csv with one
    row per bank: OK / BLOCKED / FAILED, how it was opened, and the error.
    Run it once a day (or before a demo) and compare with the last report.

Needs the browser extras: pip install -r requirements-browser.txt
and: python -m playwright install chromium
"""

from __future__ import annotations

import argparse
import csv
import logging
import pathlib
import sys
import time
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.banks import BANKS, banks_in  # noqa: E402
from browsing import config as browsing_config  # noqa: E402
from browsing.fetcher import Fetcher, is_blocked_result  # noqa: E402


def check(bank) -> dict:
    fetcher = Fetcher(
        allow_playwright=True,
        allowed_domain=bank.domain,
        language=browsing_config.LANGUAGE_ANY,
        respect_robots=True,
    )
    started = time.monotonic()
    page = fetcher.fetch(bank.homepage)
    seconds = time.monotonic() - started

    error = page["error"] or ""
    if page["ok"]:
        status = "OK"
    elif is_blocked_result(page):
        status = "BLOCKED"
    elif "robots.txt" in error:
        status = "ROBOTS"  # the site asks crawlers not to open this page
    else:
        status = "FAILED"

    stats = fetcher.stats
    if page["ok"] and stats["unblocked_by_browser"]:
        how = "browser (plain request was refused)"
    elif page["ok"] and stats.get("browser_after_request_failure"):
        how = "browser (plain request got no answer)"
    elif page["ok"] and page["render_mode"] != "requests":
        how = "browser (JavaScript page)"
    elif page["ok"]:
        how = "plain request"
    else:
        how = "-"

    return {
        "bank": bank.name,
        "url": bank.homepage,
        "status": status,
        "opened_with": how,
        "http_status": page["status"],
        "text_chars": len(page["text"] or ""),
        "seconds": round(seconds, 1),
        "error": error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="BANK", help="bank names or aliases to check")
    parser.add_argument("--delay", type=float, default=10.0, help="seconds to wait between banks (default 10)")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "reports", help="folder for the CSV report")
    parser.add_argument("--verbose", action="store_true", help="show the fetcher's log lines")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR,
                        format="%(levelname)s %(name)s: %(message)s")

    banks = list(BANKS)
    if args.only:
        wanted = []
        for name in args.only:
            found = [b for b in BANKS if b.name.casefold() == name.casefold()] or banks_in(name)
            if not found:
                print(f"unknown bank: {name}")
                return 2
            wanted.extend(b for b in found if b not in wanted)
        banks = wanted

    print(f"Checking {len(banks)} bank(s), {args.delay:.0f}s apart. This takes a while.\n")
    rows = []
    for index, bank in enumerate(banks):
        if index:
            time.sleep(args.delay)
        row = check(bank)
        rows.append(row)
        print(f"{row['status']:8} {row['bank'][:34]:34} {row['opened_with'][:36]:36} {row['error'][:70]}")

    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / f"bank_access_{datetime.now():%Y-%m-%d_%H%M}.csv"
    with report.open("w", newline="", encoding="utf-8-sig") as handle:  # utf-8-sig opens cleanly in Excel
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    counts = {s: sum(r["status"] == s for r in rows) for s in ("OK", "BLOCKED", "ROBOTS", "FAILED")}
    print("\n" + "  ".join(f"{k}: {v}" for k, v in counts.items()))
    blocked = [r["bank"] for r in rows if r["status"] == "BLOCKED"]
    if blocked:
        print("Blocked (need search fallback, saved documents or whitelisting): " + ", ".join(blocked))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
