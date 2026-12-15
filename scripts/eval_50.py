"""Ask the running app 50 questions across all the banks; report answers, time and accuracy in Excel.

The questions are in scripts/eval_50_questions.csv. Each one is about one bank;
together they cover all 37 banks and these topics: exchange rates, loans,
cards, accounts, certificates, deposits, corporate. To change a question, or
the bank it is about, edit that file ({bank} is replaced by the bank's name).

Start the app first (run.bat), then in a second terminal, from the project root:

    python scripts/eval_50.py                          # the 50 questions
    python scripts/eval_50.py --limit 3                # a quick try
    python scripts/eval_50.py --category cards         # one topic
    python scripts/eval_50.py --ids 1 10 32            # only these questions
    python scripts/eval_50.py --resume                 # continue the last stopped run
    python scripts/eval_50.py --keep-going             # wait out the model's daily limit instead of stopping
    python scripts/eval_50.py --banks CIB NBE          # ask all 50 about each of these banks instead

A bank whose site blocks 3 questions in a row is skipped for the rest of the run
and listed as blocked.

Output: reports/eval50_<date>_<time>.xlsx, saved after every answer
    Answers   question, bank, answer, time, accuracy, sources, and an empty
              column for YOUR verdict
    Summary   totals, and the same per topic
    By bank   one row per bank
    Compare   only when a question was asked about several banks

How accuracy is measured (answered questions only)
    from_website_%  The cited pages are opened again, and every figure in the
                    answer is looked up in them. Without figures: the share of
                    the app's claims that it found on its cited pages. A source
                    outside the bank's own site lowers the score.
    relevance_%     Does the answer address what was asked? Scored 0-100 by the
                    configured model; with --no-judge, by fixed rules (asks for
                    a rate -> has a %, asks for types -> lists several, ...).
    accuracy_%      The two multiplied: a relevant answer that is not on the
                    bank's site scores 0, and so does a true but unrelated one.
    "Not found" gets no accuracy: the bank may simply not publish the figure.
    It is counted in the Summary instead, in "accuracy_% (unanswered = 0)".
    These are automatic checks. A real figure can still be used for the wrong
    product, so read the answers and fill in YOUR verdict.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import pathlib
import re
import statistics
import sys
import time
import urllib.error
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("benchmark_questions", HERE / "benchmark_questions.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from agent.banks import BANKS, Bank, banks_in  # noqa: E402

BY_NAME = {bank.name: bank for bank in BANKS}
# Short names people actually use; otherwise the bank's first Arabic alias.
ARABIC_NAMES = {"CIB": "بنك CIB", "QNB Egypt": "بنك QNB", "onebank": "onebank"}
FX = "Exchange rates"
BLOCKED_LIMIT = 3  # after this many blocks in a row a bank is skipped for the rest of the run
ARABIC = re.compile(r"[؀-ۿ]")
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


# --------------------------------------------------------------------------
# Questions
# --------------------------------------------------------------------------
def bank_label(bank: Bank, arabic: bool) -> str:
    if not arabic:
        return bank.name
    return ARABIC_NAMES.get(bank.name) or next((a for a in bank.aliases if ARABIC.search(a)), bank.name)


def load_templates(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_runs(templates: list[dict], banks: list[Bank] | None) -> list[dict]:
    """Every question about every bank in ``banks``; with None, each about its own bank."""
    runs = []
    for row in templates:
        if banks is None:
            chosen = [BY_NAME[row["bank"]]]
        else:
            # The central bank publishes exchange rates; it sells no products.
            chosen = [b for b in banks if b.kind == "bank" or row["category"] == FX]
        for bank in chosen:
            runs.append({
                "id": int(row["id"]), "category": row["category"], "needs": row["needs"],
                "template": row["question"], "banks": [bank.name],
                "question": row["question"].replace("{bank}", bank_label(bank, bool(ARABIC.search(row["question"])))),
            })
    return runs


def key_of(run: dict) -> str:
    return f"{run['id']}|{';'.join(run['banks'])}"


# --------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------
def figures(text: str) -> set[str]:
    """The numbers in a text, in one spelling: "19,000.50" and "١٩٠٠٠٫٥" match."""
    text = re.sub(r"https?://\S+", " ", (text or "").translate(DIGITS))
    text = re.sub(r"(?m)^\s*\d{1,2}[.)]\s", " ", text)  # "1. " list numbering
    found = set()
    for token in NUMBER.findall(text):
        token = re.sub(r",(?=\d{3}(?:\D|$))", "", token).replace(",", ".")
        if token.count(".") > 1:
            continue  # a date such as 14.12.2026
        whole, _, fraction = token.partition(".")
        fraction = fraction.rstrip("0")
        found.add((whole.lstrip("0") or "0") + (f".{fraction}" if fraction else ""))
    return found


def right_site_share(sources: list[str], banks: list[Bank]) -> float:
    return sum(any(b.owns(u) for b in banks) for u in sources) / len(sources) if sources else 0.0


def reopen(sources: list[str], banks: list[Bank], limit: int) -> tuple[str, int]:
    """Text of the cited pages, opened again now, and how many could be opened."""
    from browsing import config as browsing_config
    from browsing.fetcher import Fetcher

    texts = []
    for bank in banks:
        urls = [u for u in sources if bank.owns(u)][:limit]
        if not urls:
            continue
        fetcher = Fetcher(allowed_domain=bank.domain, language=browsing_config.LANGUAGE_ANY)
        for url in urls:
            page = fetcher.fetch(url)
            if page["ok"] and page["text"]:
                texts.append(page["text"])
    return "\n".join(texts), len(texts)


def website_score(answer: str, sources: list[str], banks: list[Bank], support: float | None,
                  page_text: str, pages_opened: int) -> tuple[float, str]:
    share = right_site_share(sources, banks)
    wanted = figures(answer)
    if wanted and pages_opened:
        found = wanted & figures(page_text)
        return 100 * share * len(found) / len(wanted), f"{len(found)}/{len(wanted)} figures found on the cited pages"
    if support is not None:
        why = "no figures in the answer" if not wanted else "cited pages not reopened"
        return 100 * share * support, f"{why}; app's own claim check"
    return 0.0, "nothing to check against"


def rule_relevance(answer: str, needs: str, banks: list[Bank]) -> tuple[float, str]:
    text = (answer or "").translate(DIGITS)
    items = len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+\S|^.+(?:—|\|| - ).+$", text))
    checks = {
        "any": ("has an answer", bool(text.strip())),
        "types": ("lists several items", items >= 2 or text.count("،") + text.count(",") >= 2),
        "percent": ("has a percentage", bool(re.search(r"\d\s*[%٪]|[%٪]\s*\d", text))),
        "amount": ("has a figure", bool(re.search(r"\d", text))),
        "fx": ("has buy and sell rates", bool(
            re.search(r"\bbuy|شراء", text, re.I) and re.search(r"\bsell|بيع", text, re.I)
            and len(re.findall(r"\d+\.\d+", text)) >= 2)),
    }
    results = [checks[need] for need in needs.split("+")]
    if len(banks) > 1:
        results.append(("covers every bank", set(banks) <= set(banks_in(answer))))
    score = 100 * sum(ok for _, ok in results) / len(results)
    return score, "; ".join(f"{name}: {'yes' if ok else 'NO'}" for name, ok in results)


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}, "reason": {"type": "string"}},
    "required": ["score", "reason"],
    "additionalProperties": False,
}
JUDGE_PROMPT = """Question a bank customer asked:
{question}

Answer given:
{answer}

How well does the answer address the question? Judge relevance only; you cannot
check whether the figures are true.
100 = the right bank and product, and every part that was asked for.
50 = the right topic, but an important part is missing (for example types without rates).
0 = another product, another bank, or no answer.
Reply as JSON: {{"score": <0-100>, "reason": "<one short sentence>"}}"""


class Judge:
    def __init__(self) -> None:
        from agent.llm import make_api_llm_client

        self._llm = make_api_llm_client()

    def __call__(self, question: str, answer: str) -> tuple[float, str]:
        raw = self._llm.complete(JUDGE_PROMPT.format(question=question, answer=answer[:4000]),
                                 system="You are a strict, fair evaluator.", schema=JUDGE_SCHEMA)
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        return float(max(0, min(100, int(data["score"])))), "model: " + str(data.get("reason", ""))[:200]


# --------------------------------------------------------------------------
# One question
# --------------------------------------------------------------------------
def is_daily_limit(message: str) -> bool:
    return bool(re.search(r"per day|for the day|\bTPD\b|\bRPD\b", message or ""))


def is_rate_limit(message: str) -> bool:
    return bool(re.search(r"\b429\b|rate limit", message or "", re.I))


def ask(base: str, question: str, max_wait: float) -> tuple[dict, float]:
    try:
        return bench.ask(base, question, max_wait)
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        return {"state": "error", "error": {"kind": "internal", "message": str(exc)}}, 0.0


def evaluate(run: dict, status: dict, wall_s: float, judge=None, recheck: int = 2) -> dict:
    banks = [BY_NAME[name] for name in run["banks"]]
    result, detail = bench.outcome_of(status)
    data = status.get("answer") or (status.get("result") or {}).get("answer") or {}
    answer = data.get("answer") or ""
    sources = list(data.get("source_urls") or [])
    total_s = ((status.get("result") or {}).get("timing") or {}).get("total_s")
    row = {
        **run, "result": result,
        "time_s": round(total_s if isinstance(total_s, (int, float)) else wall_s, 1),
        "answer": answer or (status.get("error") or {}).get("message", ""),
        "accuracy": None, "from_website": None, "relevance": None,
        "website_check": "", "relevance_check": "",
        "sources": sources, "not_found": list(data.get("not_found") or []), "detail": detail[:500],
    }
    if result not in ("answered", "partial") or not answer:
        return row

    claims = data.get("claims_total") or 0
    support = (data.get("claims_supported") or 0) / claims if claims else None
    page_text, opened = reopen(sources, banks, recheck) if recheck else ("", 0)
    row["from_website"], row["website_check"] = website_score(answer, sources, banks, support, page_text, opened)
    row["relevance"], row["relevance_check"] = rule_relevance(answer, run["needs"], banks)
    if judge is not None:
        try:
            row["relevance"], row["relevance_check"] = judge(run["question"], answer)
        except Exception as exc:  # the rule-based score stands
            row["relevance_check"] += f" (model check failed: {str(exc)[:80]})"
    row["from_website"], row["relevance"] = round(row["from_website"]), round(row["relevance"])
    row["accuracy"] = round(row["from_website"] * row["relevance"] / 100)
    return row


# --------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------
HEAD_FILL, HEAD_FONT = PatternFill("solid", fgColor="1F3864"), Font(bold=True, color="FFFFFF")
FILLS = {"answered": "C6EFCE", "partial": "FFEB9C", "not found": "F8CBAD", "blocked": "F4B084",
         "error": "FF9999", "timeout": "FF9999"}
ANSWER_COLUMNS = [
    ("#", "id", 5), ("category", "category", 18), ("bank", "banks", 22), ("question", "question", 40),
    ("answer", "answer", 70), ("result", "result", 11), ("time_s", "time_s", 9),
    ("accuracy_%", "accuracy", 11), ("from_website_%", "from_website", 11), ("relevance_%", "relevance", 11),
    ("sources", "sources", 45), ("YOUR verdict", None, 14), ("website check", "website_check", 32),
    ("relevance check", "relevance_check", 40), ("not found fields", "not_found", 25), ("detail", "detail", 40),
]
STAT_HEADER = ["questions", "answered", "partial", "not found", "blocked", "errors", "avg time_s", "slowest_s",
               "accuracy_% (answered)", "accuracy_% (unanswered = 0)", "from_website_%", "relevance_%"]


def _cell(value):
    if isinstance(value, list):
        value = "\n".join(map(str, value))
    if isinstance(value, str):
        value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)[:32000]
        if value.startswith("="):  # text, never a formula
            value = "'" + value
    return value


def compare_cell(row: dict) -> str:
    if row["accuracy"] is None:
        return row["result"]
    return f"[{row['accuracy']}%] {row['answer'][:500]}"


def stats(rows: list[dict]) -> list:
    def count(*words):
        return sum(r["result"] in words for r in rows)

    def mean(values):
        values = [v for v in values if v is not None]
        return round(statistics.mean(values), 1) if values else None

    times = [r["time_s"] for r in rows if r["time_s"] is not None and r["result"] not in ("error", "timeout")]
    return [len(rows), count("answered"), count("partial"), count("not found"), count("blocked"),
            count("error", "timeout"), mean(times), max(times, default=None),
            mean(r["accuracy"] for r in rows), mean(r["accuracy"] or 0 for r in rows),
            mean(r["from_website"] for r in rows), mean(r["relevance"] for r in rows)]


def _sheet(workbook, title: str, header: list[str], rows: list[list], widths: list[int]) -> None:
    sheet = workbook.create_sheet(title)
    sheet.append(header)
    for row in rows:
        sheet.append([_cell(v) for v in row])
    for cell in sheet[1]:
        cell.fill, cell.font = HEAD_FILL, HEAD_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            arabic = isinstance(cell.value, str) and bool(ARABIC.search(cell.value))
            cell.alignment = Alignment(wrap_text=True, vertical="top", readingOrder=2 if arabic else 0,
                                       horizontal="right" if arabic else None)
            if cell.value in FILLS:
                cell.fill = PatternFill("solid", fgColor=FILLS[cell.value])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions


def save(path: pathlib.Path, rows: list[dict]) -> None:
    workbook = Workbook()
    workbook.remove(workbook.active)
    _sheet(workbook, "Answers", [c[0] for c in ANSWER_COLUMNS],
           [[r.get(field) if field else None for _, field, _ in ANSWER_COLUMNS] for r in rows],
           [c[2] for c in ANSWER_COLUMNS])
    categories = list(dict.fromkeys(r["category"] for r in rows))
    _sheet(workbook, "Summary", ["category", *STAT_HEADER],
           [["ALL", *stats(rows)]] + [[c, *stats([r for r in rows if r["category"] == c])] for c in categories],
           [30] + [13] * len(STAT_HEADER))
    _sheet(workbook, "By bank", ["bank", *STAT_HEADER],
           [[b.name, *stats(mine)] for b in BANKS if (mine := [r for r in rows if b.name in r["banks"]])],
           [34] + [13] * len(STAT_HEADER))
    questions = list(dict.fromkeys((r["id"], r["category"], r["template"]) for r in rows))
    if len(questions) < len(rows):
        asked = [b.name for b in BANKS if any(b.name in r["banks"] for r in rows)]
        cells = {(r["id"], name): compare_cell(r) for r in rows for name in r["banks"]}
        _sheet(workbook, "Compare", ["#", "category", "question", *asked],
               [[*q, *(cells.get((q[0], name)) for name in asked)] for q in questions],
               [5, 18, 40] + [34] * len(asked))
        workbook["Compare"].freeze_panes = "D2"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        workbook.save(path)
    except PermissionError:
        print(f"    (close {path.name} in Excel; it will be saved after the next question)")


# --------------------------------------------------------------------------
def pick_banks(names: list[str]) -> list[Bank]:
    chosen: list[Bank] = []
    for name in names:
        found = [b for b in BANKS if b.name.casefold() == name.casefold()] or banks_in(name)
        if not found:
            sys.exit(f"Unknown bank: {name}. Names are in agent/bank_sites.json.")
        chosen.extend(b for b in found if b not in chosen)
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=pathlib.Path, default=HERE / "eval_50_questions.csv")
    parser.add_argument("--base", default="http://127.0.0.1:8002", help="where the app is running")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--banks", nargs="+", metavar="BANK", help="ask every question about each of these banks")
    which.add_argument("--all-banks", action="store_true", help="ask every question about every bank (days)")
    parser.add_argument("--ids", nargs="+", type=int, metavar="N", help="only these question numbers")
    parser.add_argument("--category", help="only categories containing this word, e.g. loans, cards, exchange")
    parser.add_argument("--limit", type=int, help="only the first N")
    parser.add_argument("--pause", type=float, default=5.0, help="seconds between questions (default 5)")
    parser.add_argument("--max-wait", type=float, default=600.0, help="seconds to wait for one answer (default 600)")
    parser.add_argument("--no-judge", action="store_true", help="score relevance by rules; saves one model call each")
    parser.add_argument("--no-recheck", action="store_true", help="do not open the cited pages again (faster)")
    parser.add_argument("--resume", nargs="?", const="last", metavar="JSONL",
                        help="continue a stopped run (the last one when no file is named)")
    parser.add_argument("--keep-going", action="store_true",
                        help="when the model's daily limit is used up, wait and try again every 30 minutes")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "reports")
    args = parser.parse_args()

    templates = load_templates(args.questions)
    if args.category:
        templates = [t for t in templates if args.category.casefold() in t["category"].casefold()]
    if args.ids:
        templates = [t for t in templates if int(t["id"]) in args.ids]
    banks = list(BANKS) if args.all_banks else pick_banks(args.banks) if args.banks else None
    runs = build_runs(templates, banks)[: args.limit or None]
    if not runs:
        sys.exit("No questions match.")

    base = args.base.rstrip("/")
    bench.check_server(base)
    if args.resume == "last":
        logs = sorted(args.out.glob("eval50_*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not logs:
            sys.exit(f"Nothing to resume in {args.out}.")
        log = logs[-1]
    else:
        log = pathlib.Path(args.resume) if args.resume else args.out / f"eval50_{datetime.now():%Y-%m-%d_%H%M}.jsonl"
    rows: list[dict] = []
    if args.resume:
        saved = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Errors are asked again; everything else is kept.
        rows = [r for r in saved if r["result"] not in ("error", "timeout")]
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    done = {key_of(r) for r in rows}
    todo = [r for r in runs if key_of(r) not in done]
    report = log.with_suffix(".xlsx")

    judge = None
    if not args.no_judge:
        try:
            judge = Judge()
        except Exception as exc:
            print(f"Relevance will be scored by rules ({exc})")

    covered = {name for r in runs for name in r["banks"]}
    print(f"{len({r['id'] for r in runs})} different question(s), {len(covered)} bank(s): {len(todo)} to ask"
          + (f", {len(done)} already done" if done else "") + ".\n")
    started = time.monotonic()
    refused: dict[str, int] = {}
    for number, run in enumerate(todo, 1):
        bank = run["banks"][0]
        if refused.get(bank, 0) >= BLOCKED_LIMIT:
            # Its firewall has refused us repeatedly; do not keep knocking.
            row = evaluate(run, {"state": "error", "error": {
                "kind": "blocked", "message": f"not asked: the site blocked {BLOCKED_LIMIT} questions in a row"}}, 0.0)
            row["time_s"] = None
            rows.append(row)
            with log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            continue
        if number > 1:
            time.sleep(args.pause)
        status, wall_s = ask(base, run["question"], args.max_wait)
        message = (status.get("error") or {}).get("message", "")
        if is_rate_limit(message) and not is_daily_limit(message):
            print("    model rate limit: waiting 60 s, then asking again")
            time.sleep(60)
            status, wall_s = ask(base, run["question"], args.max_wait)
            message = (status.get("error") or {}).get("message", "")
        while is_daily_limit(message) and args.keep_going:
            print(f"    {datetime.now():%H:%M} the model's daily limit is used up: trying again in 30 minutes")
            time.sleep(1800)
            status, wall_s = ask(base, run["question"], args.max_wait)
            message = (status.get("error") or {}).get("message", "")
        if is_daily_limit(message):
            save(report, rows)
            options = " ".join(a for a in sys.argv[1:] if a != "--resume" and not a.endswith(".jsonl"))
            print(f"\nThe model's daily limit is used up. Finished so far: {report}\nContinue later with:\n"
                  f"    run_eval.bat {options} --resume".replace("  ", " "))
            return 1

        row = evaluate(run, status, wall_s, judge, 0 if args.no_recheck else 2)
        refused[bank] = refused.get(bank, 0) + 1 if row["result"] == "blocked" else 0
        rows.append(row)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        save(report, rows)
        accuracy = "-" if row["accuracy"] is None else f"{row['accuracy']}%"
        left = (time.monotonic() - started) / number * (len(todo) - number) / 3600
        print(f"{number:>4}/{len(todo)} {row['result']:9} {row['time_s']:>6}s  accuracy {accuracy:>4}  "
              f"Q{run['id']:<3}{run['banks'][0][:28]:28} ~{left:.1f}h left")

    save(report, rows)
    total = dict(zip(STAT_HEADER, stats(rows)))
    print(f"\nAnswered {total['answered']} + partial {total['partial']} of {total['questions']}; "
          f"average {total['avg time_s']}s; accuracy of the answers {total['accuracy_% (answered)']}%")
    print(f"Excel: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
