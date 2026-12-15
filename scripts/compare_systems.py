"""Ask Live Navigation and BM Insight the same questions; compare quality, data and time in Excel.

Setup
    1. Start both apps (each in its own terminal, each from its own folder):
         Live Navigation:  python -m uvicorn api.app:app --host 127.0.0.1 --port 8002
         BM Insight:       .\\.venv\\Scripts\\python.exe run_local.py          (port 8000)
    2. Tell the script how BM Insight's Research assistant is called: open
       scripts/eval_targets.json and fill in "path" (and "body" if needed).
       To find them: open BM Insight in Chrome, press F12, Network tab, ask any
       question, click the request that appears, copy its path and payload.
    3. Edit scripts/eval_questions.csv if you like. Fill the "expected" column
       with the correct answer from the bank's site (numbers or words, several
       separated by ;) -- the more you fill, the better the quality score.

Run, from the Live Navigation project root:
    python scripts/compare_systems.py
    python scripts/compare_systems.py --limit 2          # quick try
    python scripts/compare_systems.py --only "Live Navigation"

Output: reports/compare_<date>_<time>.xlsx
    Compare   one row per question: each system's result, time and score, and who won
    Totals    per system: answered / not found / blocked / errors, average and median time,
              average score, sources on the right bank, wins; plus your verdict counts
    Answers   both answers side by side with the expected answer and two empty columns
              for YOUR verdict (correct / partial / wrong) -- the real quality check
    Details   every measured value, one row per system per question

What the automatic scores mean (the same formula for both systems)
    with an expected answer:  40 x share of expected facts found in the answer
                            + 20 answered (10 partial)
                            + 20 x share of cited sources on the right bank's site
                            + 10 the answer contains a figure
                            + 10 the answer states a date
    without one:              40 answered (20 partial)
                            + 30 x share of sources on the right bank's site
                            + 15 figure + 15 date
    These are proxies. A wrong figure on the right site still scores; read the
    Answers sheet and fill in your verdict before drawing conclusions.

Fairness notes
    * Questions alternate which system is asked first.
    * BM Insight answers from data it collected earlier; Live Navigation reads the
      site now (or a saved copy). So BM Insight is usually faster, and Live
      Navigation usually fresher -- the Answers sheet shows both.
    * Live Navigation can use up to 12 model calls per question.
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
import urllib.request
from datetime import datetime
from urllib.parse import urlsplit

ROOT = pathlib.Path(__file__).resolve().parent.parent
HERE = pathlib.Path(__file__).resolve().parent

_spec = importlib.util.spec_from_file_location("benchmark_questions", HERE / "benchmark_questions.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

from openpyxl import Workbook  # noqa: E402  (benchmark_questions already checked it is installed)
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
DATE_RE = re.compile(
    r"\b(19|20)\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|"
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|"
    r"يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر",
    re.IGNORECASE,
)
GAP_RE = re.compile(
    r"\bno (\w+ ){0,2}(evidence|answer|data|information|results?)\b|not (available|found)|"
    r"could not|evidence gap|unable to|"
    r"لا (تتوفر|يوجد|توجد)|لم (أتمكن|يتم|أجد)|غير متاح",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------
# Asking each kind of system
# --------------------------------------------------------------------------
def ask_live_navigation(target: dict, question: str) -> dict:
    status, wall_s = bench.ask(target["base"].rstrip("/"), question, target.get("timeout_s", 600))
    result_word, detail = bench.outcome_of(status)
    answer = status.get("answer") or (status.get("result") or {}).get("answer") or {}
    total_s = ((status.get("result") or {}).get("timing") or {}).get("total_s")
    claims_total = answer.get("claims_total") or 0
    return {
        "result": result_word,
        "time_s": round(total_s, 1) if isinstance(total_s, (int, float)) else round(wall_s, 1),
        "wall_s": round(wall_s, 1),
        "answer": answer.get("answer") or (status.get("error") or {}).get("message", ""),
        "sources": list(answer.get("source_urls") or []),
        "support_pct": round(100 * (answer.get("claims_supported") or 0) / claims_total) if claims_total else None,
        "saved_copies": len(answer.get("saved_copies") or []),
        "detail": detail,
    }


def _field(data, dotted: str):
    for part in dotted.split("."):
        if isinstance(data, dict):
            data = data.get(part)
        elif isinstance(data, list) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        else:
            return None
    return data


def _strings(data):
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for value in data.values():
            yield from _strings(value)
    elif isinstance(data, list):
        for value in data:
            yield from _strings(value)


def _fill(template, question: str):
    if isinstance(template, str):
        return template.replace("{question}", question)
    if isinstance(template, dict):
        return {k: _fill(v, question) for k, v in template.items()}
    if isinstance(template, list):
        return [_fill(v, question) for v in template]
    return template


def ask_http_json(target: dict, question: str) -> dict:
    url = target["base"].rstrip("/") + target["path"]
    body = json.dumps(_fill(target.get("body", {}), question)).encode("utf-8")
    request = urllib.request.Request(url, data=body if target.get("method", "POST") != "GET" else None,
                                     method=target.get("method", "POST"),
                                     headers={"Content-Type": "application/json", **target.get("headers", {})})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=target.get("timeout_s", 300)) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return {"result": "error", "time_s": round(time.monotonic() - started, 1), "wall_s": None,
                "answer": f"HTTP {exc.code}: {exc.read()[:300].decode('utf-8', 'replace')}", "sources": [],
                "support_pct": None, "saved_copies": None, "detail": f"HTTP {exc.code}"}
    except (urllib.error.URLError, OSError) as exc:
        return {"result": "error", "time_s": round(time.monotonic() - started, 1), "wall_s": None,
                "answer": str(exc), "sources": [], "support_pct": None, "saved_copies": None, "detail": str(exc)}
    wall_s = round(time.monotonic() - started, 1)
    try:
        data = json.loads(raw)
    except ValueError:
        data = raw
    answer = _field(data, target["answer_field"]) if target.get("answer_field") and isinstance(data, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        answer = max(_strings(data), key=len, default="")  # the longest text in the reply
    sources = list(dict.fromkeys(URL_RE.findall(raw)))
    result = "not found" if (not answer.strip() or GAP_RE.search(answer) and not re.search(r"\d", answer)) else "answered"
    return {"result": result, "time_s": wall_s, "wall_s": wall_s, "answer": answer, "sources": sources,
            "support_pct": None, "saved_copies": None, "detail": ""}


ASKERS = {"live-navigation": ask_live_navigation, "http-json": ask_http_json}


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def _norm(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3})", "", (text or "").translate(ARABIC_DIGITS)).lower()


def score(row: dict, expected: list[str], domains: list[str]) -> dict:
    answer = _norm(row["answer"])
    hosts = [(urlsplit(u).hostname or "").lower() for u in row["sources"]]
    on_bank = [h for h in hosts if any(h == d or h.endswith("." + d) for d in domains)]
    right_bank = len(on_bank) / len(hosts) if hosts else 0.0
    has_number = bool(re.search(r"\d", answer))
    has_date = bool(DATE_RE.search(row["answer"] or ""))
    answered = {"answered": 1.0, "partial": 0.5}.get(row["result"], 0.0)
    hits = [e for e in expected if _norm(e).strip() and _norm(e).strip() in answer]
    expected_hit = len(hits) / len(expected) if expected else None
    if expected:
        value = 40 * expected_hit + 20 * answered + 20 * right_bank + 10 * has_number + 10 * has_date
    else:
        value = 40 * answered + 30 * right_bank + 15 * has_number + 15 * has_date
    return {
        "score": round(value),
        "expected_found": f"{len(hits)}/{len(expected)}" if expected else "",
        "sources_n": len(hosts),
        "right_bank_sources_pct": round(100 * right_bank) if hosts else 0,
        "has_figure": "yes" if has_number else "no",
        "states_date": "yes" if has_date else "no",
    }


# --------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------
HEAD_FILL, HEAD_FONT = PatternFill("solid", fgColor="1F3864"), Font(bold=True, color="FFFFFF")
FILLS = {"answered": "C6EFCE", "partial": "FFEB9C", "not found": "F8CBAD", "blocked": "F4B084",
         "error": "FF9999", "timeout": "FF9999"}


def _sheet(wb, title, header, rows, widths=None):
    ws = wb.create_sheet(title)
    ws.append(header)
    for cell in ws[1]:
        cell.fill, cell.font = HEAD_FILL, HEAD_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for row in rows:
        ws.append(row)
    for i, name in enumerate(header, 1):
        ws.column_dimensions[get_column_letter(i)].width = (widths or {}).get(name, max(11, min(len(str(name)) + 2, 24)))
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(cell.value, str) and cell.value in FILLS:
                cell.fill = PatternFill("solid", fgColor=FILLS[cell.value])
    ws.freeze_panes = "A2"
    return ws


def save(path, systems, questions, results):
    wb = Workbook()
    wb.remove(wb.active)

    # Compare
    header = ["#", "question", "tests"]
    for s in systems:
        header += [f"{s}: result", f"{s}: time_s", f"{s}: score"]
    if len(systems) == 2:
        header += ["faster", "higher score"]
    rows = []
    for q in questions:
        r = results.get(q["id"], {})
        row = [int(q["id"]), q["question"], q["tests"]]
        for s in systems:
            x = r.get(s)
            row += [x["result"], x["time_s"], x["score"]] if x else [None, None, None]
        if len(systems) == 2 and all(r.get(s) for s in systems):
            a, b = (r[s] for s in systems)
            row.append(systems[0] if (a["time_s"] or 1e9) < (b["time_s"] or 1e9) else systems[1])
            row.append("tie" if a["score"] == b["score"] else systems[0] if a["score"] > b["score"] else systems[1])
        rows.append(row)
    _sheet(wb, "Compare", header, rows, {"question": 46, "tests": 30})

    # Totals
    total_rows = []
    for s in systems:
        done = [results[q["id"]][s] for q in questions if s in results.get(q["id"], {})]
        times = [d["time_s"] for d in done if isinstance(d["time_s"], (int, float))]
        count = lambda w: sum(d["result"] == w for d in done)  # noqa: E731
        total_rows.append([
            s, len(done), count("answered"), count("partial"), count("not found"), count("blocked"),
            count("error") + count("timeout"),
            round(statistics.mean(times), 1) if times else None,
            round(statistics.median(times), 1) if times else None,
            max(times) if times else None,
            round(statistics.mean(d["score"] for d in done), 1) if done else None,
            round(statistics.mean(d["right_bank_sources_pct"] for d in done), 1) if done else None,
            sum(d["has_figure"] == "yes" for d in done), sum(d["states_date"] == "yes" for d in done),
        ])
    ws = _sheet(wb, "Totals", ["system", "questions", "answered", "partial", "not found", "blocked",
                               "errors", "avg time_s", "median time_s", "slowest_s", "avg score",
                               "avg % sources on right bank", "answers with a figure",
                               "answers stating a date"], total_rows)
    if len(systems) == 2:
        n = len(questions) + 1
        ws.append([])
        ws.append(["Faster on (questions)"] + [f'=COUNTIF(Compare!{get_column_letter(len(header) - 1)}2:{get_column_letter(len(header) - 1)}{n},"{s}")' for s in systems])
        ws.append(["Higher score on"] + [f'=COUNTIF(Compare!{get_column_letter(len(header))}2:{get_column_letter(len(header))}{n},"{s}")' for s in systems])
        ws.append(["Your verdict: correct"] + [f'=COUNTIF(Answers!{c}2:{c}{n},"correct")' for c in ("H", "I")])
        ws.append(["Your verdict: partial"] + [f'=COUNTIF(Answers!{c}2:{c}{n},"partial")' for c in ("H", "I")])
        ws.append(["Your verdict: wrong"] + [f'=COUNTIF(Answers!{c}2:{c}{n},"wrong")' for c in ("H", "I")])
        ws.append([" (columns above: " + " | ".join(systems) + ")"])

    # Answers (with empty verdict columns for the human check)
    a_header = ["#", "question", "expected"] + [f"{s}: answer" for s in systems] + [f"{s}: sources" for s in systems]
    if len(systems) == 2:
        a_header = a_header[:7] + [f"{systems[0]}: YOUR verdict", f"{systems[1]}: YOUR verdict", "notes"]
    a_rows = []
    for q in questions:
        r = results.get(q["id"], {})
        row = [int(q["id"]), q["question"], q["expected"]]
        row += [(r[s]["answer"] if s in r else None) for s in systems]
        row += ["\n".join(r[s]["sources"][:6]) if s in r else None for s in systems]
        if len(systems) == 2:
            row += ["", "", ""]
        a_rows.append(row)
    widths = {h: 55 for h in a_header if h.endswith(": answer")}
    widths.update({h: 40 for h in a_header if h.endswith(": sources")})
    widths.update({"question": 36, "notes": 30})
    _sheet(wb, "Answers", a_header, a_rows, widths)

    # Details
    keys = ["result", "time_s", "wall_s", "score", "expected_found", "sources_n", "right_bank_sources_pct",
            "has_figure", "states_date", "support_pct", "saved_copies", "detail"]
    d_rows = []
    for q in questions:
        for s in systems:
            if s in results.get(q["id"], {}):
                d_rows.append([int(q["id"]), q["question"], s] + [results[q["id"]][s].get(k) for k in keys])
    _sheet(wb, "Details", ["#", "question", "system"] + keys, d_rows, {"question": 36, "detail": 40})

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=pathlib.Path, default=HERE / "eval_questions_6_banks.csv")
    parser.add_argument("--targets", type=pathlib.Path, default=HERE / "eval_targets.json")
    parser.add_argument("--only", nargs="+", help="names from eval_targets.json to run")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--pause", type=float, default=5.0, help="seconds between questions (default 5)")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "reports")
    args = parser.parse_args()

    targets = {k: v for k, v in json.loads(args.targets.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    systems = [s for s in targets if not args.only or s in args.only]
    for s in systems:
        if targets[s]["type"] == "http-json" and "FILL-ME" in targets[s].get("path", ""):
            sys.exit(f'Fill in the "path" for "{s}" in {args.targets} first (see "_help" there), '
                     f'or run without it:  --only "Live Navigation"')
    with args.questions.open(encoding="utf-8-sig", newline="") as handle:
        questions = list(csv.DictReader(handle))[: args.limit or None]

    report = args.out / f"compare_{datetime.now():%Y-%m-%d_%H%M}.xlsx"
    results: dict[str, dict[str, dict]] = {}
    print(f"{len(questions)} question(s) x {len(systems)} system(s): {', '.join(systems)}\n")
    for index, q in enumerate(questions):
        order = systems if index % 2 == 0 else list(reversed(systems))  # alternate who goes first
        expected = [e.strip() for e in (q.get("expected") or "").split(";") if e.strip()]
        domains = [d.strip().lower() for d in (q.get("bank_domains") or "").split(";") if d.strip()]
        for s in order:
            if index or s != order[0]:
                time.sleep(args.pause)
            row = ASKERS[targets[s]["type"]](targets[s], q["question"])
            row.update(score(row, expected, domains))
            results.setdefault(q["id"], {})[s] = row
            print(f"{q['id']:>2}. {s:16} {row['result']:9} {row['time_s']!s:>6}s  score {row['score']:>3}  {q['question'][:55]}")
        save(report, systems, questions, results)  # after every question
    print(f"\nExcel: {report}\nOpen the Answers sheet and fill in YOUR verdict for each answer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
