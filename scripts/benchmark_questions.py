"""Ask the running app a list of questions and time each one into an Excel file.

Start the app first, in another terminal, from the project root:

    python -m uvicorn api.app:app --host 127.0.0.1 --port 8002

Then, from the project root:

    python scripts/benchmark_questions.py                       # the 20 questions in scripts/benchmark_questions.txt
    python scripts/benchmark_questions.py --limit 3             # first 3 only (a quick try)
    python scripts/benchmark_questions.py --questions my.txt    # your own list, one question per line
    python scripts/benchmark_questions.py --pause 15            # longer pause between questions

What it measures, per question
    total_s        the server's own total for the run (planning, every sub-goal, the answer)
    wall_s         from sending the question to getting the final result, as the user waits
    sections       each sub-goal (the "Plan" lines in the UI) with its time
    steps          each page visit (the "How it got there" lines) with its time
    other_s        total_s minus the sub-goals: planning and writing the answer

Output
    reports/benchmark_<date>_<time>.xlsx with three sheets:
      Summary   one row per question, with averages at the bottom
      Sections  one row per sub-goal
      Steps     one row per page visit
    The file is saved after every question, so a stopped run keeps what it has.

Each question runs in its own new conversation, one at a time, with a pause in
between so neither the bank sites nor the model quota see a burst. 20 questions
can use up to ~240 model calls; a free model quota may run out part-way, and
those questions show up as "error" with the reason.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = ROOT / "scripts" / "benchmark_questions.txt"

try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
except ImportError:  # pragma: no cover - message for the user
    sys.exit("This script writes Excel files and needs openpyxl:  pip install openpyxl")


# --------------------------------------------------------------------------
# Talking to the running app
# --------------------------------------------------------------------------
def _call(method: str, url: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def check_server(base: str) -> None:
    try:
        health = _call("GET", f"{base}/api/health", timeout=5)
    except (urllib.error.URLError, OSError) as exc:
        sys.exit(f"The app is not running at {base} ({exc}).\n"
                 "Start it first:  python -m uvicorn api.app:app --host 127.0.0.1 --port 8002")
    print(f"App is up: {json.dumps(health, ensure_ascii=False)[:160]}")


def ask(base: str, question: str, max_wait_s: float) -> tuple[dict, float]:
    """Send one question in a fresh session; wait for the final state."""
    session_id = _call("POST", f"{base}/api/sessions")["session_id"]
    started = time.monotonic()
    accepted = _call("POST", f"{base}/api/tasks", {"task": question, "session_id": session_id})
    task_url = f"{base}/api/tasks/{accepted['task_id']}"
    status: dict = {}
    while time.monotonic() - started < max_wait_s:
        time.sleep(0.5)
        status = _call("GET", task_url)
        if status.get("state") in ("done", "error"):
            break
    else:
        status = {**status, "state": "timeout"}
    return status, time.monotonic() - started


# --------------------------------------------------------------------------
# Turning one run into rows
# --------------------------------------------------------------------------
def outcome_of(status: dict) -> tuple[str, str]:
    """A short result word for the Summary sheet, and the detail behind it."""
    state = status.get("state")
    if state == "timeout":
        return "timeout", "no final result within the wait limit"
    if state == "error":
        error = status.get("error") or {}
        return ("blocked" if error.get("kind") == "blocked" else "error"), error.get("message", "")
    answer = status.get("answer") or (status.get("result") or {}).get("answer") or {}
    resolved, total = answer.get("resolved_count", 0), answer.get("sub_goals_total", 0)
    reasons = " | ".join(sg.get("reason", "") for sg in status.get("sub_goals") or [] if sg.get("reason"))
    if "blocked" in reasons.lower():
        return "blocked", reasons
    if total and resolved == total:
        return "answered", ""
    if resolved:
        return "partial", reasons
    return "not found", reasons


def rows_for(number: int, question: str, status: dict, wall_s: float):
    result = status.get("result") or {}
    answer = status.get("answer") or result.get("answer") or {}
    sub_goals = status.get("sub_goals") or []
    hops = status.get("hops") or []
    total_s = (result.get("timing") or {}).get("total_s")
    sections_s = sum(float(sg.get("elapsed_s") or 0) for sg in sub_goals)
    outcome, detail = outcome_of(status)

    summary = {
        "#": number,
        "question": question,
        "result": outcome,
        "total_s": round(total_s, 1) if isinstance(total_s, (int, float)) else None,
        "wall_s": round(wall_s, 1),
        "sections": len(sub_goals),
        "sections_s": round(sections_s, 1),
        "other_s (plan + answer)": round(total_s - sections_s, 1) if isinstance(total_s, (int, float)) else None,
        "steps": len(hops),
        "pages": result.get("pages_fetched"),
        "slowest_step_s": round(max((h.get("elapsed_ms") or 0) for h in hops) / 1000, 1) if hops else None,
        "answer_source": answer.get("answer_source"),
        "sources": len(answer.get("source_urls") or []),
        "answer (start)": (answer.get("answer") or "")[:300],
        "detail": detail[:500],
    }
    sections = [
        {
            "#": number,
            "question": question,
            "section": sg.get("question", ""),
            "status": sg.get("status", ""),
            "time_s": round(float(sg.get("elapsed_s") or 0), 1),
            "steps": sg.get("hops_used"),
            "pages": sg.get("pages_fetched"),
            "reason": (sg.get("reason") or "")[:300],
        }
        for sg in sub_goals
    ]
    steps = [
        {
            "#": number,
            "question": question,
            "section": h.get("sub_goal", ""),
            "hop": h.get("hop"),
            "label": h.get("label") or ("Starting page" if h.get("hop") == 0 else ""),
            "url": h.get("url", ""),
            "http": h.get("status"),
            "links": h.get("links_found"),
            "time_s": round((h.get("elapsed_ms") or 0) / 1000, 1),
        }
        for h in hops
    ]
    return summary, sections, steps


# --------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
HEADER_FONT = Font(bold=True, color="FFFFFF")
RESULT_FILLS = {
    "answered": "C6EFCE", "partial": "FFEB9C", "not found": "F8CBAD",
    "blocked": "F4B084", "error": "FF9999", "timeout": "FF9999",
}
WIDTHS = {"question": 48, "section": 48, "answer (start)": 60, "detail": 50,
          "reason": 50, "url": 60, "label": 28}


def _sheet(workbook, title: str, rows: list[dict], columns: list[str]) -> None:
    sheet = workbook.create_sheet(title)
    sheet.append(columns)
    for cell in sheet[1]:
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for row in rows:
        sheet.append([row.get(c) for c in columns])
    for index, name in enumerate(columns, 1):
        sheet.column_dimensions[get_column_letter(index)].width = WIDTHS.get(name, max(10, len(name) + 2))
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=columns[cell.column - 1] in WIDTHS)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions


def save(path: pathlib.Path, summaries: list[dict], sections: list[dict], steps: list[dict]) -> None:
    workbook = Workbook()
    workbook.remove(workbook.active)
    columns = list(summaries[0]) if summaries else ["#"]
    _sheet(workbook, "Summary", summaries, columns)
    summary = workbook["Summary"]

    # Colour the result column, then add averages under the numbers.
    result_col = columns.index("result") + 1
    for row in range(2, len(summaries) + 2):
        cell = summary.cell(row=row, column=result_col)
        if cell.value in RESULT_FILLS:
            cell.fill = PatternFill("solid", fgColor=RESULT_FILLS[cell.value])
    if summaries:
        last = len(summaries) + 1
        avg_row, max_row = last + 2, last + 3
        summary.cell(row=avg_row, column=2, value="Average").font = Font(bold=True)
        summary.cell(row=max_row, column=2, value="Slowest").font = Font(bold=True)
        for name in ("total_s", "wall_s", "sections_s", "other_s (plan + answer)", "steps", "pages", "slowest_step_s"):
            col = get_column_letter(columns.index(name) + 1)
            summary[f"{col}{avg_row}"] = f"=IFERROR(ROUND(AVERAGE({col}2:{col}{last}),1),\"\")"
            summary[f"{col}{max_row}"] = f"=IFERROR(MAX({col}2:{col}{last}),\"\")"
        counts_row = max_row + 2
        summary.cell(row=counts_row, column=2, value="Results").font = Font(bold=True)
        res = get_column_letter(result_col)
        for offset, word in enumerate(RESULT_FILLS):
            summary.cell(row=counts_row + 1 + offset, column=2, value=word)
            summary.cell(row=counts_row + 1 + offset, column=3,
                         value=f'=COUNTIF({res}2:{res}{last},"{word}")')

    _sheet(workbook, "Sections", sections,
           ["#", "question", "section", "status", "time_s", "steps", "pages", "reason"])
    _sheet(workbook, "Steps", steps,
           ["#", "question", "section", "hop", "label", "url", "http", "links", "time_s"])
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


# --------------------------------------------------------------------------
def load_questions(path: pathlib.Path) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=pathlib.Path, default=DEFAULT_QUESTIONS,
                        help="text file, one question per line (default: scripts/benchmark_questions.txt)")
    parser.add_argument("--base", default="http://127.0.0.1:8002", help="where the app is running")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--pause", type=float, default=5.0, help="seconds between questions (default 5)")
    parser.add_argument("--max-wait", type=float, default=600.0, help="seconds to wait for one answer (default 600)")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "reports", help="folder for the Excel file")
    args = parser.parse_args()

    questions = load_questions(args.questions)[: args.limit or None]
    if not questions:
        print(f"No questions in {args.questions}")
        return 2
    base = args.base.rstrip("/")
    check_server(base)

    report = args.out / f"benchmark_{datetime.now():%Y-%m-%d_%H%M}.xlsx"
    summaries: list[dict] = []
    sections: list[dict] = []
    steps: list[dict] = []
    print(f"Asking {len(questions)} question(s), {args.pause:.0f}s apart.\n")

    for number, question in enumerate(questions, 1):
        if number > 1:
            time.sleep(args.pause)
        try:
            status, wall_s = ask(base, question, args.max_wait)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            status, wall_s = {"state": "error", "error": {"kind": "internal", "message": str(exc)}}, 0.0
        summary, section_rows, step_rows = rows_for(number, question, status, wall_s)
        summaries.append(summary)
        sections.extend(section_rows)
        steps.extend(step_rows)
        save(report, summaries, sections, steps)  # after every question
        total = summary["total_s"] if summary["total_s"] is not None else summary["wall_s"]
        print(f"{number:>2}. {summary['result']:9} {total:>6}s  {summary['steps']:>2} steps  {question[:70]}")

    times = [s["total_s"] for s in summaries if s["total_s"] is not None]
    if times:
        print(f"\nAverage {sum(times) / len(times):.1f}s, slowest {max(times):.1f}s, "
              f"fastest {min(times):.1f}s per question.")
    print(f"Excel: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
