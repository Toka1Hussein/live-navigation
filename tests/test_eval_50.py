"""The 50-question evaluation: coverage, bank routing, and how answers are scored. Offline."""

from __future__ import annotations

import importlib.util
import pathlib
from collections import Counter

import pytest

pytest.importorskip("openpyxl")

from agent.banks import BANKS, banks_in
from agent.llm import _as_llm_error, _retry_after

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
_spec = importlib.util.spec_from_file_location("eval_50", SCRIPTS / "eval_50.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

TEMPLATES = ev.load_templates(SCRIPTS / "eval_50_questions.csv")
RUNS = ev.build_runs(TEMPLATES, None)
ALL = ev.build_runs(TEMPLATES, list(BANKS))


def test_50_different_questions_cover_every_bank_and_topic():
    assert len(RUNS) == 50
    assert len({r["question"] for r in RUNS}) == 50
    assert {r["banks"][0] for r in RUNS} == {b.name for b in BANKS} and len(BANKS) == 37
    assert Counter(r["category"] for r in RUNS) == {
        "Exchange rates": 8, "Loans": 8, "Cards": 8, "Accounts": 7,
        "Certificates": 7, "Deposits": 7, "Corporate": 5}


def test_every_question_reaches_exactly_its_bank():
    wrong = [r["question"] for r in RUNS + ALL if [b.name for b in banks_in(r["question"])] != r["banks"]]
    assert wrong == []


def test_onebank_is_found_and_ordinary_words_are_not():
    assert [b.name for b in banks_in("إيه حسابات onebank؟")] == ["onebank"]
    assert banks_in("Which one bank has the best rate?") == []


def test_figures_match_across_spellings():
    assert ev.figures("19,000.50 و ١٩٠٠٠٫٥") == {"19000.5"}
    assert ev.figures("1. Loan 21.50%\nhttps://x.eg/2026 on 14.12.2026") == {"21.5"}


def test_website_score_uses_figures_and_right_site():
    cib = [ev.BY_NAME["CIB"]]
    score, _ = ev.website_score("19% and 25%", ["https://www.cibeg.com/a"], cib, 1.0, "rate 19 %", 1)
    assert score == 50
    score, _ = ev.website_score("19%", ["https://other.com/a"], cib, 1.0, "19%", 1)
    assert score == 0


def test_rule_relevance():
    cib = [ev.BY_NAME["CIB"]]
    assert ev.rule_relevance("USD buy 54.27, sell 54.37", "fx", cib)[0] == 100
    assert ev.rule_relevance("- Cash loan\n- Car loan", "types+percent", cib)[0] == 50


def test_unanswered_has_no_accuracy_and_counts_as_zero_overall():
    status = {"state": "done", "answer": {"answer": "x", "resolved_count": 0, "sub_goals_total": 1}}
    row = ev.evaluate(RUNS[0], status, 3.0, recheck=0)
    assert row["result"] == "not found" and row["accuracy"] is None
    numbers = dict(zip(ev.STAT_HEADER, ev.stats([row, {**row, "result": "answered", "accuracy": 80}])))
    assert numbers["accuracy_% (answered)"] == 80 and numbers["accuracy_% (unanswered = 0)"] == 40


class GroqError(Exception):
    status_code = 429


def test_groq_wait_is_read_from_its_message():
    assert _retry_after(GroqError("Please try again in 21.63s. Need more")) == pytest.approx(22.13)
    assert _retry_after(GroqError("Please try again in 1m5.2s.")) == pytest.approx(65.7)
    assert _retry_after(GroqError("Please try again in 450ms.")) == pytest.approx(0.95)
    assert _retry_after(GroqError("Please try again later")) is None


def test_groq_daily_limit_is_not_retried():
    error = _as_llm_error(GroqError("Rate limit reached on tokens per day (TPD). try again in 9m3s"), "Groq")
    assert not error.retryable and "for the day" in str(error)


def test_answer_from_another_banks_site_scores_zero():
    run = next(r for r in RUNS if r["banks"] == ["National Bank of Egypt"])
    status = {"state": "done", "answer": {
        "answer": "الفائدة 21.5%", "resolved_count": 1, "sub_goals_total": 1, "claims_total": 1,
        "claims_supported": 1, "source_urls": ["https://www.alexbank.com/x"]}}
    assert ev.evaluate(run, status, 1.0, recheck=0)["accuracy"] == 0
