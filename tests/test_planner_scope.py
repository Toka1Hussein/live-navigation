"""The planner keeps simple lookups simple and knows what the CBE is."""

from __future__ import annotations

import json

import pytest

from agent.banks import banks_in
from agent.llm import FakeLLMClient
from agent.planner import describe_site, is_simple_lookup, plan_with_model

THREE_GOALS = json.dumps({
    "sub_goals": [
        {"question": "What is the current nominal interest rate and fee schedule for the CBE product?", "why": "a"},
        {"question": "What is the latest inflation rate (CPI change) for the last 12 months?", "why": "b"},
        {"question": "What is the inflation-adjusted real return of the CBE product?", "why": "c"},
    ],
    "reasoning": "over-planned",
})


def plan_for(task):
    from person_b.api import plan_task

    return plan_task(task)


@pytest.mark.parametrize("task, simple", [
    ("inflation rate at cbe", True),
    ("اسعار عملات بنك qnb", True),
    ("USD exchange rate at CIB", True),
    ("compare CIB and NBE exchange rates", False),
    ("which credit card is best for travel?", False),
    ("What credit cards does Banque Misr offer?", False),
])
def test_simple_lookup_detection(task, simple):
    assert is_simple_lookup(task) is simple


def test_a_simple_lookup_is_capped_at_one_sub_goal():
    # The exact over-plan seen live for "inflation rate at cbe".
    llm = FakeLLMClient([THREE_GOALS])
    plan = plan_for("inflation rate at cbe")
    draft = plan_with_model("inflation rate at cbe", plan, llm, site=banks_in("cbe")[0])

    assert draft.used
    assert len(plan.sub_goals) == 1
    assert "At most 1." in llm.prompts[0]


def test_the_prompt_says_the_cbe_is_a_central_bank():
    llm = FakeLLMClient([THREE_GOALS])
    plan_with_model("inflation rate at cbe", plan_for("inflation rate at cbe"), llm,
                    site=banks_in("cbe")[0])
    prompt = llm.prompts[0]
    assert "central bank and regulator" in prompt
    assert "Never invent a product" in prompt


def test_a_commercial_bank_is_described_as_a_bank():
    assert "a bank." in describe_site(banks_in("CIB")[0])
    assert describe_site(None) == ""


def test_an_open_request_keeps_its_normal_cap():
    llm = FakeLLMClient([THREE_GOALS])
    plan = plan_for("which credit card is best for travel?")
    plan_with_model("which credit card is best for travel?", plan, llm, site=banks_in("CIB")[0])
    assert len(plan.sub_goals) == 3
