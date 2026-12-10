import json

import pytest
from fastapi.testclient import TestClient

from agent.banks import BANKS, banks_in
from agent.exchange_rates import read_banque_misr_rates
from agent.llm import FakeLLMClient
from api.app import create_app
from api.runner import TaskRegistry
from browsing.fetcher import Fetcher
from browsing.extract_links import canonical_key, normalize_url
from conftest import FakeSession, html_response


def test_bank_aliases_match_all_six_in_query_order():
    assert banks_in("قارن CIB وQNB وبنك الأهلي المصري وبنك مصر والمصرف العربي الدولي وAAIB") == list(BANKS[:6])


def test_site_scope_preserves_client_routes():
    seed = "https://www.nbe.com.eg/NBE/E/"
    route = normalize_url("#/EN/ExchangeRates", seed, allowed_domain="nbe.com.eg")
    assert route == seed + "#/EN/ExchangeRates"
    assert canonical_key(route) != canonical_key(seed)
    assert normalize_url("https://www.cibeg.com/", seed, allowed_domain="nbe.com.eg") is None


def test_comparison_uses_each_banks_fetched_content(monkeypatch):
    from person_b import api

    monkeypatch.setattr(api, "validate", lambda *args, **kwargs: {
        "status": "unresolved", "resolved": False, "extracted": {},
    })
    cib, _, nbe, misr, *_ = BANKS
    def rate_page(bank, buy, sell):
        return html_response(bank.homepage, f"""
            <main><h1>{bank.name} USD exchange rates</h1><h2>Rates Against EGP</h2>
            <table><tr><th>Currency</th><th>Buy</th><th>Sell</th></tr>
            <tr><td>USD</td><td>{buy}</td><td>{sell}</td></tr></table></main>
        """)

    session = FakeSession({
        cib.homepage: rate_page(cib, "51.135", "51.235"),
        misr.homepage: rate_page(misr, "51.245", "51.345"),
    })

    def extract(prompt, **kwargs):
        buy, sell = ("51.135", "51.235") if "CIB USD exchange rates" in prompt else ("51.245", "51.345")
        return json.dumps({"present": True, "note": "", "facts": [
            {"label": "USD/EGP buy", "value": buy},
            {"label": "USD/EGP sell", "value": sell},
            {"label": "hallucinated rate", "value": "999.999"},
        ]})

    registry = TaskRegistry(
        llm_factory=lambda: FakeLLMClient(extract),
        fetcher_factory=lambda limiter: Fetcher(
            session, allow_playwright=False, respect_robots=False, delay_range=(0, 0)
        ),
    )
    try:
        with TestClient(create_app(registry=registry)) as client:
            response = client.post("/api/tasks", json={
                "task": "Compare the USD exchange rate at CIB, NBE and Banque Misr"
            })
            assert response.status_code == 202
            url = f"/api/tasks/{response.json()['task_id']}"
            with client.stream("GET", url + "/stream") as stream:
                event_names = [line.removeprefix("event: ") for line in stream.iter_lines()
                               if line.startswith("event: ")]
            result = client.get(url).json()
    finally:
        registry.shutdown()

    assert session.calls == [cib.homepage, nbe.homepage, misr.homepage]
    answer = result["answer"]
    assert answer["resolved_count"] == 2
    assert answer["claims_supported"] == 4
    assert "999.999" not in answer["answer"]
    assert answer["source_urls"] == [cib.homepage, misr.homepage]
    assert "| CIB |" in answer["answer"] and "51.135" in answer["answer"]
    assert "| Banque Misr |" in answer["answer"] and "51.245" in answer["answer"]
    assert "| National Bank of Egypt | — | Could not verify |" in answer["answer"]
    assert event_names.count("plan") == 1
    assert event_names.count("hop") == 3
    assert event_names.count("sub_goal_finished") == 3
    assert event_names.count("answer") == 1


def test_banque_misr_currency_rows_keep_cash_and_transfer_separate():
    text = """
07-12-2026 14:00:00
All Rates Are In Egyptian Pounds
Currency | Notes | Transfer
Buy | Sell | Buy | Sell
US Dollar | 51.10 | 51.20 | 51.30 | 51.40
EURO | 58.10 | 58.20 | 58.30 | 58.40
""".strip()
    extracted = read_banque_misr_rates("USD/EGP cash buy and sell rates", text)
    assert [(fact.label, fact.value) for fact in extracted.facts] == [
        ("USD/EGP Cash (Notes) buy", "51.10"),
        ("USD/EGP Cash (Notes) sell", "51.20"),
        ("Published update time", "07-12-2026 14:00:00"),
    ]

def test_extracted_certificate_names_survive_synthesis_and_attribution():
    from agent.extraction import Extraction, Fact
    from person_b.api import finalize, synthesize, validate_answer

    url = "https://www.aib.com.eg/ar/aib-certificates"
    names = [
        "شهادة الأفراد ذات العائد المتغير بالجنيه المصري",
        "شهادة الأفراد ذات العائد الدوري بالدولار الأمريكي",
    ]
    extracted = Extraction(facts=[Fact(label=name, value=name) for name in names])
    draft = synthesize("List AIB certificate types", validated_results=[{
        "bank": "Arab International Bank",
        "source_url": url,
        "extracted": {"tables": [extracted.as_table("أنواع الشهادات")]},
    }])
    verification = validate_answer(
        draft["claims"], [{"url": url, "text": "\n".join(names)}], strict=True,
    )
    answer = finalize(draft, verification)
    assert answer["source_urls"] == [url]
    assert answer["metadata"]["claims_supported"] == 2
    assert all(name in answer["answer"] for name in names)

def test_deposits_continue_past_generic_nbe_homepage_and_use_product_source():
    from agent.loop import ResearchLoop
    from conftest import choose_by

    home = "https://www.nbe.com.eg/"
    product = "https://www.nbe.com.eg/NBE/E/#/EN/LocalDeposits"
    session = FakeSession({
        home: html_response(home, f"""
            <h1>Home</h1><a href="{product}">Local Deposits</a>
            <table><tr><td>Overseas service fee</td><td>USD 20</td></tr></table>
        """),
        product: html_response(product, "<main><h1>Local Deposits</h1><p>Minimum EGP 5,000</p></main>"),
    })
    select = choose_by("LocalDeposits")

    def complete(prompt):
        if "Minimum EGP 5,000" in prompt:
            return json.dumps({"present": True, "note": "", "facts": [
                {"label": "Minimum for local deposits", "value": "EGP 5,000"},
            ]})
        return select(prompt)

    result = ResearchLoop(
        FakeLLMClient(complete), planning=False, compose=False,
        fetcher=Fetcher(session, respect_robots=False, allow_playwright=False, delay_range=(0, 0)),
    ).run("ودايع محليه ببنك الاهلى")

    assert session.calls == [home, product]
    assert result.source_urls == [product]
    assert "EGP 5,000" in result.answer
    assert "USD 20" not in result.answer


def test_cib_deposits_follow_the_link_discovered_on_the_site():
    from agent.loop import ResearchLoop
    from conftest import choose_by

    cib = BANKS[0]
    # A synthetic path proves the router does not rely on the site's current URL.
    product = cib.homepage + "personal/term-deposits/new-route"
    session = FakeSession({
        cib.homepage: html_response(cib.homepage, f'<a href="{product}">Time Deposits</a>'),
        product: html_response(product, "<h1>Time Deposit</h1><p>Minimum EGP 5,000</p>"),
    })
    extraction = json.dumps({"present": True, "note": "", "facts": [
        {"label": "Time deposit minimum", "value": "EGP 5,000"},
    ]})
    choose = choose_by("new-route")
    result = ResearchLoop(
        FakeLLMClient(lambda prompt: extraction if "Minimum EGP 5,000" in prompt else choose(prompt)),
        planning=False, compose=False,
        fetcher=Fetcher(session, respect_robots=False, allow_playwright=False, delay_range=(0, 0)),
    ).run("انواع الودائع المتاحة من CIB")

    assert session.calls == [cib.homepage, product]
    assert result.source_urls == [product]
    assert result.claims_supported == 1


def test_al_ahly_spelling_and_full_qnb_name_are_distinct():
    assert [bank.domain for bank in banks_in("سعر صرف بنك الاهلى")] == ["nbe.com.eg"]
    assert [bank.domain for bank in banks_in("سعر صرف الأهلي")] == ["nbe.com.eg"]
    assert [bank.domain for bank in banks_in("سعر صرف البنك الأهلي القطري")] == ["qnb.com.eg"]


def test_api_does_not_fetch_a_default_bank_for_an_unrecognized_bank():
    from agent.loop import ResearchLoop

    session = FakeSession()
    result = ResearchLoop(
        FakeLLMClient([]), language="ar", planning=False, compose=False,
        fetcher=Fetcher(session, respect_robots=False, allow_playwright=False, delay_range=(0, 0)),
    ).run("سعر صرف بنك غير مدعوم", routing_query="سعر صرف بنك غير مدعوم")

    assert not session.calls
    assert not result.source_urls
    assert "اسم البنك" in result.answer

@pytest.mark.parametrize("converter_has_rates", [False, True])
def test_comparison_distinguishes_checked_and_verified_converter(converter_has_rates):
    from agent.loop import ResearchLoop
    from conftest import choose_by

    cib, qnb, *_ = BANKS
    converter = cib.homepage + "en/currency-converter"
    rates = qnb.homepage + "enexchangerates.html"
    converter_html = "<h1>CIB Currency Converter</h1><p>From / To</p>"
    if converter_has_rates:
        converter_html += """
            <h2>Cash Rates Against EGP</h2>
            <table><tr><th>Code</th><th>Buy</th><th>Sell</th></tr>
            <tr><td>USD</td><td>51.335</td><td>51.435</td></tr></table>
        """
    session = FakeSession({
        qnb.homepage: html_response(qnb.homepage, f'<a href="{rates}">Exchange rates</a>'),
        rates: html_response(rates, """
            <h2>Transfer Rates Against EGP</h2>
            <table><tr><th>Code</th><th>Buy Rate</th><th>Sell Rate</th></tr>
            <tr><td>USD</td><td>51.135</td><td>51.235</td></tr>
            <tr><td>JPY</td><td>1.102</td><td>1.201</td></tr></table>
            <h2>Cash Rates Against USD</h2>
            <table><tr><th>Code</th><th>Buy Rate</th><th>Sell Rate</th></tr>
            <tr><td>EUR</td><td>0.98</td><td>1.013</td></tr></table>
        """),
        cib.homepage: html_response(cib.homepage, f'<a href="{converter}">Currency converter</a>'),
        converter: html_response(converter, converter_html),
    })

    result = ResearchLoop(
        FakeLLMClient(choose_by("enexchangerates", "currency-converter")),
        fetcher=Fetcher(session, respect_robots=False, allow_playwright=False, delay_range=(0, 0)),
        planning=False, compose=False, language="ar",
    ).run("قارن أسعار الصرف في QNB و CIB")

    assert result.source_urls == ([rates, converter] if converter_has_rates else [rates])
    assert result.checked_urls == ([] if converter_has_rates else [converter])
    assert "| البنك | زوج العملات | نوع السعر | شراء | بيع |" in result.answer
    assert "| QNB Egypt | USD/EGP | تحويل | 51.135 | 51.235 |" in result.answer
    if converter_has_rates:
        assert "| CIB | USD/EGP | نقدي | 51.335 | 51.435 |" in result.answer
    else:
        assert "| CIB | — | تعذّر التحقق | — | — |" in result.answer
    assert "JPY" not in result.answer
    assert "1.013" not in result.answer

def test_loan_plan_rejects_topic_drift_and_follows_discovered_loan_link(monkeypatch):
    from agent import config
    from agent.loop import ResearchLoop
    from conftest import choose_by

    monkeypatch.setattr(config, "LLM_PLANNING", True)
    home = "https://www.banquemisr.com/?sc_lang=ar-EG"
    history = "https://www.banquemisr.com/history"
    loans = "https://www.banquemisr.com/personal/consumer-loans"
    session = FakeSession({
        home: html_response(home, f'<a href="{history}">تاريخ البنك</a><a href="{loans}">قروض الأفراد</a>'),
        loans: html_response(loans, "<h1>قروض الأفراد</h1><p>مثال اختبار لعائد قرض الأفراد 15.25%</p>"),
    })
    choose = choose_by("consumer-loans")

    def complete(prompt):
        if "Break this into the sub-goals" in prompt:
            return json.dumps({"sub_goals": [{"question": "What are the international travel fees?", "why": ""}],
                               "reasoning": "Use the previous travel topic."})
        if "15.25%" in prompt:
            return json.dumps({"present": True, "note": "", "facts": [
                {"label": "عائد قرض الأفراد", "value": "15.25%"},
            ]})
        assert "تاريخ البنك" not in prompt
        return choose(prompt)

    task = "فوائد قروض في بنك مصر"
    result = ResearchLoop(
        FakeLLMClient(complete), planning=True, compose=False, language="ar",
        fetcher=Fetcher(session, respect_robots=False, allow_playwright=False, delay_range=(0, 0)),
    ).run(task, routing_query=task)

    assert session.calls == [home, loans]
    assert result.plan_source == "keyword"
    assert result.source_urls == [loans]
    assert "15.25%" in result.answer

def test_loan_rate_request_cannot_resolve_on_homepage_loan_news_or_a_loan_amount():
    from agent.loop import ResearchLoop
    from conftest import choose_by

    home = "https://www.banquemisr.com/?sc_lang=ar-EG"
    loan = "https://www.banquemisr.com/personal/consumer-loans"
    session = FakeSession({
        home: html_response(home, f'<h2>Loans in the news</h2><p>EGP 1.2 billion</p><a href="{loan}">Consumer loans</a>'),
        loan: html_response(loan, "<h1>Consumer loans</h1><p>Maximum loan amount EGP 300,000</p>"),
    })
    choose = choose_by("consumer-loans")

    def complete(prompt):
        if "Maximum loan amount" in prompt:
            return json.dumps({"present": True, "note": "", "facts": [
                {"label": "Loan amount", "value": "EGP 300,000"},
            ]})
        assert "EGP 1.2 billion" not in prompt
        return choose(prompt)

    task = "فوائد قروض في بنك مصر"
    result = ResearchLoop(
        FakeLLMClient(complete), planning=False, compose=False, language="ar",
        fetcher=Fetcher(session, respect_robots=False, allow_playwright=False, delay_range=(0, 0)),
    ).run(task, routing_query=task)

    assert session.calls == [home, loan]
    assert result.resolved_count == 0
    assert not result.source_urls
    assert "300,000" not in result.answer

def test_loan_rate_evidence_stays_with_its_label_and_product_column():
    from agent.loan_rates import read_loan_rates

    extraction = read_loan_rates(
        "Loan product | Interest rate | Discount\n"
        "--- | --- | ---\n"
        "Personal loan | 16.25% | 8%\n"
        "Savings deposit | 12% | 0%\n"
        "Maximum financing 80%\n"
        "Interest rate: 5% discount on fees\n"
        "Auto loan interest rate is 18%\n"
    )
    assert [(fact.label, fact.value) for fact in extraction.facts] == [
        ("Personal loan — interest rate", "16.25%"),
        ("Auto loan interest rate is", "18%"),
    ]


def test_site_terms_separate_loan_interest_from_nearby_percentage():
    from agent.loan_rates import read_loan_rates

    assert not read_loan_rates("Interest rate is available on request. Financing up to 80%.").used
    assert not read_loan_rates("Deposit product | Interest rate\nSavings deposit | 10%").used

def test_fallback_exchange_quote_needs_the_requested_side_on_the_same_line():
    from agent.exchange_rates import supports_quote_in_text

    source = "USD/EGP Cash sell: 51.25\nEUR/EGP Cash buy: 51.25\nUSD/EGP Cash buy: 51.15"
    assert supports_quote_in_text(source, ("USD", "EGP", "Cash", "buy", "51.15"))
    assert not supports_quote_in_text(source, ("USD", "EGP", "Cash", "buy", "51.25"))

def test_loan_products_are_reported_when_rates_cannot_be_verified():
    from agent.loop import ResearchLoop
    from conftest import choose_by

    home = "https://www.aib.com.eg/"
    loans = home + "personal-loans"
    session = FakeSession({
        home: html_response(home, f'<a href="{loans}">Personal loans</a>'),
        loans: html_response(loans, "<h1>Personal loans</h1><h2>Personal Auto Loan</h2>"),
    })
    choose = choose_by("personal-loans", "personal-loans")

    def complete(prompt):
        if "This sub-goal is only the product list" in prompt:
            return json.dumps({"present":True,"note":"","facts":[
                {"label":"Personal Auto Loan","value":"Personal Auto Loan"},
            ]})
        return choose(prompt)

    task = "What loan products are available at AIB and what are their interest rates?"
    result = ResearchLoop(
        FakeLLMClient(complete), planning=True, compose=False, language="en",
        fetcher=Fetcher(session, allow_browser=False, respect_robots=False, delay_range=(0, 0)),
    ).run(task, routing_query=task)

    assert [outcome.status for outcome in result.outcomes] == ["resolved", "not_available"]
    assert "Personal Auto Loan" in result.answer
    assert result.source_urls == [loans]
    assert any("interest rates" in gap for gap in result.not_found)

def test_provided_bank_page_answers_without_requesting_the_bank():
    browser_requests = FakeSession()
    registry = TaskRegistry(
        llm_factory=lambda: FakeLLMClient(['{"sub_goals":[],"reasoning":""}']),
        fetcher_factory=lambda limiter: Fetcher(
            browser_requests, allow_browser=False, respect_robots=False, delay_range=(0, 0)
        ),
    )
    page_url = "https://www.qnb.com.eg/personal/loan-products"
    try:
        with TestClient(create_app(registry=registry)) as client:
            task = "What are the loan interest rates at QNB?"
            wrong = client.post("/api/tasks", json={"task": task, "provided_page": {
                "url": "https://www.cibeg.com/personal/loan-products", "text":"Loan interest rate: 15.25%",
            }})
            assert wrong.status_code == 422
            response = client.post("/api/tasks", json={"task":task,"provided_page":{
                "url":page_url, "text":"Loan interest rate: 15.25%",
            }})
            assert response.status_code == 202
            status_path = "/api/tasks/" + response.json()["task_id"]
            with client.stream("GET", status_path + "/stream") as stream:
                assert "event: done" in list(stream.iter_lines())
            result = client.get(status_path).json()
    finally:
        registry.shutdown()

    assert not browser_requests.calls
    assert result["hops"][0]["label"] == "Page supplied by user"
    assert result["answer"]["provided_page_url"] == page_url
    assert result["answer"]["source_urls"] == [page_url]
    assert "15.25%" in result["answer"]["answer"]

def test_research_follows_a_product_link_discovered_by_opening_navigation(monkeypatch):
    from agent.loop import ResearchLoop
    from browsing.extract_links import extract_links
    from conftest import choose_by

    home = "https://www.aib.com.eg/"
    rate_page = home + "retail/consumer-loans"
    session = FakeSession({
        home: html_response(home, "<nav>Browse products</nav>"),
        rate_page: html_response(rate_page, "<h1>Personal loans</h1><p>Interest rate: 15.25%</p>"),
    })
    fetcher = Fetcher(session, respect_robots=False, allow_browser=False, delay_range=(0, 0))

    def discover(url):
        assert url == home
        return extract_links(f'<a href="{rate_page}">Personal loans</a>', url, allowed_domain="aib.com.eg")

    monkeypatch.setattr(fetcher, "discover_menu_links", discover)
    task = "What are the loan interest rates at AIB?"
    result = ResearchLoop(
        FakeLLMClient(choose_by("consumer-loans")), fetcher=fetcher, planning=False, compose=False,
    ).run(task, routing_query=task)

    assert session.calls == [home, rate_page]
    assert "Navigation menu exposed" in result.trail[0].reasoning
    assert result.source_urls == [rate_page]
    assert "15.25%" in result.answer
