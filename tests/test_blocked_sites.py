"""Pages refused by a site's bot protection (fixes 1a, 1b, 1c)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from browsing.fetcher import Fetcher, block_reason, is_blocked_result
from tests.conftest import FakeResponse, FakeSession

PAGE = "https://www.banquemisr.com/Home/Pages/Fees"

REAL_PAGE = (
    "<html><body><h1>Fees</h1><p>" + ("Card fees and charges. " * 40) + "</p>"
    + "".join(f'<a href="/Home/Pages/P{i}">Page {i}</a>' for i in range(10))
    + "</body></html>"
)
# QNB Egypt's block page, as a real browser sees it.
QNB_BLOCK = (
    "<html><body><table><tr><td><strong>Application Error</strong>"
    "<p>Please contact QNB Customer Service at +974 44407777</p>"
    "<p>Your EVENT ID is: <strong>7699173854669454246</strong></p>"
    "</td></tr></table></body></html>"
)
CAPTCHA = "<html><body><h2>Please verify you are human</h2><div id=c></div></body></html>"


def fetcher_for(status: int, body: str, *, browser: bool = True):
    session = FakeSession({PAGE: FakeResponse(PAGE, status, body.encode(), "text/html; charset=utf-8")})
    return Fetcher(
        session=session, respect_robots=False, delay_range=(0.0, 0.0),
        allow_playwright=browser, allowed_domain="banquemisr.com",
    )


def render_returning(html: str | None, error: str | None = None):
    calls = []

    def render(url, menu_links=None):
        calls.append(url)
        return html, error

    return render, calls


# --- 1a: refused pages get one real-browser load ----------------------------
def test_403_is_opened_in_a_real_browser(monkeypatch):
    fetcher = fetcher_for(403, "<html><body>Forbidden</body></html>")
    render, calls = render_returning(REAL_PAGE)
    monkeypatch.setattr(fetcher, "_render_with_playwright", render)

    page = fetcher.fetch(PAGE)

    assert calls == [PAGE]
    assert page["ok"] is True
    assert page["render_mode"] == "playwright"
    assert "Card fees" in page["text"]
    assert fetcher.stats["unblocked_by_browser"] == 1


def test_waf_page_with_200_is_opened_in_a_real_browser(monkeypatch):
    fetcher = fetcher_for(200, "<html><body>The requested URL was rejected. Your support ID is: 1</body></html>")
    render, calls = render_returning(REAL_PAGE)
    monkeypatch.setattr(fetcher, "_render_with_playwright", render)

    page = fetcher.fetch(PAGE)

    assert calls == [PAGE]
    assert page["ok"] is True and "Card fees" in page["text"]


def test_qnb_block_page_is_reported_as_blocked_not_content(monkeypatch):
    fetcher = fetcher_for(200, QNB_BLOCK)
    render, _ = render_returning(QNB_BLOCK)
    monkeypatch.setattr(fetcher, "_render_with_playwright", render)

    page = fetcher.fetch(PAGE)

    assert page["ok"] is False
    assert is_blocked_result(page)
    assert page["text"] is None  # the block page never reaches the answer


def test_captcha_is_reported_and_not_attempted(monkeypatch):
    fetcher = fetcher_for(403, "<html><body>Forbidden</body></html>")
    render, calls = render_returning(CAPTCHA)
    monkeypatch.setattr(fetcher, "_render_with_playwright", render)

    page = fetcher.fetch(PAGE)

    assert calls == [PAGE]  # one ordinary load, nothing more
    assert is_blocked_result(page)
    assert "CAPTCHA (not attempted)" in page["error"]


def test_browser_refused_too_is_blocked(monkeypatch):
    fetcher = fetcher_for(403, "<html><body>Forbidden</body></html>")
    render, _ = render_returning(None, "browser returned HTTP 403")
    monkeypatch.setattr(fetcher, "_render_with_playwright", render)

    page = fetcher.fetch(PAGE)

    assert is_blocked_result(page)
    assert "browser returned HTTP 403" in page["error"]


def test_plain_403_without_browser_keeps_old_behaviour():
    page = fetcher_for(403, "<html><body>Forbidden</body></html>", browser=False).fetch(PAGE)
    assert page["ok"] is False
    assert page["error"] == "HTTP 403"
    assert not is_blocked_result(page)


def test_normal_page_does_not_touch_the_browser(monkeypatch):
    fetcher = fetcher_for(200, REAL_PAGE)
    monkeypatch.setattr(fetcher, "_render_with_playwright",
                        lambda *a, **k: pytest.fail("browser should not run"))
    assert fetcher.fetch(PAGE)["ok"] is True


def test_recaptcha_widget_on_a_normal_page_is_not_a_block():
    # Many bank pages carry a reCAPTCHA on their contact forms.
    text = "Contact us. I'm not a robot " + "content " * 200
    assert block_reason(text, link_count=60) is None


def test_navigator_stops_the_run_on_the_qnb_block_page():
    from agent.llm import FakeLLMClient
    from agent.navigator import Navigator
    from tests.test_navigator import reply

    home = "https://www.banquemisr.com/"
    fetcher = Fetcher(session=FakeSession({home: FakeResponse(home, content=QNB_BLOCK.encode())}),
                      respect_robots=False, delay_range=(0.0, 0.0), allow_playwright=False,
                      allowed_domain="banquemisr.com")
    result = Navigator(FakeLLMClient([reply(0)]), fetcher=fetcher,
                       allowed_domain="banquemisr.com").navigate("goal")
    assert result.status == "blocked"
    assert result.page is None


# --- 1b / 1c: Playwright mocks ----------------------------------------------
def fake_playwright(monkeypatch, browser):
    runtime = MagicMock()
    runtime.__enter__.return_value.chromium.launch.return_value = browser
    monkeypatch.setenv("BM_PLAYWRIGHT_CHANNEL", "chrome")
    monkeypatch.setitem(sys.modules, "playwright.sync_api", SimpleNamespace(
        sync_playwright=lambda: runtime, TimeoutError=TimeoutError, Error=RuntimeError,
    ))
    return runtime.__enter__.return_value.chromium.launch


def make_page(goto_side_effect=None):
    page = MagicMock(url=PAGE)
    page.content.return_value = REAL_PAGE
    if goto_side_effect is not None:
        page.goto.side_effect = goto_side_effect
    else:
        page.goto.return_value.status = 200
    return page


def browser_with_pages(*pages):
    browser = MagicMock()
    browser.is_connected.return_value = True
    contexts = []
    for page in pages:
        context = MagicMock()
        context.new_page.return_value = page
        contexts.append(context)
    browser.new_context.side_effect = contexts
    return browser, contexts


def test_retry_after_timeout_reuses_the_same_open_browser(monkeypatch):
    ok = MagicMock(status=200)
    first, second = make_page(goto_side_effect=TimeoutError("slow")), make_page(goto_side_effect=[ok])
    browser, contexts = browser_with_pages(first, second)
    launch = fake_playwright(monkeypatch, browser)

    html, error = fetcher_for(200, REAL_PAGE)._render_with_playwright(PAGE)

    assert error is None and html == REAL_PAGE
    assert launch.call_count == 1                 # no relaunch on timeout
    assert browser.new_context.call_count == 2    # second attempt really ran
    assert all(c.close.called for c in contexts)  # each attempt's context closed
    browser.close.assert_called_once()            # browser closed once, at the end


def test_crashed_browser_is_relaunched_with_the_same_channel(monkeypatch):
    first = make_page(goto_side_effect=RuntimeError("Target crashed"))
    browser, _ = browser_with_pages(first)
    browser.is_connected.return_value = False
    second_browser, _ = browser_with_pages(make_page())
    launch = fake_playwright(monkeypatch, browser)
    launch.side_effect = [browser, second_browser]

    html, error = fetcher_for(200, REAL_PAGE)._render_with_playwright(PAGE)

    assert error is None and html == REAL_PAGE
    assert [c.kwargs.get("channel") for c in launch.call_args_list] == ["chrome", "chrome"]


def _post(url="https://www.banquemisr.com/NBEeChannelManager/CallMW.aspx"):
    route = MagicMock()
    route.request.is_navigation_request.return_value = False
    route.request.method = "POST"
    route.request.url = url
    return route


def test_site_posts_are_allowed_during_load_and_blocked_while_exploring_menus(monkeypatch):
    seen = {}

    def goto(url, **kwargs):
        # Runs while the page is loading, before any menu exploration.
        handler = page.route.call_args.args[1]
        seen["during_load"] = _post()
        handler(seen["during_load"])
        seen["handler"] = handler
        return MagicMock(status=200)

    page = make_page(goto_side_effect=goto)
    browser, _ = browser_with_pages(page)
    fake_playwright(monkeypatch, browser)
    fetcher_for(200, REAL_PAGE)._render_with_playwright(PAGE, menu_links=[])

    seen["during_load"].continue_.assert_called_once()   # NBE's CallMW POST goes through
    seen["during_load"].abort.assert_not_called()
    after = _post()
    seen["handler"](after)                                 # menu exploration has started
    after.abort.assert_called_once()


def test_xhr_is_no_longer_replaced_inside_the_page(monkeypatch):
    page = make_page()
    browser, _ = browser_with_pages(page)
    fake_playwright(monkeypatch, browser)
    fetcher_for(200, REAL_PAGE)._render_with_playwright(PAGE)

    for call in page.evaluate.call_args_list:
        assert "XMLHttpRequest" not in str(call.args[0])
    events = [c.args[0] for c in page.on.call_args_list]
    assert {"request", "requestfinished", "requestfailed"} <= set(events)


# --- request got no HTTP answer at all (FABMISR timeout, ABK reset) ----------
class _RaisingSession(FakeSession):
    def get(self, url, **kwargs):
        import requests
        raise requests.ConnectionError("Connection aborted: reset by peer")


def _unreachable_fetcher(browser=True):
    return Fetcher(session=_RaisingSession({}), respect_robots=False, delay_range=(0.0, 0.0),
                   allow_playwright=browser, allowed_domain="banquemisr.com", max_retries=0)


def test_connection_failure_is_tried_once_in_a_browser(monkeypatch):
    fetcher = _unreachable_fetcher()
    render, calls = render_returning(REAL_PAGE)
    monkeypatch.setattr(fetcher, "_render_with_playwright", render)

    page = fetcher.fetch(PAGE)

    assert calls == [PAGE]
    assert page["ok"] is True and page["render_mode"] == "playwright"
    assert fetcher.stats["browser_after_request_failure"] == 1


def test_site_down_for_the_browser_too_stays_a_plain_failure(monkeypatch):
    fetcher = _unreachable_fetcher()
    render, _ = render_returning(None, "net::ERR_CONNECTION_RESET")
    monkeypatch.setattr(fetcher, "_render_with_playwright", render)

    page = fetcher.fetch(PAGE)

    assert page["ok"] is False and not is_blocked_result(page)
    assert "browser: net::ERR_CONNECTION_RESET" in page["error"]


def test_connection_failure_without_browser_is_unchanged():
    page = _unreachable_fetcher(browser=False).fetch(PAGE)
    assert page["ok"] is False and "browser" not in page["error"]
