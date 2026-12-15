"""Pages that load late or stay empty, and links whose text names no destination. Offline."""

from __future__ import annotations

import pytest

from browsing import config
from browsing.extract_links import extract_links
from browsing.fetcher import EMPTY_PAGE_ERROR, Fetcher, browser_headless, is_empty_page

EMPTY = '<html><head><meta name="robots" content="noindex,nofollow"></head><body><script>x()</script></body></html>'
REAL = "<html><body><p>" + "Loan details. " * 40 + '</p><a href="/loans">Loans</a></body></html>'


class Response:
    status_code, headers, is_redirect = 200, {"Content-Type": "text/html"}, False

    def __init__(self, url, body):
        self.url, self.content = url, body.encode()

    def iter_content(self, chunk_size=0):
        yield self.content

    def close(self):
        pass


class Session:
    def __init__(self, body):
        self.headers, self.body = {}, body

    def get(self, url, **_):
        return Response(url, self.body)


def fetcher(body, rendered, monkeypatch):
    f = Fetcher(session=Session(body), respect_robots=False, delay_range=(0, 0), allowed_domain="bank.test")
    monkeypatch.setattr(f, "_render_with_fallbacks", lambda url, **_: rendered)
    return f


def test_page_that_stays_empty_is_a_failure_not_an_answer(monkeypatch):
    page = fetcher(EMPTY, (None, EMPTY_PAGE_ERROR, "requests"), monkeypatch).fetch("https://www.bank.test/")
    assert not page["ok"]
    assert page["error"] == EMPTY_PAGE_ERROR


def test_page_the_browser_opens_is_used(monkeypatch):
    page = fetcher(EMPTY, (REAL, None, "playwright"), monkeypatch).fetch("https://www.bank.test/")
    assert page["ok"] and page["render_mode"] == "playwright"


def test_is_empty_page():
    # NBE, 2026-12-15: stuck in <head>, a title but no body.
    assert is_empty_page("<html><head><title>National Bank of Egypt</title><script src=a.js></script></head></html>")
    assert is_empty_page(EMPTY)
    assert not is_empty_page(REAL)
    assert not is_empty_page('<html><body><a href="/x"><img src="i.png"></a></body></html>')


def test_waits_through_a_reload_until_content_arrives():
    class Reloading(Exception):
        pass

    class Page:
        url, steps = "https://www.bank.test/", [EMPTY, Reloading(), EMPTY, REAL, REAL]

        def wait_for_timeout(self, _ms):
            pass

        def content(self):
            step = self.steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return step

    assert Fetcher._wait_while_empty(Page(), lambda _url: True, Reloading) == REAL


@pytest.mark.parametrize("value,expected", [("true", True), ("", True), ("false", False), ("0", False)])
def test_headless_switch(monkeypatch, value, expected):
    monkeypatch.setenv("BM_BROWSER_HEADLESS", value)
    assert browser_headless() is expected


def labels(html):
    links = extract_links(html, "https://www.bank.test/", language=config.LANGUAGE_ANY, allowed_domain="bank.test")
    return [link["label"] for link in links]


def test_generic_link_takes_its_own_cards_heading():
    html = """<div><div class=c><h4>Personal Loans</h4><a href="/a">More</a></div>
              <div class=c><h4>قرض السيارة</h4><a href="/b">المزيد</a></div></div>"""
    assert labels(html) == ["Personal Loans", "قرض السيارة"]


def test_click_here_takes_its_sentence_and_ambiguous_more_is_left_alone():
    assert labels('<li>For loan fees <a href="/a">click here</a></li>') == ["For loan fees click here"]
    assert labels('<div><h2>Title</h2><li>For loan fees <a href="/a">click here</a></li></div>') == ["For loan fees click here"]
    assert labels('<div><h3>One</h3><h3>Two</h3><a href="/a">More</a></div>') != ["One"]
