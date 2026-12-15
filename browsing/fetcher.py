"""
Page retrieval for the Banque Misr agent.

What it does
    Fetches one URL and returns everything the rest of the agent needs to reason
    about it: the raw HTML (kept verbatim for downstream table extraction), a
    cleaned readable text rendering, and enough metadata to log and audit the
    step. Handles HTML and PDF, escalates to a headless browser only when a
    page looks under-rendered, and never raises on a bad fetch.

Inputs
    ``fetch_page(url, session=None)`` -- an absolute URL on the allowed domain.
    ``Fetcher(...)`` -- optional injected ``requests.Session``, robots policy,
    rate limiter and render policy.

Outputs
    A ``PageDict``::

        {"url", "requested_url", "status", "ok", "content_type",
         "raw_html", "text", "fetched_at", "render_mode", "error"}

    ``robots_allowed(url)`` -> bool.
    ``html_to_text(raw_html)`` -> readable text with table structure preserved.

Why it is needed
    ``fetch_page`` is the only way the agent perceives anything. Every claim in
    a final answer has to trace back to a page pulled through here during the
    current run, so this module is also where the audit trail starts -- one
    structured log line per fetch, carrying the canonical key so dedupe
    behaviour can be debugged after the fact.

Caching policy (deliberate, and load-bearing for the project's premise)
    The cache is an in-memory dict on a ``Fetcher`` instance, keyed by
    canonical URL. It exists so that revisiting a page *within one task* does
    not re-fetch it. It is never written to disk and never shared between
    tasks: every new task constructs a new ``Fetcher`` and therefore starts
    from the live site with an empty cache. There is no pre-built index here
    and there must not be one.

Concurrency
    All mutable state (cache, robots cache, politeness clock, counters) lives
    on the instance, so two tasks running at once share nothing. One caveat:
    two instances also do not share a politeness clock, so N concurrent tasks
    hit the host at N times the intended rate. Pass a single shared
    :class:`RateLimiter` to every ``Fetcher`` if that matters.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import random
import re
import ssl
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, TypedDict
from urllib.parse import unquote, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4.element import Comment, NavigableString, Tag

from browsing import config
from browsing.extract_links import (
    canonical_key,
    extract_links,
    is_pdf_hint,
    link_language,
    make_soup,
    normalize_url,
)
from browsing.rtl import (
    fix_table_row,
    looks_visual_order,
    normalize_presentation_forms,
    protect_ligatures,
    restore_logical_order,
)

logger = logging.getLogger(__name__)

ContentKind = Literal["html", "pdf", "other"]
RenderMode = Literal["requests", "playwright", "selenium", "browser_use", "provided"]


@dataclass
class FetchTiming:
    """Where the wall-clock of one fetch went.

    Kept apart because they have different causes and different fixes: a
    politeness wait is our own pacing, a retry wait is the site failing,
    request time is the site being slow, and the last three are work this code
    does after the bytes arrive -- which on a large PDF dominates everything
    else.
    """

    wait_s: float = 0.0
    retry_wait_s: float = 0.0
    request_s: float = 0.0
    pdf_text_s: float = 0.0
    html_parse_s: float = 0.0
    link_extract_s: float = 0.0

    @property
    def total_s(self) -> float:
        return (
            self.wait_s + self.retry_wait_s + self.request_s
            + self.pdf_text_s + self.html_parse_s + self.link_extract_s
        )


class PageDict(TypedDict):
    """One fetched page. Always returned -- failures come back as ok=False."""

    url: str
    requested_url: str
    status: int
    ok: bool
    content_type: ContentKind
    raw_html: str | None
    text: str | None
    fetched_at: str
    render_mode: RenderMode
    error: str | None
    # Per-page text for PDFs, set so chunks keep the true page number:
    # ``[(page_num, text), ...]``. Absent (None) for HTML and unreadable PDFs.
    _pdf_pages: list[tuple[int, str]] | None


# --------------------------------------------------------------------------
# Text rendering
# --------------------------------------------------------------------------
_INVISIBLE = str.maketrans(config.INVISIBLE_TRANSLATION)


def _clean_inline(value: str) -> str:
    return re.sub(r"[^\S\n]+", " ", (value or "").translate(_INVISIBLE)).strip()


def _render_rows(rows: list[list[str | None]]) -> str:
    """Render table rows as delimited lines.

    Cells are joined with " | " and rows with newlines. Without this a fee
    table collapses into one unbroken run of numbers and labels, and neither
    the LLM nor a human can tell which figure belongs to which row -- which is
    exactly the content the agent is most often asked to report.
    """
    lines: list[str] = []
    for row in rows:
        cells = [_clean_inline(cell or "") for cell in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _render_table(table: Tag) -> str:
    rows: list[list[str | None]] = []
    header_width = 0
    for index, row in enumerate(table.find_all("tr")):
        cells = row.find_all(["th", "td"])
        rows.append([cell.get_text(" ", strip=True) for cell in cells])
        if index == 0 and cells and all(cell.name == "th" for cell in cells):
            header_width = len(cells)

    body = _render_rows(rows)
    if not body:
        return ""
    if header_width:
        # A separator line after a header row keeps the header visibly attached
        # to its columns once the text is flattened into a prompt.
        first, _, rest = body.partition("\n")
        body = "\n".join([first, " | ".join(["---"] * header_width), rest]).rstrip("\n")
    return "\n" + body + "\n"


def html_to_text(raw_html: str) -> str:
    """Convert HTML to readable plain text, preserving table structure.

    Scripts, styles, noscript blocks and comments are removed; tables are
    rendered row-per-line with pipe-delimited cells; whitespace is collapsed
    without merging separate text nodes into one line.
    """
    if not raw_html:
        return ""

    soup = make_soup(raw_html)
    for tag in soup(["script", "style", "noscript", "template", "svg"]):
        tag.decompose()
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    # Reversed document order renders innermost tables first, so an outer
    # table picks up its nested table's already-formatted text.
    for table in reversed(soup.find_all("table")):
        table.replace_with(NavigableString(_render_table(table)))

    for br in soup.find_all("br"):
        br.replace_with(NavigableString("\n"))

    lines = []
    for line in soup.get_text("\n").splitlines():
        cleaned = _clean_inline(line)
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def _decode(content: bytes, content_type_header: str) -> str:
    """Decode response bytes without trusting requests' ISO-8859-1 default.

    ``requests`` falls back to ISO-8859-1 for text/* responses that omit a
    charset, which mojibakes this site's UTF-8 content (Arabic text and
    typographic punctuation both come through wrong). Header charset, then the
    document's own meta charset, then UTF-8.
    """
    for candidate in _charset_candidates(content, content_type_header):
        try:
            return content.decode(candidate, errors="replace")
        except (LookupError, UnicodeDecodeError):
            continue
    return content.decode("utf-8", errors="replace")


def _charset_candidates(content: bytes, content_type_header: str) -> list[str]:
    candidates = []
    match = re.search(r"charset=[\"']?([\w:.-]+)", content_type_header or "", re.I)
    if match:
        candidates.append(match.group(1))
    head = content[:4096].decode("ascii", errors="replace")
    match = re.search(r"charset=[\"']?([\w:.-]+)", head, re.I)
    if match:
        candidates.append(match.group(1))
    candidates.append("utf-8")
    return candidates


# --------------------------------------------------------------------------
# PDF text
# --------------------------------------------------------------------------
def _page_count(content: bytes) -> int | None:
    """Pages in a PDF, or None if it cannot be read cheaply.

    Costs ~45ms on a 7MB document -- only the cross-reference table is parsed --
    which is worth paying to pick the right extractor for the size.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        return len(PdfReader(io.BytesIO(content)).pages)
    except Exception:
        return None


def _pdfplumber_text(content: bytes, *, extract_tables: bool) -> tuple[str | None, str | None]:
    """High-fidelity extraction: keeps the column structure of tables."""
    try:
        import pdfplumber
    except ImportError:
        return None, "pdfplumber not installed"

    try:
        pages_text: list[str] = []
        pages_tables: list[list[list[str | None]]] = []
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                # Must run before any text is built: tables read the same chars.
                protect_ligatures(page.chars)
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages_text.append(page_text)
                if not extract_tables:
                    continue
                pages_tables.extend(page.extract_tables() or [])

        # Arabic PDFs hand back visual order (reversed letters, mirrored
        # columns). Decide once for the whole document, then repair.
        flat = normalize_presentation_forms("\n".join(pages_text))
        visual = looks_visual_order(flat)
        if visual:
            logger.info("pdf text looks like visual-order Arabic -- restoring logical order")
        parts: list[str] = [restore_logical_order(flat, visual=visual)] if flat else []
        for table in pages_tables:
            rows = [
                fix_table_row([normalize_presentation_forms(c or "") for c in row], visual)
                for row in table
            ]
            # Deliberately overlaps extract_text(): the flat pass loses
            # column alignment, so the delimited copy is what makes a
            # fee row readable downstream.
            rendered = _render_rows(rows)
            if rendered:
                parts.append("[table]\n" + rendered)
        text = "\n".join(parts).strip()
        if text:
            return text, None
        return None, "pdfplumber extracted no text (scanned or image-only PDF?)"
    except Exception as exc:  # pdfplumber raises a wide variety of errors
        return None, f"pdfplumber failed: {exc}"


def _pypdf_text(content: bytes) -> tuple[str | None, str | None]:
    """Fast extraction: all of the content, none of the column structure."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return None, "pypdf not installed"
    try:
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        text = restore_logical_order(text)
        return (text, None) if text else (None, "pypdf extracted no text")
    except Exception as exc:
        return None, f"pypdf failed: {exc}"


def _pypdf_pages(content: bytes) -> list[str]:
    """One text string per PDF page using the fast flat extractor."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    return [restore_logical_order(page.extract_text() or "") for page in reader.pages]


def _pdfplumber_pages(content: bytes, *, extract_tables: bool) -> list[str]:
    """One text string per PDF page using the high-fidelity extractor."""
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page in pdf.pages:
            # Must run before any text is built: tables read the same chars.
            protect_ligatures(page.chars)
            parts.append(page.extract_text() or "")

    if not parts:
        return parts
    flat = normalize_presentation_forms("\n".join(parts))
    visual = looks_visual_order(flat)
    return [restore_logical_order(t, visual=visual) for t in parts]


def pdf_pages_text(
    content: bytes,
) -> tuple[list[tuple[int, str]], str, str | None]:
    """Per-page text for a PDF plus the combined text and any error.

    Returns ``(pages, combined_text, error)`` where ``pages`` is
    ``[(page_num, text), ...]`` for pages that yielded text. Mirrors
    :func:`pdf_to_text`'s extractor selection (page-count threshold, fast path,
    fallback) so the per-page attribution and the combined text stay consistent.
    """
    pages = _page_count(content)
    use_fast = pages is not None and pages > config.PDF_FIDELITY_MAX_PAGES

    page_list: list[tuple[int, str]] = []
    chosen_error: str | None = None

    if use_fast:
        logger.info(
            "pdf has %d pages (over the %d-page fidelity limit) -- using the fast "
            "flat-text extractor; table columns will not be preserved",
            pages, config.PDF_FIDELITY_MAX_PAGES,
        )
        try:
            page_list = [(i + 1, t) for i, t in enumerate(_pypdf_pages(content)) if t]
        except Exception as exc:  # pragma: no cover - defensive
            chosen_error = f"fast pdf extraction failed: {exc}"
            logger.warning("fast pdf extraction failed (%s); falling back to pdfplumber", exc)
        if any(t for _, t in page_list):
            return page_list, "\n".join(t for _, t in page_list).strip(), None

    # Normal fidelity path.
    try:
        page_list = [(i + 1, t) for i, t in enumerate(_pdfplumber_pages(content,
                                                                           extract_tables=config.PDF_EXTRACT_TABLES)) if t]
    except Exception as exc:
        chosen_error = f"pdfplumber failed: {exc}"
    if any(t for _, t in page_list):
        return page_list, "\n".join(t for _, t in page_list).strip(), chosen_error

    # Fallback to the fast extractor.
    try:
        page_list = [(i + 1, t) for i, t in enumerate(_pypdf_pages(content)) if t]
        if any(t for _, t in page_list):
            if chosen_error:
                logger.info("pdf fallback to pypdf succeeded (%s)", chosen_error)
            return page_list, "\n".join(t for _, t in page_list).strip(), None
    except Exception:  # pragma: no cover - defensive
        pass

    return [], None, chosen_error or "no text could be extracted from any page"


def pdf_to_text(content: bytes) -> tuple[str | None, str | None]:
    """Extract text from PDF bytes. Returns ``(text, error)``.

    Which extractor runs depends on the document's size, because the right
    answer changes with it: pdfplumber keeps the table structure that makes a
    fee schedule readable, but its layout analysis dominates a long document
    (measured: 24.4s against pypdf's 6.3s on 84 pages, and the other way round
    on 7). Above :data:`config.PDF_FIDELITY_MAX_PAGES` the fast path is used --
    the full text, without column alignment -- and the choice is logged so a
    slow or flat extraction is never a mystery.
    """
    _pages, combined, error = pdf_pages_text(content)
    return (combined or None), error


# --------------------------------------------------------------------------
# Politeness
# --------------------------------------------------------------------------
class RateLimiter:
    """Per-host politeness clock, safe to share between concurrent Fetchers."""

    def __init__(self, delay_range: tuple[float, float] | None = None) -> None:
        self._delay_range = delay_range if delay_range is not None else config.DELAY_RANGE_S
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, host: str, min_delay: float = 0.0) -> float:
        """Block until this host may be hit again. Returns seconds slept."""
        low, high = self._delay_range
        delay = max(random.uniform(low, high), min_delay)
        with self._lock:
            now = time.monotonic()
            last = self._last.get(host)
            sleep_for = 0.0 if last is None else max(0.0, delay - (now - last))
            # Reserve the slot before releasing the lock so a second thread
            # queues behind this request instead of racing it.
            self._last[host] = now + sleep_for
        if sleep_for > 0:
            # Logged before sleeping so a live run shows the pause as it
            # happens, and so a politeness wait is never mistaken for a retry
            # backoff or a slow server.
            logger.info(
                "rate-limit wait host=%s slept=%.2fs (politeness delay between "
                "requests to the same host; not a retry)",
                host, sleep_for,
            )
            time.sleep(sleep_for)
        return sleep_for


# --------------------------------------------------------------------------
# Fetcher
# --------------------------------------------------------------------------
class _WindowsTrustAdapter(requests.adapters.HTTPAdapter):
    """Use Windows' trusted roots alongside the Requests CA bundle."""

    def __init__(self) -> None:
        self._ssl_context = ssl.create_default_context()
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):
        kwargs.setdefault("ssl_context", self._ssl_context)
        super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, proxy, **kwargs):
        kwargs.setdefault("ssl_context", self._ssl_context)
        return super().proxy_manager_for(proxy, **kwargs)

    def build_connection_pool_key_attributes(self, request, verify, cert=None):
        host, options = super().build_connection_pool_key_attributes(request, verify, cert)
        if verify is True:
            options["ssl_context"] = self._ssl_context
        return host, options


class Fetcher:
    """Per-run page fetcher. Construct one per task; discard it when done."""

    def __init__(
        self,
        session: requests.Session | None = None,
        *,
        allow_playwright: bool = True,
        allow_browser: bool | None = None,
        respect_robots: bool = True,
        language: str | None = None,
        allowed_domain: str | None = None,
        rate_limiter: RateLimiter | None = None,
        delay_range: tuple[float, float] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        # Browser rendering options
        browser_dom_wait_ms: int | None = None,
        browser_max_total_ms: int | None = None,
        browser_per_attempt_timeout_ms: int | None = None,
        browser_max_attempts: int | None = None,
        browser_capture_diagnostics: bool | None = None,
        browser_diagnostics_dir: str | None = None,
    ) -> None:
        self._session = session if session is not None else requests.Session()
        if session is None and sys.platform == "win32":
            self._session.mount("https://", _WindowsTrustAdapter())
        headers = getattr(self._session, "headers", None)
        if headers is not None:
            headers.setdefault("User-Agent", config.USER_AGENT)
            if config.LANGUAGE:
                headers.setdefault("Accept-Language", config.LANGUAGE)
        self._allow_browser = allow_playwright if allow_browser is None else allow_browser
        self._respect_robots = respect_robots
        # The run's language, not a process-wide constant, so two tasks in
        # different languages can share a process. None defers to the config.
        self.language = language
        self.allowed_domain = allowed_domain
        self._rate_limiter = rate_limiter or RateLimiter(delay_range)
        self._timeout = timeout if timeout is not None else config.REQUEST_TIMEOUT_S
        self._max_retries = max_retries if max_retries is not None else config.MAX_RETRIES

        # Browser rendering configuration
        self._browser_dom_wait_ms = browser_dom_wait_ms if browser_dom_wait_ms is not None else config.BROWSER_DOM_WAIT_MS
        self._browser_max_total_ms = browser_max_total_ms if browser_max_total_ms is not None else config.BROWSER_MAX_TOTAL_MS
        self._browser_per_attempt_timeout_ms = browser_per_attempt_timeout_ms if browser_per_attempt_timeout_ms is not None else config.BROWSER_PER_ATTEMPT_TIMEOUT_MS
        self._browser_max_attempts = browser_max_attempts if browser_max_attempts is not None else config.BROWSER_MAX_ATTEMPTS
        self._browser_capture_diagnostics = browser_capture_diagnostics if browser_capture_diagnostics is not None else config.BROWSER_CAPTURE_DIAGNOSTICS
        self._browser_diagnostics_dir = browser_diagnostics_dir or config.BROWSER_DIAGNOSTICS_DIR

        # Per-run state. Nothing here outlives the instance.
        self._cache: dict[str, PageDict] = {}
        self._menu_cache: dict[str, list[dict[str, Any]]] = {}
        self._failed_renders: set[str] = set()
        # Cookies the site gave our browser during this run. Reused for the
        # next page, as any browser does, so a site that checks the browser
        # once does not make every single page pay for that check again.
        self._browser_state: dict[str, Any] | None = None
        # Where the browser ended up for each page it opened. A script redirect
        # (nbe.com.eg/ -> /NBE/E/#/EN/Home) changes what relative links mean.
        self._landed: dict[str, str] = {}
        self._robots: dict[str, tuple[RobotFileParser, float]] = {}
        self._stats = {
            "fetches": 0,
            "cache_hits": 0,
            "escalations": 0,
            "escalations_helped": 0,
            "pdfs": 0,
            "errors": 0,
            "robots_blocked": 0,
            "browser_retries": 0,
            "browser_timeouts": 0,
            # Pages a site's bot protection refused (403/429 or a WAF page),
            # and how many of those a real browser then opened normally.
            "blocked": 0,
            "unblocked_by_browser": 0,
            # Pages a browser reached after the plain request got no answer.
            "browser_after_request_failure": 0,
        }
        # Seconds, so a slow run can be attributed without a stopwatch.
        self._timing = {
            "rate_limit_wait_s": 0.0,
            "retry_wait_s": 0.0,
            "request_s": 0.0,
            "robots_s": 0.0,
            "pdf_text_s": 0.0,
            "html_parse_s": 0.0,
            "link_extract_s": 0.0,
            "browser_render_s": 0.0,
        }

    # -- public ------------------------------------------------------------
    @property
    def stats(self) -> dict[str, Any]:
        """Counters for the run report (how often the browser was needed).

        ``rate_limit_wait_s`` is our own politeness pacing, ``retry_wait_s`` is
        time spent backing off after a failure, ``request_s`` is the site being
        slow, and ``pdf_text_s``/``html_parse_s``/``link_extract_s`` are this
        code's own work on the bytes. Keeping them apart is what makes a long
        run explainable.
        """
        # Millisecond resolution: rounding to hundredths reported a 6ms parse
        # as 0.0, which reads as "did not happen" rather than "was fast".
        return {**self._stats, **{k: round(v, 3) for k, v in self._timing.items()}}

    def clear_cache(self) -> None:
        self._cache.clear()
        self._menu_cache.clear()
        self._failed_renders.clear()

    def fetch(self, url: str) -> PageDict:
        """Fetch one URL. Never raises -- failures return ``ok=False``.

        The agent loop must be able to try a different link when a hop fails,
        so an exception here would cost the whole task.
        """
        started = time.perf_counter()
        normalized = normalize_url(url, url, language=self.language, allowed_domain=self.allowed_domain)
        if normalized is None:
            result = self._failure(
                url, url, 0, "url rejected by normalize_url (off-domain, asset, or wrong language)"
            )
            self._log(result, canonical_key(url) if url else "", 0, started, FetchTiming(), cache="miss")
            return result

        key = canonical_key(normalized)

        cached = self._cache.get(key)
        if cached is not None:
            self._stats["cache_hits"] += 1
            self._log(cached, key, 0, started, FetchTiming(), cache="hit")
            return dict(cached)  # copy: callers must not mutate the cache

        if self._respect_robots and not self.robots_allowed(normalized):
            self._stats["robots_blocked"] += 1
            result = self._failure(url, normalized, 0, "blocked by robots.txt")
            self._cache[key] = result
            self._log(result, key, 0, started, FetchTiming(), cache="miss")
            return dict(result)

        timing = FetchTiming()
        result, link_count = self._fetch_live(url, normalized, timing)
        self._cache[key] = result
        self._stats["fetches"] += 1
        self._timing["rate_limit_wait_s"] += timing.wait_s
        self._timing["retry_wait_s"] += timing.retry_wait_s
        self._timing["request_s"] += timing.request_s
        self._timing["pdf_text_s"] += timing.pdf_text_s
        self._timing["html_parse_s"] += timing.html_parse_s
        self._timing["link_extract_s"] += timing.link_extract_s
        if not result["ok"]:
            self._stats["errors"] += 1
        self._log(result, key, link_count, started, timing, cache="miss")
        return dict(result)

    def robots_allowed(self, url: str) -> bool:
        """Check robots.txt, fetched once per origin per run.

        Fails *open* when robots.txt cannot be fetched or is missing (a 404
        means allow-all) and *closed* on an explicit Disallow. Subdomains get
        their own robots.txt, hence the per-origin cache.
        """
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        entry = self._robots.get(origin)
        if entry is None:
            entry = self._load_robots(origin)
            self._robots[origin] = entry
        parser, _ = entry
        allowed = parser.can_fetch(config.USER_AGENT, url)
        if not allowed:
            logger.warning("robots.txt disallows %s -- not fetching", url)
        return allowed

    # -- internals ---------------------------------------------------------
    def _load_robots(self, origin: str) -> tuple[RobotFileParser, float]:
        parser = RobotFileParser()
        parser.set_url(f"{origin}/robots.txt")
        crawl_delay = 0.0
        robots_started = time.perf_counter()
        try:
            response = self._get_in_scope(f"{origin}/robots.txt", timeout=min(self._timeout, 10.0))
            if response.status_code >= 400:
                logger.info(
                    "robots.txt for %s returned HTTP %s -- treating as allow-all",
                    origin,
                    response.status_code,
                )
                parser.parse([])
            else:
                body = _decode(response.content, response.headers.get("Content-Type", ""))
                parser.parse(body.splitlines())
                logger.info("robots.txt loaded for %s", origin)
        except requests.RequestException as exc:
            logger.warning("robots.txt fetch failed for %s (%s) -- treating as allow-all", origin, exc)
            parser.parse([])

        self._timing["robots_s"] += time.perf_counter() - robots_started
        try:
            declared = parser.crawl_delay(config.USER_AGENT)
            crawl_delay = float(declared) if declared else 0.0
        except (AttributeError, TypeError, ValueError):
            crawl_delay = 0.0
        if crawl_delay:
            logger.info("robots.txt declares crawl-delay=%.1fs for %s", crawl_delay, origin)
        return parser, crawl_delay

    def _crawl_delay(self, url: str) -> float:
        parts = urlsplit(url)
        entry = self._robots.get(f"{parts.scheme}://{parts.netloc}")
        return entry[1] if entry else 0.0

    def _get_in_scope(self, url: str, **kwargs) -> requests.Response:
        for _ in range(6):
            response = self._session.get(url, allow_redirects=False, **kwargs)
            if not getattr(response, "is_redirect", False):
                return response
            target = urljoin(url, response.headers["Location"])
            response.close()
            if normalize_url(target, url, language=config.LANGUAGE_ANY,
                             allowed_domain=self.allowed_domain) is None:
                raise requests.RequestException("redirect outside bank scope")
            url = target
        raise requests.TooManyRedirects("bank redirect limit exceeded")

    def _get_with_retry(
        self, url: str, timing: FetchTiming
    ) -> tuple[requests.Response | None, str | None]:
        host = urlsplit(url).hostname or ""
        attempts = max(1, self._max_retries + 1)
        last_error: str | None = None

        for attempt in range(attempts):
            timing.wait_s += self._rate_limiter.wait(host, self._crawl_delay(url))
            retryable = False
            started = time.perf_counter()
            try:
                response = self._get_in_scope(url, timeout=self._timeout, stream=True)
            except requests.Timeout as exc:
                timing.request_s += time.perf_counter() - started
                last_error, retryable = f"timeout after {self._timeout}s: {exc}", True
            except requests.RequestException as exc:
                last_error, retryable = f"request failed: {exc}", True
            else:
                timing.request_s += time.perf_counter() - started
                status = getattr(response, "status_code", 0)
                # 403/404 are settled answers; retrying only spends page budget.
                if status in config.RETRY_STATUS and attempt < attempts - 1:
                    response.close()
                    last_error, retryable = f"HTTP {status}", True
                else:
                    return response, None

            if retryable and attempt < attempts - 1:
                backoff = config.RETRY_BACKOFF_S * (2**attempt)
                logger.warning("retrying %s in %.1fs after %s", url, backoff, last_error)
                timing.retry_wait_s += backoff
                time.sleep(backoff)

        return None, last_error

    @staticmethod
    def _read_capped(response: requests.Response) -> bytes:
        declared = response.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > config.MAX_CONTENT_BYTES:
            raise ValueError(f"response too large ({declared} bytes)")
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > config.MAX_CONTENT_BYTES:
                raise ValueError(f"response exceeded {config.MAX_CONTENT_BYTES} bytes")
            chunks.append(chunk)
        return b"".join(chunks)

    @staticmethod
    def _classify(content_type_header: str, content: bytes) -> ContentKind:
        """Content-Type first, magic bytes as the tiebreaker.

        Sitecore serves PDFs from ``/-/media/...ashx`` paths with no useful
        extension, so the URL cannot decide this. The ``%PDF-`` signature
        catches the case where the header is generic (octet-stream) too.
        """
        header = (content_type_header or "").lower()
        if content[:5] == b"%PDF-" or "application/pdf" in header:
            return "pdf"
        if "html" in header or "xhtml" in header:
            return "html"
        if not header and b"<html" in content[:2048].lower():
            return "html"
        return "other"

    def _fetch_live(
        self, requested: str, url: str, timing: FetchTiming
    ) -> tuple[PageDict, int]:
        response, error = self._get_with_retry(url, timing)
        if response is None:
            # No HTTP answer at all (timeout, connection reset, TLS error).
            # Some bank sites answer a browser but not the plain HTTP client
            # (FABMISR times out, ABK-Egypt resets the connection), so give
            # the page one browser load before calling it failed.
            return self._browser_after_request_failure(requested, url, error or "unknown fetch error")

        read_started = time.perf_counter()
        try:
            content = self._read_capped(response)
        except ValueError as exc:
            return self._failure(requested, url, response.status_code, str(exc)), 0
        except requests.RequestException as exc:
            return self._failure(requested, url, response.status_code, f"read failed: {exc}"), 0
        finally:
            timing.request_s += time.perf_counter() - read_started
            response.close()

        status = response.status_code
        final_url = normalize_url(str(response.url), url, language=config.LANGUAGE_ANY,
                                  allowed_domain=self.allowed_domain)
        if final_url is None:
            return self._failure(requested, url, status, "response outside bank scope"), 0
        if urlsplit(url).fragment:
            final_url = final_url.split("#", 1)[0] + "#" + urlsplit(url).fragment
        header = response.headers.get("Content-Type", "")
        kind = self._classify(header, content)

        if status >= 400:
            if status in config.BROWSER_RETRY_STATUS and kind != "pdf":
                # Usually a bot wall refusing the plain HTTP client, not a
                # missing page. A real browser that runs the site's own
                # JavaScript is often let through; if it is not, the page is
                # reported as blocked rather than retried again.
                return self._retry_blocked_in_browser(requested, final_url, status, f"HTTP {status}")
            return (
                self._failure(requested, final_url, status, f"HTTP {status}", content_type=kind),
                0,
            )

        if kind == "pdf":
            self._stats["pdfs"] += 1
            pdf_started = time.perf_counter()
            pdf_pages, text, pdf_error = pdf_pages_text(content)
            timing.pdf_text_s += time.perf_counter() - pdf_started
            return (
                PageDict(
                    url=final_url,
                    requested_url=requested,
                    status=status,
                    ok=text is not None,
                    content_type="pdf",
                    raw_html=None,
                    text=text,
                    fetched_at=_now(),
                    render_mode="requests",
                    error=pdf_error,
                    _pdf_pages=pdf_pages,
                ),
                0,
            )

        if kind != "html":
            return (
                PageDict(
                    url=final_url,
                    requested_url=requested,
                    status=status,
                    ok=False,
                    content_type="other",
                    raw_html=None,
                    text=None,
                    fetched_at=_now(),
                    render_mode="requests",
                    error=f"unsupported content type: {header or 'unknown'}",
                ),
                0,
            )

        raw_html = _decode(content, header)
        parse_started = time.perf_counter()
        text = html_to_text(raw_html)
        timing.html_parse_s += time.perf_counter() - parse_started
        link_started = time.perf_counter()
        links = extract_links(raw_html, final_url, language=self.language, allowed_domain=self.allowed_domain)
        timing.link_extract_s += time.perf_counter() - link_started
        block = block_reason(text, len(links))
        if block is not None:
            return self._retry_blocked_in_browser(requested, final_url, status, block)
        browser_allowed = self._allow_browser
        if browser_allowed and is_pdf_hint(final_url) and is_empty_page(raw_html):
            # CIB answers a plain request for a PDF with its empty check page.
            # Opened as a page, the browser only shows its own PDF viewer.
            document, pdf_error = self._pdf_through_browser(requested, final_url)
            if document is not None:
                return document, 0
            return self._failure(requested, final_url, status, f"PDF not available: {pdf_error}", content_type="pdf"), 0
        raw_html, text, link_count, render_mode = self._maybe_escalate(
            final_url, raw_html, text, len(links)
        )
        if render_mode != "requests":
            final_url = self._landed_url(final_url)
        if browser_allowed and not link_count and is_empty_page(raw_html):
            # Nothing to read and nowhere to go. Reporting this as ok=True made
            # a page that never loaded look like a bank with no answer.
            return (
                self._failure(requested, final_url, status, EMPTY_PAGE_ERROR, content_type="html"),
                0,
            )

        return (
            PageDict(
                url=final_url,
                requested_url=requested,
                status=status,
                ok=True,
                content_type="html",
                raw_html=raw_html,
                text=text,
                fetched_at=_now(),
                render_mode=render_mode,
                error=None,
            ),
            link_count,
        )

    # -- render escalation -------------------------------------------------
    def _browser_after_request_failure(
        self, requested: str, url: str, error: str
    ) -> tuple[PageDict, int]:
        """One browser load for a page the HTTP client could not reach at all."""
        if not self._allow_browser or url in self._failed_renders or urlsplit(url).path.lower().endswith(".pdf"):
            return self._failure(requested, url, 0, error), 0
        logger.info("plain request failed for %s (%s) -- trying once in a real browser", url, error)
        if is_pdf_hint(url):
            document, pdf_error = self._pdf_through_browser(requested, url)
            if document is not None:
                return document, 0
            return self._failure(requested, url, 0, f"{error}; browser: {pdf_error}", content_type="pdf"), 0
        self._stats["escalations"] += 1
        rendered, browser_error, render_mode = self._render_with_fallbacks(url)
        if rendered is None:
            self._failed_renders.add(url)
            return self._failure(requested, url, 0, f"{error}; browser: {browser_error}"), 0
        url = self._landed_url(url)
        text = html_to_text(rendered)
        links = extract_links(rendered, url, language=self.language, allowed_domain=self.allowed_domain)
        block = block_reason(text, len(links))
        if block is not None:
            self._stats["blocked"] += 1
            return (
                self._failure(requested, url, 0, f"{BLOCKED_ERROR_PREFIX} {error}; browser: {block}",
                              content_type="html"),
                0,
            )
        self._stats["escalations_helped"] += 1
        self._stats["browser_after_request_failure"] += 1
        logger.info("real browser reached %s after the plain request failed (links=%d text=%d)",
                    url, len(links), len(text))
        return (
            PageDict(
                url=url, requested_url=requested, status=200, ok=True, content_type="html",
                raw_html=rendered, text=text, fetched_at=_now(), render_mode=render_mode, error=None,
            ),
            len(links),
        )

    def _retry_blocked_in_browser(
        self, requested: str, url: str, status: int, reason: str
    ) -> tuple[PageDict, int]:
        """Open a page the site's protection refused once in a real browser.

        Bot walls such as F5 and Imperva/Incapsula refuse the plain HTTP client
        but let a normal browser through after it runs their JavaScript. That
        is the only thing tried here: one ordinary page load. If the browser is
        refused too, or is shown a CAPTCHA, the page comes back as blocked
        (``ok=False``, error starting with :data:`BLOCKED_ERROR_PREFIX`) so the
        navigator stops instead of hammering a site that has flagged us.
        """
        self._stats["blocked"] += 1
        detail = reason
        if self._allow_browser and is_pdf_hint(url) and url not in self._failed_renders:
            # A PDF cannot be rendered as a page; let the browser download it.
            document, pdf_error = self._pdf_through_browser(requested, url)
            if document is not None:
                self._stats["unblocked_by_browser"] += 1
                return document, 0
            detail = f"{reason}; browser: {pdf_error}"
            logger.warning("blocked by site protection: %s (%s)", url, detail)
            return (
                self._failure(requested, url, status, f"{BLOCKED_ERROR_PREFIX} {detail}", content_type="pdf"),
                0,
            )
        if self._allow_browser and url not in self._failed_renders:
            logger.info("site protection refused %s (%s) -- trying once in a real browser", url, reason)
            self._stats["escalations"] += 1
            rendered, error, render_mode = self._render_with_fallbacks(url)
            if rendered is None:
                self._failed_renders.add(url)
                detail = f"{reason}; browser: {error}"
            else:
                url = self._landed_url(url)
                text = html_to_text(rendered)
                links = extract_links(rendered, url, language=self.language, allowed_domain=self.allowed_domain)
                still_blocked = block_reason(text, len(links))
                if still_blocked is None:
                    self._stats["escalations_helped"] += 1
                    self._stats["unblocked_by_browser"] += 1
                    logger.info("real browser was let through at %s (links=%d text=%d)", url, len(links), len(text))
                    return (
                        PageDict(
                            url=url,
                            requested_url=requested,
                            status=200,
                            ok=True,
                            content_type="html",
                            raw_html=rendered,
                            text=text,
                            fetched_at=_now(),
                            render_mode=render_mode,
                            error=None,
                        ),
                        len(links),
                    )
                detail = f"{reason}; browser: {still_blocked}"
        elif not self._allow_browser:
            if reason.startswith("HTTP ") and status != 429:
                # A bare 403/401 with no second opinion from a browser may be
                # an ordinary forbidden page, so keep the old behaviour (one
                # failed link, navigation goes on) instead of stopping the run.
                return self._failure(requested, url, status, reason, content_type="html"), 0
            detail = f"{reason}; browser rendering disabled"
        logger.warning("blocked by site protection: %s (%s)", url, detail)
        return (
            self._failure(requested, url, status, f"{BLOCKED_ERROR_PREFIX} {detail}", content_type="html"),
            0,
        )

    def _maybe_escalate(
        self, url: str, raw_html: str, text: str, link_count: int
    ) -> tuple[str, str, int, RenderMode]:
        if block_reason(text, link_count) is not None:
            return raw_html, text, link_count, "requests"

        reason = escalation_reason(raw_html, text, link_count)
        if is_exchange_rate_page(url) and not has_exchange_rate_rows(text):
            reason = "exchange page without populated rates"
        elif urlsplit(url).fragment:
            reason = "client-side route"
        elif "{{" in text and "}}" in text:
            reason = "unrendered template bindings"
        if reason is None:
            return raw_html, text, link_count, "requests"

        if not self._allow_browser:
            logger.info("under-rendered page kept as-is (browser rendering disabled): %s [%s]", url, reason)
            return raw_html, text, link_count, "requests"

        # Emit browser escalation event for progress tracking
        logger.info("escalating to browser: %s [reason=%s text=%d links=%d]", url, reason, len(text), link_count)
        self._stats["escalations"] += 1

        rendered, error, render_mode = self._render_with_fallbacks(url)
        if rendered is None:
            self._failed_renders.add(url)
            logger.warning("browser escalation failed for %s: %s", url, error)
            return raw_html, text, link_count, "requests"

        new_text = html_to_text(rendered)
        new_count = len(extract_links(rendered, self._landed_url(url), language=self.language, allowed_domain=self.allowed_domain))
        bindings_resolved = reason == "unrendered template bindings" and "{{" not in new_text
        rates_rendered = reason == "exchange page without populated rates" and has_exchange_rate_rows(new_text)
        if not (bindings_resolved or rates_rendered) and len(new_text) <= len(text) and new_count <= link_count:
            # A browser render that is no better means the page really is thin,
            # or we hit a bot wall. Keeping the requests result means
            # render_mode always names what was actually returned.
            logger.info(
                "browser escalation did not help %s (text %d->%d, links %d->%d) [mode=%s]",
                url, len(text), len(new_text), link_count, new_count, render_mode,
            )
            return raw_html, text, link_count, "requests"

        self._stats["escalations_helped"] += 1
        logger.info(
            "browser escalation improved %s (text %d->%d, links %d->%d) [mode=%s]",
            url, len(text), len(new_text), link_count, new_count, render_mode,
        )
        return rendered, new_text, new_count, render_mode

    def discover_menu_links(self, url: str) -> list[dict[str, Any]]:
        """Read links exposed by public navigation controls on this page."""
        if not self._allow_browser or url in self._failed_renders:
            return []
        if url not in self._menu_cache:
            found: list[dict[str, Any]] = []
            html, error = self._render_with_playwright(url, menu_links=found)
            if html is None:
                logger.info("Menu discovery unavailable for %s: %s", url, error)
            self._menu_cache[url] = found if html is not None else []
        return self._menu_cache[url]

    def _discover_browser_menu_links(self, page: Any, start_url: str, on_error: type[Exception]) -> list[dict]:
        """Use rendered navigation semantics, independent of a bank's markup."""
        selectors = (
            "nav li, [role=navigation] li, header [aria-haspopup], "
            "nav [aria-haspopup], [role=navigation] [aria-haspopup], "
            "header [aria-expanded], nav [aria-expanded], [role=navigation] [aria-expanded], "
            "nav details > summary, header details > summary"
        )
        found = {}
        deadline = time.monotonic() + 3.0
        controls = page.locator(selectors)

        def collect():
            if page.url != start_url:
                return
            for link in extract_links(
                page.content(), start_url, language=self.language, allowed_domain=self.allowed_domain,
            ):
                found.setdefault(link["key"], link)

        collect()
        for index in range(min(12, controls.count())):
            if time.monotonic() >= deadline or page.url != start_url:
                break
            control = controls.nth(index)
            try:
                if not control.is_visible():
                    continue
                control.hover(timeout=350)
                collect()
                # Only activate a declared menu toggle or native expander.
                # Anchors, form controls and unspecified buttons are skipped.
                toggle = control.evaluate("""el => {
                    if (el.closest('form, a')) return false;
                    if (el.tagName === 'SUMMARY') return !el.parentElement.open;
                    return el.matches('button, [role=button]')
                        && el.getAttribute('aria-expanded') === 'false'
                        && Boolean(el.getAttribute('aria-controls') ||
                                   el.getAttribute('aria-haspopup') === 'menu');
                }""", timeout=250)
                if toggle and page.url == start_url:
                    control.click(timeout=350)
                    collect()
            except on_error:
                continue
        return list(found.values())

    def _discover_card_button_links(self, page: Any, start_url: str) -> list[dict]:
        """Where do the page's "Find more" buttons lead?

        Some sites (NBE's product cards) use a <button> with a click handler
        instead of a link, so there is no href to read. Each such button is
        clicked while the Navigation API records the destination and cancels
        the move, so the page stays where it is. Two kinds are tried: generic
        "more" buttons inside a card (labelled with the card's heading) and
        buttons that are menu entries in a list ("Fees And Charges"). "Apply",
        "Login" and the like are skipped, and the caller is already blocking
        page loads and POSTs.
        """
        try:
            raw = page.evaluate(_CARD_BUTTONS_JS, sorted(config.GENERIC_LINK_LABELS))
        except Exception as exc:
            logger.debug("card button discovery failed for %s: %s", start_url, exc)
            return []
        links: dict[str, dict] = {}
        for item in raw if isinstance(raw, list) else []:
            target = normalize_url(
                item["url"], start_url, language=self.language, allowed_domain=self.allowed_domain,
            )
            if target is None or canonical_key(target) == canonical_key(start_url):
                continue
            key = canonical_key(target)
            links.setdefault(key, {
                "label": item["label"], "url": target, "key": key, "source": "body",
                "is_pdf": is_pdf_hint(target), "language": link_language(target, item["label"]),
            })
        if links:
            logger.info("found %d destinations behind buttons on %s", len(links), start_url)
        return list(links.values())

    def _landed_url(self, url: str) -> str:
        """The address the browser ended on when it opened ``url``."""
        landed = self._landed.get(url)
        if not landed:
            return url
        return normalize_url(
            landed, url, language=config.LANGUAGE_ANY, allowed_domain=self.allowed_domain,
        ) or url

    def _pdf_through_browser(self, requested: str, url: str) -> tuple[PageDict | None, str | None]:
        """A PDF page read from a browser download, or ``(None, why not)``."""
        self._stats["escalations"] += 1
        content, error = self._download_pdf_with_browser(url)
        if content is None:
            self._failed_renders.add(url)
            return None, error
        self._stats["escalations_helped"] += 1
        self._stats["pdfs"] += 1
        pdf_pages, text, text_error = pdf_pages_text(content)
        return PageDict(
            url=url, requested_url=requested, status=200, ok=bool(text), content_type="pdf",
            raw_html=None, text=text, fetched_at=_now(), render_mode="playwright",
            error=None if text else text_error, _pdf_pages=pdf_pages,
        ), None

    def _download_pdf_with_browser(self, url: str) -> tuple[bytes | None, str | None]:
        """Download one PDF from inside the site, as a visitor's browser would.

        Opens a page of the site, then has that page request the file. When the
        run already has the site's cookies, the tiny robots.txt is enough; if
        that does not work, or there are none yet, the front page is opened.
        Anything that is not a PDF is reported as a refusal.
        """
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return None, "playwright is not installed; install requirements-browser.txt"
        parts = urlsplit(url)
        channel = (os.environ.get("BM_PLAYWRIGHT_CHANNEL") or "auto").strip().lower() or "auto"
        channels = ("chrome", "msedge", None) if channel == "auto" else (None if channel == "chromium" else channel,)
        logger.info("downloading PDF through the browser: %s", url)
        try:
            with sync_playwright() as driver:
                browser, launch_error = None, None
                for candidate in channels:
                    try:
                        browser = driver.chromium.launch(
                            headless=browser_headless(), **({"channel": candidate} if candidate else {}),
                        )
                        break
                    except Exception as exc:
                        launch_error = exc
                if browser is None:
                    return None, f"browser did not start: {launch_error}"
                try:
                    context = browser.new_context(
                        service_workers="block",
                        **({"storage_state": self._browser_state} if self._browser_state else {}),
                    )
                    context.route("**/*", lambda route: (
                        route.abort() if is_skippable_resource(route.request) else route.continue_()
                    ))
                    error = "the site did not return a PDF"
                    for start in (("robots.txt", "") if self._browser_state else ("",)):
                        page = context.new_page()
                        try:
                            page.goto(f"{parts.scheme}://{parts.netloc}/{start}", wait_until="commit",
                                      timeout=self._browser_per_attempt_timeout_ms)
                            if not start:
                                self._wait_while_empty(page, lambda _url: True, Exception)
                            if (urlsplit(page.url).hostname or "") != parts.hostname:
                                error = "the site redirected to another host"
                                continue
                            encoded = page.evaluate(_DOWNLOAD_JS, [url, config.MAX_CONTENT_BYTES])
                        except Exception as exc:
                            error = f"playwright error: {str(exc).splitlines()[0][:200]}"
                            continue
                        content = base64.b64decode(encoded or "")
                        if content[:5] == b"%PDF-":
                            self._browser_state = context.storage_state()
                            return content, None
                    return None, error
                finally:
                    browser.close()
        except Exception as exc:
            return None, f"playwright error: {str(exc).splitlines()[0][:200]}"

    @staticmethod
    def _wait_while_empty(page: Any, in_scope_fn, on_error: type[Exception]) -> str | None:
        """Keep waiting while the page has no text and no links; None if it stays so.

        Read from outside the page, so it survives the reload that follows a
        site's JavaScript check.
        """
        step_ms = 500
        for _ in range(max(1, config.BROWSER_EMPTY_PAGE_EXTRA_MS // step_ms)):
            page.wait_for_timeout(step_ms)
            try:
                if is_empty_page(page.content()):
                    continue
                page.wait_for_timeout(1500)  # content has started; let it finish
                html = page.content()
            except on_error:  # in the middle of a reload
                continue
            if not in_scope_fn(page.url):
                return None
            if not is_empty_page(html):
                return html
        return None

    def _render_with_playwright(
        self, url: str, *, menu_links: list[dict[str, Any]] | None = None,
    ) -> tuple[str | None, str | None]:
        """Render a page with Playwright with retries, adaptive readiness, and diagnostics."""
        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import TimeoutError as PlaywrightTimeout, sync_playwright
        except ImportError:
            self._allow_browser = False
            return None, "playwright is not installed; install requirements-browser.txt"

        def in_scope(target: str) -> bool:
            return normalize_url(
                target, url, language=config.LANGUAGE_ANY, allowed_domain=self.allowed_domain,
            ) is not None

        if not in_scope(url):
            return None, "browser URL outside bank scope"

        # Prepare diagnostics directory
        diag_dir = None
        if self._browser_capture_diagnostics:
            try:
                import pathlib
                diag_dir = pathlib.Path(self._browser_diagnostics_dir)
                diag_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                diag_dir = None

        try:
            channel = (os.environ.get("BM_PLAYWRIGHT_CHANNEL") or "auto").strip().lower() or "auto"
            channels = ("chrome", "msedge", None) if channel == "auto" else (channel,)
            with sync_playwright() as driver:
                for candidate in channels:
                    launch_options = {"channel": candidate} if candidate else {}
                    try:
                        browser = driver.chromium.launch(
                            headless=browser_headless(), timeout=int(self._browser_per_attempt_timeout_ms), **launch_options,
                        )
                        break
                    except PlaywrightError as exc:
                        if len(channels) == 1:
                            raise
                        logger.debug("Playwright startup failed for %s: %s", candidate or "Chromium", exc)
                else:
                    return None, "Playwright could not start Chrome, Edge, or bundled Chromium."

                def relaunch_if_closed(current):
                    """Start a browser again only if the old one is gone, same channel."""
                    try:
                        if current.is_connected():
                            return current
                    except Exception:
                        pass
                    try:
                        current.close()
                    except Exception:
                        pass
                    return driver.chromium.launch(
                        headless=browser_headless(), timeout=int(self._browser_per_attempt_timeout_ms), **launch_options,
                    )

                try:
                    # Total time budget for all attempts
                    total_started = time.monotonic()
                    last_error: str | None = None

                    for attempt in range(self._browser_max_attempts):
                        attempt_started = time.monotonic()
                        # Check total time budget
                        elapsed_total_ms = (time.monotonic() - total_started) * 1000
                        if elapsed_total_ms >= self._browser_max_total_ms:
                            return None, f"browser total time budget exceeded ({self._browser_max_total_ms}ms)"

                        remaining_budget_ms = self._browser_max_total_ms - elapsed_total_ms
                        attempt_timeout_ms = min(self._browser_per_attempt_timeout_ms, int(remaining_budget_ms))

                        context = None
                        try:
                            context = browser.new_context(
                                accept_downloads=False,
                                service_workers="block",
                                viewport={"width": 1280, "height": 720},
                                **({"storage_state": self._browser_state} if self._browser_state else {}),
                            )
                            page = context.new_page()

                            # Diagnostics collection
                            console_logs: list[str] = []
                            failed_requests: list[dict[str, Any]] = []
                            page_errors: list[str] = []

                            def on_console(msg):
                                if msg.type in ("error", "warning", "log"):
                                    console_logs.append(f"[{msg.type}] {msg.text}")

                            def on_request_failed(request):
                                if is_skippable_resource(request):
                                    return  # we skipped it ourselves
                                failed_requests.append({
                                    "url": request.url,
                                    "resource_type": request.resource_type,
                                    "failure": str(request.failure) if request.failure else "unknown",
                                })

                            def on_page_error(error):
                                page_errors.append(str(error))

                            page.on("console", on_console)
                            page.on("requestfailed", on_request_failed)
                            page.on("pageerror", on_page_error)
                            # Registered before goto so the page's first data
                            # requests are counted too.
                            inflight = self._track_data_requests(page)

                            exploring = False

                            def keep_navigation_in_scope(route):
                                request = route.request
                                if request.is_navigation_request() and (exploring or not in_scope(request.url)):
                                    route.abort()
                                elif is_skippable_resource(request):
                                    route.abort()
                                elif exploring and request.method not in {"GET", "HEAD"}:
                                    # Only while hovering/clicking menus: a click
                                    # must never submit anything. During the normal
                                    # page load the site's own POSTs are allowed --
                                    # NBE loads its content through a POST to
                                    # CallMW.aspx, and blocking it left the page empty.
                                    route.abort()
                                else:
                                    route.continue_()

                            page.route("**/*", keep_navigation_in_scope)

                            # Navigate with adaptive wait strategy
                            try:
                                response = page.goto(
                                    url,
                                    wait_until="commit",
                                    timeout=attempt_timeout_ms,
                                )
                            except PlaywrightTimeout:
                                last_error = f"browser navigation timed out before document commit (attempt {attempt + 1}/{self._browser_max_attempts})"
                                logger.info("%s for %s", last_error, url)
                                self._stats["browser_timeouts"] += 1
                                continue

                            if response is not None and response.status >= 400:
                                last_error = f"browser returned HTTP {response.status}"
                                break

                            if not in_scope(page.url):
                                last_error = "browser left bank scope"
                                break

                            # Check for hash routing (SPA client-side navigation)
                            has_hash_route = urlsplit(url).fragment.startswith("/")

                            # For SPA/hash routes, wait for network idle to let client-side content load
                            if has_hash_route:
                                try:
                                    page.wait_for_load_state("networkidle", timeout=5000)
                                except PlaywrightTimeout:
                                    logger.debug("networkidle timeout for hash route %s, continuing", url)

                            # Adaptive DOM readiness check
                            html, readiness_error = self._wait_for_content_ready(
                                page, url, menu_links, attempt_timeout_ms, in_scope, failures={},
                                inflight=inflight,
                            )

                            if html is not None and is_empty_page(html):
                                html = self._wait_while_empty(page, in_scope, PlaywrightError)
                                if html is None:
                                    last_error = EMPTY_PAGE_ERROR
                                    logger.warning("%s: %s", last_error, url)
                                    if diag_dir:
                                        self._save_browser_diagnostics(
                                            diag_dir, page, url, attempt, console_logs, failed_requests, page_errors
                                        )
                                    break

                            if html is None:
                                last_error = readiness_error or f"content readiness check failed (attempt {attempt + 1})"
                                logger.info("%s for %s", last_error, url)
                                self._stats["browser_retries"] += 1
                                # Small delay before retry
                                time.sleep(1.0)
                                continue

                            try:
                                state = context.storage_state()
                                self._browser_state = state if isinstance(state, dict) else None
                            except Exception:  # a convenience; never fail a page over it
                                pass

                            landed_url = page.url if isinstance(page.url, str) else None

                            # Success - capture diagnostics if enabled
                            if diag_dir:
                                self._save_browser_diagnostics(
                                    diag_dir, page, url, attempt, console_logs, failed_requests, page_errors
                                )

                            if menu_links is not None:
                                initial_links = extract_links(html, page.url, language=self.language, allowed_domain=self.allowed_domain)
                                if not is_access_denied(html_to_text(html), len(initial_links)):
                                    exploring = True
                                    menu_links.extend(self._discover_browser_menu_links(page, page.url, PlaywrightError))
                                    known = {link["key"] for link in menu_links}
                                    menu_links.extend(
                                        link for link in self._discover_card_button_links(page, page.url)
                                        if link["key"] not in known
                                    )

                            if len(html.encode("utf-8")) > config.MAX_CONTENT_BYTES:
                                return None, "rendered page exceeds the response limit"

                            self._timing["browser_render_s"] += time.monotonic() - attempt_started
                            if landed_url:
                                self._landed[url] = landed_url
                            return html, None

                        except PlaywrightError as exc:
                            last_error = f"playwright error on attempt {attempt + 1}: {exc}"
                            logger.warning("%s for %s", last_error, url)
                            self._stats["browser_retries"] += 1
                            time.sleep(1.0)
                            browser = relaunch_if_closed(browser)
                        except Exception as exc:
                            last_error = f"unexpected error on attempt {attempt + 1}: {exc}"
                            logger.exception("Unexpected error rendering %s", url)
                            self._stats["browser_retries"] += 1
                            time.sleep(1.0)
                            browser = relaunch_if_closed(browser)
                        finally:
                            # Close this attempt's context only. Closing the
                            # browser here used to shut the one just relaunched
                            # for the next attempt, so every retry failed with
                            # "Target page, context or browser has been closed".
                            if context is not None:
                                try:
                                    context.close()
                                except Exception:
                                    pass

                    # All attempts exhausted
                    if diag_dir and last_error:
                        # Save failure diagnostics
                        try:
                            import json
                            failure_info = {
                                "url": url,
                                "attempts": self._browser_max_attempts,
                                "last_error": last_error,
                                "total_time_ms": int((time.monotonic() - total_started) * 1000),
                            }
                            failure_path = diag_dir / f"failure_{int(time.time() * 1000)}.json"
                            failure_path.write_text(json.dumps(failure_info, indent=2))
                        except Exception:
                            pass

                    return None, last_error or f"browser rendering failed after {self._browser_max_attempts} attempts"
                finally:
                    try:
                        browser.close()
                    except Exception:
                        pass

        except Exception as exc:
            return None, f"playwright error: {exc}"

    def _wait_for_content_ready(
        self,
        page: Any,
        url: str,
        menu_links: list[dict[str, Any]] | None,
        timeout_ms: int,
        in_scope_fn,
        failures: dict[str, int],
        inflight: set[Any] | None = None,
    ) -> tuple[str | None, str | None]:
        """Wait for page content to be ready using adaptive checks.

        Returns (html, error) where error is None on success.
        """
        from playwright.sync_api import TimeoutError as PlaywrightTimeout

        # Check for hash routing (SPA client-side navigation)
        has_hash_route = urlsplit(url).fragment.startswith("/")

        # Build adaptive readiness checks
        readiness_checks = []

        # 1. Exchange rate page: wait for rate table
        if is_exchange_rate_page(url):
            readiness_checks.append((
                "exchange_rates",
                r"""() => Array.from(document.querySelectorAll('tr, [role="row"]'))
                    .some(row => /\b[A-Z]{3}\b.*\d[.,]\d/.test(
                        (row.innerText || '').replace(/\s+/g, ' ')))""",
            ))

        # 2. Hash route: wait for client-side content to appear
        if has_hash_route:
            readiness_checks.append((
                "hash_route_content",
                """() => {
                    // Wait for SPA content to render after hash route
                    const body = document.body;
                    if (!body) return false;
                    const text = (body.innerText || '').trim();
                    return text.length > 200;
                }""",
            ))
            readiness_checks.append((
                "hash_route_containers",
                """() => {
                    const containers = document.querySelectorAll('[id="app"], [id="root"], [id="__nuxt"], [id="__next"], [id="vue-app"], main, [role="main"], .content, #content');
                    return Array.from(containers).some(el => (el.innerText || '').trim().length > 100);
                }""",
            ))

        # 3. Shadow DOM: check for content in shadow roots
        readiness_checks.append((
            "shadow_dom_content",
            """() => {
                // Check shadow roots for content
                const body = document.body;
                if (!body) return false;
                const walker = document.createTreeWalker(body, 1 /* NodeFilter.SHOW_ELEMENT */);
                while (walker.nextNode()) {
                    const el = walker.currentNode;
                    if (el.shadowRoot) {
                        const text = el.shadowRoot.innerText || '';
                        if (text.trim().length > 100) return true;
                    }
                }
                return false;
            }""",
        ))

        # 4. Iframes: check for content in iframes (same-origin only)
        readiness_checks.append((
            "iframe_content",
            """() => {
                const iframes = document.querySelectorAll('iframe');
                for (const iframe of iframes) {
                    try {
                        const doc = iframe.contentDocument || iframe.contentWindow.document;
                        if (doc && (doc.body?.innerText || '').trim().length > 100) return true;
                    } catch (e) {
                        // Cross-origin iframe, skip
                    }
                }
                return false;
            }""",
        ))

        # 5. General content: meaningful text appeared in body
        readiness_checks.append((
            "body_text_appeared",
            """() => {
                const body = document.body;
                if (!body) return false;
                return (body.innerText || '').trim().length > 200;
            }""",
        ))

        # 7. General content: links or meaningful text
        readiness_checks.append((
            "general_content",
            """lookingForMenu => (lookingForMenu && Array.from(
                document.querySelectorAll(
                    'nav button, nav summary, header [aria-expanded], header [aria-haspopup]'
                )
            ).some(control => control.getClientRects().length > 0))
            || Array.from(document.links).some(link => {
                const raw = link.getAttribute('href')?.trim();
                if (!raw || (raw.startsWith('#') && !raw.startsWith('#/'))) return false;
                const target = new URL(link.href);
                return target.origin === location.origin && target.href !== location.href;
            })""",
        ))

        # Run the checks. They used to run one after another, each waiting up
        # to its own timeout even when the page was already complete -- the
        # shadow-DOM and iframe checks time out on almost every bank page, so
        # every render paid several seconds for nothing. Now:
        #   * a page-specific check (exchange-rate rows) still has to pass on
        #     its own, because it is what that page is for;
        #   * every generic check is folded into ONE wait that ends as soon as
        #     ANY of them is true.
        started = time.monotonic()
        required = [(n, c) for n, c in readiness_checks if n == "exchange_rates"]
        generic = [(n, c) for n, c in readiness_checks if n != "exchange_rates"]

        for check_name, check_script in required:
            try:
                page.wait_for_function(check_script, arg=menu_links is not None, timeout=max(1000, timeout_ms // 2))
                logger.debug("Readiness check '%s' passed for %s", check_name, url)
            except PlaywrightTimeout:
                logger.debug("Readiness check '%s' timed out for %s", check_name, url)

        if generic:
            combined = (
                "(arg) => [" + ", ".join(f"({c})" for _, c in generic) + "]"
                ".some(check => { try { return Boolean(check(arg)); } catch (e) { return false; } })"
            )
            remaining = int(timeout_ms - (time.monotonic() - started) * 1000)
            try:
                page.wait_for_function(combined, arg=menu_links is not None, timeout=max(1000, remaining))
                logger.debug("Readiness: page content ready for %s", url)
            except PlaywrightTimeout:
                logger.debug("Readiness: no generic check passed for %s; using the page as it is", url)

        # Lazy-loaded content: wait briefly for the page's own data requests
        # to finish. Counted from Playwright's network events in Python -- the
        # old version replaced window.XMLHttpRequest/fetch inside the page,
        # which broke sites that rely on XMLHttpRequest.DONE, instanceof or
        # their own onloadend handlers (NBE among them).
        if inflight is not None:
            self._wait_for_network_settled(page, inflight, max_wait_ms=min(3000, timeout_ms))

        # Final check: get the HTML
        if not in_scope_fn(page.url):
            return None, "browser left bank scope during readiness checks"

        html = page.content()
        return html, None

    @staticmethod
    def _wait_for_network_settled(page: Any, inflight: set[Any], *, max_wait_ms: int, quiet_ms: int = 500) -> bool:
        """Wait until no data request has been pending for ``quiet_ms``.

        Returns True if the network went quiet, False if ``max_wait_ms`` ran
        out first (long-polling, chat widgets). Either way the caller goes on.
        """
        deadline = time.monotonic() + max_wait_ms / 1000
        quiet_since: float | None = None
        while time.monotonic() < deadline:
            if inflight:
                quiet_since = None
            elif quiet_since is None:
                quiet_since = time.monotonic()
            elif (time.monotonic() - quiet_since) * 1000 >= quiet_ms:
                return True
            # Sleeping through Playwright lets it dispatch the network events.
            page.wait_for_timeout(100)
        return False

    @staticmethod
    def _track_data_requests(page: Any) -> set[Any]:
        """Live set of the page's pending document/XHR/fetch requests."""
        inflight: set[Any] = set()

        def started(request):
            if request.resource_type in {"xhr", "fetch", "document"}:
                inflight.add(request)

        def ended(request):
            inflight.discard(request)

        page.on("request", started)
        page.on("requestfinished", ended)
        page.on("requestfailed", ended)
        return inflight

    def _save_browser_diagnostics(
        self,
        diag_dir: Any,
        page: Any,
        url: str,
        attempt: int,
        console_logs: list[str],
        failed_requests: list[dict[str, Any]],
        page_errors: list[str],
    ) -> None:
        """Save browser diagnostics: screenshot, HTML, console logs, network failures."""
        import json
        import pathlib

        timestamp = int(time.time() * 1000)
        safe_url = url.replace("://", "_").replace("/", "_").replace("?", "_")[:100]

        try:
            # Screenshot
            # Only for a page that came out thin. Taken on every page, with
            # Playwright's 30 s default, it cost up to 30 s per page.
            if len(html_to_text(page.content())) < config.ESCALATE_MIN_TEXT_CHARS:
                screenshot_path = diag_dir / f"{safe_url}_attempt{attempt}_{timestamp}.png"
                page.screenshot(path=str(screenshot_path), timeout=config.BROWSER_SCREENSHOT_TIMEOUT_MS)
        except Exception:
            pass

        try:
            # Rendered HTML
            html_path = diag_dir / f"{safe_url}_attempt{attempt}_{timestamp}.html"
            html = page.content()
            html_path.write_text(html, encoding="utf-8")
        except Exception:
            pass

        try:
            # Console logs
            console_path = diag_dir / f"{safe_url}_attempt{attempt}_{timestamp}_console.json"
            console_path.write_text(json.dumps(console_logs, indent=2))
        except Exception:
            pass

        try:
            # Failed network requests
            network_path = diag_dir / f"{safe_url}_attempt{attempt}_{timestamp}_network.json"
            network_path.write_text(json.dumps(failed_requests, indent=2))
        except Exception:
            pass

        try:
            # Page errors
            errors_path = diag_dir / f"{safe_url}_attempt{attempt}_{timestamp}_errors.json"
            errors_path.write_text(json.dumps(page_errors, indent=2))
        except Exception:
            pass

        try:
            # Final URL and metadata
            meta_path = diag_dir / f"{safe_url}_attempt{attempt}_{timestamp}_meta.json"
            meta = {
                "url": url,
                "final_url": page.url,
                "attempt": attempt,
                "timestamp": timestamp,
                "viewport": page.viewport_size,
                "console_log_count": len(console_logs),
                "failed_request_count": len(failed_requests),
                "page_error_count": len(page_errors),
            }
            meta_path.write_text(json.dumps(meta, indent=2))
        except Exception:
            pass

    def _try_fallback_renderers(
        self, url: str, *, menu_links: list[dict[str, Any]] | None = None,
    ) -> tuple[str | None, str | None, RenderMode]:
        """Try Selenium and Browser Use as fallback renderers when Playwright fails."""
        # Try Selenium first
        try:
            from browsing.browser_fallback import render_with_selenium
            logger.info("Attempting Selenium fallback for %s", url)
            html, error = render_with_selenium(
                url,
                allowed_domain=self.allowed_domain,
                timeout_ms=self._browser_per_attempt_timeout_ms,
                capture_diagnostics=self._browser_capture_diagnostics,
                diagnostics_dir=self._browser_diagnostics_dir,
            )
            if html is not None:
                logger.info("Selenium fallback succeeded for %s", url)
                return html, None, "selenium"
            logger.warning("Selenium fallback failed for %s: %s", url, error)
        except Exception as exc:
            logger.warning("Selenium fallback error for %s: %s", url, exc)

        # Try Browser Use
        try:
            from browsing.browser_fallback import render_with_browser_use
            logger.info("Attempting Browser Use fallback for %s", url)
            html, error = render_with_browser_use(
                url,
                allowed_domain=self.allowed_domain,
                timeout_ms=self._browser_per_attempt_timeout_ms,
                capture_diagnostics=self._browser_capture_diagnostics,
                diagnostics_dir=self._browser_diagnostics_dir,
            )
            if html is not None:
                logger.info("Browser Use fallback succeeded for %s", url)
                return html, None, "browser_use"
            logger.warning("Browser Use fallback failed for %s: %s", url, error)
        except Exception as exc:
            logger.warning("Browser Use fallback error for %s: %s", url, exc)

        return None, "all fallback renderers failed", "requests"

    def _render_with_fallbacks(
        self, url: str, *, menu_links: list[dict[str, Any]] | None = None,
    ) -> tuple[str | None, str | None, RenderMode]:
        """Render with Playwright first, then fall back to Selenium/Browser Use."""
        # Try Playwright first
        html, error = self._render_with_playwright(url, menu_links=menu_links)
        if html is not None:
            return html, None, "playwright"

        # Playwright failed, try fallbacks if enabled
        if os.environ.get("BM_ENABLE_BROWSER_FALLBACKS", "").lower() in ("1", "true", "yes"):
            logger.info("Playwright failed for %s, trying fallback renderers: %s", url, error)
            return self._try_fallback_renderers(url, menu_links=menu_links)

        return None, error, "requests"

    @staticmethod
    def _failure(
        requested: str,
        url: str,
        status: int,
        error: str,
        content_type: ContentKind = "other",
    ) -> PageDict:
        return PageDict(
            url=url,
            requested_url=requested,
            status=status,
            ok=False,
            content_type=content_type,
            raw_html=None,
            text=None,
            fetched_at=_now(),
            render_mode="requests",
            error=error,
        )

    @staticmethod
    def _log(
        result: PageDict, key: str, link_count: int, started: float,
        timing: FetchTiming, *, cache: str,
    ) -> None:
        """One structured line per fetch -- part of the deliverable audit trail.

        The canonical key is logged next to the URL so that a dedupe bug (two
        spellings of one page, or a token that survived stripping) is visible
        directly in the step log instead of needing a reproduction.

        ``wait_ms``/``retry_ms``/``req_ms``/``parse_ms``/``pdf_ms`` break the
        total down, so a slow hop can be attributed to our own pacing, to
        backing off after a failure, to the site itself, or to the work done on
        the bytes once they arrive -- without guessing.
        """
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "fetch url=%s key=%s status=%s ok=%s type=%s render=%s cache=%s links=%d text=%d "
            "wait_ms=%d retry_ms=%d req_ms=%d parse_ms=%d pdf_ms=%d ms=%d%s",
            result["url"],
            key,
            result["status"],
            result["ok"],
            result["content_type"],
            result["render_mode"],
            cache,
            link_count,
            len(result["text"] or ""),
            int(timing.wait_s * 1000),
            int(timing.retry_wait_s * 1000),
            int(timing.request_s * 1000),
            int((timing.html_parse_s + timing.link_extract_s) * 1000),
            int(timing.pdf_text_s * 1000),
            elapsed_ms,
            f" error={result['error']!r}" if result["error"] else "",
        )


BLOCKED_ERROR_PREFIX = "blocked by site protection:"
EMPTY_PAGE_ERROR = "page stayed empty in the browser (no text, no links)"

_DOWNLOAD_JS = """async ([url, limit]) => {
    const response = await fetch(url, { credentials: 'same-origin', signal: AbortSignal.timeout(30000) });
    if (!response.ok) return '';
    const blob = await response.blob();
    if (blob.size > limit) return '';
    return await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result).split(',')[1] || '');
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
    });
}"""

# Returns [{url, label}] for buttons such as "Find more" that navigate by script.
_CARD_BUTTONS_JS = """async (generic) => {
    if (!window.navigation) return [];
    const clean = s => (s || '').replace(/\\s+/g, ' ').trim();
    const isGeneric = el => generic.includes(
        clean(el.textContent).replace(/[\\s.>»›…]+$/, '').toLowerCase());
    const action = /log ?in|log ?out|sign|apply|register|submit|pay|buy|purchase|تسجيل|دخول|خروج|قدم|تقديم|ادفع|شراء/i;
    const all = Array.from(document.querySelectorAll('button, [role="button"]'))
        .filter(b => !b.disabled && !b.closest('a[href]'));
    const cards = all.filter(b => isGeneric(b) && !b.closest('header, nav, footer'));
    const entries = all.filter(b => {
        const text = clean(b.textContent);
        return b.closest('li') && !isGeneric(b) && text.length > 2 && text.length < 60 && !action.test(text);
    });
    const buttons = cards.slice(0, 15).concat(entries.slice(0, 40));
    const labelOf = button => {
        if (!isGeneric(button)) return clean(button.textContent);
        for (let el = button.parentElement, i = 0; el && el !== document.body && i < 6; el = el.parentElement, i++) {
            if (Array.from(el.querySelectorAll('button, [role="button"]')).filter(isGeneric).length > 1) break;
            const heading = Array.from(el.querySelectorAll('h1,h2,h3,h4,h5,h6'))
                .map(h => clean(h.textContent)).find(Boolean);
            if (heading) return heading;
        }
        return '';
    };
    let target = null;
    const record = event => {
        target = event.destination.url;
        if (event.cancelable) event.preventDefault();
    };
    const realOpen = window.open;
    window.open = url => { target = url ? new URL(url, location.href).href : null; return null; };
    navigation.addEventListener('navigate', record);
    const found = [];
    try {
        const deadline = Date.now() + 5000;
        for (const button of buttons) {
            if (Date.now() > deadline) break;
            const label = labelOf(button);
            if (!label || !button.isConnected) continue;
            target = null;
            button.click();
            for (let i = 0; i < 4 && !target; i++) await new Promise(r => setTimeout(r, 25));
            if (target) found.push({ url: target, label: label.slice(0, 180) });
        }
    } finally {
        navigation.removeEventListener('navigate', record);
        window.open = realOpen;
    }
    return found;
}"""


def browser_headless() -> bool:
    """Hidden by default; BM_BROWSER_HEADLESS=false shows the window, for debugging."""
    return os.environ.get("BM_BROWSER_HEADLESS", "").strip().lower() not in ("0", "false", "no")


def is_skippable_resource(request: Any) -> bool:
    """Pictures, fonts and video: slow to load and never read by the agent."""
    kind = getattr(request, "resource_type", "")
    if kind in config.BROWSER_SKIP_RESOURCE_TYPES:
        return True
    if kind != "image":
        return False
    path = urlsplit(request.url).path.lower()
    return config.MEDIA_PATH_MARKER in path or any(path.endswith(e) for e in config.IMAGE_EXTENSIONS)


def is_empty_page(raw_html: str) -> bool:
    """Nothing in the body: a page that has not loaded yet, or never will.

    The <title> does not count. A page stuck on a slow script in its <head>
    has a title and no body at all (seen on NBE and CIB).
    """
    body = make_soup(raw_html).body if raw_html else None
    if body is None:
        return True
    for tag in body(["script", "style", "noscript", "template", "svg"]):
        tag.decompose()
    return not _clean_inline(body.get_text(" ", strip=True)) and not body.select("[href]")


def is_access_denied(text: str, link_count: int) -> bool:
    return link_count <= config.WAF_MAX_LINKS and any(
        marker in text.lower() for marker in config.WAF_BLOCK_MARKERS
    )


def is_captcha_page(text: str, link_count: int) -> bool:
    """A page whose visible content is a human check (CAPTCHA).

    ``text`` is the rendered visible text (scripts removed), so a normal page
    that merely loads a reCAPTCHA script for a contact form does not match.
    """
    return link_count <= config.WAF_MAX_LINKS and any(
        marker in text.lower() for marker in config.CAPTCHA_MARKERS
    )


def block_reason(text: str, link_count: int) -> str | None:
    """Why this page is a refusal rather than content, or None if it is content."""
    if is_access_denied(text, link_count):
        return "WAF block page"
    if is_captcha_page(text, link_count):
        return "CAPTCHA (not attempted)"
    return None


def is_blocked_result(page: PageDict) -> bool:
    """True for a fetch the site's bot protection refused (see _retry_blocked_in_browser)."""
    return not page.get("ok") and str(page.get("error") or "").startswith(BLOCKED_ERROR_PREFIX)


def is_exchange_rate_page(url: str) -> bool:
    parts = urlsplit(url)
    route = unquote(f"{parts.path}/{parts.fragment}").casefold()
    letters = re.sub(r"[^a-z]", "", route)
    return any(term in letters for term in ("currencyconverter", "exchangerate", "currencyrate", "forex")) or bool(
        re.search(r"صرف|اسعار.العملات|أسعار.العملات", route)
    )


def has_exchange_rate_rows(text: str) -> bool:
    return bool(
        re.search(r"\bbuy\b|شراء", text, re.IGNORECASE)
        and re.search(r"\bsell\b|بيع", text, re.IGNORECASE)
        and re.search(r"\d\s*\|\s*\d", text)
    )


def escalation_reason(raw_html: str, text: str, link_count: int) -> str | None:
    """Decide whether a requests-fetched page looks under-rendered.

    A survey of the site found ~1931 pages fine with plain requests against ~65
    needing a browser, so escalation has to be evidence-driven: rendering
    everything would pay browser cost on ~97% of fetches for nothing. Returns a
    reason code for the log, or None to keep the requests result.
    """
    soup = make_soup(raw_html)
    body = soup.body
    if body is None or not _clean_inline(body.get_text(" ", strip=True)):
        return "C:empty-body"
    if len(text) < config.ESCALATE_MIN_TEXT_CHARS:
        return "B:thin-text"
    if any(soup.find(id=marker) is not None for marker in config.SPA_SHELL_IDS) and len(
        text
    ) < config.ESCALATE_MIN_TEXT_CHARS * config.ESCALATE_SHELL_TEXT_MULTIPLIER:
        return "D:spa-shell"
    # Weakest signal, checked last: the nav renders into every server-rendered
    # page, so a page with almost no links genuinely is a shell.
    if link_count < config.ESCALATE_MIN_LINKS:
        return "A:few-links"
    return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------
# Module-level convenience API
# --------------------------------------------------------------------------
def fetch_page(url: str, session: requests.Session | Fetcher | None = None, allowed_domain: str | None = None) -> PageDict:
    """Fetch one page.

    Pass a :class:`Fetcher` to share its per-run cache, politeness clock and
    counters -- the agent loop should always do this. Passing a bare
    ``requests.Session`` (or nothing) creates a throwaway ``Fetcher``, which is
    fine for scripts and one-off calls but caches nothing across calls.
    """
    if isinstance(session, Fetcher):
        return session.fetch(url)
    return Fetcher(session=session, allowed_domain=allowed_domain).fetch(url)


def robots_allowed(url: str, session: requests.Session | Fetcher | None = None) -> bool:
    """Check robots.txt for a URL. See :meth:`Fetcher.robots_allowed`."""
    if isinstance(session, Fetcher):
        return session.robots_allowed(url)
    return Fetcher(session=session).robots_allowed(url)


if __name__ == "__main__":  # pragma: no cover - manual inspection helper
    # Reads saved fixtures, never the live site.
    #
    #   python -m browsing.fetcher                       # synthetic fixtures
    #   python -m browsing.fetcher fixtures/live         # a directory
    #   python -m browsing.fetcher fixtures/live/index.html
    #   python -m browsing.fetcher "fixtures/live/*.html"
    import pathlib
    import sys

    from browsing._demo import FixtureNotFound, base_url_for, resolve_fixture_paths

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    root = pathlib.Path(__file__).resolve().parent.parent
    try:
        files = resolve_fixture_paths(sys.argv[1:], root / "fixtures" / "synthetic")
    except FixtureNotFound as exc:
        print(exc)
        raise SystemExit(1) from None

    for path in files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        base = base_url_for(path, "https://www.banquemisr.com/")
        text = html_to_text(raw)
        count = len(extract_links(raw, base, allowed_domain="banquemisr.com"))
        reason = escalation_reason(raw, text, count)
        print(f"\n=== {path.name} ===")
        print(f"  text={len(text)} chars  links={count}  escalate={reason or 'no'}")
        preview = "\n".join(f"  | {line}" for line in text.splitlines()[:12])
        print(preview)
