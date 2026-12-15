# BM Agent — Live research across Egyptian banks — Project Summary

_Last updated: 2026-12-10_

## In plain words

Ask a question about an Egyptian bank in Arabic or English. The app opens that
bank's public website, reads the relevant pages and PDFs, checks every fact it
finds against the page text, and answers with links to its sources. There is no
login and no database of bank data: it looks things up live, and shows how long
each step took while it works.

## Who it is for

- **End users:** banking product, rate and fee information with citations.
- **Developers:** a Python/FastAPI backend and a single HTML frontend. Settings
  live in `agent/config.py`; the bank list lives in `agent/bank_sites.json`.

## Scope

- **37 active entries:** 36 banks, including onebank, and the Central Bank of Egypt (CBE). Citibank Egypt is switched off (`"enabled": false`). Each has a name,
  Arabic and English aliases, a homepage, and optionally a localized homepage.
  The CBE is marked `"kind": "central_bank"`.
- **Single-bank questions and comparisons.** In a comparison each bank is
  researched inside its own website only, so one bank's page can never stand in
  for another's.
- **Follow-ups** ("and the minimum term?") reuse the bank and topic of the
  earlier turn within the same session.

## How a question is answered

```text
Question (chat UI)
   |
   | POST /api/sessions, POST /api/tasks  -> task_id
   v
Session resolver ---- rewrites a follow-up into a standalone question
   |
Bank routing -------- finds the bank(s) named in the question (agent/banks.py)
   |
Planner ------------- splits the question into 1-3 sub-goals
   |                  (1 for a short single-figure request; the CBE is
   |                   described to the model as a regulator, not a seller)
   v
For each sub-goal: Navigator
   |  start at the bank's homepage
   |  Fetcher: HTTP -> Playwright when needed -> PDF text
   |  Validator + acceptance gate: does this page answer it?
   |  if not: the model picks the next link from ranked candidates
   |  stops on: answered, blocked, out of links, or budget spent
   v
Synthesis -> claims checked against fetched page text -> optional model wording
   -> grounding check removes unsupported sentences -> answer + sources
   |
   +--> progress streamed to the UI over SSE (polling if SSE drops)
```

Main files: `api/runner.py` (task workers), `agent/loop.py` (the plan-to-answer
flow), `agent/navigator.py` (walking a site), `browsing/fetcher.py` (opening a
page), `frontend/index.html` (the UI).

## Opening pages, and what happens when a site blocks the agent

| Situation | What the fetcher does |
|---|---|
| Normal page | Plain HTTP request; HTML turned into text with table rows kept. |
| Page needs JavaScript (thin text, few links, client-side route, unrendered template) | Renders it with Playwright, waits until the page has content and its data requests have finished. |
| Site refuses the plain request: HTTP 401/403/429, or a WAF page served with 200 (F5, Imperva/Incapsula, QNB's "Your EVENT ID is" page) | Opens the page **once** in a real browser. Many bank firewalls let a normal browser through after it runs their JavaScript. |
| Plain request gets no answer (timeout, connection reset) | Opens the page once in a real browser. |
| The browser is refused too, or shown a CAPTCHA | Reports `blocked by site protection: …`; the navigator stops that site's run so it does not keep hitting a firewall that has flagged it. |
| PDF | `pdfplumber` (keeps table columns), `pypdf` above 25 pages or as fallback; Arabic order repaired. No OCR: an image-only PDF is reported unreadable. |

The agent does **not** solve CAPTCHAs, rotate proxies or disguise itself as a
person. A site that blocks it is reported as blocked. The user can then paste
the page they opened themselves (**Analyze a page you opened**), or the bank can
allow-list the server's IP address.

### Access on 2026-12-10 (from `scripts/check_all_banks.py`)

- **28 opened** on the first check; FABMISR, ABK-Egypt and Citibank were fixed
  afterwards (browser fallback on no answer; corrected Citibank URL).
- **Opened only thanks to the browser fallback:** QNB Egypt, Attijariwafa,
  Emirates NBD, FABMISR, ABK-Egypt.
- **Blocked for the agent** (they open in a normal browser): AAIB, The United
  Bank, EGBANK, Standard Chartered, CBE; plus QNB's Exchange Rates page.
- **Down at the time:** MIDBANK.

Re-run the script for the current picture; access changes.

## Models and what each one does

Default: **Groq, `openai/gpt-oss-120b`**, set in `agent/config.py` and
overridable with `BM_LLM_PROVIDER` / `BM_LLM_MODEL`. Gemini, Claude, OpenAI and
Ollama adapters exist; one provider is active at a time (optional Groq↔Gemini
failover).

| Task | Model involvement |
|---|---|
| Follow-up resolution | Rewrites a follow-up using earlier turn summaries. |
| Planning | Splits the request into sub-goals (`LLM_PLANNING = True`); the keyword planner is the fallback. |
| Link selection | Picks the next link at each hop from pre-ranked candidates. |
| Fact extraction fallback | Off by default (`LLM_EXTRACTION_FALLBACK = False`), on for runs that need live evidence; skipped when the model is unavailable or the site blocked the run. |
| Final wording | `COMPOSE_ANSWER = True`: the model words the answer from verified claims only. |
| Validation and claim checking | Deterministic code, not the model grading itself. |

Budgets per question: 25 pages and 12 model calls in total; 10 hops and 18
pages per sub-goal; at most 3 planned sub-goals.

## What the user sees

| Section | Content |
|---|---|
| Live clock | `⏱ Running for …` under the question while the run is going. |
| **Plan** | Sub-goals with status and reason; a running sub-goal counts up, a finished one shows its time; page and model-call budget. |
| **How it got there** | Every hop: link label, why it was chosen, URL, HTTP status, links and candidates, confidence, and `⏱` time for that step. |
| **Final answer** | Template or model-worded answer; facts, analysis and recommendations are marked differently. |
| Verification | How many claim values were found on their cited pages; removed sentences. |
| **Sources cited** / **Not found** | Clickable sources; requested fields that could not be verified. |
| Total | `⏱ Total time … · N pages · N steps` at the end, also on blocked or failed runs. |
| Blocked result | "The site blocked the request" and the **Analyze a page you opened** form. |

## RAG (saved page chunks)

- Page text is split into 700-character chunks (100 overlap), embedded with
  `intfloat/multilingual-e5-small` and stored in local Qdrant (`./qdrant_data`).
- Chunk IDs are stable per source URL, PDF page and chunk; refreshing a page
  replaces its old chunks. PDF chunks keep their real page numbers.
- Retrieval returns the top 5 chunks above a 0.3 score, filtered by language.
- `RAG_ENABLED = True`; it is not used for runs that must show live evidence
  (a named bank, exchange rates).
- `RAG_RETRIEVE_BEFORE_BROWSE = False`: a new task still starts from the
  homepage. When turned on, a strong saved source is fetched and re-verified
  live before it can answer.
- Needs `qdrant-client` and `sentence-transformers` (both in
  `requirements.txt`); without them the app runs without retrieval.

## Conversation memory

In-memory only (`agent/session.py`): up to 8 turns per conversation, 1 hour of
inactivity, 200 sessions. A server restart clears it. It holds turn summaries
and hops, not page contents.

## Tools for operators

| Command | Use |
|---|---|
| `python scripts/check_all_banks.py` | Opens every bank's homepage once, 10 s apart; writes `reports/bank_access_<date>.csv` with OK / BLOCKED / ROBOTS / FAILED. |
| `python scripts/check_blocked_sites.py` | Quick check of CIB, NBE, QNB, AAIB. |
| `python scripts/benchmark_questions.py` | Asks the running app the 20 questions in `scripts/benchmark_questions.txt` and writes `reports/benchmark_<date>.xlsx`: time per question, per section (sub-goal) and per step. |
| `python scripts/live_navigate.py "<goal>"` | One sub-goal on Banque Misr, without the API. |
| `python -m pytest` | Offline test suite (no real websites). |

## Changes in this round (2026-12-10)

- **Blocked sites:** a refused or unanswered request now gets one real-browser
  load; block pages from F5, Imperva, Cloudflare and QNB are recognised; a
  blocked fetch stops the run cleanly instead of being read as content.
- **Browser fixes:** retries no longer close the browser they just opened; the
  page's own POST requests (NBE's `CallMW.aspx`) are allowed while it loads;
  `XMLHttpRequest` is no longer replaced inside the page.
- **Speed:** the generic readiness checks are one wait that ends as soon as the
  page is ready, instead of several waits that each ran to their timeout.
- **Planner:** a short single-figure request gets one sub-goal; the CBE is
  described as a regulator, so the plan no longer asks about "the CBE product".
- **Hop 0 answers:** a page the user pasted, and a verified exchange-rate table
  on a homepage, can now answer at the first page (this had broken
  **Analyze a page you opened**).
- **Model failure:** after the model fails, the loop no longer spends another
  call on the extraction fallback.
- **UI timing:** live clock, per-sub-goal and per-step times, and a total.
- **Timing benchmark:** `scripts/benchmark_questions.py` times a list of
  questions across banks into an Excel report (Summary, Sections, Steps).
- **Bank list:** AAIB starts at `/eg` (Egypt, not the group site); Citibank
  points to its Egypt page.
- **Tests:** 8 outdated tests updated; new `tests/test_blocked_sites.py` and
  `tests/test_planner_scope.py`; mocked browser runs no longer write into the
  repository. Full suite: 903 passed, 2 skipped (provider SDKs not installed),
  plus `tests/test_rag.py` when its packages are installed.
- **Repository:** `browser_diagnostics/`, `qdrant_data/`, `qdrant_test_data/`,
  `pdf_out.txt` and `reports/` are no longer committed.

## Known gaps and next work

1. **Search fallback for blocked banks** (AAIB, United Bank, EGBANK, Standard
   Chartered, CBE) for stable facts such as products and charges. Not suitable
   for daily exchange rates, which go stale.
2. **Mark blocked banks in `bank_sites.json`** (from the access report) so the
   agent goes straight to the fallback instead of hitting the firewall first.
3. **Shared rate limiter** across concurrent tasks (`api/runner.py`), so two
   users asking about one bank do not double its traffic.
4. **Selenium fallback** uses insecure flags (`--disable-web-security`) and the
   Browser Use fallback does not work; remove or fix both. Neither is on by
   default.
5. **Allow-listing** with the banks that block the agent, using the support or
   event ID shown on their block page.
6. **MIDBANK** was down; re-check it with `check_all_banks.py --only MIDBANK`.
7. **Measure answer quality**, not only speed: a small set of questions per
   bank with known correct answers, run before and after each change.

## Key files

- `api/app.py`, `api/runner.py`, `api/schemas.py` — HTTP API, task workers, event shapes.
- `agent/loop.py` — plan, sub-goals, validation, synthesis, answer.
- `agent/planner.py` — model planning and the single-figure cap.
- `agent/navigator.py`, `agent/link_selector.py` — walking a site and choosing links.
- `agent/banks.py`, `agent/bank_sites.json` — the bank registry and routing.
- `browsing/fetcher.py`, `browsing/config.py` — opening pages, browser fallback, block detection.
- `browsing/extract_links.py` — link extraction and URL normalisation.
- `agent/session.py` — in-memory conversation sessions.
- `rag/` — chunking, embeddings, Qdrant storage, retrieval.
- `frontend/index.html` — the chat UI, including timing.
- `scripts/check_all_banks.py`, `scripts/check_blocked_sites.py` — access checks.
