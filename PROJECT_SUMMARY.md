# BM Agent — Live research across Egyptian banks — Project Summary

## In plain words

Ask a question about an Egyptian bank in Arabic or English. The app opens the
bank's public website, reads the relevant pages (and PDFs), checks the facts it
finds against the page text, and answers with links to sources. No login, no
database of bank data — it looks things up live.

## Who it is for

- End users: get banking product/rate info with citations.
- Developers: Python/FastAPI backend + single HTML frontend; config in `agent/config.py`.

## What this project does

The user asks a question about an Egyptian bank (37 banks) (CIB, QNB Egypt, NBE, Banque
Misr, AIB, AAIB,...). The assistant plans what to look for, browses the live bank
website, reads HTML pages and PDFs, checks extracted facts against the fetched
page text, and returns an answer with sources.

The frontend shows the plan, the path through the website, the final answer,
and the cited sources. The backend is Python/FastAPI; the frontend is a
single HTML/CSS/JavaScript page.

> **Current-state note:** live navigation and PDF text extraction are
> implemented. RAG (saved page chunks and semantic search) is present in the
> code, but it is not ready to rely on: its Python packages are not declared in
> `requirements.txt`, they were unresolved in the VS Code-selected interpreter
> at the time this file was updated, and the Qdrant point IDs currently collide.
> Also, the current navigator still starts a new task from the homepage; RAG
> does not yet skip that browse.

## Architecture at a glance


```text
Browser input
    |
    | POST /api/sessions (first question in this conversation)
    | POST /api/tasks { task, session_id }
    v
FastAPI task runner
    |
    +--> Resolve a follow-up using this session's short conversation history
    |
    +--> Make a plan (deterministic planner + optional LLM planning)
    |
    +--> For each sub-goal:
    |       Start at the Banque Misr homepage
    |       Fetch page -> extract HTML/PDF text and links
    |       Optionally index page and retrieve relevant saved chunks (RAG)
    |       Validate page text
    |       If not answered, LLM selects a link and navigation continues
    |
    +--> Extract/verify claims -> compose answer -> ground model-written prose
    |
    +--> Stream progress and result events to the frontend (SSE)
             |
             +--> If streaming fails, frontend polls GET /api/tasks/{task_id}
```

The main orchestration is in `api/runner.py` and `agent/loop.py`; live
navigation is in `agent/navigator.py`.

## Inputs and run lifecycle

### What the browser sends

- The visible input is the user's question.
- The frontend creates a conversation session with `POST /api/sessions` and
  sends `POST /api/tasks` with the question and `session_id`.
- The API also supports an optional `language` field. The current frontend
  sends the question and session ID; it does not send a language selector.
- The backend returns a `task_id`. The frontend receives progress over
  `GET /api/tasks/{task_id}/stream`; if the stream is unavailable, it polls
  `GET /api/tasks/{task_id}`.

### What happens to the question

1. **Follow-up resolution:** On the first turn, the request passes through. On
   later turns, an LLM can rewrite a follow-up such as “what about the fees?”
   into a standalone question using the previous turns' summaries.
2. **Planning:** The keyword planner runs to provide task type and fields. With
   `LLM_PLANNING = True`, the LLM also creates sub-goals. If model planning
   fails, the deterministic plan remains available.
3. **Navigation:** Each sub-goal is navigated separately. The navigator starts
   from the configured Banque Misr homepage seed, fetches the page, then asks
   the link-selection LLM to choose from the links it found. It stops when the
   page is verified, navigation ends, or a page/call budget is reached.
4. **Page reading:** HTML is converted to readable text while preserving table
   rows. PDFs are text-extracted. The page validator and acceptance gate decide
   whether the page supports the sub-goal or is only navigation/boilerplate.
5. **Claim creation and checking:** The deterministic extraction/validation
   pipeline produces claims. Their values are checked against the text of the
   pages fetched in this run.
6. **Answer:** A template answer is created first. With answer composition
   enabled, the LLM may improve the wording using only verified claims.
   `agent/grounding.py` checks the model-written sentences; unsupported
   sentences are removed. A template answer remains available if composition
   fails or is rejected.

## Models and what each one does

The configured default is:

- **Provider:** Groq
- **Model:** `openai/gpt-oss-120b`
- **Configured in:** `agent/config.py`

The same configured LLM client is used for model-powered tasks:

| Task | Model involvement |
|---|---|
| Follow-up resolution | Rewrites a follow-up using prior turn summaries. |
| Planning | Decomposes the request into sub-goals when LLM planning is enabled. |
| Link selection | Chooses a candidate link at each navigation hop. |
| Fact extraction fallback | A page-reading fallback exists, but
  `LLM_EXTRACTION_FALLBACK = False`, so it is off by default. |
| Final wording | Answer composition is enabled; it receives verified claims,
  not unrestricted page content. |
| Page validation and claim verification | Uses the deterministic/vendored
  validation pipeline; this is not the same as asking the LLM to certify its
  own answer. |

Other LLM providers are supported/configured in `agent/llm.py` and
`agent/config.py`. They are alternatives, not simultaneously active models.
The embedding model described below is separate from the answer/planning LLM.

## Browsing and document extraction

### HTML pages

- `requests` fetches page content and follows the configured site/rate-limit
  policies.
- BeautifulSoup with `lxml` parses HTML. Scripts and non-content elements are
  removed; tables are rendered into text rows.
- Links are extracted separately and offered to the link-selection model.
- Playwright is optional. It is only attempted when the fetched page looks
  under-rendered and Playwright is enabled and installed. It is not the normal
  path for every page.

### PDFs

- The fetcher identifies PDF content and sends the bytes to the PDF extractor.
- `pdfplumber` is the preferred path for ordinary-sized PDFs because it can
  preserve table structure.
- Above `PDF_FIDELITY_MAX_PAGES = 25`, `pypdf` is tried first for speed; this
  produces flatter text and can lose table-column alignment.
- If the preferred extraction path fails, the other extractor is tried as a
  fallback.
- Arabic right-to-left PDF text has special order/ligature handling.
- There is no OCR path in the current implementation. A scanned, image-only
  PDF may therefore have no extractable text and be reported unreadable.

## RAG: what is implemented and what it currently does

RAG means the assistant can save page text in searchable pieces and retrieve
pieces related to a later question. It is different from conversation memory.

### Intended index/search mechanics

1. Split fetched text into chunks of **700 characters** with **100 characters
   of overlap**. Paragraphs are preferred as split boundaries. These values are
   characters, not tokens.
2. Create vectors using the multilingual local embedding model
   `intfloat/multilingual-e5-small` (384 dimensions), with E5's `passage:`
   prefix for stored text and `query:` prefix for searches.
3. Store the vector and its text/source metadata in the Qdrant collection
   `bm_chunks`, using cosine distance. The default local storage path is
   `./qdrant_data`.
4. Search the collection for the **top 5** chunks closest in meaning to the
   sub-goal. The result includes the text and source URL; the current code does
   not apply a minimum score threshold, reranker, or language filter.
5. In the current navigator, retrieved text is appended to the text of a page
   that has already been fetched, before validation.

Relevant files: `agent/rag_integration.py`, `agent/navigator.py`,
`rag/chunker.py`, `rag/embedder.py`, `rag/retriever.py`, and `rag/store.py`.
Configuration is in `agent/config.py` (`RAG_ENABLED`, `RAG_LIMIT`,
`RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`).

### Important distinction: RAG does not currently avoid a fresh browse

`RAG_ENABLED = True` means the navigator attempts to index and retrieve chunks
while a task is running. It does **not** mean it searches Qdrant before the
first network request. A new task still begins from the homepage and follows
links. The existing retrieval can make earlier pages in the **same run**
available to validation on a later hop, but it is not yet a cache-first
short-cut for the next task.

### Current blockers and correctness issues

1. **Dependencies:** `requirements.txt` does not declare `qdrant-client` or
   `sentence-transformers`. Both imports were unresolved in the VS
   Code-selected interpreter when this file was updated. The Qdrant
   integration catches a missing store and continues without retrieval. Check
   the interpreter actually used to start Uvicorn before concluding whether a
   particular server process has these packages.
2. **Colliding point IDs:** `rag/store.py` assigns IDs with `enumerate()` from
   zero for each `upsert()`. Indexing another page therefore reuses IDs and can
   overwrite chunks from an earlier page. A persistent collection does not
   help if distinct chunks keep replacing each other.
3. **PDF page metadata:** `index_page()` supports a `_pdf_pages` field, but
   the current fetcher does not populate that field. As a result, PDF text
   falls through to whole-document chunking and chunks are labelled with the
   generic page value `1`, rather than the actual PDF page number.
4. **Stale data:** There is no expiry/version policy or refresh process for
   stored chunks. A saved chunk must not be treated as current bank information
   without checking its source and age.

## Conversation memory is separate

The active `SessionStore` in `agent/session.py` is in-memory only. It keeps
compact turn summaries and navigation hops, not full page contents. Its
defaults are:

- Up to 8 turns per conversation.
- 1 hour of inactivity before expiry.
- Up to 200 sessions in the process.
- A server restart clears these sessions.

`agent/memory_store.py` contains SQLite save/load helpers, but a code search
found no callers wiring those helpers into the active API/session flow. Do not
describe conversation memory as persistent until it is connected and tested.

Qdrant, if its dependencies are installed and indexing works, is a separate
local page-chunk store at `./qdrant_data`. It is not keyed to the one-hour
conversation lifetime.

## What the frontend shows

The frontend receives events from the backend and renders these sections:

| Frontend section | What the user sees |
|---|---|
| User question | The submitted question. |
| Interpretation | Only shown when a follow-up was rewritten or prior
  conversation context affected the request. |
| **Plan** | Sub-goals, their status/reason, planning rationale, and page/model
  call budget. |
| **How it got there** | Starting page and each chosen hop, link label, why it
  was chosen, URL, HTTP status, links/candidates, and model confidence. |
| **Final answer** | Template or model-composed response. When available, fact,
  analysis, and recommendation/judgment statements are distinguished. |
| Support/provenance | How many claim values were found on their cited pages;
  whether wording was model-written; unsupported sentences removed. |
| **Sources cited** | Clickable source URLs. |
| **Not found** | Requested fields the run could not verify. |

The extraction event is part of the backend flow, but it is not currently a
dedicated visible frontend section. If a run is blocked, runs out of budget,
or has no verified claims, the final panel can also show that limitation.

## Recommended next work: make Qdrant reduce repeated browsing safely

Implement in this order; the items below are recommendations, not claims that
they are already done.

### 1. Make RAG installable and observable

- Add compatible `qdrant-client` and `sentence-transformers` dependencies to
  `requirements.txt`.
- Install them into the same Python environment that launches Uvicorn.
- Log a clear RAG-ready/RAG-disabled status at startup or task start. Do not
  silently present a run as RAG-enabled if the store or embedding model failed
  to load.
- Keep a tested fallback path when RAG is unavailable.

### 2. Make saved chunks unique and replaceable

- Give each chunk a stable ID derived from its canonical source URL, actual
  page number (where available), and chunk index/content version.
- On refresh, replace/remove the old chunks for that source so deleted or
  shortened page content does not remain as stale tail chunks.
- Add tests that index two different pages and prove chunks from both remain,
  then refresh one page and prove only that page's old chunks are replaced.

### 3. Add retrieval before homepage navigation

For each new sub-goal:

```text
Question
   -> embed the question
   -> retrieve candidate chunks from Qdrant
   -> check score, source URL, language, and saved-at/expiry time
   -> if a strong candidate exists, fetch that official source directly
   -> verify the current page text and update its saved chunks
   -> answer from newly verified evidence
   -> otherwise, fall back to the existing homepage/link-navigation flow
```

This can save homepage/category/list-page fetches and link-selection model
calls. It may still make one request to the source page to verify freshness;
that is a deliberate trade-off between speed and stale answers. If the source
is unavailable, too old, or does not verify the requested fact, use the normal
live navigation instead.

Add a freshness policy (for example a configurable TTL) and store
`fetched_at`, canonical source URL, language, and content hash. Where supported,
HTTP validators such as ETag or Last-Modified can help check whether a page
changed without downloading it fully. Do not claim a cached fact is verified
unless the current page text supports it.

### 4. Preserve source/page attribution end to end

- Have the PDF extractor return text per PDF page so chunks retain the true
  page number.
- Carry the retrieved chunk's source URL and PDF page into validation, claims,
  citations, and the final answer.
- Add score and language filtering before deciding that a saved chunk is
  relevant.
- Show a small frontend status such as “Saved source found; checking live
  page” or “No suitable saved source; browsing from homepage” so users can
  understand why the run took a path.

### 5. Verify the behavior

Test at least:

- First question indexes a page; a later similar question retrieves its
  relevant chunk.
- A strong cached result opens the saved source directly instead of starting
  with homepage navigation.
- A changed/expired source is refreshed before answering.
- A weak or missing retrieval falls back to normal browsing.
- Qdrant/dependency failure produces an explicit RAG-disabled signal and
  preserves normal browsing.
- Arabic and English retrieval both preserve correct citations.

## Key files

- `api/app.py`, `api/runner.py`, `api/schemas.py` — HTTP API, task/session
  handling, and event shapes.
- `agent/loop.py` — plan, sub-goal, validation, synthesis, and answer flow.
- `agent/navigator.py`, `agent/link_selector.py` — live page navigation and
  link choice.
- `browsing/fetcher.py`, `browsing/extract_links.py` — HTML/PDF retrieval,
  parsing, and link extraction.
- `agent/session.py`, `agent/memory_store.py` — active in-memory conversation
  sessions and currently-unwired SQLite helpers.
- `agent/config.py` — default model, navigation budgets, answer options, and
  RAG settings.
- `frontend/index.html` — question input, progress display, answer, and source
  rendering.
- `rag/` — chunking, multilingual embeddings, Qdrant storage, and retrieval.


## RAG status (updated)

RAG is now effective: deps installed (qdrant-client, sentence-transformers), stable chunk IDs (no collisions), refresh replaces old chunks, per-PDF-page metadata, score + language filtering, opt-in pre-navigation retrieval (RAG_RETRIEVE_BEFORE_BROWSE). 13 new tests in tests/test_rag.py; full suite passes (exit 0). Server running on http://127.0.0.1:8000.

### What is next
- Enable RAG_RETRIEVE_BEFORE_BROWSE by default once navigation tests expect the saved-source hop.
- Frontend status badge for saved-source vs live browse.
- Re-vendor src/person_b and re-run validator_bench.py.
- Synonym layer or LLM-in-validation for the two fees-hub paraphrase cases.
