# Banque Misr Research Assistant — Presentation Notes (5 minutes)

## 1. What the assistant does

The user asks a question about Banque Misr. The assistant makes a plan,
navigates the bank's public website, reads relevant HTML pages or PDFs,
validates facts against fetched page text, and returns a grounded answer with
sources.

The assistant does **not** begin with a pre-built copy of the whole website.
The normal path starts at the homepage and discovers useful pages by following
links. Qdrant can save page chunks for reuse, but the cache-first shortcut is
currently disabled by default; see the RAG section below.

## 2. End-to-end flow

```text
Question in frontend
  -> POST /api/tasks (question + conversation session ID)
  -> resolve follow-up using earlier conversation summaries, if any
  -> plan question into sub-goals
  -> for each sub-goal:
       optionally check saved Qdrant chunks (cache-first is OFF by default)
       fetch homepage
       parse page text and discover links
       rank candidate links structurally
       ask LLM which offered link best fits the sub-goal
       fetch chosen page and validate its content
       repeat until answered, no useful link remains, or a budget is reached
  -> extract claims and verify them against pages fetched in this run
  -> compose answer from verified claims; remove unsupported prose
  -> stream plan, hops, answer, and sources to the frontend
```

Main code: `api/runner.py`, `agent/loop.py`, `agent/navigator.py`.

## 3. How the assistant reads links

On every fetched HTML page:

1. BeautifulSoup parses the page using `lxml` when available.
2. The link extractor looks for elements with an `href` attribute. This includes
   the site's custom navigation elements, not only standard `<a>` tags.
3. It builds a useful label for each link, preferring visible text, then a
   heading, image alt text, accessibility/title labels, and finally the URL
   path as a fallback.
4. It records whether the link came from the navigation, page body, or footer.
   The region is metadata, not a reason to discard the link.
5. It resolves relative URLs and removes unusable targets: non-web links,
   off-domain pages, static assets, fragments, duplicates, and links excluded
   by the language policy.
6. It flags likely PDF/document links for the model. The flag is a hint, not
   proof that the target really is a PDF.

This keeps the candidate list focused on fetchable Banque Misr pages while
preserving links from the footer and other regions that may contain fees,
policies, or documents.

Code: `browsing/extract_links.py`.

## 4. How it chooses the next link

The navigator keeps a **frontier**: links discovered on all pages visited so
far. It can choose a link discovered on an earlier page; it does not have to
follow only links on the current page.

### Stage A — structural ranking in Python

Python removes already-visited links and gives the remaining candidates a
structural score. The score does **not** compare link text with the question.
Its signals include:

- Link is on the current page: **+3.0**
- Recently discovered: up to **+1.0**, decreasing with age
- Found in page body: **+0.5**; footer: **+0.25**; navigation: **+0.0**
- Navigation link after the first hop: **−0.75**
- Link offered before but not selected: **−0.5 per offer**
- Link is an alternate URL for an already visited page: **−1.5**
- Link language differs from the request: **−1.0**

These are ranking hints only. In particular, a footer link is not automatically
discarded, and a previously offered link is demoted rather than permanently
removed.

The agent offers at most **50 candidates** to the model. It also reserves
candidate-list space for footer and navigation links so that body links cannot
crowd those regions out completely.

### Stage B — semantic choice by the LLM

The configured LLM receives the sub-goal and the ranked candidate list:
link number, label, region, URL path, and a PDF marker when applicable. It
chooses a **number from that list**, not a new URL. This prevents a model from
inventing a destination that was never present on the website.

The model may respond:

- **follow** — fetch the selected link next.
- **arrived** — the current page appears to be the destination, so stop
  walking. This is only a route decision; it does **not** mean the answer was
  verified.
- **none** — no offered link looks useful.

The page validator separately checks whether the current page actually
supports the sub-goal. Only validation can mark it resolved.

**In one sentence:** Python prioritizes a diverse, sensible shortlist; the LLM
judges which shortlisted destination is most likely to answer the question.

Code: `agent/link_selector.py`, `agent/navigator.py`,
`agent/config.py`.

## 5. How browsing and PDF fetching work

### HTML

- `requests` fetches the selected page, respecting robots rules and per-host
  pacing, with a limited retry for transient failures.
- BeautifulSoup and `lxml` remove scripts and other non-content markup and
  convert the page into readable text. HTML tables are rendered row by row to
  preserve their relationships better than plain text extraction.
- The raw HTML is also used to discover links for the next navigation step.
- Playwright is optional. It is attempted only when the page looks
  under-rendered; it is not used for every request.

### PDFs and other document links

1. A link ending in `.pdf` or pointing to the site's media path is marked as a
   **possible** document. Some media links are images, so the URL alone is not
   trusted.
2. When that link is selected, the normal fetcher downloads its target.
3. The fetcher confirms PDF content using the HTTP `Content-Type` and/or the
   `%PDF-` file signature. It can identify a PDF even when the URL has no
   `.pdf` extension.
4. `pdfplumber` is preferred for PDFs up to 25 pages because it can preserve
   table layout. For longer PDFs, `pypdf` is tried first for speed; the text is
   flatter and column alignment may be lost.
5. Extracted PDF text is split per real page before RAG chunking, so saved
   chunks can retain their PDF page number.
6. Arabic PDF text has right-to-left order and ligature handling. There is no
   OCR: image-only scanned PDFs may be unreadable.

Code: `browsing/fetcher.py`, `browsing/config.py`.

## 6. Models

The current default in `agent/config.py` is:

- **LLM provider:** Groq
- **LLM model:** `openai/gpt-oss-120b`
- **Embedding model (separate from the LLM):**
  `intfloat/multilingual-e5-small`, 384 dimensions

The configured LLM is used for model-powered follow-up resolution, planning,
link selection, and final-answer wording. A model-based extraction fallback is
available but disabled by default (`LLM_EXTRACTION_FALLBACK = False`).

Answer wording is based on verified claims. Unsupported model-written
sentences are removed by grounding checks; a template answer is kept as a
fallback.

## 7. RAG / Qdrant: what happens now

When RAG dependencies are available and `RAG_ENABLED = True`:

- Each fetched HTML page or PDF is split into **700-character chunks** with
  **100-character overlap**.
- Each chunk is embedded locally with the multilingual E5 model.
- Chunks, source URL, page number, and language are stored in the local Qdrant
  collection `bm_chunks` under `./qdrant_data`.
- The search embeds the sub-goal and retrieves up to **5** similar chunks.
- A minimum similarity score of **0.3** filters weak chunks. Although a
  language check exists in the integration code, the current Qdrant search
  result does not return the stored language field, so that filter cannot
  currently exclude cross-language results.
- During ordinary navigation, retrieved chunks are added to the text being
  validated. Stable chunk IDs let a refreshed source replace its earlier
  chunks.

### Important: cache-first browsing is implemented but switched off

`RAG_RETRIEVE_BEFORE_BROWSE = False` by default. Therefore, a new sub-goal
normally still starts from the homepage. It indexes/retrieves during the run,
but does not use saved Qdrant results to skip the homepage path.

If cache-first is enabled, the intended behavior is:

```text
Question -> search saved chunks -> fetch the best saved source directly
         -> validate the live page -> answer if verified
         -> otherwise fall back to normal homepage/link navigation
```

This can avoid fetching the homepage and intermediate category pages and can
save link-selection LLM calls. It still fetches the saved source live, so a
cached answer is checked against current content before being returned.

## 8. What the frontend shows

- **Plan:** sub-goals, status, reasoning, and usage budget.
- **How it got there:** each fetched page, chosen link, reason for choosing it,
  candidate counts, and confidence.
- **Final answer:** the answer built from verified claims.
- **Support/provenance:** claim support, whether wording was model-written, and
  whether unsupported sentences were removed.
- **Sources cited:** clickable URLs for evidence.
- **Not found:** requested fields the run could not verify.

Progress is streamed over Server-Sent Events (SSE). The frontend polls task
status if streaming is unavailable.

## 9. Limits and next improvement

- Per sub-goal: up to **5 link hops** and **15 pages**.
- Across a whole plan: up to **25 fetched pages** and **12 LLM calls**.
- Up to **4 sub-goals** including expansions.
- The frontend currently shows navigation hops and final answer, but does not
  show a dedicated RAG panel indicating cache hit/miss.
- Return the stored `language` field from Qdrant search results before claiming
  that cross-language filtering is effective.
- For a demo of saved-source acceleration, enable
  `RAG_RETRIEVE_BEFORE_BROWSE`, then test both cases: a matching saved source
  should be fetched and verified directly; a missing/weak result must fall back
  to homepage navigation.
- RAG requires `qdrant-client` and `sentence-transformers` in the same Python
  environment that runs Uvicorn. They are listed in `requirements.txt`; verify
  the selected interpreter has them installed.

## 10. Suggested presentation explanation

> “The system first extracts and cleans links from each Banque Misr page. A
> Python ranking step prioritizes fresh, relevant-in-structure links and
> protects footer/navigation links from being dropped. Then the language model
> compares the question with up to 50 real links and picks one by list number,
> so it cannot invent a URL. The fetcher opens the selected page; if it is a
> PDF, it confirms that from the response and extracts its text. A separate
> validator checks whether the page really answers the question. Qdrant can
> remember page chunks and retrieve a source for later questions, but the
> cache-first shortcut is currently off by default; when enabled, it checks the
> saved source live and falls back to normal browsing if it cannot verify it.”
