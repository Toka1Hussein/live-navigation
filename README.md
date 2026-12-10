# BM Agent — Live research across Egyptian banks

BM Agent answers Arabic and English questions using public bank pages. It identifies the requested bank, plans what to look up, navigates its website, extracts relevant evidence and shows the answer with sources. The same flow handles a single bank and comparisons.

## Quick start

Run these commands from the directory that contains this README, `requirements.txt` and `api/`. In a fresh PowerShell terminal:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-browser.txt
.\.venv\Scripts\python.exe -m playwright install chromium
```

An existing virtual environment can be reused. In the nested workspace setup, the existing interpreter may be at `..\.venv\Scripts\python.exe`. Use the same interpreter for installing dependencies and starting the API.

Create or update a local `.env` beside this README:

```dotenv
BM_LLM_PROVIDER=groq
BM_LLM_MODEL=openai/gpt-oss-20b
BM_LLM_FALLBACK_ENABLED=false
GROQ_API_KEY=<your Groq key>
BM_PLAYWRIGHT_CHANNEL=auto
```

Keep the key in your local environment or ignored `.env`. Environment variables set in the terminal take precedence over `.env`. The explicit model setting here selects GPT-OSS 20B on Groq even when the source-code default is different. With fallback disabled, this setup uses Groq only.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8002
```

Open [the chat](http://127.0.0.1:8002/) and check [API health](http://127.0.0.1:8002/api/health) for the selected provider and model. Health reports whether a key is configured. A real query tests the provider's quota and connectivity. Leave Uvicorn running while you use the chat and restart it after changing model or browser settings.

## Try a query

| Question | Expected flow |
|---|---|
| What types of personal banking products does CIB offer? | Finds CIB's personal banking pages and returns supported product categories. |
| ما أنواع شهادات الادخار المتاحة في المصرف العربي الدولي؟ | Routes to AIB and looks for its certificate pages. |
| ما أنواع القروض المتاحة في بنك مصر وما أسعار الفائدة؟ | Looks for loan products and their published rates. The answer can retain product names when rates are missing. |
| قارن سعر شراء وبيع الدولار في CIB وبنك مصر والبنك الأهلي المصري | Checks each bank independently and displays comparable verified rates when available. |
| والحد الأدنى لمدة السداد؟ | Can reuse the bank and subject from a relevant earlier turn. |

## Supported banks and routing

| Bank | Example aliases | Starting site |
|---|---|---|
| CIB | Commercial International Bank, البنك التجاري الدولي | [CIB](https://www.cibeg.com/) |
| QNB Egypt | QNB, Qatar National Bank, الأهلي القطري | [QNB Egypt](https://www.qnb.com.eg/) |
| National Bank of Egypt | NBE, البنك الأهلي المصري, بنك الأهلي | [NBE](https://www.nbe.com.eg/) |
| Banque Misr | Bank Misr, Bank Masr, بنك مصر | [Banque Misr](https://www.banquemisr.com/) |
| Arab International Bank | AIB, المصرف العربي الدولي | [AIB](https://www.aib.com.eg/) |
| Arab African International Bank | AAIB, البنك العربي الأفريقي | [AAIB](https://www.aaib.com/) |

The current registry has 37 banks. [`agent/bank_sites.json`](agent/bank_sites.json) holds names, aliases and public homepage URLs, including a localized homepage where configured. To extend coverage, add a bank to that registry and test its aliases and a representative query. Product routes are discovered during navigation. All registered banks use the same navigation pipeline.

An explicit bank in the latest question determines the live lookup. The session can supply the bank for a genuine follow-up. If the API cannot identify a bank, the chat asks for its name. For a comparison, each bank is researched within its own site scope, so evidence from one bank cannot stand in for another.

## From the question to the final answer

1. **Interpret the latest question.** The session resolver identifies follow-ups and uses relevant chat history where needed. The topic checks protect explicit new banking questions from being rewritten into an earlier subject.
2. **Plan the lookup.** The configured model decomposes the task into subgoals, with a keyword planner available as a fallback. The loop checks the plan against the requested topic. A request for both loan options and interest rates can get separate evidence checks, allowing a partial answer.
3. **Read the homepage and discover candidates.** The fetcher first tries HTTP, extracts page text and links, and can render JavaScript pages with Playwright. When an unresolved page lacks a suitable candidate, bounded menu discovery inspects typical navigation elements. It can hover over menu items and open declared expandable controls to reveal links such as a Retail menu's Loans or Time Deposits entries.
4. **Rank links and visit the next page.** Structural and topic signals prioritize plausible candidates. The model chooses among the candidates and gives a reason shown in the hop trace. Links stay in the selected bank's domain scope. Page, hop and model-call budgets bound research. Candidate quality depends on the labels and structure the site exposes.
5. **Extract and validate evidence.** The validator looks for the fields relevant to the subgoal. Structured extraction and a model-based fallback can read relevant page text, including Arabic. Topic checks and the acceptance gate can keep navigation going when a page provides a weak match. Loan rate extraction looks for values labeled as loan interest. Exchange-rate extraction preserves the relationship between a currency pair, buy and sell values, and a channel such as cash or transfers when indicated. PDF support uses text/table extraction through pdfplumber and pypdf.
6. **Compose and cite the result.** The loop synthesizes supported claims, then can ask the model to compose readable prose from them. Attribution checks claim values against cited page text. Grounding checks can remove unsupported figures and statements. If composition is unavailable, the extracted values can still be shown through the template. A page can appear in the route without qualifying for **Sources Cited**. A comparison can show a verified row for one bank and an explicit gap for another.

The chat exposes **Interpreting as** when context resolution is surfaced, **Plan**, **How it got there**, **Final Answer**, **Sources Cited**, and **Not Found** when information is missing. The verification bar measures whether extracted values appear in the cited evidence. Derived analysis can still contain interpretation errors, and semantic mismatches remain possible even when a value appears on a page.

## Playwright and blocked sites

Install Playwright into the same Python environment as Uvicorn. Set one of these values in `.env`:

| `BM_PLAYWRIGHT_CHANNEL` | Browser |
|---|---|
| `auto` | Tries installed Chrome, then Edge, then Playwright Chromium if the previous browser fails to start. |
| `chrome` | Uses installed Google Chrome. |
| `msedge` | Uses installed Microsoft Edge. |
| `chromium` | Uses Playwright Chromium. Install it with the quick-start command. |

Browser rendering handles JavaScript shells and dynamic menus. Confirmed access-denial pages cause the live lookup for that site to stop. A site can return HTTP 200 with an access-denial page and zero usable links. QNB Egypt and AAIB previously showed this behavior for app requests. Access can differ between a normal browser session and the app, and can change between runs.

If the page opens in your browser, use **Analyze a page you opened** from the blocked or no-verified-answer result:

1. Open the relevant public product page on the bank's official website.
2. Paste the product page URL and the visible text or table rows, including headers, units and any date that applies.
3. Submit the original question for that one bank. The app validates that the URL belongs to the named bank, analyzes the supplied text and labels the hop and source as supplied by the user. The URL is used for attribution and is not fetched during that analysis.

Paste public product information only. The configured LLM can receive the text. The API accepts up to 30,000 characters of pasted text.

## Models and configuration

| Setting | Use |
|---|---|
| `BM_LLM_PROVIDER` | Selects the model provider. The quick start uses `groq`. |
| `BM_LLM_MODEL` | Overrides the selected provider's configured model. |
| `BM_LLM_FALLBACK_ENABLED` | Controls provider failover. When enabled and both keys are configured, Groq and Gemini can fail over for quota or overload errors. |
| `GROQ_API_KEY` | Key for Groq. |
| `GEMINI_API_KEY` | Key for the optional Gemini provider. |
| `BM_PLAYWRIGHT_CHANNEL` | Chooses the browser as described above. |
| `BM_LOG_LEVEL` | Controls server logging verbosity. |
| `BM_RECORD_DIR`, `BM_REPLAY_DIR` | Save and replay task event streams for demos. Leave replay unset in the environment and `.env` for a live run. |

The selected model can support planning, link selection, extraction and composition. The Python pipeline controls bank scope, candidate pre-ranking, budgets and evidence checks. A provider quota error concerns the model request. A blocked-site result concerns the bank page response. Switching providers changes the model and leaves website access independent.

The API also supports Ollama. Run Ollama locally, use `ollama list` to find an installed model, set `BM_LLM_PROVIDER=ollama` and set `BM_LLM_MODEL` to its installed name. Playwright can still handle websites while Ollama handles model calls. Gemini, Claude and OpenAI adapters also exist. See [`agent/config.py`](agent/config.py) and [`agent/llm.py`](agent/llm.py) for defaults, SDK construction and retries. The API quick-start dependencies cover Groq and Gemini. Claude and OpenAI selections may require their respective Python SDKs.

## RAG and replay

RAG can index page text into local Qdrant storage using multilingual E5 embeddings. The optional retrieval-before-browse setting is off by default. If enabled, a saved source can become a candidate for a fresh fetch and validation. `agent/config.py` controls the RAG settings and `agent/rag_integration.py` connects them to navigation. Supplied-page analysis skips RAG and recording/replay.

For a demo, set `BM_RECORD_DIR` before starting the server and run a query. To play a matching recorded run back, set `BM_REPLAY_DIR` and restart. The UI labels replayed results.

## API and project layout

| Endpoint | Purpose |
|---|---|
| `GET /` | Serves the chat UI. |
| `GET /api/health` | Reports provider, model and worker status. |
| `POST /api/sessions` | Creates a conversation session. |
| `POST /api/tasks` | Queues a question and returns a task and session ID. Supports `task`, optional `session_id`, `language` and `provided_page` with `url` and `text`. |
| `GET /api/tasks/{task_id}` | Polls task state, plan, hops and result. |
| `GET /api/tasks/{task_id}/stream` | Streams progress and results using Server-Sent Events. |
| `GET /docs` | Opens FastAPI's interactive API docs. |

| Path | Responsibility |
|---|---|
| [`api/`](api/) | FastAPI routes, task workers, event schemas and demo replay. |
| [`frontend/index.html`](frontend/index.html) | Chat UI with Arabic/RTL rendering, live progress, citations and supplied-page input. No frontend build step. |
| [`browsing/`](browsing/) | HTTP fetching, domain controls, HTML and PDF text extraction, link normalization, and Playwright rendering and menu discovery. |
| [`agent/`](agent/) | Routing, session context, plan, navigation, link ranking, targeted extraction, synthesis and grounding. |
| [`src/person_b/`](src/person_b/) | Vendored planning, validation, extraction, reasoning and attribution components. Local changes are documented in [PATCHES.md](src/person_b/PATCHES.md). |
| [`rag/`](rag/) | Page chunking, multilingual embeddings, retrieval and local vector storage. |
| [`tests/`](tests/) and [`fixtures/`](fixtures/) | Offline regression tests, synthetic pages and snapshots used as fixtures. |
| [`scripts/`](scripts/) and [`examples/`](examples/) | Fixture capture, navigation inspection, validation benchmark and integration smoke check. |

## Architecture (flow)

```mermaid
flowchart TD
  Q[User question] --> S[Session resolver]
  S --> P[Planner: sub-goals]
  P --> N[Navigator per sub-goal]
  N --> F[Fetcher: HTTP/Playwright/PDF]
  F --> V[Validator + acceptance gate]
  V -->|resolved| Syn[Synthesis + composition]
  V -->|not resolved| L[Link selector LLM] --> N
  Syn --> G[Grounding check]
  G --> A[Final answer + sources]
```

## Run

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8002
```

## Key limits

- MAX_HOPS=10, MAX_PAGES=18 per sub-goal
- MAX_SUB_GOALS=4, LOOP_MAX_PAGES=25, LOOP_MAX_LLM_CALLS=12 global
- MAX_PLANNED_SUB_GOALS=3
- Default model: Groq `openai/gpt-oss-120b` (configurable)
- RAG: chunks 700 chars / 100 overlap, top-5, min score 0.3

Run these commands with the API's Python environment:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m browsing.extract_links fixtures/synthetic
.\.venv\Scripts\python.exe -m browsing.fetcher "fixtures/synthetic/*.html"
```

The inspection commands read local fixtures. `scripts/save_fixtures.py` makes live site requests to refresh snapshots. `scripts/live_navigate.py --help` shows the standalone single-subgoal navigation options. Use the chat/API to exercise multi-bank routing.

| Symptom | What to check |
|---|---|
| Uvicorn shows `Application shutdown complete` | The process exited. Read the preceding terminal lines for the cause and start it again on an available port. |
| Health shows an unexpected provider or model | Check the current terminal's environment overrides, restart Uvicorn and confirm the port you opened. |
| Groq reports `429` or asks for a tier upgrade | Check the model's quota or reset window. The quick start selects GPT-OSS 20B explicitly. Its own limit still applies. |
| Hop 0 shows zero links or `no_candidates` | Check whether the run reported access denial, a fetch/render failure, or a page without usable links. Verify Playwright and its browser are installed in the API environment. |
| The plan looks right but the final answer is incomplete | Open the hop trace and see whether the agent reached a page with the requested fields. A product page may list names without rates. Only verified findings should appear as facts. |
| A bank opens manually but the app shows a block | Use the supplied-page flow with relevant public content from the official site. |

## Backend

FastAPI (`api/app.py`) exposes sessions/tasks/SSE. `api/runner.py` runs each task in a background worker. `agent/loop.py` drives planning, navigation, validation, synthesis. `agent/navigator.py` fetches pages (HTTP/Playwright/PDF) and ranks links. `agent/llm.py` builds the configured provider client. State is in-memory sessions; Qdrant stores page chunks for RAG.

## Current boundaries

Coverage can vary by bank, section and query. Site redesigns can change which links browsers expose, and dynamic links may use controls the generic menu discovery does not recognize. CAPTCHA, access-denial pages, information behind login and values absent from public pages can leave a subgoal unresolved. Link ranking and answer formatting remain areas for improvement. For live rates, read the bank source and any published date or channel alongside the result.
