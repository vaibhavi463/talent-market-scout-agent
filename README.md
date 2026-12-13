# Talent Market Scout Agent

An AI-powered talent market intelligence agent built with **Python**, **LangGraph**, **LangChain**, **Google Gemini**, **HTTPX**, **Adzuna Jobs API**, **Pydantic**, and **Streamlit**.

For a concise 1-page architectural overview, HITL design, honest failure modes, and production roadmap, see [WRITEUP.md](WRITEUP.md).

---

## 1. Project Overview

The **Talent Market Scout Agent** helps recruiters and hiring managers understand the live hiring market for any target role and location. Given a natural-language hiring request (for example, `"Data Analyst, Bangalore"` or `"Engineer, Texas"`), the agent:

1. Parses the request with **Google Gemini** (`gemini-3.5-flash-lite`, automatic fallback to `gemini-3.5-flash`) to extract `role`, `location`, `experience_level`, `employment_type`, `work_mode`, and `currency`.
2. Pauses for **Human-in-the-Loop (HITL)** clarification via LangGraph `interrupt()` / `Command(resume=...)` with 1–3 concise questions whenever essential details are missing or overly broad (e.g., `"Engineer, Texas"`).
3. Drafts a structured Pydantic **`SearchPlan`** (title variants, dynamically resolved 2-letter Adzuna `country_code` across 20 markets, lookback window `max_days_old`, target volume, and target currency).
4. Invokes the **`search_adzuna_jobs` LangChain `@tool`** via real LLM tool calling (`llm.bind_tools([search_adzuna_jobs])`) with bounded HTTPX pagination and exponential backoff on HTTP 429/5xx.
5. Evaluates posting volume on a **second conditional edge** (*"Enough postings?"*) and automatically broadens the search up to 2 retries when postings fall below `MIN_POSTINGS_THRESHOLD`.
6. Fans out retrieved postings (including >200-posting datasets) across parallel **`Send("analyze_batch", ...)`** chunks (40 postings per batch) for domain-agnostic skill & relevance extraction with cross-batch synonym merging.
7. Computes deterministic salary statistics (**median, P25–P75 middle 50%, pay disclosure rate %, hourly/monthly annualization, optional FX conversion**), posting recency (`7d`/`14d`/`30d`, median age), employer activity, **confidence tags (`High`/`Medium`/`Low`)**, **Hiring Outlook** (`Favourable` / `Competitive` / `Hard to fill`), actionable **Recommendations**, and full **Run Notes**.
8. Delivers an interactive **Streamlit** dashboard and CLI runner with validated **JSON** and **Markdown** brief exports.

---

## 2. Key Features

- **Structured Intake & Multi-Question HITL:** Extracts role, location, experience level, employment type, work mode (`remote`/`hybrid`/`on-site`), and currency (ISO-4217). Routes resumed free-form answers back through Gemini Q&A merge while preserving confirmed fields.
- **Dynamic 20-Country Adzuna Routing:** Automatically resolves cities, states, and countries across all 20 Adzuna markets (`Bangalore` → `in`, `Austin, Texas` → `us`, `London` → `gb`, `Berlin` → `de`, etc.) without relying on a single hardcoded country.
- **Real LLM Tool Calling + Broadening Loop:** `fetch_agent` binds `search_adzuna_jobs` via `llm.bind_tools(...)`; sparse results (`< MIN_POSTINGS_THRESHOLD`) trigger up to 2 broadening retries (relaxing optional filters, widening `max_days_old` 30→60→90 days, expanding title variants/location) and document any shortfall in `RunNotes`.
- **Parallel Batched Analysis (`Send` API):** Handles 200+ postings smoothly via parallel 40-posting chunks, cross-batch synonym merging (`Postgres` → `PostgreSQL`), and per-batch fallback to an expanded domain-agnostic taxonomy if a chunk times out.
- **Rigorous Compensation & Recency Analytics:** Reports pay disclosure %, median, P25–P75 middle 50%, annualized hourly/daily/weekly/monthly pay, optional FX conversion with logged assumptions, and 7d/14d/30d posting recency.
- **Confidence-Tagged Briefs & Run Notes:** Every insight carries an explicit `High`/`Medium`/`Low` confidence tag and backing posting count (`n`), paired with structured `HiringOutlook`, `BriefRecommendations`, and full Q&A/telemetry `RunNotes`.
- **Cross-Session Preference Memory (Bonus):** Uses LangGraph `InMemoryStore` keyed by `user_id` to remember preferred `currency` and `work_mode` across separate sessions/threads.
- **Optional Plan-Approval Pause (Bonus):** Set `ENABLE_PLAN_APPROVAL_PAUSE=true` to enable a second HITL pause to review or edit the drafted `SearchPlan` before executing live API searches.

---

## 3. Architecture & Workflow

```text
START
  │
  ▼
initialize (Store recall) ──▶ analyze_request (Gemini) ──▶ validate_request ◀──────────┐
                                                                │                      │
                                                  [Decision #1: Request clear?]        │
                                                    ├── No  ──▶ clarification_node ────┘
                                                    │           (interrupt() / resume)
                                                    ├── Terminal error ──▶ END
                                                    └── Yes ──▶ plan_search (SearchPlan)
                                                                  │
                                                                  ├── (optional) approve_plan
                                                                  ▼
                                                                fetch_agent (llm.bind_tools)
                                                                  │
                                                                  ▼
                                                                execute_tools (@tool Adzuna)
                                                                  │
                                                                  ▼
                                                                deduplicate_and_check
                                                                  │
                                                  [Decision #2: Enough postings?]
                                                    ├── No (retries < 2) ──▶ broaden_search ──▶ fetch_agent
                                                    ├── Failed ──▶ END
                                                    └── Yes (or max retries) ──▶ Send("analyze_batch") x N
                                                                                   │ (40 postings/chunk)
                                                                                   ▼
                                                                                 merge_and_analyze
                                                                                   │
                                                                                   ▼
                                                                                 write_brief (Store save) ──▶ END
```

- **UI Session Lifecycle ([app/ui/streamlit_app.py](app/ui/streamlit_app.py), [app/ui/ui_service.py](app/ui/ui_service.py)):** Caches the compiled `StateGraph` + `MemorySaver` + `InMemoryStore` via `@st.cache_resource` across Streamlit reruns while keeping each browser session's `active_thread_id`, `user_id`, `workflow_phase`, and `workflow_result` isolated in `st.session_state`.

---

## 4. Confidence Tag Thresholds

Every insight in the generated Talent Market Brief is deterministically tagged using explicit, auditable thresholds:

| Confidence | Rule |
| :--- | :--- |
| **High** | `>= 20` backing postings, `>= 40%` dataset coverage, complete non-partial retrieval, no broadening required |
| **Medium** | `5–19` backing postings, **or** `>= 20` postings with `< 40%` coverage, partial retrieval, broadening applied, or provider-predicted salaries |
| **Low** | `< 5` backing postings or insufficient comparable observations |

---

## 5. Technology Stack

| Layer | Technology |
| :--- | :--- |
| Language | Python 3.11+ |
| Agent Orchestration | LangGraph (`StateGraph`, `interrupt`, `Command`, `Send`, `MemorySaver`, `InMemoryStore`) |
| LLM Integration | LangChain (`@tool`, `bind_tools`, `with_structured_output`) + `langchain-google-genai` (`gemini-3.5-flash-lite` + fallback `gemini-3.5-flash`) |
| Jobs API Client | HTTPX + Adzuna Jobs Search API (20 countries) |
| Validation & Config | Pydantic v2 + `pydantic-settings` + `python-dotenv` |
| Frontend UI | Streamlit + Altair + Pandas (editorial light theme) |
| Testing | Pytest + Streamlit `AppTest` |

---

## 6. Project Structure

```text
talent-market-scout-agent/
├── .streamlit/
│   └── config.toml            # Light editorial Streamlit theme defaults
├── app/
│   ├── agent/
│   │   ├── graph.py           # Compiled StateGraph (MemorySaver + InMemoryStore + Send)
│   │   ├── nodes.py           # Workflow nodes, LLM tool calling, broadening, batch fan-out
│   │   ├── session.py         # Thread ID, user_id & HITL start/resume lifecycle helpers
│   │   └── state.py           # TypedDict AgentState & create_initial_state()
│   ├── analysis/
│   │   ├── demand_analyzer.py # Volume breakdowns + 7d/14d/30d recency & median age
│   │   ├── employer_analyzer.py
│   │   ├── insights_generator.py # Confidence tags, HiringOutlook, Recommendations & grounding
│   │   ├── report_builder.py  # Orchestrates analyzers, RunNotes & demo fixture helper
│   │   ├── report_exporter.py # Validated JSON & 9-section Markdown serializers
│   │   ├── salary_analyzer.py # Median, P25–P75, pay disclosure %, annualization & FX
│   │   └── skills_analyzer.py # Batched LLM merge + expanded fallback taxonomy
│   ├── core/
│   │   ├── config.py          # pydantic-settings & SecretStr credential safety
│   │   ├── geo.py             # 20-country Adzuna resolver, currency map & FX helper
│   │   └── llm.py             # Centralized Gemini factory & primary->fallback retry
│   ├── prompts/
│   │   ├── batch_analysis.py
│   │   ├── market_insights.py
│   │   ├── request_analysis.py
│   │   └── search_planning.py
│   ├── schemas/
│   │   ├── job.py             # JobPosting & JobSearchMetadata
│   │   ├── report.py          # TalentMarketReport, HiringOutlook, BriefRecommendations, RunNotes
│   │   └── request.py         # TalentSearchRequest, RequestExtractionResult, SearchPlan
│   ├── tools/
│   │   ├── adzuna_client.py   # HTTPX client, max_days_old, backoff retries & redaction
│   │   ├── job_normalizer.py  # HTML cleanup, normalization & deterministic deduplication
│   │   └── job_search.py      # LangChain @tool wrapper with dynamic country resolution
│   └── ui/
│       ├── streamlit_app.py   # Editorial light-mode Streamlit dashboard UI
│       ├── theme.py           # Editorial CSS tokens, range bar & Altair helpers
│       └── ui_service.py      # UI controller, state sync & export formatting
├── samples/
│   ├── clear_data_analyst_bangalore/
│   │   ├── brief.json
│   │   └── brief.md
│   └── ambiguous_engineer_texas/
│       ├── brief.json
│       ├── brief.md
│       └── clarification_transcript.md
├── tests/
│   ├── test_adzuna.py
│   ├── test_analysis.py
│   ├── test_graph.py
│   └── test_ui.py
├── outputs/                   # Local runtime exports (gitignored)
├── .env                       # Local API credentials (gitignored)
├── .env.example               # Placeholder environment template
├── .gitignore
├── requirements.txt
├── README.md
├── WRITEUP.md                 # 1-page technical write-up
└── run.py                     # Interactive CLI runner (supports --demo-fixture & --save-sample)
```

---

## 7. Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 8. Environment Configuration & API Credentials

Copy `.env.example` to `.env` and populate your real credentials (never commit `.env`):

```env
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.5-flash
GEMINI_TEMPERATURE=0.0
GEMINI_TIMEOUT_SECONDS=30.0
GEMINI_MAX_RETRIES=2
MAX_CLARIFICATION_ATTEMPTS=3

ADZUNA_APP_ID=your_adzuna_app_id_here
ADZUNA_APP_KEY=your_adzuna_app_key_here
ADZUNA_COUNTRY=gb
ADZUNA_RESULTS_PER_PAGE=50
ADZUNA_MAX_PAGES=5
ADZUNA_TIMEOUT_SECONDS=20.0
ADZUNA_RETRY_BACKOFF_SECONDS=0.75

MIN_POSTINGS_THRESHOLD=10
MAX_SEARCH_RETRIES=2
ANALYSIS_BATCH_SIZE=40
ENABLE_PLAN_APPROVAL_PAUSE=false
ENABLE_LLM_TOOL_CALLING=true
ENABLE_LLM_BATCH_ANALYSIS=true
ENABLE_LLM_INSIGHTS=true
REPORTS_OUTPUT_DIR=outputs
```

- **Google Gemini API:** Obtain a key from [Google AI Studio](https://aistudio.google.com/apikey). `gemini-3.5-flash-lite` is the live-verified primary model with `gemini-3.5-flash` configured as an automatic fallback.
- **Adzuna Jobs API:** Register at [developer.adzuna.com](https://developer.adzuna.com/) for an App ID and App Key. Country routing is resolved automatically from the requested location (`ADZUNA_COUNTRY` is used only as fallback when location is generic such as `"Remote"`).

---

## 9. Running the Application

### Streamlit Web UI

```powershell
streamlit run app/ui/streamlit_app.py
```

Or using the project virtual environment directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/ui/streamlit_app.py
```

### Terminal Runner (CLI)

```powershell
.\.venv\Scripts\python.exe run.py "Data Analyst, Bangalore"
.\.venv\Scripts\python.exe run.py "Engineer, Texas"
# Save a structured sample bundle under samples/<name>/:
.\.venv\Scripts\python.exe run.py --save-sample my_sample "Data Analyst, Bangalore"
# Preview offline demo fixture export without API keys:
.\.venv\Scripts\python.exe run.py --demo-fixture
```

---

## 10. Real Sample Runs

Two live end-to-end sample runs generated with real Gemini + Adzuna APIs are committed under [`samples/`](samples/):

1. **Clear Request — `"Data Analyst, Bangalore"`:**
   - [samples/clear_data_analyst_bangalore/brief.md](samples/clear_data_analyst_bangalore/brief.md)
   - [samples/clear_data_analyst_bangalore/brief.json](samples/clear_data_analyst_bangalore/brief.json)
   - Auto-resolved `country_code="in"` (Adzuna India), fetched 199 live postings (`185` relevant after filtering `14` off-role listings) across 5 parallel batches, and produced grounded INR compensation (`median 1,450,000`, `middle 50% 1,175,000–1,775,000`, `5.9%` explicit pay disclosure) plus posting recency and confidence-tagged insights.

2. **Ambiguous Request with HITL Clarification — `"Engineer, Texas"`:**
   - [samples/ambiguous_engineer_texas/clarification_transcript.md](samples/ambiguous_engineer_texas/clarification_transcript.md)
   - [samples/ambiguous_engineer_texas/brief.md](samples/ambiguous_engineer_texas/brief.md)
   - [samples/ambiguous_engineer_texas/brief.json](samples/ambiguous_engineer_texas/brief.json)
   - Paused on LangGraph `interrupt()` with 2 targeted questions (engineering discipline + Texas city vs. statewide), resumed with `"Software Engineer in Austin, Texas, USD"`, auto-resolved `country_code="us"` (Adzuna US), fetched `250` live postings across 7 parallel batches (`>200` posting batching), separated explicit (`n=48`, `19.2%` disclosure, median `$167,445`, middle 50% `$135,000–$198,388`) from provider-predicted (`n=202`) compensation, and recorded the full Q&A in `RunNotes`.

---

## 11. Running Tests

Run the entire deterministic Pytest suite (125 tests covering graph routing, HITL interrupt/resume, Decision #2 broadening, LLM tool calling, 240-posting `Send()` batching, `InMemoryStore` preference recall, Adzuna HTTPX client/backoff, analyzers, and Streamlit `AppTest` — zero live network calls required):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 12. Known Limitations

- **In-memory state persistence:** `MemorySaver` and `InMemoryStore` preserve HITL checkpoints and user preferences within a running server process, and do not persist across process restarts.
- **Snippet-only job descriptions:** Adzuna search responses return truncated description snippets, which limits recall for skills mentioned only late in a full job description.
- **Single-snapshot scope:** Posting counts and recency reflect a live API snapshot rather than multi-month historical market trends.
- **Indicative static FX rates:** When cross-currency conversion is requested, static indicative FX rates are applied and logged explicitly in `RunNotes.assumptions`.
