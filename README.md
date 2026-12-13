# Talent Market Scout Agent

An AI-powered talent market intelligence agent built with **Python**, **LangGraph**, **LangChain**, **Google Gemini**, **HTTPX**, **Adzuna Jobs API**, **Pydantic**, and **Streamlit**.

---

## 1. Project Overview

The **Talent Market Scout Agent** helps recruiters and hiring managers understand the external job market for a target role and location. Given a natural-language request, the agent extracts structured criteria using **Gemini 2.5 Flash**, pauses for **Human-in-the-Loop (HITL)** clarification via LangGraph `interrupt()` / `Command(resume=...)` whenever essential details are missing or ambiguous, retrieves real job postings from the **Adzuna Jobs API**, normalizes and deduplicates them, computes strictly separated salary/skills/employer/demand analytics, and delivers an interactive **Streamlit** dashboard with downloadable **JSON** and **Markdown** reports.

---

## 2. Key Features

- **Structured Request Parsing:** Extracts `role`, `location`, `experience_level`, and `employment_type` without guessing or fabricating missing fields.
- **Multi-Round HITL Clarification:** Pauses execution with `interrupt()`, preserves state in `MemorySaver` checkpoints keyed by `thread_id`, and resumes the same thread via `Command(resume=...)` up to a configurable attempt cap (`MAX_CLARIFICATION_ATTEMPTS`).
- **Real Job Retrieval & Deduplication:** Queries Adzuna via HTTPX with bounded pagination, HTML stripping, UTC date normalization, and primary/fallback deduplication.
- **Rigorous Market Analytics:** Separates salary cohorts by currency, pay period, and prediction status; extracts technical vs. soft skills with synonym normalization; tracks employer activity; and computes data-quality coverage metrics.
- **Evidence-Grounded Insights:** Uses deterministic analytics as the source of truth, with optional Gemini synthesis guarded against ungrounded numbers or unsupported labor-market claims.
- **Interactive Streamlit UI & CLI Runner:** Explore results visually, preview clearly labelled offline demo fixtures, and download validated JSON and Markdown reports.

---

## 3. Architecture & Workflow

```text
START
  │
  ▼
initialize ──▶ analyze_request (Gemini) ──▶ validate_request ◀────────────┐
                                                  │                       │
                                      [route_after_validation]            │
                                        ├── clarification_node (interrupt)┘
                                        ├── __end__ (failed / max attempts)
                                        └── prepare_search
                                              └── fetch_jobs (@tool -> AdzunaClient)
                                                    └── [route_after_fetch]
                                                          ├── __end__ (failed)
                                                          └── normalize
                                                                └── deduplicate
                                                                      └── analyze_market
                                                                            └── build_report ──▶ END
```

- **UI Session Lifecycle ([streamlit_app.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/ui/streamlit_app.py), [ui_service.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/ui/ui_service.py)):** Caches the compiled `StateGraph` + `MemorySaver` checkpointer via `@st.cache_resource` across Streamlit reruns while keeping each browser session's `active_thread_id`, `workflow_phase`, and `workflow_result` isolated in `st.session_state`.

---

## 4. Technology Stack

| Layer | Technology |
| :--- | :--- |
| Language | Python 3.11+ |
| Agent Orchestration | LangGraph (`StateGraph`, `interrupt`, `Command`, `MemorySaver`) |
| LLM Integration | LangChain (`@tool`) + `langchain-google-genai` (`gemini-3.5-flash-lite`) |
| Jobs API Client | HTTPX + Adzuna Jobs Search API |
| Validation & Config | Pydantic v2 + `pydantic-settings` + `python-dotenv` |
| Frontend UI | Streamlit + Pandas |
| Testing | Pytest + Streamlit `AppTest` |

---

## 5. Project Structure

```text
talent-market-scout/
├── app/
│   ├── agent/
│   │   ├── graph.py           # Compiled StateGraph with MemorySaver checkpointer
│   │   ├── nodes.py           # All workflow nodes & conditional routers
│   │   ├── session.py         # Thread ID & HITL start/resume lifecycle helpers
│   │   └── state.py           # TypedDict AgentState & create_initial_state()
│   ├── analysis/
│   │   ├── demand_analyzer.py
│   │   ├── employer_analyzer.py
│   │   ├── insights_generator.py
│   │   ├── report_builder.py  # Orchestrates analyzers + demo fixture helper
│   │   ├── report_exporter.py # JSON & Markdown serializers
│   │   ├── salary_analyzer.py
│   │   └── skills_analyzer.py
│   ├── core/
│   │   └── config.py          # pydantic-settings & SecretStr credential safety
│   ├── prompts/
│   │   ├── market_insights.py
│   │   └── request_analysis.py
│   ├── schemas/
│   │   ├── job.py             # JobPosting & JobSearchMetadata
│   │   ├── report.py          # TalentMarketReport & nested analysis schemas
│   │   └── request.py         # TalentSearchRequest & RequestExtractionResult
│   ├── tools/
│   │   ├── adzuna_client.py   # HTTPX client, retries, pagination & redaction
│   │   ├── job_normalizer.py  # HTML cleanup, normalization & deduplication
│   │   └── job_search.py      # LangChain @tool wrapper
│   └── ui/
│       ├── streamlit_app.py   # Stage 6 Streamlit application
│       └── ui_service.py      # UI controller, state sync & export formatting
├── tests/
│   ├── test_adzuna.py
│   ├── test_analysis.py
│   ├── test_graph.py
│   └── test_ui.py
├── outputs/                   # Exported reports (gitignored)
├── .env                       # Local API credentials (gitignored)
├── .env.example               # Placeholder environment template
├── .gitignore
├── requirements.txt
├── README.md
└── run.py                     # Interactive CLI runner
```

---

## 6. Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 7. Environment Configuration & API Credentials

Copy `.env.example` to `.env` and populate your real credentials (never commit `.env`):

```env
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TEMPERATURE=0.0
GEMINI_TIMEOUT_SECONDS=30.0
GEMINI_MAX_RETRIES=2
MAX_CLARIFICATION_ATTEMPTS=3

ADZUNA_APP_ID=your_adzuna_app_id_here
ADZUNA_APP_KEY=your_adzuna_app_key_here
ADZUNA_COUNTRY=gb
ADZUNA_RESULTS_PER_PAGE=20
ADZUNA_MAX_PAGES=3
ADZUNA_TIMEOUT_SECONDS=20.0

ENABLE_LLM_INSIGHTS=true
REPORTS_OUTPUT_DIR=outputs
```

- **Google Gemini API:** Required for natural-language request extraction and optional insight synthesis.
- **Adzuna Jobs API:** Register at [https://developer.adzuna.com/](https://developer.adzuna.com/) for an App ID and App Key. `ADZUNA_COUNTRY` must be an explicit 2-letter Adzuna code (default `gb`).

---

## 8. Running the Application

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
.\.venv\Scripts\python.exe run.py
# Or preview offline demo fixture export:
.\.venv\Scripts\python.exe run.py --demo-fixture
```

---

## 9. Using Demo Mode

When API keys are not yet configured, you can explore the full dashboard and download pipeline safely:
- **In Streamlit:** Click **Load Sample Demo Report** in the sidebar. Results are visibly labelled as **Sample Demo Fixture Mode** and never pretend to come from live Gemini or Adzuna calls. Live workflow failures never fall back silently to demo data.
- **In CLI:** Run `.\.venv\Scripts\python.exe run.py --demo-fixture`.

---

## 10. Example Request & Sample Report

**Example request:**
> `"Analyze the market for Python developers in London, UK, including salary ranges, in-demand skills, and top hiring companies."`

A generated report (`TalentMarketReport`) contains:
1. **Search Overview & Data Quality:** Target role/location, unique posting counts, and per-analyzer coverage/exclusions.
2. **Salary Analysis:** Comparable cohorts separated by currency, pay period, and `salary_is_predicted`, enforcing `min <= median <= max` and `min <= mean <= max` with sample sizes (`>= 2` required).
3. **Skills Mentioned:** Technical and soft skill frequencies (`mention_count`, share percentage, denominator) extracted from available titles and descriptions.
4. **Employer Activity:** Unique employer counts and open-role shares strictly within the retrieved snapshot.
5. **Hiring Demand Indicators:** Retrieved counts vs. provider-reported totals, employment types, categories, locations, and explicit title seniority.
6. **Market Insights & Limitations:** Grounded observations with supporting evidence plus dataset caveats.
7. **Downloads:** Validated `.json` (`application/json`) and 9-section `.md` (`text/markdown`) exports.

---

## 11. Running Tests

Run the entire deterministic Pytest suite (mocked Gemini, mocked HTTPX, and Streamlit `AppTest`; zero network calls or live keys required):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 12. Known Limitations

- **In-memory checkpointing only:** `MemorySaver` persists thread state across Streamlit reruns within a single server process, and does not persist across process restarts.
- **Snippet-only job descriptions:** Adzuna search responses commonly return description snippets, limiting full-text skill extraction.
- **Snapshot scope:** Counts reflect retrieved Adzuna listings for the configured `ADZUNA_COUNTRY` rather than the entire labor market or multi-period trends.
- **Live API validation:** Automated tests mock Gemini and Adzuna; live API execution requires configuring valid credentials in `.env`.
