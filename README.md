# Talent Market Scout Agent

An AI-powered talent market intelligence agent built with **Python**, **LangGraph**, **LangChain**, **Google Gemini**, **HTTPX**, **Adzuna Jobs API**, and **Pydantic**.

> **Current Status:** Stage 4 — Real Job Search API Integration (Adzuna, LangChain `@tool`, Pagination, Normalization & Deduplication).  
> **Stage 5 (Market Analysis & Report Generation)** and **Stage 6 (Streamlit UI)** have **not yet been implemented**.

---

## 1. Stage 4 Architecture

```text
START
  │
  ▼
initialize
  │
  ▼
analyze_request  (Gemini 2.5 Flash structured extraction)
  │
  ▼
validate_request ◀────────────────────────────┐
  │                                           │
  ▼                                           │
[route_after_validation]                      │
  ├── needs clarification       ──▶ clarification_node (interrupt -> resume) ──┘
  ├── failed / max attempts     ──▶ END
  └── complete & valid          ──▶ prepare_search
                                       │
                                       ▼
                                   fetch_jobs (LangChain @tool -> AdzunaClient)
                                       │
                                 [route_after_fetch]
                                   ├── failed ──▶ END
                                   └── ok     ──▶ normalize ──▶ deduplicate ──▶ END
```

---

## 2. Adzuna API Registration & Configuration

1. Register a free developer account at [https://developer.adzuna.com/](https://developer.adzuna.com/) and create an application to obtain an **App ID** and **App Key** (see [https://developer.adzuna.com/docs/search](https://developer.adzuna.com/docs/search)).
2. Add your credentials to `.env` (never commit `.env`):

```env
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-2.5-flash

ADZUNA_APP_ID=your_adzuna_app_id_here
ADZUNA_APP_KEY=your_adzuna_app_key_here
ADZUNA_COUNTRY=gb
ADZUNA_RESULTS_PER_PAGE=20
ADZUNA_MAX_PAGES=3
ADZUNA_TIMEOUT_SECONDS=20.0
```

- `ADZUNA_APP_KEY` is stored as a Pydantic `SecretStr`, never printed in logs or exception messages, and `.env` is excluded via `.gitignore`.
- `ADZUNA_COUNTRY` is explicit (default `gb`; never guessed silently from user text).

---

## 3. Endpoint, Authentication & Tool Design

- **Endpoint:** `GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}` (1-based pagination).
- **Authentication:** Passes `app_id` and `app_key` as query parameters via HTTPX `params=...`. Credentials and query strings are automatically redacted from error text.
- **Parameter mapping:**
  - `role` -> `what`
  - `location` -> `where`
  - `employment_type` -> mapped only when explicitly supported (`full_time=1`, `part_time=1`, `permanent=1`, `contract=1`).
- **LangChain `@tool` ([job_search.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/tools/job_search.py)):** `search_adzuna_jobs` uses `@tool` with a Pydantic `JobSearchInput` `args_schema`. The graph invokes `search_adzuna_jobs.invoke(search_params)` deterministically from `fetch_jobs_node` (no autonomous LLM tool-calling loop).
- **HTTP Client ([adzuna_client.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/tools/adzuna_client.py)):** Uses `httpx.Client` with explicit timeouts and bounded retries only for transient errors (`429`, `5xx`, timeouts, transport errors). Never retries `400`, `401`, `403`, or malformed JSON/schema responses.

---

## 4. Pagination, Normalization & Deduplication

- **Bounded Pagination:** Fetches pages `1..ADZUNA_MAX_PAGES`, stopping early when a page returns `0` results or `len(raw_results) >= total_available`. If page 1 fails, an error is raised and `workflow_status="failed"`. If a later page fails after earlier successes, valid results are preserved and `search_metadata["partial_results"] = True`.
- **Normalization ([job_normalizer.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/tools/job_normalizer.py) & [job.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/schemas/job.py)):** Converts raw Adzuna items into validated `JobPosting` objects, stripping HTML markup via stdlib `HTMLParser`, collapsing whitespace, normalizing ISO-8601 timestamps to UTC, safely extracting nested `company`/`location`/`category` fields, validating salary bounds (`0 <= salary_min <= salary_max`), and never inventing missing salaries or currencies.
- **Deduplication:** Deterministic deduplication keeping the first valid posting:
  - Primary key: `(provider, provider_job_id)`
  - Fallback key when provider ID is absent: `(normalized_title, normalized_company, normalized_location, created_at_or_redirect_url)`
  - Distinct jobs sharing identical titles are preserved.

---

## 5. How to Run & Sample Output

```powershell
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe run.py "Find senior Python developer jobs in London"
```

Example summary output when configured:

```text
Agent: Request validated and real job postings retrieved.

=== Search Parameters ===
{
  "role": "Python Developer",
  "location": "London",
  "experience_level": "Senior"
}

=== Search Metadata ===
{
  "provider": "adzuna",
  "country": "gb",
  "total_available": 42,
  "pages_fetched": 2,
  "raw_result_count": 40,
  "unique_result_count": 38,
  "partial_results": false
}

=== Retrieved Job Postings (38 unique) ===
1. Senior Python Developer — Example FinTech Ltd (London)
   URL: https://www.adzuna.co.uk/jobs/details/123456
```

---

## 6. Testing

Run the full deterministic Pytest suite (uses mocked HTTPX transports and mocked Gemini; no live keys or network access required):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 7. API & Known Limitations

- **Snippet-only descriptions:** Adzuna's public search API commonly returns truncated description snippets rather than full job-post prose; full skill extraction in Stage 5 must account for snippet truncation.
- **Explicit country configuration:** `ADZUNA_COUNTRY` must match the target market (`gb` for UK, `us`, `de`, etc.); cross-country queries require configuring `ADZUNA_COUNTRY`.
- **In-memory checkpoints:** `MemorySaver` does not survive process restarts.
- **Not yet implemented (Stage 5 & Stage 6):** Salary statistics, skills extraction, employer demand rankings, market outlook, final `TalentMarketReport` generation, and Streamlit UI.
