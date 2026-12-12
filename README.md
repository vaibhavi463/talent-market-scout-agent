# Talent Market Scout Agent

An AI-powered talent market intelligence agent built with **Python**, **LangGraph**, **LangChain**, **Google Gemini**, **HTTPX**, **Adzuna Jobs API**, and **Pydantic**.

> **Current Status:** Stage 5 — Deterministic Market Analysis, Grounded Insights, & JSON/Markdown Report Export.  
> **Stage 6 (Streamlit UI & Final Delivery)** has **not yet been implemented**.

---

## 1. Stage 5 Architecture

```text
START -> initialize -> analyze_request -> validate_request ◀──────────────┐
                                              │                           │
                                  [route_after_validation]                │
                                    ├── clarification_node (interrupt) ───┘
                                    ├── __end__ (failed / max attempts)
                                    └── prepare_search
                                          └── fetch_jobs (@tool -> AdzunaClient)
                                                └── [route_after_fetch]
                                                      ├── __end__ (failed)
                                                      └── normalize -> deduplicate -> analyze_market -> build_report -> END
```

---

## 2. Analysis Methodology & Data Quality Rules

### Data Quality & Eligibility
Every unique posting from Stage 4 is evaluated independently per dimension—a posting missing a salary is **not** discarded from skills, employer, or demand counts. [report_builder.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/analysis/report_builder.py) tracks `total_retrieved_postings`, `unique_postings`, `postings_with_salary`, `postings_with_descriptions`, `postings_with_employer`, and per-analyzer exclusion counts and reasons.

### Salary Analysis (`app/analysis/salary_analyzer.py`)
- Missing, negative, non-numeric, or inverted (`salary_min > salary_max`) salaries are excluded—never treated as `0`.
- **Strict cohort separation:** Postings are grouped by `(currency, salary_period, salary_is_predicted)`. Different currencies (e.g., `GBP` vs `USD`), different periods (`annual`, `monthly`, `weekly`, `daily`, `hourly`, `unspecified`), and predicted vs. explicitly reported salaries are **never combined**.
- Currencies and salary periods are never guessed when omitted by the API.
- Requires at least `2` comparable observations per cohort (`MIN_COMPARABLE_SAMPLE_SIZE = 2`); smaller cohorts return `status="insufficient_data"`.
- Guarantees `min_salary <= median_salary <= max_salary` and `min_salary <= mean_salary <= max_salary`.

### Skills Analysis (`app/analysis/skills_analyzer.py`)
- Uses a transparent regex-backed taxonomy (`SKILL_TAXONOMY`) separating **technical** and **soft** skills, normalizing synonyms (e.g., `k8s` -> `Kubernetes`, `postgres` -> `PostgreSQL`, `aws` -> `AWS`) with strict boundaries to avoid partial-word false positives (e.g., `Java` vs `JavaScript`, `SQL` vs `PostgreSQL`).
- Counts each skill **at most once per posting** across available titles and descriptions.
- Wording explicitly states `"mentioned in job postings"` rather than asserting mandatory job requirements.

### Employer Analysis (`app/analysis/employer_analyzer.py`)
- Deduplicates by `(provider, provider_job_id)`, excludes missing/blank company names, normalizes casing/whitespace only for grouping while preserving display names, and **never merges distinct employers with similar names**.
- Reports employer posting counts and shares strictly within the retrieved dataset.

### Hiring Demand Indicators (`app/analysis/demand_analyzer.py`)
- Reports descriptive counts for unique retrieved postings vs. Adzuna's `total_available`, preserving `partial_results` flags.
- Breaks down distributions by employer, employment type, category, location, and explicit title seniority (`Senior`, `Staff`, `Lead`, etc.) without inventing missing labels or claiming growth/decline from a single snapshot.

### Grounded Insights & Safeguards (`app/analysis/insights_generator.py`)
- Deterministic insights (`generate_deterministic_insights`) serve as the baseline source of truth.
- When `ENABLE_LLM_INSIGHTS=true` and `GOOGLE_API_KEY` is configured, Gemini synthesizes structured `MarketInsight` items strictly from deterministic JSON metrics. Output is checked by `_is_llm_output_grounded()` to reject ungrounded numbers or disallowed claims (e.g., `"entire labor market"`, `"market is growing"`) and falls back automatically to deterministic insights on failure.

---

## 3. Report Schema & Exports

- **Schema ([report.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/schemas/report.py)):** `TalentMarketReport` includes `report_generated_at`, `role`, `location`, `search_parameters`, `provider`, `retrieval_metadata`, `data_quality` (`DataQualityReport`), `salary_statistics` (`SalaryStatistics`), `salary_analysis` (`SalaryAnalysis`), `top_skills`, `skill_demand` (`SkillsAnalysis`), `top_employers`, `employer_demand` (`EmployerAnalysis`), `hiring_demand` (`HiringDemandAnalysis`), `market_insights` (`list[MarketInsight]`), `hiring_outlook`, `data_limitations`, and `limitations`.
- **JSON & Markdown Export ([report_exporter.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/analysis/report_exporter.py)):**
  - `export_report_json()`: `report.model_dump_json(indent=2)`
  - `export_report_markdown()`: 9-section readable Markdown report showing sample sizes, denominators, unavailable stats, and partial retrieval warnings.
  - `save_report_files()`: Saves unique timestamped `.json` and `.md` files into `REPORTS_OUTPUT_DIR` (`outputs/`).

---

## 4. How to Run & Test

```powershell
# Interactive workflow (requires GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY in .env)
.\.venv\Scripts\python.exe run.py

# Demo fixture preview (clearly labelled non-live fixture data, exports JSON + MD to outputs/)
.\.venv\Scripts\python.exe run.py --demo-fixture

# Run deterministic test suite (no network calls or live keys required)
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 5. Known Limitations & Stage 6 Scope

- **Dataset vs. entire labor market:** Retrieved postings reflect a bounded Adzuna API snapshot (often with snippet-only descriptions and omitted currencies/periods), not the entire labor market.
- **In-memory checkpoints:** `MemorySaver` does not persist across process restarts.
- **Not yet implemented (Stage 6):** Streamlit UI, production deployment, PDF/presentation export, and database-backed checkpointing.
