# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture

The **Talent Market Scout Agent** is orchestrated as a deterministic, stateful **LangGraph `StateGraph`** backed by **Google Gemini** (`gemini-3.5-flash-lite` primary with automatic fallback to `gemini-3.5-flash` via `app/core/llm.py`) and the **Adzuna Jobs Search API** across all 20 supported country markets (`app/core/geo.py`).

```text
START
  │
  ▼
initialize (recall Store prefs) ─▶ analyze_request ─▶ validate_request ◀───────┐
                                                           │                    │
                                             [Decision #1: Clear request?]      │
                                               ├── No  ─▶ clarification_node ───┘
                                               │          (LangGraph interrupt())
                                               └── Yes ─▶ plan_search (SearchPlan)
                                                            │
                                                            ▼ (optional approve_plan)
                                                          fetch_agent (llm.bind_tools)
                                                            │
                                                            ▼
                                                          execute_tools (@tool Adzuna)
                                                            │
                                                            ▼
                                                          deduplicate_and_check
                                                            │
                                             [Decision #2: Enough postings (>=10)?]
                                               ├── No (retries < 2) ─▶ broaden_search ─▶ fetch_agent
                                               └── Yes (or max retries) ─▶ Send("analyze_batch") x N
                                                                             │ (parallel chunks of 40)
                                                                             ▼
                                                                           merge_and_analyze
                                                                             │
                                                                             ▼
                                                                           write_brief (save Store prefs) ─▶ END
```

**Why this structure:**
- **Explicit Search Planning + Real LLM Tool Calling:** `plan_search` creates a typed Pydantic `SearchPlan` (title variants, dynamically resolved 2-letter Adzuna `country_code`, `max_days_old`, target volume, currency), and `fetch_agent` invokes Gemini with `llm.bind_tools([search_adzuna_jobs])` bounded to 3 calls per round (with deterministic plan fallback if the LLM emits zero calls).
- **Two Conditional Decisions:** Decision #1 gates search execution on request clarity; Decision #2 detects sparse markets (`< 10` unique postings) and loops through `broaden_search` up to 2 times (relaxing optional filters, widening `max_days_old` 30→60→90 days, expanding title variants, and widening city→region) before proceeding and logging any shortfall in `RunNotes`.
- **Parallel Batched Analysis for >200 Postings:** `route_after_deduplicate` fans out postings into chunks of 40 via LangGraph's `Send("analyze_batch", ...)` API. Each batch extracts domain-agnostic skills and filters irrelevant postings via Gemini structured output, and `merge_and_analyze` canonically merges cross-batch synonyms (e.g., `Postgres` → `PostgreSQL`) while deterministic Python computes all math (median, P25–P75 middle 50%, pay disclosure rate, posting recency, employer shares, and confidence tags).
- **Cross-Session Preference Memory:** The compiled graph attaches both `MemorySaver` (per-thread HITL checkpoints) and LangGraph `InMemoryStore` (persisting user `currency` and `work_mode` preferences across distinct threads keyed by `user_id`).

---

## 2. Human-in-the-Loop (HITL)

HITL is built natively on LangGraph's **`interrupt()`**, **`Command(resume=...)`**, and **`MemorySaver`** checkpointing:
- **When it pauses:** Whenever `role` is missing or overly generic (e.g., `"Engineer"`, `"Developer"`, `"software jobs"`) or `location` is missing or a standalone broad US state (e.g., `"Texas"` without a city), `clarification_node` pauses cleanly via `interrupt()` with 1–3 concise, targeted questions, preserving the thread's checkpoint state.
- **How resume works:** The UI (Streamlit) or CLI passes the user's free-form answer back on the same `thread_id` via `Command(resume=...)`. Substantive answers route back to `analyze_request` with the original query plus full Q&A history so Gemini cleanly merges multi-part responses (e.g., `"Software Engineer in Austin, Texas, USD"`) without overwriting confirmed fields.
- **Safety & Optional 2nd Pause:** Clarification rounds are bounded (`MAX_CLARIFICATION_ATTEMPTS=3`), vague non-answers re-prompt safely, and an optional second HITL pause (`ENABLE_PLAN_APPROVAL_PAUSE=true`) lets recruiters approve or edit the drafted `SearchPlan` before live API calls execute.

---

## 3. Honest Failure Modes

Real-world testing surfaced four concrete failure modes and explicit mitigations:
1. **Low / Missing Salary Disclosures & Outliers:** In our live `Data Analyst, Bangalore` run (185 analyzed postings), only 11 postings (5.9%) disclosed pay, and raw ranges included extreme outliers (`₹120,000–₹24,000,000`). **Mitigation:** Report **pay disclosure rate %**, anchor recommendations on **median + middle 50% (P25–P75)** instead of raw min/max, never substitute `0` for missing pay, and downgrade compensation confidence to `Medium`/`Low` automatically.
2. **Adzuna Snippet-Only Descriptions:** Adzuna's search API returns ~300–500 character snippets rather than full job descriptions, under-counting skills mentioned later in a JD. **Mitigation:** Label skill shares transparently as *"mentioned in available titles/snippets"* and document the limitation in every brief.
3. **Transient LLM Batch Timeouts & Model Deprecations:** During live testing, `gemini-2.5-flash` returned `404 NOT_FOUND` on new API keys, and parallel batch calls occasionally hit `504 DEADLINE_EXCEEDED` on a single chunk. **Mitigation:** Standardized on live-verified `gemini-3.5-flash-lite` with automatic `gemini-3.5-flash` fallback, and isolated batch failures so a timed-out chunk falls back cleanly to our expanded deterministic skill taxonomy without aborting the brief.
4. **Rate Limits & Sparse Niche Markets:** Adzuna returns HTTP `429` under burst traffic and sparse counts for niche titles. **Mitigation:** Bounded exponential backoff honoring `Retry-After` (capped at 5s), max 2 broadening retries, and explicit shortfall disclosure in `RunNotes`.

---

## 4. What's Next (Production Roadmap)

- **Durable Persistence:** Replace `MemorySaver` / `InMemoryStore` with `PostgresSaver` / `PostgresStore` so paused HITL threads and recruiter preferences survive server restarts and horizontal scaling.
- **Multi-Source Aggregation & Live FX:** Add secondary job boards (e.g., Greenhouse/Lever/USAJobs) with cross-source deduplication and daily ECB/OpenExchangeRates FX feeds instead of static indicative FX rates.
- **Historical Trend Tracking:** Persist periodic snapshots in a warehouse table to compute true month-over-month hiring velocity and salary drift rather than single-snapshot indicators.
- **Automated Evaluation & Observability:** Wire LangSmith / OpenTelemetry traces and golden-set evaluation suites to track skill extraction precision, grounding accuracy, and per-run LLM token cost.
