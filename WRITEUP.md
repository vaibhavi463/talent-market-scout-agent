# Talent Market Scout Agent — 1-Page Technical Write-Up

## 1. Architecture & State Design
The agent is built as an explicit **LangGraph `StateGraph`** backed by **Google Gemini** (`gemini-3.5-flash-lite` primary with automatic `gemini-3.5-flash` fallback in `app/core/llm.py`) and the **Adzuna Jobs API** across all 20 supported markets (`app/core/geo.py`).

```text
START -> initialize (Store recall) -> analyze_request -> validate_request
  [Decision #1: Clear?] --No--> clarification_node (interrupt/resume) -> analyze_request
                        --Yes-> plan_search -> [opt. approve_plan] -> fetch_agent (bind_tools)
                                  -> execute_tools (@tool Adzuna) -> deduplicate_and_check
  [Decision #2: >=10?]  --No (retries<2)--> broaden_search -> fetch_agent
                        --Yes / max retries-> Send("analyze_batch") x N (40/chunk)
                                  -> merge_and_analyze -> write_brief (Store save) -> END
```

**Key design choices:**
- **Typed State (`AgentState`):** Separates replaceable turn fields (`validation_errors`, `pending_tool_calls`) from append-only logs (`errors`, `tool_calls_log`, `batch_extractions` via `operator.add`), keeping HITL resumes idempotent and audit trails intact.
- **Explicit Planning + Real LLM Tool Calling:** `plan_search` creates a Pydantic `SearchPlan` (title variants, dynamically resolved 2-letter Adzuna `country_code`, `max_days_old`, target currency). `fetch_agent` binds `search_adzuna_jobs` via `llm.bind_tools(...)` (capped at 3 calls/round, with deterministic plan fallback).
- **Decision #2 Broadening Loop:** Sparse markets (`< 10` postings) loop through `broaden_search` at most twice (relaxing optional filters, widening lookback 30→60→90 days, expanding title variants, widening city→region) before proceeding and disclosing any shortfall in `RunNotes`.
- **Parallel Map-Reduce (`Send` API) + Deterministic Math:** `route_after_deduplicate` splits postings (including 200+ datasets) into parallel 40-posting `Send("analyze_batch", ...)` chunks for domain-agnostic skill/relevance extraction and synonym merging (`Postgres`→`PostgreSQL`). All quantitative statistics (median, P25–P75 middle 50%, explicit pay disclosure %, 7d/14d/30d recency, confidence tags) remain 100% deterministic Python—preventing hallucinated numbers.
- **Memory (`MemorySaver` + `InMemoryStore`):** `MemorySaver` checkpoints paused HITL threads; `InMemoryStore` persists user `currency` and `work_mode` preferences across threads keyed by `user_id`.

## 2. Human-in-the-Loop (HITL)
- **Pause Trigger:** When `role` is missing or generic (`"Engineer"`, `"software jobs"`) or `location` is missing or a standalone broad US state (`"Texas"`), `clarification_node` pauses via `interrupt(payload)` with 1–3 targeted questions on the active `thread_id`.
- **Resume Mechanics:** Streamlit and CLI resume via `Command(resume=...)` on the same `thread_id`. Substantive answers route back to `analyze_request` with the original query plus full Q&A history so Gemini cleanly resolves multi-field responses (`"Software Engineer in Austin, Texas, USD"`) without overwriting confirmed values. Clarifications are capped (`MAX_CLARIFICATION_ATTEMPTS=3`), and an optional 2nd HITL pause (`ENABLE_PLAN_APPROVAL_PAUSE=true`) allows editing the `SearchPlan` before live API calls.

## 3. Honest Failure Modes & Mitigations
1. **Low Pay Transparency & Pre-Annualized Adzuna Pay:** Live runs showed only ~6–22% explicit pay disclosure (Adzuna US backfills 78% with ML-estimated salaries), and naive keyword annualization initially mis-multiplied already-annual salaries when descriptions mentioned *"weekly"* or *"monthly"*. **Fix:** Exclude predicted salaries from explicit pay disclosure rate, require pay-context regexes plus magnitude caps before annualizing, anchor bands on **median + P25–P75**, and auto-downgrade confidence when coverage `< 40%`.
2. **Snippet-Only Job Descriptions:** Adzuna returns ~300–500 character snippets, under-counting skills mentioned later in full JDs. **Mitigation:** Label skill shares transparently as *"mentioned in available titles/snippets"* and surface limitations in every brief.
3. **LLM Timeouts & Model Lifecycle:** `gemini-2.5-flash` returned `404` on new keys and parallel chunks can occasionally hit `504`. **Mitigation:** Verified `gemini-3.5-flash-lite` primary with `gemini-3.5-flash` fallback, plus per-batch deterministic taxonomy fallback so one slow chunk never fails the run.
4. **API Rate Limits & Sparse Niche Roles:** Adzuna returns HTTP `429` under bursts and thin results for niche queries. **Mitigation:** Exponential backoff honoring `Retry-After` (capped at 5s), max 2 broadening retries, and explicit `RunNotes` caveats.

## 4. What's Next
- **Durable Storage:** Swap `MemorySaver`/`InMemoryStore` for `PostgresSaver`/`PostgresStore` to survive restarts and horizontal scaling.
- **Multi-Board Aggregation & Live FX:** Add secondary job APIs (Greenhouse/Lever/USAJobs) with cross-source dedup and live ECB/FX feeds instead of static indicative rates.
- **Historical Snapshots & Eval Suite:** Store periodic snapshots for real demand velocity trends, plus LangSmith tracing and a golden benchmark for skill precision and grounding accuracy.
