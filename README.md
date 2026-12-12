# Talent Market Scout Agent

An AI-powered talent market intelligence agent built with **Python**, **LangGraph**, **LangChain**, **Google Gemini**, and **Pydantic**.

> **Current Status:** Stage 3 — Human-in-the-Loop (`interrupt` / `Command(resume=...)`) & Thread Checkpointing (`MemorySaver`).  
> Adzuna live jobs integration (Stage 4), market analysis (Stage 5), and Streamlit UI (Stage 6) are intentionally deferred to upcoming stages.

---

## 1. Project Overview

The **Talent Market Scout Agent** helps recruiters understand the talent market for a given role and location. In Stage 3, incomplete or ambiguous hiring requests no longer fail at the end of a single turn—instead, the graph **pauses cleanly using LangGraph `interrupt()`**, preserves full workflow state in an in-memory checkpoint keyed by `thread_id`, accepts real user clarification via `Command(resume=...)`, re-validates the updated parameters across as many cycles as needed (up to a configurable attempt limit), and transitions into `prepare_search` once complete.

---

## 2. Technology Stack

| Layer | Technology |
| :--- | :--- |
| Language | Python 3.11+ |
| Agent Orchestration | LangGraph (`StateGraph`, `interrupt`, `Command`) |
| Checkpointing | `langgraph.checkpoint.memory.MemorySaver` (in-memory) |
| LLM Framework | LangChain + `langchain-google-genai` (`ChatGoogleGenerativeAI`) |
| LLM Model | Google Gemini (`gemini-2.5-flash` by default) |
| Validation & Settings | Pydantic v2 + `pydantic-settings` |
| Testing | Pytest (deterministic with mocked Gemini) |

---

## 3. Stage 3 Architecture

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
  ├── complete & valid          ──▶ prepare_search ──▶ END
  ├── failed / max attempts     ──▶ END
  └── needs clarification       ──▶ clarification_node
                                       │
                                   interrupt(payload)  [PAUSES]
                                       │
                               Command(resume=answer) [RESUMES]
                                       │
                                       └──────────────┘
```

Notice that after `clarification_node` processes a user's clarification answer, the edge routes back to **`validate_request`** rather than `analyze_request`—preventing Gemini from overwriting explicit answers provided by the user.

### Core HITL & State Concepts Explained

| Concept | What It Is & How It Differs |
| :--- | :--- |
| **Graph State (`AgentState`)** | The typed dictionary (`TypedDict`) representing current workflow data (`user_query`, `role`, `location`, `clarification_attempts`, `validation_errors`, `errors`, `search_params`, etc.). |
| **Checkpoint** | A serialized snapshot of `AgentState` and next-node execution pointers saved automatically at superstep boundaries by `MemorySaver`. |
| **Thread ID (`thread_id`)** | The unique session identifier passed in `config={"configurable": {"thread_id": "..."}}` that isolates one conversation's checkpoints from every other conversation. |
| **Interrupt (`interrupt()`)** | A LangGraph control primitive called inside `clarification_node` that halts graph execution, saves a checkpoint, and returns a structured `__interrupt__` payload to the caller. On resume, LangGraph re-runs `clarification_node` from its top, so nothing non-idempotent runs before `interrupt()`. |
| **Resume Command (`Command(resume=...)`)** | The LangGraph instruction passed to `graph.invoke(Command(resume=answer), config=config)` on the **same `thread_id`** so `interrupt()` returns `answer` and the graph continues into `validate_request`. |

---

## 4. Thread & Session Management (`app/agent/session.py`)

[session.py](file:///c:/Users/hp/OneDrive/Desktop/assignment/app/agent/session.py) provides a small, reusable session layer around the compiled graph:

- `generate_thread_id()`: Generates unique IDs (`scout-<12-hex-chars>`).
- `validate_thread_id()` & `build_thread_config()`: Rejects blank/malformed IDs and builds `{"configurable": {"thread_id": ...}}`.
- `start_workflow(...)`: Prevents `thread_id` collisions and runs initial `graph.invoke(...)`.
- `resume_workflow(thread_id, user_response)`: Verifies the thread exists, is currently paused on an interrupt, matches `thread_id`, validates the resume payload, and invokes `Command(resume=...)`. Raises clear `SessionError` subclasses (`InvalidThreadIdError`, `SessionNotFoundError`, `SessionAlreadyCompletedError`, `InvalidResumeInputError`, `SessionConflictError`) on misuse.
- `get_session_status(thread_id)`: Inspects checkpoint state (`unknown`, `paused`, `completed`).

---

## 5. Folder Structure

```text
talent-market-scout/
├── app/
│   ├── __init__.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── graph.py           # Compiled StateGraph with MemorySaver checkpointer
│   │   ├── nodes.py           # Nodes including interrupt-based clarification_node
│   │   ├── session.py         # Thread ID & HITL start/resume helpers
│   │   └── state.py           # TypedDict AgentState with HITL tracking fields
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py          # pydantic-settings including MAX_CLARIFICATION_ATTEMPTS
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── request_analysis.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── report.py
│   │   └── request.py
│   ├── tools/                 # Reserved for Stage 4 (Adzuna API & tools)
│   └── analysis/              # Reserved for Stage 5 (Market analytics)
├── tests/
│   ├── __init__.py
│   └── test_graph.py          # Deterministic Stage 1, 2 & 3 tests
├── samples/
├── .env                       # Local secrets (gitignored)
├── .env.example               # Placeholder template
├── .gitignore
├── requirements.txt
├── README.md
└── run.py                     # Interactive HITL terminal runner
```

---

## 6. How to Run the Interactive Terminal Workflow

1. Ensure `.env` contains your `GOOGLE_API_KEY` (and optional `MAX_CLARIFICATION_ATTEMPTS=3`).
2. Run the interactive CLI:

```powershell
.\.venv\Scripts\python.exe run.py
# Or pass an initial query directly:
.\.venv\Scripts\python.exe run.py "Find software jobs in Germany."
```

### Clarification Examples

**Single-turn clarification (missing role):**
```text
User: Find software jobs in Germany.
Agent (clarification 1/3): Which specific job role in Germany would you like to research?
User: Python Backend Developer.
Agent: Request validated. Search parameters prepared.
```

**Multi-cycle clarification (missing both role and location):**
```text
User: Find jobs.
Agent (clarification 1/3): Which specific job role and geographic location (or Remote) would you like me to research?
User: Data Engineer
Agent (clarification 2/3): Which city, country, or region (or Remote) should I research for Data Engineer?
User: Berlin, Germany
Agent: Request validated. Search parameters prepared.
```

---

## 7. Testing

Run the full deterministic Pytest suite (Gemini calls mocked; no live API key or network required):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 8. Limitations of In-Memory Checkpointing & Reserved for Stage 4

- **Process-bound memory:** `MemorySaver` stores checkpoints in Python process memory only—all active sessions and thread states are lost when the process restarts. Persistent storage (e.g., SQLite/Postgres checkpointers) belongs to later production stages.
- **No live job retrieval yet:** `prepare_search` builds and validates `search_params` with `job_postings=[]`.
- **Reserved for Stage 4 (Real Jobs API):** Adzuna API integration via HTTPX, LangChain custom tools, job retrieval, data normalization, deduplication, and API error handling.
