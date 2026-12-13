"""Typed state definition for the Talent Market Scout LangGraph workflow."""

import operator
from typing import Annotated, Any, NotRequired, Optional, TypedDict


class AgentState(TypedDict):
    """Shared graph state passed between LangGraph nodes.

    Each node receives a read-only view of this state and returns a partial
    dictionary containing only the keys it updates. Collection fields avoid
    shared mutable defaults by being initialized per run via
    `create_initial_state` or inside `initialize_node`.
    """

    # Raw natural-language hiring request supplied by the user.
    user_query: str

    # Optional logical user identifier for cross-session preference memory (LangGraph Store).
    user_id: NotRequired[str]

    # Normalized target job title (e.g., "Senior Python Engineer").
    role: NotRequired[Optional[str]]

    # Normalized target hiring location (e.g., "London, UK" or "Remote").
    location: NotRequired[Optional[str]]

    # Optional seniority filter extracted from query or provided directly.
    experience_level: NotRequired[Optional[str]]

    # Optional employment type extracted from query or provided directly.
    employment_type: NotRequired[Optional[str]]

    # Optional work arrangement filter ("remote", "hybrid", or "on-site").
    work_mode: NotRequired[Optional[str]]

    # Optional preferred ISO-4217 3-letter currency code (e.g., "USD", "INR").
    currency: NotRequired[Optional[str]]

    # Flag indicating whether routing should direct to clarification instead of planning.
    clarification_needed: NotRequired[bool]

    # List of missing or overly broad fields that triggered clarification.
    ambiguous_fields: NotRequired[list[str]]

    # Single primary clarification question (first item of clarification_questions).
    clarification_question: NotRequired[Optional[str]]

    # One to three concise clarification questions shown during HITL pause.
    clarification_questions: NotRequired[list[str]]

    # Structured payload sent to LangGraph interrupt() during HITL clarification or plan approval.
    clarification_payload: NotRequired[Optional[dict[str, Any]]]

    # Number of clarification cycles attempted in the current thread/session.
    clarification_attempts: NotRequired[int]

    # Key-value answers gathered during Human-in-the-Loop clarification.
    clarification_answers: NotRequired[dict[str, str]]

    # Ordered clarification Q&A transcript passed to LLM merge and RunNotes.
    clarification_history: NotRequired[list[dict[str, Any]]]

    # Lifecycle status: "in_progress", "needs_clarification", "awaiting_plan_approval",
    # "completed", "max_attempts_exceeded", or "failed".
    workflow_status: NotRequired[str]

    # Replaceable validation diagnostics for the current turn (cleared once valid).
    validation_errors: NotRequired[list[str]]

    # Validated, structured search parameters derived from TalentSearchRequest.
    search_params: NotRequired[dict[str, Any]]

    # Explicit search plan created by plan_search_node (title variants, country, max_days_old).
    search_plan: NotRequired[dict[str, Any]]

    # Whether the user approved the drafted search plan (used when plan-approval HITL is enabled).
    plan_approved: NotRequired[bool]

    # Optional per-run override for 2nd HITL plan-approval pause (None defers to Settings).
    pause_for_plan_approval: NotRequired[Optional[bool]]

    # Number of search-broadening retries executed by Decision #2 (max configured via settings).
    search_retries: NotRequired[int]

    # Human-readable log of each broadening retry applied when postings were below threshold.
    broadening_history: NotRequired[list[str]]

    # Append-only audit log of every LangChain job-search tool invocation.
    tool_calls_log: NotRequired[Annotated[list[dict[str, Any]], operator.add]]

    # Tool calls planned by fetch_agent_node for execute_tools_node to invoke.
    pending_tool_calls: NotRequired[list[dict[str, Any]]]

    # Accumulated normalized job postings across search retries prior to graph deduplication.
    raw_postings_buffer: NotRequired[list[dict[str, Any]]]

    # Retrieval metadata from jobs API (provider, pagination, counts, partial flag).
    search_metadata: NotRequired[dict[str, Any]]

    # Cleaned, deduplicated job postings retrieved from external APIs.
    job_postings: NotRequired[list[dict[str, Any]]]

    # Parallel fan-in results from Send("analyze_batch", ...) chunk extractions.
    batch_extractions: NotRequired[Annotated[list[dict[str, Any]], operator.add]]

    # Preferences recalled from LangGraph Store at session start.
    recalled_preferences: NotRequired[dict[str, Any]]

    # Append-only execution/diagnostic error log across graph nodes.
    # Kept separate from replaceable `validation_errors` so HITL turns
    # can clear resolved input errors without losing fault history.
    errors: NotRequired[Annotated[list[str], operator.add]]

    # Intermediate deterministic analysis bundle generated by merge_and_analyze_node.
    analysis_results: NotRequired[dict[str, Any]]

    # Structured market intelligence output matching TalentMarketReport.
    final_report: NotRequired[Optional[dict[str, Any]]]


def create_initial_state(
    user_query: str,
    role: Optional[str] = None,
    location: Optional[str] = None,
    experience_level: Optional[str] = None,
    employment_type: Optional[str] = None,
    work_mode: Optional[str] = None,
    currency: Optional[str] = None,
    user_id: str = "default",
    pause_for_plan_approval: Optional[bool] = None,
) -> AgentState:
    """Build a fresh AgentState with isolated container instances per run."""
    return {
        "user_query": user_query,
        "user_id": user_id,
        "role": role,
        "location": location,
        "experience_level": experience_level,
        "employment_type": employment_type,
        "work_mode": work_mode,
        "currency": currency,
        "clarification_needed": False,
        "ambiguous_fields": [],
        "clarification_question": None,
        "clarification_questions": [],
        "clarification_payload": None,
        "clarification_attempts": 0,
        "clarification_answers": {},
        "clarification_history": [],
        "workflow_status": "in_progress",
        "validation_errors": [],
        "search_params": {},
        "search_plan": {},
        "plan_approved": False,
        "pause_for_plan_approval": pause_for_plan_approval,
        "search_retries": 0,
        "broadening_history": [],
        "tool_calls_log": [],
        "pending_tool_calls": [],
        "raw_postings_buffer": [],
        "search_metadata": {},
        "job_postings": [],
        "batch_extractions": [],
        "recalled_preferences": {},
        "errors": [],
        "analysis_results": {},
        "final_report": None,
    }
