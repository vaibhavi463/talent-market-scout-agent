"""Typed state definition for the Talent Market Scout LangGraph workflow."""

import operator
from typing import Annotated, Any, NotRequired, Optional, TypedDict


class AgentState(TypedDict):
    """Shared graph state passed between LangGraph nodes.

    Each node receives a read-only view of this state and returns a partial
    dictionary containing only the keys it updates. Collection fields avoid
    shared mutable defaults by being initialized per run via
    `create_initial_state` or inside the initialization node.
    """

    # Raw natural-language hiring request supplied by the user.
    user_query: str

    # Normalized target job title (e.g., "Senior Python Engineer").
    role: NotRequired[Optional[str]]

    # Normalized target hiring location (e.g., "London, UK" or "Remote").
    location: NotRequired[Optional[str]]

    # Optional seniority filter extracted from query or provided directly.
    experience_level: NotRequired[Optional[str]]

    # Optional employment type extracted from query or provided directly.
    employment_type: NotRequired[Optional[str]]

    # Flag indicating whether routing should direct to clarification instead of search.
    clarification_needed: NotRequired[bool]

    # Single concise question generated when essential search fields are missing/ambiguous.
    clarification_question: NotRequired[Optional[str]]

    # Structured payload sent to LangGraph interrupt() during HITL clarification.
    clarification_payload: NotRequired[Optional[dict[str, Any]]]

    # Number of clarification cycles attempted in the current thread/session.
    clarification_attempts: NotRequired[int]

    # Key-value answers gathered during Human-in-the-Loop clarification (Stage 3).
    clarification_answers: NotRequired[dict[str, str]]

    # Lifecycle status: "in_progress", "needs_clarification", "completed",
    # "max_attempts_exceeded", or "failed".
    workflow_status: NotRequired[str]

    # Replaceable validation diagnostics for the current turn (cleared once valid).
    validation_errors: NotRequired[list[str]]

    # Validated, structured search parameters passed to job API tools (Stage 4).
    search_params: NotRequired[dict[str, Any]]

    # Retrieval metadata from jobs API (provider, pagination, counts, partial flag).
    search_metadata: NotRequired[dict[str, Any]]

    # Cleaned, deduplicated job postings retrieved from external APIs (Stage 4).
    job_postings: NotRequired[list[dict[str, Any]]]

    # Append-only execution/diagnostic error log across graph nodes.
    # Kept separate from replaceable `validation_errors` so Stage 3 HITL turns
    # can clear resolved input errors without losing fault history.
    errors: NotRequired[Annotated[list[str], operator.add]]

    # Structured market intelligence output matching TalentMarketReport (Stage 5).
    final_report: NotRequired[Optional[dict[str, Any]]]


def create_initial_state(
    user_query: str,
    role: Optional[str] = None,
    location: Optional[str] = None,
    experience_level: Optional[str] = None,
    employment_type: Optional[str] = None,
) -> AgentState:
    """Build a fresh AgentState with isolated container instances per run."""
    return {
        "user_query": user_query,
        "role": role,
        "location": location,
        "experience_level": experience_level,
        "employment_type": employment_type,
        "clarification_needed": False,
        "clarification_question": None,
        "clarification_payload": None,
        "clarification_attempts": 0,
        "clarification_answers": {},
        "workflow_status": "in_progress",
        "validation_errors": [],
        "search_params": {},
        "search_metadata": {},
        "job_postings": [],
        "errors": [],
        "final_report": None,
    }
