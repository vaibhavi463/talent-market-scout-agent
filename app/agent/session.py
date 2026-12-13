"""Thread, session, and cross-session Store helpers for HITL LangGraph execution."""

import re
import uuid
from typing import Any, Optional

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.agent.graph import graph
from app.agent.state import create_initial_state

_THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")


class SessionError(ValueError):
    """Base exception for thread validation, session lookup, and resume errors."""


class InvalidThreadIdError(SessionError):
    """Raised when a thread_id is missing, blank, or malformed."""


class SessionNotFoundError(SessionError):
    """Raised when attempting to inspect or resume an unknown thread_id."""


class SessionAlreadyCompletedError(SessionError):
    """Raised when attempting to resume a session that has already finished."""


class SessionConflictError(SessionError):
    """Raised when a thread_id already exists on start or mismatches on resume."""


class InvalidResumeInputError(SessionError):
    """Raised when a HITL resume payload is missing, blank, or unsupported."""


def generate_thread_id(prefix: str = "scout") -> str:
    """Generate a unique, readable thread identifier for a new workflow session."""
    clean_prefix = re.sub(r"[^A-Za-z0-9_-]", "", prefix).strip("-_") or "scout"
    return f"{clean_prefix}-{uuid.uuid4().hex[:12]}"


def validate_thread_id(thread_id: Any) -> str:
    """Validate and normalize a LangGraph thread identifier."""
    if not isinstance(thread_id, str):
        raise InvalidThreadIdError("thread_id must be a non-empty string.")
    cleaned = thread_id.strip()
    if not cleaned:
        raise InvalidThreadIdError("thread_id cannot be blank.")
    if not _THREAD_ID_PATTERN.match(cleaned):
        raise InvalidThreadIdError(
            "thread_id must be 2-64 characters using letters, digits, '.', '_', or '-'."
        )
    return cleaned


def build_thread_config(
    thread_id: str,
    user_id: Optional[str] = None,
) -> dict[str, dict[str, str]]:
    """Construct a LangGraph RunnableConfig dictionary bound to a validated thread_id."""
    validated_id = validate_thread_id(thread_id)
    configurable: dict[str, str] = {"thread_id": validated_id}
    if isinstance(user_id, str) and user_id.strip():
        configurable["user_id"] = user_id.strip()
    return {"configurable": configurable}


def is_interrupted(result: dict[str, Any]) -> bool:
    """Return True if a graph invocation paused on a LangGraph interrupt()."""
    interrupts = result.get("__interrupt__")
    return isinstance(interrupts, (list, tuple)) and len(interrupts) > 0


def extract_interrupt_payload(result: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Extract the structured interrupt payload dictionary from a paused graph result."""
    if not is_interrupted(result):
        return None
    first = result["__interrupt__"][0]
    value = getattr(first, "value", first)
    if isinstance(value, dict):
        return value
    return {"question": str(value), "questions": [str(value)]}


def _validate_resume_input(user_response: Any) -> Any:
    """Validate a clarification or plan-approval response before Command(resume=...)."""
    if user_response is None:
        raise InvalidResumeInputError("Resume response cannot be None.")
    if isinstance(user_response, str):
        if not user_response.strip():
            raise InvalidResumeInputError("Resume response cannot be blank.")
        return user_response
    if isinstance(user_response, dict):
        if not user_response:
            raise InvalidResumeInputError("Resume response dictionary cannot be empty.")
        return user_response
    raise InvalidResumeInputError(
        f"Invalid resume response type: expected str or dict, got {type(user_response).__name__}."
    )


def get_session_status(
    thread_id: str,
    *,
    target_graph: CompiledStateGraph = graph,
) -> dict[str, Any]:
    """Inspect the checkpoint state for a given thread_id without modifying it."""
    config = build_thread_config(thread_id)
    try:
        snapshot = target_graph.get_state(config)
    except Exception as exc:  # noqa: BLE001
        raise SessionError(f"Failed to read checkpoint for thread '{thread_id}': {exc}") from exc

    if snapshot.created_at is None:
        return {
            "thread_id": config["configurable"]["thread_id"],
            "status": "unknown",
            "is_paused": False,
            "is_completed": False,
        }

    is_paused = bool(snapshot.next) and bool(snapshot.interrupts)
    is_completed = not snapshot.next
    return {
        "thread_id": config["configurable"]["thread_id"],
        "status": "paused" if is_paused else ("completed" if is_completed else "in_progress"),
        "is_paused": is_paused,
        "is_completed": is_completed,
        "workflow_status": snapshot.values.get("workflow_status"),
    }


def start_workflow(
    user_query: str,
    *,
    thread_id: Optional[str] = None,
    user_id: str = "default",
    role: Optional[str] = None,
    location: Optional[str] = None,
    experience_level: Optional[str] = None,
    employment_type: Optional[str] = None,
    work_mode: Optional[str] = None,
    currency: Optional[str] = None,
    pause_for_plan_approval: Optional[bool] = None,
    target_graph: CompiledStateGraph = graph,
) -> tuple[str, dict[str, Any]]:
    """Start a new checkpointed workflow session and return (thread_id, result)."""
    active_thread_id = (
        generate_thread_id() if thread_id is None else validate_thread_id(thread_id)
    )
    config = build_thread_config(active_thread_id, user_id=user_id)

    try:
        existing = target_graph.get_state(config)
    except Exception as exc:  # noqa: BLE001
        raise SessionError(f"Checkpoint lookup failed for '{active_thread_id}': {exc}") from exc

    if existing.created_at is not None:
        raise SessionConflictError(
            f"Session '{active_thread_id}' already exists. "
            "Use a new thread_id or resume the existing session."
        )

    initial_state = create_initial_state(
        user_query=user_query,
        role=role,
        location=location,
        experience_level=experience_level,
        employment_type=employment_type,
        work_mode=work_mode,
        currency=currency,
        user_id=user_id,
        pause_for_plan_approval=pause_for_plan_approval,
    )
    try:
        result = target_graph.invoke(initial_state, config=config)
    except Exception as exc:  # noqa: BLE001
        raise SessionError(f"Failed to start workflow for '{active_thread_id}': {exc}") from exc

    return active_thread_id, result


def resume_workflow(
    thread_id: str,
    user_response: Any,
    *,
    user_id: Optional[str] = None,
    expected_question: Optional[str] = None,
    target_graph: CompiledStateGraph = graph,
) -> dict[str, Any]:
    """Resume a paused HITL workflow session on the same thread_id using Command(resume=...)."""
    validated_id = validate_thread_id(thread_id)
    validated_response = _validate_resume_input(user_response)
    config = build_thread_config(validated_id, user_id=user_id)

    try:
        snapshot = target_graph.get_state(config)
    except Exception as exc:  # noqa: BLE001
        raise SessionError(f"Checkpoint lookup failed for '{validated_id}': {exc}") from exc

    if snapshot.created_at is None or not snapshot.values:
        raise SessionNotFoundError(f"Unknown session thread_id: '{validated_id}'.")

    if not snapshot.next or not snapshot.interrupts:
        raise SessionAlreadyCompletedError(
            f"Session '{validated_id}' is already completed and cannot be resumed."
        )

    pending_interrupt = snapshot.interrupts[0]
    payload = getattr(pending_interrupt, "value", pending_interrupt)
    if isinstance(payload, dict):
        payload_thread = payload.get("thread_id")
        if payload_thread is not None and payload_thread != validated_id:
            raise SessionConflictError(
                f"Interrupt thread mismatch: expected '{validated_id}', got '{payload_thread}'."
            )
        if expected_question is not None and payload.get("question") != expected_question:
            raise SessionConflictError(
                "Pending clarification question does not match the expected session prompt."
            )

    try:
        return target_graph.invoke(Command(resume=validated_response), config=config)
    except Exception as exc:  # noqa: BLE001
        raise SessionError(f"Failed to resume workflow '{validated_id}': {exc}") from exc
