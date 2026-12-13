"""UI service layer bridging Streamlit session state with LangGraph HITL workflows."""

from datetime import datetime, timezone
import logging
import re
from typing import Any, MutableMapping, Optional

from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from app.agent.graph import graph as default_graph
from app.agent.session import (
    SessionError,
    extract_interrupt_payload,
    is_interrupted,
    resume_workflow,
    start_workflow,
)
from app.analysis.report_builder import build_demo_fixture_report
from app.analysis.report_exporter import export_report_json, export_report_markdown
from app.core.config import Settings, get_settings
from app.schemas.report import TalentMarketReport

logger = logging.getLogger(__name__)

EXAMPLE_REQUESTS: tuple[str, ...] = (
    "Data Analyst, Bangalore",
    "Engineer, Texas",
    "Analyze the market for Python developers in London, UK, including salary ranges, in-demand skills, and top hiring companies.",
    "Find software jobs in Germany.",
    "Scout senior data engineers in Manchester, permanent full-time.",
)

_QUERY_SECRET_RE = re.compile(r"(app_id|app_key|key)=[^&\s'\"]+", re.IGNORECASE)


def init_ui_session_state(session_state: MutableMapping[str, Any]) -> None:
    """Initialize required Streamlit session_state keys without overwriting active state."""
    defaults: dict[str, Any] = {
        "active_thread_id": None,
        "user_id": "default",
        "enable_plan_approval_pause": None,
        "workflow_result": None,
        "workflow_phase": "idle",
        "is_demo_mode": False,
        "last_error": None,
        "query_input": "",
        "clarification_input": "",
    }
    for key, default_val in defaults.items():
        if key not in session_state:
            session_state[key] = default_val


def reset_ui_session_state(session_state: MutableMapping[str, Any]) -> None:
    """Clear active workflow state to begin a fresh scouting session."""
    session_state["active_thread_id"] = None
    session_state["workflow_result"] = None
    session_state["workflow_phase"] = "idle"
    session_state["is_demo_mode"] = False
    session_state["last_error"] = None
    session_state["clarification_input"] = ""


def sanitize_user_text(text: str, settings: Optional[Settings] = None) -> str:
    """Redact any credentials or query-string secrets before rendering to UI."""
    sanitized = _QUERY_SECRET_RE.sub(r"\1=[REDACTED]", text)
    active_settings = settings or get_settings()

    if active_settings.google_api_key is not None:
        g_key = active_settings.google_api_key.get_secret_value().strip()
        if g_key:
            sanitized = sanitized.replace(g_key, "[REDACTED]")
    if active_settings.adzuna_app_id:
        app_id = active_settings.adzuna_app_id.strip()
        if app_id:
            sanitized = sanitized.replace(app_id, "[REDACTED]")
    if active_settings.adzuna_app_key is not None:
        app_key = active_settings.adzuna_app_key.get_secret_value().strip()
        if app_key:
            sanitized = sanitized.replace(app_key, "[REDACTED]")

    # Never surface raw Python traceback blocks to end users.
    if "Traceback (most recent call last):" in sanitized:
        sanitized = sanitized.split("Traceback (most recent call last):", 1)[0].strip() or (
            "An internal error occurred while processing the workflow."
        )
    return sanitized


def format_user_errors(
    raw_errors: Any,
    settings: Optional[Settings] = None,
) -> Optional[str]:
    """Convert raw workflow error strings into safe, actionable user messages."""
    if not isinstance(raw_errors, list) or not raw_errors:
        return None
    cleaned = [sanitize_user_text(str(err), settings=settings) for err in raw_errors if err]
    if not cleaned:
        return None
    unique = list(dict.fromkeys(cleaned))
    return "\n".join(f"• {msg}" for msg in unique)


def _sync_phase_from_result(
    session_state: MutableMapping[str, Any],
    result: dict[str, Any],
    settings: Optional[Settings] = None,
) -> None:
    """Update workflow_phase and last_error consistently from LangGraph output."""
    session_state["workflow_result"] = result

    if is_interrupted(result):
        payload = extract_interrupt_payload(result) or {}
        if payload.get("interrupt_type") == "plan_approval":
            session_state["workflow_phase"] = "waiting_for_plan_approval"
        else:
            session_state["workflow_phase"] = "waiting_for_clarification"
        session_state["last_error"] = None
        return

    status = result.get("workflow_status")
    if status == "completed":
        session_state["workflow_phase"] = "completed"
        session_state["last_error"] = None
    elif status == "max_attempts_exceeded":
        session_state["workflow_phase"] = "max_attempts_exceeded"
        session_state["last_error"] = sanitize_user_text(
            result.get("clarification_question")
            or "Maximum clarification attempts reached without complete search criteria.",
            settings=settings,
        )
    else:
        session_state["workflow_phase"] = "failed"
        session_state["last_error"] = (
            format_user_errors(result.get("errors"), settings=settings)
            or sanitize_user_text(
                result.get("clarification_question")
                or "Workflow could not complete due to a configuration or API error.",
                settings=settings,
            )
        )


def get_saved_user_preferences(
    target_graph: CompiledStateGraph,
    user_id: str,
) -> dict[str, Any]:
    """Read persisted currency/work_mode preferences for user_id from LangGraph Store."""
    store = getattr(target_graph, "store", None)
    clean_uid = user_id.strip() if isinstance(user_id, str) and user_id.strip() else "default"
    if store is None:
        return {}
    try:
        item = store.get(("user_preferences", clean_uid), "defaults")
        if item is not None and isinstance(item.value, dict):
            return {
                k: v
                for k, v in item.value.items()
                if k in {"currency", "work_mode"} and isinstance(v, str) and v.strip()
            }
    except Exception:  # noqa: BLE001
        return {}
    return {}


def submit_new_request(
    session_state: MutableMapping[str, Any],
    user_query: str,
    *,
    user_id: Optional[str] = None,
    pause_for_plan_approval: Optional[bool] = None,
    target_graph: CompiledStateGraph = default_graph,
    settings: Optional[Settings] = None,
) -> bool:
    """Validate input and start a new checkpointed LangGraph session."""
    init_ui_session_state(session_state)
    cleaned = user_query.strip() if isinstance(user_query, str) else ""
    if len(cleaned) < 3:
        session_state["last_error"] = (
            "Please enter a hiring request of at least 3 characters (for example, "
            "'Data Analyst, Bangalore' or 'Python developers in London')."
        )
        return False

    session_state["is_demo_mode"] = False
    session_state["last_error"] = None
    active_user_id = (
        user_id.strip()
        if isinstance(user_id, str) and user_id.strip()
        else str(session_state.get("user_id") or "default").strip() or "default"
    )

    effective_plan_pause = (
        pause_for_plan_approval
        if isinstance(pause_for_plan_approval, bool)
        else (
            session_state.get("enable_plan_approval_pause")
            if isinstance(session_state.get("enable_plan_approval_pause"), bool)
            else None
        )
    )

    try:
        thread_id, result = start_workflow(
            user_query=cleaned,
            user_id=active_user_id,
            pause_for_plan_approval=effective_plan_pause,
            target_graph=target_graph,
        )
    except SessionError as exc:
        logger.warning("Failed to start workflow session: %s", sanitize_user_text(str(exc), settings))
        session_state["workflow_phase"] = "failed"
        session_state["last_error"] = sanitize_user_text(str(exc), settings=settings)
        return False
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error starting workflow: %s", type(exc).__name__)
        session_state["workflow_phase"] = "failed"
        session_state["last_error"] = (
            "An unexpected error occurred while starting the workflow. Please try again."
        )
        return False

    session_state["active_thread_id"] = thread_id
    _sync_phase_from_result(session_state, result, settings=settings)
    return True


def submit_clarification_answer(
    session_state: MutableMapping[str, Any],
    answer: Any,
    *,
    target_graph: CompiledStateGraph = default_graph,
    settings: Optional[Settings] = None,
) -> bool:
    """Resume the paused LangGraph thread with the user's clarification or plan-approval answer."""
    init_ui_session_state(session_state)
    thread_id = session_state.get("active_thread_id")
    if not isinstance(thread_id, str) or not thread_id.strip():
        session_state["last_error"] = "No active paused session found. Please start a new request."
        return False

    if isinstance(answer, str):
        cleaned_answer: Any = answer.strip()
        if not cleaned_answer:
            session_state["last_error"] = "Please enter a non-empty clarification response."
            return False
    elif isinstance(answer, dict) and answer:
        cleaned_answer = answer
    else:
        session_state["last_error"] = "Please enter a non-empty clarification response."
        return False

    prev_result = session_state.get("workflow_result")
    payload = extract_interrupt_payload(prev_result) if isinstance(prev_result, dict) else None
    expected_question = payload.get("question") if isinstance(payload, dict) else None
    active_user_id = str(session_state.get("user_id") or "default").strip() or "default"

    try:
        result = resume_workflow(
            thread_id=thread_id,
            user_response=cleaned_answer,
            user_id=active_user_id,
            expected_question=expected_question,
            target_graph=target_graph,
        )
    except SessionError as exc:
        logger.warning(
            "Clarification resume failed for thread %s: %s",
            thread_id,
            sanitize_user_text(str(exc), settings),
        )
        session_state["last_error"] = sanitize_user_text(str(exc), settings=settings)
        return False
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error resuming thread %s: %s", thread_id, type(exc).__name__)
        session_state["last_error"] = (
            "An unexpected error occurred while resuming the session. Please try again."
        )
        return False

    _sync_phase_from_result(session_state, result, settings=settings)
    return True


def load_demo_workflow(
    session_state: MutableMapping[str, Any],
    *,
    settings: Optional[Settings] = None,
) -> None:
    """Populate session state with clearly labelled offline demo fixture results."""
    init_ui_session_state(session_state)
    active_settings = settings or get_settings()
    postings, metadata, report = build_demo_fixture_report(settings=active_settings)

    session_state["active_thread_id"] = None
    session_state["is_demo_mode"] = True
    session_state["workflow_phase"] = "completed"
    session_state["last_error"] = None
    session_state["clarification_input"] = ""
    session_state["workflow_result"] = {
        "user_query": "[Demo Fixture] Python Engineer in London",
        "role": "Python Engineer",
        "location": "London",
        "clarification_needed": False,
        "search_params": {"role": "Python Engineer", "location": "London"},
        "search_metadata": metadata,
        "job_postings": postings,
        "analysis_results": {"demo_fixture": True},
        "final_report": report.model_dump(mode="json"),
        "workflow_status": "completed",
        "errors": [],
    }


def derive_workflow_status(
    result: Optional[dict[str, Any]],
    *,
    phase: str = "idle",
    is_demo: bool = False,
) -> dict[str, Any]:
    """Derive honest workflow status label and step states from actual state only."""
    if not isinstance(result, dict) or phase == "idle":
        return {
            "label": "Ready — submit a job market request to begin.",
            "steps": [],
        }

    if is_demo:
        return {
            "label": "Completed (Sample Demo Fixture — Not Live API Data)",
            "steps": [
                ("Demo fixture dataset loaded", "done"),
                ("Market data analyzed", "done"),
                ("Brief generated", "done"),
            ],
        }

    interrupted = is_interrupted(result)
    payload = extract_interrupt_payload(result) or {} if interrupted else {}
    interrupt_type = payload.get("interrupt_type")
    status = result.get("workflow_status")
    has_query = bool(result.get("user_query"))
    has_search_params = bool(result.get("search_params"))
    has_search_plan = bool(result.get("search_plan"))
    has_metadata = bool(result.get("search_metadata"))
    has_analysis = bool(result.get("analysis_results"))
    has_report = result.get("final_report") is not None
    retries = int(result.get("search_retries") or 0)

    steps: list[tuple[str, str]] = [
        ("Request submitted", "done" if has_query else "pending"),
        (
            "Request analyzed & validated",
            "failed"
            if status == "failed" and not has_search_params
            else (
                "active"
                if interrupted and interrupt_type != "plan_approval"
                else ("done" if has_search_params else "pending")
            ),
        ),
        (
            "Human-in-the-loop clarification",
            "failed"
            if status == "max_attempts_exceeded"
            else (
                "active"
                if interrupted and interrupt_type != "plan_approval"
                else ("done" if result.get("clarification_attempts") else "skipped")
            ),
        ),
        (
            "Search plan drafted",
            "active"
            if interrupted and interrupt_type == "plan_approval"
            else ("done" if has_search_plan else "pending"),
        ),
        (
            f"Job postings fetched & deduplicated{f' ({retries} broadening retries)' if retries else ''}",
            "failed"
            if status == "failed" and has_search_params and not has_report
            else ("done" if has_metadata and status == "completed" else "pending"),
        ),
        (
            "Parallel batch analysis & market brief generated",
            "done" if has_analysis and has_report and status == "completed" else "pending",
        ),
    ]

    if interrupted:
        if interrupt_type == "plan_approval":
            label = "Waiting for search plan approval"
        else:
            attempt = payload.get("attempt", 1)
            max_attempts = payload.get("max_attempts", 3)
            label = f"Waiting for clarification (attempt {attempt} of {max_attempts})"
    elif status == "completed" and has_report:
        label = "Completed"
    elif status == "max_attempts_exceeded":
        label = "Failed — clarification attempt limit reached"
    elif status == "failed":
        label = "Failed"
    else:
        label = "In progress"

    return {"label": label, "steps": steps}


def validate_report_state(
    result: Optional[dict[str, Any]],
) -> tuple[Optional[TalentMarketReport], Optional[str]]:
    """Safely validate final_report in state without crashing the UI."""
    if not isinstance(result, dict):
        return None, None
    raw_report = result.get("final_report")
    if raw_report is None:
        return None, None
    try:
        return TalentMarketReport.model_validate(raw_report), None
    except ValidationError:
        logger.warning("Invalid final_report payload encountered in UI state.")
        return None, "The generated market report failed schema validation and cannot be displayed."


def prepare_report_downloads(
    report: TalentMarketReport,
    *,
    is_demo: bool = False,
) -> dict[str, str]:
    """Generate JSON/Markdown payloads and safe filenames using existing exporters."""
    role_slug = re.sub(r"[^A-Za-z0-9]+", "_", (report.role or "market").lower()).strip("_") or "market"
    loc_slug = re.sub(r"[^A-Za-z0-9]+", "_", (report.location or "report").lower()).strip("_") or "report"
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    prefix = "demo_fixture_" if is_demo else "talent_market_brief_"
    stem = f"{prefix}{role_slug}_{loc_slug}_{date_part}"

    return {
        "json_data": export_report_json(report),
        "markdown_data": export_report_markdown(report),
        "json_filename": f"{stem}.json",
        "markdown_filename": f"{stem}.md",
    }


def _format_job_salary(job: dict[str, Any]) -> str:
    s_min = job.get("salary_min")
    s_max = job.get("salary_max")
    currency = job.get("salary_currency") or ""
    suffix = f" {currency}" if currency else ""
    if s_min is not None and s_max is not None:
        return f"{float(s_min):,.0f} – {float(s_max):,.0f}{suffix}"
    if s_min is not None:
        return f"From {float(s_min):,.0f}{suffix}"
    if s_max is not None:
        return f"Up to {float(s_max):,.0f}{suffix}"
    return "Not disclosed"


def build_jobs_table_rows(job_postings: Any) -> list[dict[str, Any]]:
    """Transform normalized JobPosting dicts into safe, readable UI table rows."""
    if not isinstance(job_postings, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in job_postings:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "Title": item.get("title") or "Untitled",
                "Employer": item.get("company") or "Not listed",
                "Location": item.get("location") or "Not listed",
                "Salary": _format_job_salary(item),
                "Posted": item.get("created_at") or "Not listed",
                "Source": item.get("redirect_url") or "",
            }
        )
    return rows
