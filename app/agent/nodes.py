"""LangGraph node implementations for the Talent Market Scout Agent workflow."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from app.agent.state import AgentState
from app.analysis.report_builder import build_market_report, run_market_analysis
from app.analysis.skills_analyzer import extract_skills_from_text
from app.core.config import ConfigurationError, Settings, get_settings
from app.core.geo import COUNTRY_TO_CURRENCY, resolve_adzuna_country
from app.core.llm import (
    invoke_structured_with_fallback,
    invoke_tools_with_fallback,
    sanitize_secret,
)
from app.prompts.batch_analysis import build_batch_analysis_messages
from app.prompts.request_analysis import (
    build_clarification_merge_messages,
    build_request_analysis_messages,
)
from app.prompts.search_planning import (
    build_fetch_agent_messages,
    build_search_plan_messages,
)
from app.schemas.report import BatchExtractionOutput, PostingSkillExtraction
from app.schemas.request import (
    RequestExtractionResult,
    SearchPlan,
    TalentSearchRequest,
)
from app.tools.job_normalizer import deduplicate_job_postings
from app.tools.job_search import search_adzuna_jobs

logger = logging.getLogger(__name__)

_VAGUE_RESPONSES = {
    "jobs",
    "job",
    "roles",
    "role",
    "software jobs",
    "software roles",
    "tech jobs",
    "tech roles",
    "developer jobs",
    "it jobs",
    "anything",
    "any",
    "whatever",
    "idk",
    "i don't know",
    "dont know",
    "don't know",
    "not sure",
    "unsure",
    "unknown",
    "none",
    "n/a",
    "na",
    "null",
    "?",
}

_BROAD_ROLES = {
    "engineer",
    "engineers",
    "developer",
    "developers",
    "analyst",
    "analysts",
    "manager",
    "managers",
    "specialist",
    "consultant",
    "designer",
    "architect",
    "technician",
    "coordinator",
    "associate",
    "intern",
    "lead",
    "director",
    "staff",
    "software",
    "tech",
    "it",
}

_BROAD_US_STATES = {
    "texas",
    "tx",
    "california",
    "ca",
    "florida",
    "fl",
    "new york state",
    "illinois",
    "ohio",
    "georgia",
    "pennsylvania",
    "virginia",
    "north carolina",
}

_SENIORITY_PREFIX_RE = re.compile(
    r"^(?:junior|jr\.?|mid[-\s]?level|senior|sr\.?|staff|principal|lead|head of)\s+",
    re.IGNORECASE,
)
_SPLIT_ROLE_LOCATION_RE = re.compile(r"^(.+?)\s+(?:in|at)\s+(.+)$", re.IGNORECASE)
_KV_ROLE_RE = re.compile(r"role\s*[:=]\s*([^,;\n]+)", re.IGNORECASE)
_KV_LOCATION_RE = re.compile(r"location\s*[:=]\s*([^,;\n]+)", re.IGNORECASE)
_CURRENCY_TOKEN_RE = re.compile(
    r"\b(USD|INR|GBP|EUR|CAD|AUD|SGD|NZD|BRL|ZAR|PLN|MXN|CHF)\b",
    re.IGNORECASE,
)
_WORK_MODE_RE = re.compile(r"\b(remote|hybrid|on[-\s]?site|onsite)\b", re.IGNORECASE)

_STORE_NAMESPACE_PREFIX = "user_preferences"
_STORE_PREF_KEY = "defaults"


class _StructuredFallbackAdapter:
    """Thin adapter exposing `.invoke(messages)` over `invoke_structured_with_fallback`."""

    def __init__(self, schema: type[Any], settings: Settings) -> None:
        self._schema = schema
        self._settings = settings

    def invoke(self, messages: Any) -> Any:
        result, _model_used = invoke_structured_with_fallback(
            messages=messages,
            schema=self._schema,
            settings=self._settings,
        )
        return result


def _normalize_optional_text(value: Any) -> Any:
    """Strip whitespace from strings, convert blank strings to None, and leave non-strings untouched."""
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    cleaned = value.strip()
    return cleaned if cleaned else None


def _normalize_user_query(value: Any) -> Any:
    """Safely normalize user_query without invoking string methods on non-strings."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return value


def _clean_clarification_text(text: str) -> str:
    """Trim whitespace and trailing sentence punctuation from clarification input."""
    return text.strip().rstrip(".!").strip()


def _is_vague_value(value: str) -> bool:
    """Return True if a response is a known non-answer or overly vague placeholder."""
    return value.strip().lower() in _VAGUE_RESPONSES


def _is_broad_role(value: Any) -> bool:
    """Return True if a role is overly generic (e.g., bare 'Engineer' or 'software jobs')."""
    if not isinstance(value, str):
        return True
    cleaned = value.strip().lower()
    return len(cleaned) < 2 or cleaned in _VAGUE_RESPONSES or cleaned in _BROAD_ROLES


def _is_broad_us_state(value: Any) -> bool:
    """Return True if a location is a standalone whole US state with no city specified."""
    if not isinstance(value, str):
        return False
    return value.strip().lower() in _BROAD_US_STATES


def _sanitize_error_message(message: str, secret: str) -> str:
    """Redact any accidental occurrence of an API secret from error text."""
    return sanitize_secret(message, secret)


def _build_request_analyzer(settings: Settings) -> Any:
    """Construct a structured-output Gemini runnable using validated settings."""
    return _StructuredFallbackAdapter(RequestExtractionResult, settings)


def _build_search_planner(settings: Settings) -> Any:
    """Construct a structured-output Gemini runnable for SearchPlan drafting."""
    return _StructuredFallbackAdapter(SearchPlan, settings)


def _build_fetch_tool_agent(settings: Settings) -> Any:
    """Return a callable invoking Gemini with bound `search_adzuna_jobs` tool."""

    def _invoke(messages: list[Any]) -> Any:
        ai_message, _model_used = invoke_tools_with_fallback(
            messages=messages,
            tools=[search_adzuna_jobs],
            settings=settings,
        )
        return ai_message

    return _invoke


def _build_batch_analyzer(settings: Settings) -> Any:
    """Construct a structured-output Gemini runnable for parallel posting batch extraction."""
    return _StructuredFallbackAdapter(BatchExtractionOutput, settings)


def _coerce_extraction_result(raw_output: Any) -> RequestExtractionResult:
    """Validate structured output from Gemini into RequestExtractionResult."""
    if isinstance(raw_output, RequestExtractionResult):
        return raw_output
    if isinstance(raw_output, dict):
        return RequestExtractionResult.model_validate(raw_output)
    raise ValueError(
        f"Gemini returned unexpected structured output type: {type(raw_output).__name__}."
    )


def _collect_field_errors(
    user_query: Any,
    role: Any,
    location: Any,
    experience_level: Any = None,
    employment_type: Any = None,
    work_mode: Any = None,
    currency: Any = None,
) -> list[str]:
    """Validate presence and string types for request fields."""
    errors: list[str] = []

    if not isinstance(user_query, str):
        errors.append(
            f"Invalid type for user_query: expected str, got {type(user_query).__name__}."
        )
    elif not user_query:
        errors.append("user_query cannot be empty.")

    for field_name, field_value in (("role", role), ("location", location)):
        if field_value is None:
            errors.append(f"Missing required field: {field_name}.")
        elif not isinstance(field_value, str):
            errors.append(
                f"Invalid type for {field_name}: expected str, got {type(field_value).__name__}."
            )

    for opt_name, opt_value in (
        ("experience_level", experience_level),
        ("employment_type", employment_type),
        ("work_mode", work_mode),
        ("currency", currency),
    ):
        if opt_value is not None and not isinstance(opt_value, str):
            errors.append(
                f"Invalid type for {opt_name}: expected str, got {type(opt_value).__name__}."
            )

    return errors


def _determine_missing_fields(state: AgentState) -> list[str]:
    """Identify which essential search fields are missing, invalid, or ambiguous."""
    missing: list[str] = []
    role = state.get("role")
    location = state.get("location")
    ambiguous = list(state.get("ambiguous_fields") or [])

    if (
        not isinstance(role, str)
        or len(role.strip()) < 2
        or _is_broad_role(role)
        or "role" in ambiguous
    ):
        missing.append("role")

    if (
        not isinstance(location, str)
        or len(location.strip()) < 2
        or _is_vague_value(location)
        or "location" in ambiguous
    ):
        missing.append("location")

    if not missing and state.get("clarification_needed"):
        missing.append("role")

    return missing


def _build_clarification_questions(
    role: Any,
    location: Any,
    ambiguous_fields: Optional[list[str]] = None,
    existing_questions: Optional[list[str]] = None,
) -> list[str]:
    """Build 1 to 3 concise clarification questions targeting missing or broad fields."""
    cleaned_existing = [
        q.strip() for q in (existing_questions or []) if isinstance(q, str) and q.strip()
    ]
    amb_set = set(ambiguous_fields or [])
    missing_role = (
        not isinstance(role, str)
        or len(role.strip()) < 2
        or _is_broad_role(role)
        or "role" in amb_set
    )
    missing_location = (
        not isinstance(location, str)
        or len(location.strip()) < 2
        or _is_vague_value(location)
        or "location" in amb_set
    )

    if cleaned_existing:
        questions = list(dict.fromkeys(cleaned_existing))[:3]
        # Ensure both role and location are addressed if both are ambiguous/missing
        combined_lower = " ".join(questions).lower()
        if missing_location and _is_broad_us_state(location) and len(questions) < 3:
            if not any(tok in combined_lower for tok in ("city", "metro", "austin", "statewide")):
                questions.append(
                    f"Which city or metro area in {location} should I focus on (or statewide / remote)?"
                )
        return questions[:3]

    questions: list[str] = []
    if missing_role and missing_location:
        if isinstance(role, str) and _is_broad_role(role) and isinstance(location, str) and _is_broad_us_state(location):
            questions.append(
                f"Which specific '{role}' discipline should I research (e.g., Software, Mechanical, Civil, Data, or Electrical Engineer)?"
            )
            questions.append(
                f"Which city or metro area in {location} (e.g., Austin, Dallas, Houston), or statewide / remote?"
            )
            questions.append(
                "Do you have a preferred seniority level, work mode (remote/hybrid/on-site), or currency?"
            )
        else:
            questions.append(
                "Which specific job role and geographic location (or Remote) would you like me to research?"
            )
    elif missing_role:
        if isinstance(role, str) and _is_broad_role(role) and isinstance(location, str):
            questions.append(
                f"Which specific '{role}' specialization in {location} would you like me to research?"
            )
        else:
            questions.append(
                f"Which specific job role in {location} would you like me to research?"
            )
    elif missing_location:
        if isinstance(location, str) and _is_broad_us_state(location):
            questions.append(
                f"Which city or metro area in {location} should I search for {role} (or statewide / remote)?"
            )
        else:
            questions.append(
                f"Which city, country, or region (or Remote) should I research for {role}?"
            )
    else:
        questions.append(
            "Could you clarify the specific job role and location so I can prepare accurate search parameters?"
        )

    return questions[:3]


def _extract_optional_hints_from_text(text: str) -> dict[str, str]:
    """Deterministically detect explicit currency or work_mode tokens in a clarification answer."""
    hints: dict[str, str] = {}
    currency_match = _CURRENCY_TOKEN_RE.search(text)
    if currency_match:
        hints["currency"] = currency_match.group(1).upper()
    mode_match = _WORK_MODE_RE.search(text)
    if mode_match:
        raw_mode = mode_match.group(1).lower().replace(" ", "-")
        hints["work_mode"] = "on-site" if raw_mode in {"onsite", "on-site"} else raw_mode
    return hints


def _parse_dict_clarification(
    response: dict[str, Any],
    current_role: Any,
    current_location: Any,
    current_exp: Any,
    current_emp: Any,
    current_work_mode: Any,
    current_currency: Any,
    missing_fields: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Extract missing fields from a structured dict resume payload without clobbering explicit values."""
    updates: dict[str, Any] = {}
    errors: list[str] = []

    if not response:
        return updates, ["Clarification response dictionary cannot be empty."]

    role_ambiguous = "role" in missing_fields
    location_ambiguous = "location" in missing_fields

    if "role" in response:
        raw_role = response["role"]
        if not isinstance(raw_role, str):
            errors.append("Invalid type for role in clarification response; expected str.")
        else:
            cleaned_role = _clean_clarification_text(raw_role)
            if not cleaned_role or _is_broad_role(cleaned_role):
                errors.append("Clarification role is empty or still ambiguous.")
            elif current_role is None or not isinstance(current_role, str) or role_ambiguous:
                updates["role"] = cleaned_role

    if "location" in response:
        raw_loc = response["location"]
        if not isinstance(raw_loc, str):
            errors.append("Invalid type for location in clarification response; expected str.")
        else:
            cleaned_loc = _clean_clarification_text(raw_loc)
            if not cleaned_loc or _is_vague_value(cleaned_loc):
                errors.append("Clarification location is empty or still ambiguous.")
            elif current_location is None or not isinstance(current_location, str) or location_ambiguous:
                updates["location"] = cleaned_loc

    if "experience_level" in response and current_exp is None:
        raw_exp = response["experience_level"]
        if isinstance(raw_exp, str) and raw_exp.strip():
            updates["experience_level"] = _clean_clarification_text(raw_exp)

    if "employment_type" in response and current_emp is None:
        raw_emp = response["employment_type"]
        if isinstance(raw_emp, str) and raw_emp.strip():
            updates["employment_type"] = _clean_clarification_text(raw_emp)

    if "work_mode" in response and current_work_mode is None:
        raw_wm = response["work_mode"]
        if isinstance(raw_wm, str) and raw_wm.strip():
            updates["work_mode"] = _clean_clarification_text(raw_wm).lower()

    if "currency" in response and current_currency is None:
        raw_cur = response["currency"]
        if isinstance(raw_cur, str) and raw_cur.strip():
            updates["currency"] = _clean_clarification_text(raw_cur).upper()

    if not updates and not errors:
        errors.append("Clarification response did not provide any usable missing fields.")

    return updates, errors


def _parse_text_clarification(
    response: str,
    current_role: Any,
    current_location: Any,
    missing_fields: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Deterministic fallback parser for natural-language clarification answers."""
    cleaned = _clean_clarification_text(response)
    if not cleaned:
        return {}, ["Clarification response cannot be empty."]
    if _is_vague_value(cleaned):
        return {}, [
            "Clarification response is still ambiguous; please provide a specific role or location."
        ]

    updates: dict[str, Any] = _extract_optional_hints_from_text(cleaned)

    kv_role = _KV_ROLE_RE.search(cleaned)
    kv_loc = _KV_LOCATION_RE.search(cleaned)
    if kv_role or kv_loc:
        if kv_role and ("role" in missing_fields or current_role is None):
            candidate_role = _clean_clarification_text(kv_role.group(1))
            if candidate_role and not _is_broad_role(candidate_role):
                updates["role"] = candidate_role
        if kv_loc and ("location" in missing_fields or current_location is None):
            candidate_loc = _clean_clarification_text(kv_loc.group(1))
            if candidate_loc and not _is_vague_value(candidate_loc):
                updates["location"] = candidate_loc
        if "role" in updates or "location" in updates:
            return updates, []
        return {}, ["Clarification response did not contain valid role or location values."]

    need_role = "role" in missing_fields
    need_location = "location" in missing_fields

    # Strip trailing currency token for cleaner role/location parsing
    text_for_split = re.sub(
        r"[,\s]+\b(USD|INR|GBP|EUR|CAD|AUD|SGD|NZD|BRL|ZAR|PLN|MXN|CHF)\b$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    if need_role and need_location:
        match = _SPLIT_ROLE_LOCATION_RE.match(text_for_split)
        if match:
            cand_role = _clean_clarification_text(match.group(1))
            cand_loc = _clean_clarification_text(match.group(2))
            if cand_role and not _is_broad_role(cand_role):
                updates["role"] = cand_role
            if cand_loc and not _is_vague_value(cand_loc):
                updates["location"] = cand_loc
            if "role" in updates or "location" in updates:
                return updates, []
            return {}, ["Clarification response is still ambiguous; please specify role and location."]

        if not _is_broad_role(text_for_split):
            updates["role"] = text_for_split
            return updates, []
        return {}, ["Clarification response is still ambiguous; please provide a specific job role."]

    if need_role:
        if _is_broad_role(text_for_split):
            return {}, ["Clarification role is still too broad; please specify a concrete role."]
        updates["role"] = text_for_split
        return updates, []

    if need_location:
        updates["location"] = text_for_split
        return updates, []

    return {}, ["No missing fields required clarification."]


def _parse_clarification_response(
    user_response: Any,
    state: AgentState,
    missing_fields: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Validate and map a HITL resume payload onto missing AgentState fields."""
    if isinstance(user_response, dict):
        return _parse_dict_clarification(
            user_response,
            current_role=state.get("role"),
            current_location=state.get("location"),
            current_exp=state.get("experience_level"),
            current_emp=state.get("employment_type"),
            current_work_mode=state.get("work_mode"),
            current_currency=state.get("currency"),
            missing_fields=missing_fields,
        )
    if isinstance(user_response, str):
        return _parse_text_clarification(
            user_response,
            current_role=state.get("role"),
            current_location=state.get("location"),
            missing_fields=missing_fields,
        )
    return {}, [
        f"Invalid clarification response type: expected str or dict, got {type(user_response).__name__}."
    ]


def _resolve_user_id(state: AgentState, config: Optional[RunnableConfig]) -> str:
    """Resolve logical user_id from state or RunnableConfig for LangGraph Store lookup."""
    state_uid = state.get("user_id")
    if isinstance(state_uid, str) and state_uid.strip():
        return state_uid.strip()
    if isinstance(config, dict):
        cfg_uid = (config.get("configurable") or {}).get("user_id")
        if isinstance(cfg_uid, str) and cfg_uid.strip():
            return cfg_uid.strip()
    return "default"


def initialize_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
    *,
    store: Optional[BaseStore] = None,
) -> dict[str, Any]:
    """Normalize initial inputs, isolate default containers, and recall Store user preferences."""
    user_query = _normalize_user_query(state.get("user_query"))
    user_id = _resolve_user_id(state, config)
    role = _normalize_optional_text(state.get("role"))
    location = _normalize_optional_text(state.get("location"))
    experience_level = _normalize_optional_text(state.get("experience_level"))
    employment_type = _normalize_optional_text(state.get("employment_type"))
    work_mode = _normalize_optional_text(state.get("work_mode"))
    currency = _normalize_optional_text(state.get("currency"))
    clarification_question = _normalize_optional_text(state.get("clarification_question"))

    recalled_preferences: dict[str, Any] = {}
    if store is not None:
        try:
            item = store.get((_STORE_NAMESPACE_PREFIX, user_id), _STORE_PREF_KEY)
            if item is not None and isinstance(item.value, dict):
                saved_cur = item.value.get("currency")
                saved_wm = item.value.get("work_mode")
                if isinstance(saved_cur, str) and saved_cur.strip():
                    recalled_preferences["currency"] = saved_cur.strip().upper()
                    if currency is None:
                        currency = recalled_preferences["currency"]
                if isinstance(saved_wm, str) and saved_wm.strip():
                    recalled_preferences["work_mode"] = saved_wm.strip().lower()
                    if work_mode is None:
                        work_mode = recalled_preferences["work_mode"]
        except Exception as exc:  # noqa: BLE001
            logger.debug("LangGraph Store preference recall skipped: %s", exc)

    raw_answers = state.get("clarification_answers")
    raw_history = state.get("clarification_history")
    raw_validation_errors = state.get("validation_errors")
    raw_params = state.get("search_params")
    raw_plan = state.get("search_plan")
    raw_metadata = state.get("search_metadata")
    raw_postings = state.get("job_postings")
    raw_analysis = state.get("analysis_results")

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
        "clarification_question": clarification_question,
        "clarification_questions": [],
        "clarification_payload": None,
        "clarification_attempts": 0,
        "clarification_answers": dict(raw_answers) if isinstance(raw_answers, dict) else {},
        "clarification_history": list(raw_history) if isinstance(raw_history, list) else [],
        "workflow_status": "in_progress",
        "validation_errors": (
            list(raw_validation_errors) if isinstance(raw_validation_errors, list) else []
        ),
        "search_params": dict(raw_params) if isinstance(raw_params, dict) else {},
        "search_plan": dict(raw_plan) if isinstance(raw_plan, dict) else {},
        "plan_approved": False,
        "pause_for_plan_approval": (
            state.get("pause_for_plan_approval")
            if isinstance(state.get("pause_for_plan_approval"), bool)
            else None
        ),
        "search_retries": 0,
        "broadening_history": [],
        "pending_tool_calls": [],
        "raw_postings_buffer": [],
        "search_metadata": dict(raw_metadata) if isinstance(raw_metadata, dict) else {},
        "job_postings": list(raw_postings) if isinstance(raw_postings, list) else [],
        "recalled_preferences": recalled_preferences,
        "analysis_results": dict(raw_analysis) if isinstance(raw_analysis, dict) else {},
        "final_report": state.get("final_report"),
    }


def _apply_ambiguity_safety_net(
    role: Any,
    location: Any,
    extracted: RequestExtractionResult,
    attempts: int,
) -> tuple[bool, list[str], list[str]]:
    """Enforce deterministic ambiguity guardrails for overly broad roles or standalone US states."""
    ambiguous_fields = list(extracted.ambiguous_fields or [])
    is_ambiguous = bool(extracted.is_ambiguous)

    if role is None or (isinstance(role, str) and _is_broad_role(role)):
        is_ambiguous = True
        if "role" not in ambiguous_fields:
            ambiguous_fields.append("role")

    if location is None or (isinstance(location, str) and _is_vague_value(location)):
        is_ambiguous = True
        if "location" not in ambiguous_fields:
            ambiguous_fields.append("location")
    elif attempts == 0 and isinstance(location, str) and _is_broad_us_state(location):
        # On the first turn, a whole US state like "Texas" without a city is ambiguous.
        is_ambiguous = True
        if "location" not in ambiguous_fields:
            ambiguous_fields.append("location")

    questions = (
        _build_clarification_questions(
            role=role,
            location=location,
            ambiguous_fields=ambiguous_fields,
            existing_questions=extracted.clarification_questions,
        )
        if is_ambiguous
        else []
    )
    return is_ambiguous, ambiguous_fields, questions


def analyze_request_node(state: AgentState) -> dict[str, Any]:
    """Use Gemini structured output to interpret initial requests or merge HITL clarifications.

    On turn 0: analyzes `user_query` directly.
    On post-clarification turns (when `clarification_history` is non-empty): passes the
    original query + full Q&A history to Gemini so natural-language multi-field answers
    (e.g., "Software Engineer in Austin, Texas, USD") are merged cleanly, with deterministic
    fallback if Gemini is unavailable or returns no updates.
    """
    user_query = state.get("user_query")
    if not isinstance(user_query, str) or not user_query:
        return {}

    history = list(state.get("clarification_history") or [])
    attempts = int(state.get("clarification_attempts") or 0)
    is_clarification_merge = len(history) > 0

    api_key = ""
    extracted: Optional[RequestExtractionResult] = None
    try:
        settings = get_settings()
        api_key = settings.require_google_api_key()
        analyzer = _build_request_analyzer(settings)
        if is_clarification_merge:
            messages = build_clarification_merge_messages(
                original_query=user_query,
                current_fields={
                    "role": state.get("role") if isinstance(state.get("role"), str) else None,
                    "location": (
                        state.get("location") if isinstance(state.get("location"), str) else None
                    ),
                    "experience_level": state.get("experience_level"),
                    "employment_type": state.get("employment_type"),
                    "work_mode": state.get("work_mode"),
                    "currency": state.get("currency"),
                },
                clarification_history=history,
            )
        else:
            messages = build_request_analysis_messages(user_query)

        raw_output = analyzer.invoke(messages)
        extracted = _coerce_extraction_result(raw_output)
    except ConfigurationError as exc:
        if is_clarification_merge:
            # Post-clarification deterministic fallback keeps HITL working even offline.
            return {}
        return {
            "clarification_needed": True,
            "workflow_status": "failed",
            "errors": [f"Configuration error: {exc}"],
        }
    except (ValidationError, TimeoutError, ValueError, Exception) as exc:  # noqa: BLE001
        safe_detail = _sanitize_error_message(str(exc) or type(exc).__name__, api_key)
        if is_clarification_merge:
            return {
                "errors": [f"Gemini clarification merge fallback triggered: {safe_detail}"],
            }
        return {
            "clarification_needed": True,
            "workflow_status": "failed",
            "errors": [f"Gemini request analysis failed: {safe_detail}"],
        }

    assert extracted is not None
    extracted_role = (
        None
        if (extracted.role is not None and _is_vague_value(extracted.role))
        else extracted.role
    )

    prev_ambiguous = set(state.get("ambiguous_fields") or [])
    current_role = state.get("role")
    current_location = state.get("location")

    if is_clarification_merge:
        # Only update role/location from LLM merge when missing, ambiguous, or refined cleanly;
        # never overwrite an already-valid non-ambiguous explicit value from the user.
        if (
            current_role is None
            or not isinstance(current_role, str)
            or _is_broad_role(current_role)
            or "role" in prev_ambiguous
        ):
            role = (
                extracted_role
                if (extracted_role is not None and not _is_broad_role(extracted_role))
                else current_role
            )
        else:
            role = current_role

        if (
            current_location is None
            or not isinstance(current_location, str)
            or _is_vague_value(current_location)
            or "location" in prev_ambiguous
        ):
            location = (
                extracted.location
                if (extracted.location is not None and not _is_vague_value(extracted.location))
                else current_location
            )
        else:
            location = current_location

        experience_level = extracted.experience_level or state.get("experience_level")
        employment_type = extracted.employment_type or state.get("employment_type")
        work_mode = extracted.work_mode or state.get("work_mode")
        currency = extracted.currency or state.get("currency")

        # If a single-response test stub echoed the old ambiguous result, rely on
        # the deterministic parsed values already stored by clarification_node!
        still_missing_role = not isinstance(role, str) or _is_broad_role(role)
        still_missing_loc = not isinstance(location, str) or _is_vague_value(location)
        if not still_missing_role and not still_missing_loc:
            return {
                "role": role,
                "location": location,
                "experience_level": experience_level,
                "employment_type": employment_type,
                "work_mode": work_mode,
                "currency": currency,
                "ambiguous_fields": [],
                "clarification_needed": False,
                "clarification_question": None,
                "clarification_questions": [],
            }

        ambiguous_fields: list[str] = []
        if still_missing_role:
            ambiguous_fields.append("role")
        if still_missing_loc:
            ambiguous_fields.append("location")
        prior_questions = {
            q.strip().lower()
            for entry in history
            for q in (entry.get("questions") or [])
            if isinstance(q, str)
        }
        fresh_llm_questions = [
            q
            for q in (extracted.clarification_questions or [])
            if isinstance(q, str) and q.strip() and q.strip().lower() not in prior_questions
        ]
        questions = _build_clarification_questions(
            role=role,
            location=location,
            ambiguous_fields=ambiguous_fields,
            existing_questions=fresh_llm_questions or None,
        )
        return {
            "role": role,
            "location": location,
            "experience_level": experience_level,
            "employment_type": employment_type,
            "work_mode": work_mode,
            "currency": currency,
            "ambiguous_fields": ambiguous_fields,
            "clarification_needed": True,
            "clarification_questions": questions,
            "clarification_question": questions[0] if questions else None,
        }

    # Initial turn extraction
    role = current_role if current_role is not None else extracted_role
    location = current_location if current_location is not None else extracted.location
    experience_level = (
        state.get("experience_level")
        if state.get("experience_level") is not None
        else extracted.experience_level
    )
    employment_type = (
        state.get("employment_type")
        if state.get("employment_type") is not None
        else extracted.employment_type
    )
    # Explicit query values override recalled Store defaults
    work_mode = extracted.work_mode if extracted.work_mode is not None else state.get("work_mode")
    currency = extracted.currency if extracted.currency is not None else state.get("currency")

    is_ambiguous, ambiguous_fields, questions = _apply_ambiguity_safety_net(
        role=role,
        location=location,
        extracted=extracted,
        attempts=attempts,
    )
    clarification_question = (
        state.get("clarification_question") or (questions[0] if questions else None)
        if is_ambiguous
        else None
    )
    if is_ambiguous and clarification_question and not questions:
        questions = [clarification_question]

    return {
        "role": role,
        "location": location,
        "experience_level": experience_level,
        "employment_type": employment_type,
        "work_mode": work_mode,
        "currency": currency,
        "ambiguous_fields": ambiguous_fields,
        "clarification_needed": is_ambiguous,
        "clarification_questions": questions if is_ambiguous else [],
        "clarification_question": clarification_question,
    }


def validate_request_node(state: AgentState) -> dict[str, Any]:
    """Validate extracted or user-clarified fields and enforce clarification attempt limits."""
    settings = get_settings()
    max_attempts = settings.max_clarification_attempts
    attempts = int(state.get("clarification_attempts") or 0)

    user_query = state.get("user_query")
    role = state.get("role")
    location = state.get("location")
    experience_level = state.get("experience_level")
    employment_type = state.get("employment_type")
    work_mode = state.get("work_mode")
    currency = state.get("currency")
    ambiguous_fields = list(state.get("ambiguous_fields") or [])

    if state.get("workflow_status") == "failed":
        field_errors = _collect_field_errors(
            user_query=user_query,
            role=role,
            location=location,
            experience_level=experience_level,
            employment_type=employment_type,
            work_mode=work_mode,
            currency=currency,
        )
        msg = (
            state.get("clarification_question")
            or "I could not analyze your request automatically due to a Gemini "
            "configuration or API error. Please check GOOGLE_API_KEY in `.env` "
            "or verify connectivity, then try again."
        )
        return {
            "clarification_needed": True,
            "clarification_question": msg,
            "clarification_questions": [msg],
            "workflow_status": "failed",
            "search_params": {},
            "job_postings": [],
            "validation_errors": field_errors,
            "errors": field_errors,
        }

    field_errors = _collect_field_errors(
        user_query=user_query,
        role=role,
        location=location,
        experience_level=experience_level,
        employment_type=employment_type,
        work_mode=work_mode,
        currency=currency,
    )

    validation_issues = list(field_errors)
    validated: Optional[TalentSearchRequest] = None

    if not validation_issues:
        try:
            validated = TalentSearchRequest(
                role=role,  # type: ignore[arg-type]
                location=location,  # type: ignore[arg-type]
                experience_level=experience_level,
                employment_type=employment_type,
                work_mode=work_mode,
                currency=currency,
            )
        except ValidationError as exc:
            validation_issues = [
                f"Validation error in {'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            ]

    if not validation_issues and validated is not None:
        if _is_broad_role(validated.role):
            validation_issues = [
                f"Role '{validated.role}' is too broad; please specify a concrete job title."
            ]
            if "role" not in ambiguous_fields:
                ambiguous_fields.append("role")
        elif attempts == 0 and _is_broad_us_state(validated.location):
            validation_issues = [
                f"Location '{validated.location}' is a whole state; please clarify a city/metro or confirm statewide."
            ]
            if "location" not in ambiguous_fields:
                ambiguous_fields.append("location")
        elif state.get("clarification_needed"):
            validation_issues = ["Request requires clarification before searching."]

    if validation_issues:
        prior_validation = list(state.get("validation_errors") or [])
        combined_validation = list(dict.fromkeys(prior_validation + validation_issues))

        if attempts >= max_attempts:
            limit_msg = (
                f"Maximum clarification attempts ({max_attempts}) reached without "
                "complete search parameters."
            )
            full_msg = (
                f"{limit_msg} Please start a new session with both a specific "
                "job role and location."
            )
            return {
                "clarification_needed": True,
                "clarification_question": full_msg,
                "clarification_questions": [full_msg],
                "workflow_status": "max_attempts_exceeded",
                "search_params": {},
                "job_postings": [],
                "validation_errors": combined_validation,
                "errors": [limit_msg],
            }

        existing_qs = list(state.get("clarification_questions") or [])
        if not existing_qs and state.get("clarification_question"):
            existing_qs = [str(state["clarification_question"])]
        questions = _build_clarification_questions(
            role=role,
            location=location,
            ambiguous_fields=ambiguous_fields,
            existing_questions=existing_qs,
        )
        return {
            "ambiguous_fields": ambiguous_fields,
            "clarification_needed": True,
            "clarification_questions": questions,
            "clarification_question": questions[0] if questions else None,
            "workflow_status": "needs_clarification",
            "search_params": {},
            "job_postings": [],
            "validation_errors": combined_validation,
            "errors": validation_issues,
        }

    assert validated is not None
    return {
        "role": validated.role,
        "location": validated.location,
        "experience_level": validated.experience_level,
        "employment_type": validated.employment_type,
        "work_mode": validated.work_mode,
        "currency": validated.currency,
        "ambiguous_fields": [],
        "clarification_needed": False,
        "clarification_question": None,
        "clarification_questions": [],
        "workflow_status": "in_progress",
        "validation_errors": [],
    }


def route_after_validation(
    state: AgentState,
) -> Literal["clarification_node", "plan_search", "__end__"]:
    """Route validated requests to search planning, incomplete ones to HITL, or exit on terminal errors."""
    if state.get("workflow_status") in {"failed", "max_attempts_exceeded"}:
        return "__end__"
    if (
        state.get("clarification_needed")
        or state.get("validation_errors")
        or not state.get("role")
        or not state.get("location")
    ):
        return "clarification_node"
    return "plan_search"


def clarification_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() and record the user's resumed answer.

    Safe for re-execution on resume: no non-idempotent side effects occur prior to
    calling `interrupt()`.
    """
    settings = get_settings()
    current_attempts = int(state.get("clarification_attempts") or 0)
    missing_fields = _determine_missing_fields(state)
    ambiguous_fields = list(state.get("ambiguous_fields") or missing_fields)

    existing_qs = list(state.get("clarification_questions") or [])
    if not existing_qs and state.get("clarification_question"):
        existing_qs = [str(state["clarification_question"])]
    questions = _build_clarification_questions(
        role=state.get("role"),
        location=state.get("location"),
        ambiguous_fields=ambiguous_fields,
        existing_questions=existing_qs,
    )
    primary_question = questions[0]

    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    thread_id = configurable.get("thread_id")

    payload: dict[str, Any] = {
        "interrupt_type": "clarification",
        "question": primary_question,
        "questions": questions,
        "missing_fields": missing_fields,
        "ambiguous_fields": ambiguous_fields,
        "current_role": state.get("role"),
        "current_location": state.get("location"),
        "current_work_mode": state.get("work_mode"),
        "current_currency": state.get("currency"),
        "attempt": current_attempts + 1,
        "max_attempts": settings.max_clarification_attempts,
    }
    if thread_id is not None:
        payload["thread_id"] = thread_id

    user_response = interrupt(payload)

    next_attempt = current_attempts + 1
    answer_text = user_response if isinstance(user_response, str) else repr(user_response)
    answers = dict(state.get("clarification_answers") or {})
    answers[f"attempt_{next_attempt}"] = answer_text

    history = list(state.get("clarification_history") or [])
    history.append(
        {
            "attempt": next_attempt,
            "questions": questions,
            "answer": answer_text,
        }
    )

    field_updates, parse_errors = _parse_clarification_response(
        user_response=user_response,
        state=state,
        missing_fields=missing_fields,
    )

    # Reject completely empty, non-string/dict, or known non-answers immediately.
    is_structurally_invalid = (
        not isinstance(user_response, (str, dict))
        or (isinstance(user_response, str) and (not user_response.strip() or _is_vague_value(user_response)))
        or (isinstance(user_response, dict) and not user_response)
    )
    if is_structurally_invalid:
        return {
            "clarification_attempts": next_attempt,
            "clarification_payload": payload,
            "clarification_answers": answers,
            "clarification_history": history,
            "clarification_needed": True,
            "clarification_question": None,
            "clarification_questions": [],
            "validation_errors": parse_errors or ["Clarification response was empty or invalid."],
            "search_params": {},
            "job_postings": [],
        }

    # For structured dict responses, deterministic mapping is authoritative; for free-form
    # natural language, apply deterministic updates as a safe baseline and let analyze_request
    # merge the full Q&A history with Gemini.
    remaining_ambiguous = [
        f for f in ambiguous_fields if f not in field_updates
    ]
    return {
        **field_updates,
        "ambiguous_fields": remaining_ambiguous,
        "clarification_attempts": next_attempt,
        "clarification_payload": payload,
        "clarification_answers": answers,
        "clarification_history": history,
        "clarification_needed": bool(parse_errors and not field_updates and isinstance(user_response, dict)),
        "clarification_question": None,
        "clarification_questions": [],
        "validation_errors": parse_errors if (parse_errors and isinstance(user_response, dict)) else [],
        "search_params": {},
        "job_postings": [],
    }


def route_after_clarification(
    state: AgentState,
) -> Literal["analyze_request", "validate_request"]:
    """Send substantive free-form answers to Gemini merge; invalid inputs straight to validation."""
    if state.get("validation_errors"):
        return "validate_request"
    # If all required fields were explicitly resolved via structured dict or clean answer,
    # still run analyze_request on free-form answers so multi-part text (role + city + currency)
    # is cleanly interpreted by Gemini.
    latest_answer = (state.get("clarification_history") or [{}])[-1].get("answer", "")
    if isinstance(latest_answer, str) and latest_answer.startswith("{") and latest_answer.endswith("}"):
        return "validate_request"
    return "analyze_request"


def _build_deterministic_search_plan(
    validated: TalentSearchRequest,
    country_code: str,
    settings: Settings,
) -> SearchPlan:
    """Build a reliable deterministic SearchPlan without requiring an LLM call."""
    target_currency = validated.currency or COUNTRY_TO_CURRENCY.get(country_code) or "USD"
    variants = [validated.role]
    stripped = _SENIORITY_PREFIX_RE.sub("", validated.role).strip()
    if stripped and stripped.lower() != validated.role.lower() and not _is_broad_role(stripped):
        variants.append(stripped)

    return SearchPlan(
        primary_role=validated.role,
        title_variants=variants,
        location=validated.location,
        country_code=country_code,
        max_days_old=30,
        target_postings=max(settings.min_postings_threshold, 20),
        min_postings_threshold=settings.min_postings_threshold,
        employment_type=validated.employment_type,
        work_mode=validated.work_mode,
        target_currency=target_currency,
        rationale=(
            f"Search Adzuna ({country_code.upper()}) for '{validated.role}' in "
            f"'{validated.location}' over the last 30 days."
        ),
    )


def plan_search_node(state: AgentState) -> dict[str, Any]:
    """Generate a validated SearchPlan (variants, country_code, recency window, target volume)."""
    settings = get_settings()
    validated = TalentSearchRequest(
        role=state["role"],  # type: ignore[arg-type]
        location=state["location"],  # type: ignore[arg-type]
        experience_level=state.get("experience_level"),
        employment_type=state.get("employment_type"),
        work_mode=state.get("work_mode"),
        currency=state.get("currency"),
    )

    resolved_country, _used_fallback = resolve_adzuna_country(
        validated.location,
        fallback=settings.adzuna_country,
    )
    fallback_plan = _build_deterministic_search_plan(validated, resolved_country, settings)
    plan = fallback_plan

    # Refine title variants via Gemini when API key and tool-calling/planning LLM mode are active
    if settings.has_google_api_key() and settings.enable_llm_tool_calling:
        try:
            planner = _build_search_planner(settings)
            messages = build_search_plan_messages(
                {
                    "role": validated.role,
                    "location": validated.location,
                    "country_code": resolved_country,
                    "experience_level": validated.experience_level,
                    "employment_type": validated.employment_type,
                    "work_mode": validated.work_mode,
                    "currency": validated.currency or COUNTRY_TO_CURRENCY.get(resolved_country),
                    "min_postings_threshold": settings.min_postings_threshold,
                }
            )
            raw_plan = planner.invoke(messages)
            candidate = (
                raw_plan
                if isinstance(raw_plan, SearchPlan)
                else SearchPlan.model_validate(raw_plan)
            )
            # Always keep the user's primary role first and honor resolved Adzuna country code
            variants = [validated.role] + [
                v for v in candidate.title_variants if v.lower() != validated.role.lower()
            ]
            plan = candidate.model_copy(
                update={
                    "title_variants": variants[:3],
                    "location": validated.location,
                    "country_code": resolved_country,
                    "employment_type": validated.employment_type,
                    "work_mode": validated.work_mode,
                    "target_currency": (
                        validated.currency
                        or candidate.target_currency
                        or COUNTRY_TO_CURRENCY.get(resolved_country)
                    ),
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Using deterministic SearchPlan fallback: %s", exc)

    return {
        "role": validated.role,
        "location": validated.location,
        "experience_level": validated.experience_level,
        "employment_type": validated.employment_type,
        "work_mode": validated.work_mode,
        "currency": validated.currency,
        "clarification_needed": False,
        "clarification_question": None,
        "clarification_questions": [],
        "workflow_status": "in_progress",
        "validation_errors": [],
        "search_params": validated.model_dump(exclude_none=True),
        "search_plan": plan.model_dump(mode="json"),
        "search_retries": 0,
        "broadening_history": [],
        "raw_postings_buffer": [],
        "search_metadata": {},
        "job_postings": [],
    }


def route_after_plan(state: AgentState) -> Literal["approve_plan", "fetch_agent"]:
    """Optionally pause for human plan approval via per-run flag or ENABLE_PLAN_APPROVAL_PAUSE."""
    settings = get_settings()
    override = state.get("pause_for_plan_approval")
    should_pause = override if isinstance(override, bool) else settings.enable_plan_approval_pause
    if should_pause and not state.get("plan_approved"):
        return "approve_plan"
    return "fetch_agent"


def approve_plan_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Optional 2nd HITL pause allowing the user to approve or edit the drafted SearchPlan."""
    plan = dict(state.get("search_plan") or {})
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    thread_id = configurable.get("thread_id")

    payload: dict[str, Any] = {
        "interrupt_type": "plan_approval",
        "question": "Review the drafted search plan. Reply 'approve' to proceed or provide edits.",
        "questions": [
            "Review the drafted search plan. Reply 'approve' to start searching, or specify adjustments."
        ],
        "search_plan": plan,
        "current_role": state.get("role"),
        "current_location": state.get("location"),
    }
    if thread_id is not None:
        payload["thread_id"] = thread_id

    response = interrupt(payload)

    if isinstance(response, dict):
        updated_plan = dict(plan)
        for key in ("title_variants", "location", "country_code", "max_days_old", "target_currency"):
            if key in response and response[key] is not None:
                val = response[key]
                if key == "title_variants" and isinstance(val, str):
                    val = [v.strip() for v in val.split(",") if v.strip()][:4]
                updated_plan[key] = val
        validated_plan = SearchPlan.model_validate(updated_plan)
        return {
            "search_plan": validated_plan.model_dump(mode="json"),
            "plan_approved": True,
            "clarification_payload": payload,
            "workflow_status": "in_progress",
        }

    return {
        "plan_approved": True,
        "clarification_payload": payload,
        "workflow_status": "in_progress",
    }


def _build_fallback_tool_calls(plan: dict[str, Any], retry_num: int) -> list[dict[str, Any]]:
    """Construct bounded deterministic `search_adzuna_jobs` tool call arguments from SearchPlan."""
    variants = list(plan.get("title_variants") or [])
    if not variants:
        return []

    max_calls = 2 if retry_num > 0 else 1
    calls: list[dict[str, Any]] = []
    for title in variants[:max_calls]:
        args: dict[str, Any] = {
            "role": title,
            "location": plan["location"],
            "country": plan["country_code"],
            "max_days_old": plan.get("max_days_old", 30),
        }
        if plan.get("employment_type"):
            args["employment_type"] = plan["employment_type"]
        calls.append({"name": "search_adzuna_jobs", "args": args, "source": "deterministic_plan"})
    return calls


def fetch_agent_node(state: AgentState) -> dict[str, Any]:
    """Use LLM tool calling (`llm.bind_tools([search_adzuna_jobs])`) to issue bounded job searches.

    Falls back deterministically to the validated `SearchPlan` if the LLM returns zero tool
    calls, errors out, or is disabled in offline mode.
    """
    settings = get_settings()
    plan = dict(state.get("search_plan") or {})
    if not plan.get("location") or not plan.get("title_variants"):
        return {
            "workflow_status": "failed",
            "pending_tool_calls": [],
            "errors": ["Cannot invoke job search without a valid SearchPlan."],
        }

    retry_num = int(state.get("search_retries") or 0)
    broadening_history = list(state.get("broadening_history") or [])
    planned_calls: list[dict[str, Any]] = []

    if settings.has_google_api_key() and settings.enable_llm_tool_calling:
        try:
            tool_agent = _build_fetch_tool_agent(settings)
            messages = build_fetch_agent_messages(
                search_plan=plan,
                search_retries=retry_num,
                broadening_history=broadening_history,
            )
            ai_message = tool_agent(messages)
            raw_tool_calls = getattr(ai_message, "tool_calls", None) or []
            for tc in raw_tool_calls[:3]:
                if not isinstance(tc, dict):
                    continue
                if tc.get("name") != "search_adzuna_jobs":
                    continue
                tc_args = dict(tc.get("args") or {})
                if not tc_args.get("role") or not tc_args.get("location"):
                    continue
                # Guardrail: always enforce valid Adzuna country code from plan if omitted/unsupported
                resolved_tc_country, _ = resolve_adzuna_country(
                    str(tc_args.get("location")),
                    fallback=plan["country_code"],
                )
                tc_args["country"] = resolved_tc_country
                if "max_days_old" not in tc_args and plan.get("max_days_old"):
                    tc_args["max_days_old"] = plan["max_days_old"]
                planned_calls.append(
                    {"name": "search_adzuna_jobs", "args": tc_args, "source": "llm_tool_call"}
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("LLM tool-calling fallback triggered: %s", exc)

    if not planned_calls:
        planned_calls = _build_fallback_tool_calls(plan, retry_num=retry_num)

    return {"pending_tool_calls": planned_calls}


def execute_tools_node(state: AgentState) -> dict[str, Any]:
    """Execute bounded `search_adzuna_jobs` tool calls and accumulate postings and telemetry."""
    pending_calls = list(state.get("pending_tool_calls") or [])
    if not pending_calls:
        return {
            "workflow_status": "failed",
            "errors": ["No tool calls were prepared for job search execution."],
        }

    retry_num = int(state.get("search_retries") or 0)
    buffer = list(state.get("raw_postings_buffer") or [])
    existing_meta = dict(state.get("search_metadata") or {})

    total_available = existing_meta.get("total_available")
    pages_fetched = int(existing_meta.get("pages_fetched") or 0)
    raw_count_accum = int(existing_meta.get("raw_result_count") or 0)
    partial_results = bool(existing_meta.get("partial_results", False))
    provider = existing_meta.get("provider", "adzuna")
    country = existing_meta.get("country")

    new_tool_logs: list[dict[str, Any]] = []
    errors_to_log: list[str] = []
    any_ok = False

    for call in pending_calls:
        args = dict(call.get("args") or {})
        source = str(call.get("source") or "llm_tool_call")
        try:
            tool_result = search_adzuna_jobs.invoke(args)
        except Exception as exc:  # noqa: BLE001
            err_msg = f"Job search tool failed: {exc}"
            errors_to_log.append(err_msg)
            new_tool_logs.append(
                {
                    "retry": retry_num,
                    "source": source,
                    "tool": "search_adzuna_jobs",
                    "args": args,
                    "ok": False,
                    "raw_count": 0,
                    "unique_count": 0,
                    "errors": [err_msg],
                }
            )
            continue

        if not isinstance(tool_result, dict) or not tool_result.get("ok"):
            tool_errors = (
                list(tool_result.get("errors", []))
                if isinstance(tool_result, dict)
                else ["Job search tool returned unexpected response."]
            )
            errors_to_log.extend(tool_errors or ["Adzuna job search failed."])
            meta = dict(tool_result.get("metadata", {})) if isinstance(tool_result, dict) else {}
            if meta.get("country") and not country:
                country = meta["country"]
            new_tool_logs.append(
                {
                    "retry": retry_num,
                    "source": source,
                    "tool": "search_adzuna_jobs",
                    "args": args,
                    "ok": False,
                    "raw_count": 0,
                    "unique_count": 0,
                    "errors": tool_errors,
                }
            )
            continue

        any_ok = True
        postings = list(tool_result.get("postings") or [])
        meta = dict(tool_result.get("metadata") or {})
        buffer.extend(postings)

        provider = meta.get("provider", provider)
        country = meta.get("country", country)
        pages_fetched += int(meta.get("pages_fetched") or 0)
        raw_count_accum += int(meta.get("raw_result_count") or len(postings))
        partial_results = partial_results or bool(meta.get("partial_results", False))
        if isinstance(meta.get("total_available"), int):
            total_available = (
                max(total_available, meta["total_available"])
                if isinstance(total_available, int)
                else meta["total_available"]
            )

        tool_warnings = list(tool_result.get("errors") or [])
        if tool_warnings:
            errors_to_log.extend(tool_warnings)

        new_tool_logs.append(
            {
                "retry": retry_num,
                "source": source,
                "tool": "search_adzuna_jobs",
                "args": args,
                "ok": True,
                "raw_count": int(meta.get("raw_result_count") or len(postings)),
                "unique_count": int(meta.get("unique_result_count") or len(postings)),
                "total_available": meta.get("total_available"),
                "pages_fetched": int(meta.get("pages_fetched") or 0),
                "partial_results": bool(meta.get("partial_results", False)),
                "errors": tool_warnings,
            }
        )

    merged_meta: dict[str, Any] = {
        "provider": provider,
        "country": country or (state.get("search_plan") or {}).get("country_code"),
        "total_available": total_available,
        "pages_fetched": pages_fetched,
        "raw_result_count": raw_count_accum,
        "partial_results": partial_results,
        "search_retries": retry_num,
    }

    updates: dict[str, Any] = {
        "pending_tool_calls": [],
        "raw_postings_buffer": buffer,
        "search_metadata": merged_meta,
        "tool_calls_log": new_tool_logs,
    }

    if not any_ok and not buffer:
        updates["workflow_status"] = "failed"
        updates["job_postings"] = []
    if errors_to_log:
        updates["errors"] = errors_to_log

    return updates


def deduplicate_and_check_node(state: AgentState) -> dict[str, Any]:
    """Perform single graph-level deduplication of accumulated postings across retries."""
    buffer = list(state.get("raw_postings_buffer") or [])
    unique, raw_count, unique_count = deduplicate_job_postings(buffer)

    metadata = dict(state.get("search_metadata") or {})
    metadata["raw_result_count"] = max(int(metadata.get("raw_result_count") or 0), raw_count)
    metadata["unique_result_count"] = unique_count

    return {
        "job_postings": unique,
        "search_metadata": metadata,
    }


def _broaden_location_text(location: str, country_code: str) -> str:
    """Widen a city-level location to state/region or country level on final retry."""
    parts = [p.strip() for p in location.split(",") if p.strip()]
    if len(parts) >= 2:
        # e.g., "Austin, Texas" -> "Texas", "London, UK" -> "UK"
        return parts[-1]
    country_names = {
        "in": "India",
        "us": "United States",
        "gb": "United Kingdom",
        "de": "Germany",
        "ca": "Canada",
        "au": "Australia",
        "fr": "France",
        "nl": "Netherlands",
        "sg": "Singapore",
    }
    return country_names.get(country_code, location)


def _broaden_title_variants(role: str, existing_variants: list[str]) -> list[str]:
    """Generate closely related broader title variants for low-volume retry."""
    variants = list(existing_variants)
    stripped = _SENIORITY_PREFIX_RE.sub("", role).strip()
    if stripped and stripped.lower() != role.lower() and not _is_broad_role(stripped):
        if all(v.lower() != stripped.lower() for v in variants):
            variants.append(stripped)

    lower = role.lower()
    synonyms: list[str] = []
    if "software engineer" in lower:
        synonyms.append("Software Developer")
    elif "software developer" in lower:
        synonyms.append("Software Engineer")
    elif "data analyst" in lower:
        synonyms.append("Business Intelligence Analyst")
    elif "data scientist" in lower:
        synonyms.append("Machine Learning Engineer")
    elif "python" in lower and "developer" in lower:
        synonyms.append("Python Engineer")
    elif "backend" in lower:
        synonyms.append("Software Engineer")
    elif "frontend" in lower or "front-end" in lower:
        synonyms.append("UI Developer")

    for syn in synonyms:
        if all(v.lower() != syn.lower() for v in variants):
            variants.append(syn)
    return variants[:3]


def broaden_search_node(state: AgentState) -> dict[str, Any]:
    """Decision #2 retry node: broaden search plan when unique postings fall below threshold."""
    retry_num = int(state.get("search_retries") or 0) + 1
    plan = dict(state.get("search_plan") or {})
    history = list(state.get("broadening_history") or [])
    unique_so_far = len(state.get("job_postings") or [])

    if retry_num == 1:
        old_days = plan.get("max_days_old", 30)
        plan["max_days_old"] = max(int(old_days or 30), 60)
        plan["employment_type"] = None
        plan["work_mode"] = None
        plan["title_variants"] = _broaden_title_variants(
            str(state.get("role") or (plan.get("title_variants") or [""])[0]),
            list(plan.get("title_variants") or []),
        )
        note = (
            f"Retry 1 (had {unique_so_far} unique postings): relaxed optional employment/work-mode "
            f"filters, widened recency window to {plan['max_days_old']} days, and expanded title "
            f"variants to {plan['title_variants']}."
        )
    else:
        plan["max_days_old"] = 90
        old_loc = str(plan.get("location") or state.get("location") or "")
        broader_loc = _broaden_location_text(old_loc, str(plan.get("country_code") or "gb"))
        plan["location"] = broader_loc
        note = (
            f"Retry {retry_num} (had {unique_so_far} unique postings): widened location from "
            f"'{old_loc}' to '{broader_loc}' and recency window to 90 days."
        )

    history.append(note)
    return {
        "search_plan": plan,
        "search_retries": retry_num,
        "broadening_history": history,
    }


def route_after_deduplicate(
    state: AgentState,
) -> Literal["broaden_search", "merge_and_analyze", "__end__"] | list[Send]:
    """Decision #2 conditional edge: enough postings -> Send() parallel batching, else broaden (max 2)."""
    if state.get("workflow_status") == "failed":
        return "__end__"

    settings = get_settings()
    postings = list(state.get("job_postings") or [])
    retries = int(state.get("search_retries") or 0)
    plan = state.get("search_plan") or {}
    min_threshold = int(plan.get("min_postings_threshold") or settings.min_postings_threshold)

    if len(postings) < min_threshold and retries < settings.max_search_retries:
        return "broaden_search"

    if not postings:
        return "merge_and_analyze"

    batch_size = max(1, settings.analysis_batch_size)
    chunks = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]
    total_batches = len(chunks)
    role = str(state.get("role") or "Target Role")
    location = str(state.get("location") or "Target Location")

    return [
        Send(
            "analyze_batch",
            {
                "batch_index": idx,
                "total_batches": total_batches,
                "role": role,
                "location": location,
                "postings": chunk,
            },
        )
        for idx, chunk in enumerate(chunks)
    ]


def _build_taxonomy_batch_output(
    postings: list[dict[str, Any]],
    batch_index: int,
) -> dict[str, Any]:
    """Build a BatchExtractionOutput dict using the deterministic fallback taxonomy."""
    extractions: list[PostingSkillExtraction] = []
    for idx, rec in enumerate(postings):
        pid = str(rec.get("provider_job_id") or f"b{batch_index}-{idx}")
        title = str(rec.get("title") or "").strip()
        description = str(rec.get("description") or "").strip()
        combined = " ".join(part for part in (title, description) if part)
        skills = [label for label, _cat in extract_skills_from_text(combined)]
        extractions.append(
            PostingSkillExtraction(
                posting_id=pid,
                is_relevant=True,
                skills=skills,
            )
        )
    return BatchExtractionOutput(
        batch_id=batch_index,
        extractions=extractions,
        synonym_merges={},
    ).model_dump()


def analyze_batch_node(batch_state: dict[str, Any]) -> dict[str, Any]:
    """Analyze a bounded chunk of postings (default 40) in parallel via Gemini or taxonomy fallback."""
    settings = get_settings()
    batch_index = int(batch_state.get("batch_index", 0))
    postings = list(batch_state.get("postings") or [])
    role = str(batch_state.get("role") or "")

    if not postings:
        return {"batch_extractions": []}

    if settings.enable_llm_batch_analysis and settings.has_google_api_key():
        api_key = settings.google_api_key.get_secret_value().strip()
        try:
            analyzer = _build_batch_analyzer(settings)
            messages = build_batch_analysis_messages(
                batch_id=batch_index,
                target_role=role,
                postings=postings,
            )
            raw_out = analyzer.invoke(messages)
            parsed = (
                raw_out
                if isinstance(raw_out, BatchExtractionOutput)
                else BatchExtractionOutput.model_validate(raw_out)
            )
            return {"batch_extractions": [parsed.model_dump()]}
        except Exception as exc:  # noqa: BLE001
            safe_detail = _sanitize_error_message(str(exc) or type(exc).__name__, api_key)
            return {
                "batch_extractions": [_build_taxonomy_batch_output(postings, batch_index)],
                "errors": [
                    f"Batch {batch_index + 1} LLM analysis fell back to deterministic taxonomy: {safe_detail}"
                ],
            }

    return {"batch_extractions": [_build_taxonomy_batch_output(postings, batch_index)]}


def merge_and_analyze_node(state: AgentState) -> dict[str, Any]:
    """Merge parallel batch extractions and run deterministic salary, skill, employer, and recency analyzers."""
    postings = list(state.get("job_postings") or [])
    batch_extractions = list(state.get("batch_extractions") or [])
    analysis = run_market_analysis(
        postings,
        search_params=state.get("search_params"),
        search_metadata=state.get("search_metadata"),
        search_plan=state.get("search_plan"),
        batch_extractions=batch_extractions or None,
    )
    return {"analysis_results": analysis}


def write_brief_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
    *,
    store: Optional[BaseStore] = None,
) -> dict[str, Any]:
    """Assemble the final validated TalentMarketReport and persist user preferences in LangGraph Store."""
    settings = get_settings()
    postings = list(state.get("job_postings") or [])
    search_retries = int(state.get("search_retries") or 0)
    broadening_history = list(state.get("broadening_history") or [])

    if len(postings) < settings.min_postings_threshold and search_retries > 0:
        broadening_history.append(
            f"Completed after {search_retries} search-broadening retries with "
            f"{len(postings)} unique postings (below target threshold of {settings.min_postings_threshold})."
        )

    batch_extractions = list(state.get("batch_extractions") or [])
    report = build_market_report(
        postings,
        search_params=state.get("search_params"),
        search_metadata=state.get("search_metadata"),
        precomputed_analysis=state.get("analysis_results") or None,
        search_plan=state.get("search_plan") or None,
        clarification_history=list(state.get("clarification_history") or []),
        search_retries=search_retries,
        broadening_history=broadening_history,
        tool_calls_log=list(state.get("tool_calls_log") or []),
        batches_processed=len(batch_extractions),
        recalled_preferences=dict(state.get("recalled_preferences") or {}),
    )

    # Persist explicit user preferences into LangGraph Store for future threads
    if store is not None:
        user_id = _resolve_user_id(state, config)
        pref_payload: dict[str, str] = {}
        if isinstance(state.get("currency"), str) and state["currency"].strip():
            pref_payload["currency"] = state["currency"].strip().upper()
        if isinstance(state.get("work_mode"), str) and state["work_mode"].strip():
            pref_payload["work_mode"] = state["work_mode"].strip().lower()
        if pref_payload:
            try:
                existing = store.get((_STORE_NAMESPACE_PREFIX, user_id), _STORE_PREF_KEY)
                merged = dict(existing.value) if (existing and isinstance(existing.value, dict)) else {}
                merged.update(pref_payload)
                store.put((_STORE_NAMESPACE_PREFIX, user_id), _STORE_PREF_KEY, merged)
            except Exception as exc:  # noqa: BLE001
                logger.debug("LangGraph Store preference save skipped: %s", exc)

    return {
        "final_report": report.model_dump(mode="json"),
        "workflow_status": "completed",
    }
