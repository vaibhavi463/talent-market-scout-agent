"""Stage 3 LangGraph node implementations with HITL interrupt and cycle routing."""

import re
from typing import Any, Literal, Optional

from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt
from pydantic import ValidationError

from app.agent.state import AgentState
from app.analysis.report_builder import build_market_report, run_market_analysis
from app.core.config import ConfigurationError, Settings, get_settings
from app.prompts.request_analysis import build_request_analysis_messages
from app.schemas.request import RequestExtractionResult, TalentSearchRequest
from app.tools.job_normalizer import deduplicate_job_postings, normalize_adzuna_records
from app.tools.job_search import search_adzuna_jobs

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

_SPLIT_ROLE_LOCATION_RE = re.compile(r"^(.+?)\s+(?:in|at)\s+(.+)$", re.IGNORECASE)
_KV_ROLE_RE = re.compile(r"role\s*[:=]\s*([^,;\n]+)", re.IGNORECASE)
_KV_LOCATION_RE = re.compile(r"location\s*[:=]\s*([^,;\n]+)", re.IGNORECASE)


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
    cleaned = text.strip().rstrip(".!").strip()
    return cleaned


def _is_vague_value(value: str) -> bool:
    """Return True if a response is a known non-answer or overly vague placeholder."""
    return value.strip().lower() in _VAGUE_RESPONSES


def _sanitize_error_message(message: str, secret: str) -> str:
    """Redact any accidental occurrence of an API secret from error text."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _build_request_analyzer(settings: Settings) -> Any:
    """Construct a structured-output Gemini runnable using validated settings."""
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.require_google_api_key(),
        temperature=settings.gemini_temperature,
        timeout=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )
    return llm.with_structured_output(RequestExtractionResult)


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

    if not isinstance(role, str) or len(role.strip()) < 2 or _is_vague_value(role):
        missing.append("role")
    if not isinstance(location, str) or len(location.strip()) < 2 or _is_vague_value(location):
        missing.append("location")

    if not missing and state.get("clarification_needed"):
        missing.append("role")

    return missing


def _build_clarification_question(role: Any, location: Any) -> str:
    """Build a concise clarification question targeting only missing essential fields."""
    missing_role = not isinstance(role, str) or len(role.strip()) < 2 or _is_vague_value(role)
    missing_location = (
        not isinstance(location, str) or len(location.strip()) < 2 or _is_vague_value(location)
    )

    if missing_role and missing_location:
        return (
            "Which specific job role and geographic location (or Remote) "
            "would you like me to research?"
        )
    if missing_role:
        return f"Which specific job role in {location} would you like me to research?"
    if missing_location:
        return f"Which city, country, or region (or Remote) should I research for {role}?"
    return (
        "Could you clarify the specific job role and location so I can prepare "
        "accurate market search parameters?"
    )


def _parse_dict_clarification(
    response: dict[str, Any],
    current_role: Any,
    current_location: Any,
    current_exp: Any,
    current_emp: Any,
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
            if not cleaned_role or _is_vague_value(cleaned_role):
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

    if not updates and not errors:
        errors.append("Clarification response did not provide any usable missing fields.")

    return updates, errors


def _parse_text_clarification(
    response: str,
    current_role: Any,
    current_location: Any,
    missing_fields: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Parse a natural-language clarification answer into missing role/location fields."""
    cleaned = _clean_clarification_text(response)
    if not cleaned:
        return {}, ["Clarification response cannot be empty."]
    if _is_vague_value(cleaned):
        return {}, [
            "Clarification response is still ambiguous; please provide a specific role or location."
        ]

    updates: dict[str, Any] = {}

    kv_role = _KV_ROLE_RE.search(cleaned)
    kv_loc = _KV_LOCATION_RE.search(cleaned)
    if kv_role or kv_loc:
        if kv_role and ("role" in missing_fields or current_role is None):
            candidate_role = _clean_clarification_text(kv_role.group(1))
            if candidate_role and not _is_vague_value(candidate_role):
                updates["role"] = candidate_role
        if kv_loc and ("location" in missing_fields or current_location is None):
            candidate_loc = _clean_clarification_text(kv_loc.group(1))
            if candidate_loc and not _is_vague_value(candidate_loc):
                updates["location"] = candidate_loc
        if updates:
            return updates, []
        return {}, ["Clarification response did not contain valid role or location values."]

    need_role = "role" in missing_fields
    need_location = "location" in missing_fields

    if need_role and need_location:
        match = _SPLIT_ROLE_LOCATION_RE.match(cleaned)
        if match:
            cand_role = _clean_clarification_text(match.group(1))
            cand_loc = _clean_clarification_text(match.group(2))
            if cand_role and not _is_vague_value(cand_role):
                updates["role"] = cand_role
            if cand_loc and not _is_vague_value(cand_loc):
                updates["location"] = cand_loc
            if updates:
                return updates, []
            return {}, ["Clarification response is still ambiguous; please specify role and location."]

        # Single value provided when both are missing: capture role first; next cycle asks location.
        updates["role"] = cleaned
        return updates, []

    if need_role:
        updates["role"] = cleaned
        return updates, []

    if need_location:
        updates["location"] = cleaned
        return updates, []

    return {}, ["No missing fields required clarification."]


def _parse_clarification_response(
    user_response: Any,
    state: AgentState,
    missing_fields: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Validate and map a HITL resume payload onto missing AgentState fields."""
    current_role = state.get("role")
    current_location = state.get("location")
    current_exp = state.get("experience_level")
    current_emp = state.get("employment_type")

    if isinstance(user_response, dict):
        return _parse_dict_clarification(
            user_response,
            current_role=current_role,
            current_location=current_location,
            current_exp=current_exp,
            current_emp=current_emp,
            missing_fields=missing_fields,
        )
    if isinstance(user_response, str):
        return _parse_text_clarification(
            user_response,
            current_role=current_role,
            current_location=current_location,
            missing_fields=missing_fields,
        )
    return {}, [
        f"Invalid clarification response type: expected str or dict, got {type(user_response).__name__}."
    ]


def initialize_node(state: AgentState) -> dict[str, Any]:
    """Normalize initial inputs and ensure isolated default containers exist.

    Preserves valid user-provided values and returns a partial state update
    instead of mutating the incoming state dict.
    """
    user_query = _normalize_user_query(state.get("user_query"))
    role = _normalize_optional_text(state.get("role"))
    location = _normalize_optional_text(state.get("location"))
    experience_level = _normalize_optional_text(state.get("experience_level"))
    employment_type = _normalize_optional_text(state.get("employment_type"))
    clarification_question = _normalize_optional_text(state.get("clarification_question"))

    raw_answers = state.get("clarification_answers")
    raw_validation_errors = state.get("validation_errors")
    raw_params = state.get("search_params")
    raw_metadata = state.get("search_metadata")
    raw_postings = state.get("job_postings")
    raw_analysis = state.get("analysis_results")

    return {
        "user_query": user_query,
        "role": role,
        "location": location,
        "experience_level": experience_level,
        "employment_type": employment_type,
        "clarification_needed": False,
        "clarification_question": clarification_question,
        "clarification_payload": None,
        "clarification_attempts": 0,
        "clarification_answers": dict(raw_answers) if isinstance(raw_answers, dict) else {},
        "workflow_status": "in_progress",
        "validation_errors": (
            list(raw_validation_errors) if isinstance(raw_validation_errors, list) else []
        ),
        "search_params": dict(raw_params) if isinstance(raw_params, dict) else {},
        "search_metadata": dict(raw_metadata) if isinstance(raw_metadata, dict) else {},
        "job_postings": list(raw_postings) if isinstance(raw_postings, list) else [],
        "analysis_results": dict(raw_analysis) if isinstance(raw_analysis, dict) else {},
        "final_report": state.get("final_report"),
    }


def analyze_request_node(state: AgentState) -> dict[str, Any]:
    """Use Gemini structured output to extract search parameters and detect ambiguity.

    Preserves any explicit fields already provided in state and handles missing
    configuration, timeouts, API errors, and malformed responses gracefully.
    """
    user_query = state.get("user_query")
    if not isinstance(user_query, str) or not user_query:
        return {}

    api_key = ""
    try:
        settings = get_settings()
        api_key = settings.require_google_api_key()
        analyzer = _build_request_analyzer(settings)
        messages = build_request_analysis_messages(user_query)
        raw_output = analyzer.invoke(messages)
        extracted = _coerce_extraction_result(raw_output)
    except ConfigurationError as exc:
        return {
            "clarification_needed": True,
            "workflow_status": "failed",
            "errors": [f"Configuration error: {exc}"],
        }
    except (ValidationError, TimeoutError, ValueError, Exception) as exc:  # noqa: BLE001
        safe_detail = _sanitize_error_message(str(exc) or type(exc).__name__, api_key)
        return {
            "clarification_needed": True,
            "workflow_status": "failed",
            "errors": [f"Gemini request analysis failed: {safe_detail}"],
        }

    extracted_role = (
        None if (extracted.role is not None and _is_vague_value(extracted.role)) else extracted.role
    )
    role = state.get("role") if state.get("role") is not None else extracted_role
    location = state.get("location") if state.get("location") is not None else extracted.location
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

    missing_essential = role is None or location is None
    clarification_needed = extracted.is_ambiguous or missing_essential
    clarification_question = (
        state.get("clarification_question") or extracted.clarification_question
        if clarification_needed
        else None
    )

    return {
        "role": role,
        "location": location,
        "experience_level": experience_level,
        "employment_type": employment_type,
        "clarification_needed": clarification_needed,
        "clarification_question": clarification_question,
    }


def validate_request_node(state: AgentState) -> dict[str, Any]:
    """Validate extracted or user-clarified fields and enforce attempt limits."""
    settings = get_settings()
    max_attempts = settings.max_clarification_attempts
    attempts = int(state.get("clarification_attempts") or 0)

    user_query = state.get("user_query")
    role = state.get("role")
    location = state.get("location")
    experience_level = state.get("experience_level")
    employment_type = state.get("employment_type")

    if state.get("workflow_status") == "failed":
        field_errors = _collect_field_errors(
            user_query=user_query,
            role=role,
            location=location,
            experience_level=experience_level,
            employment_type=employment_type,
        )
        return {
            "clarification_needed": True,
            "clarification_question": (
                state.get("clarification_question")
                or "I could not analyze your request automatically due to a Gemini "
                "configuration or API error. Please check GOOGLE_API_KEY in `.env` "
                "or verify connectivity, then try again."
            ),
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
            )
        except ValidationError as exc:
            validation_issues = [
                f"Validation error in {'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            ]

    if not validation_issues and validated is not None and (
        _is_vague_value(validated.role) or state.get("clarification_needed")
    ):
        validation_issues = ["Request requires clarification before searching."]

    if validation_issues:
        prior_validation = list(state.get("validation_errors") or [])
        combined_validation = list(dict.fromkeys(prior_validation + validation_issues))

        if attempts >= max_attempts:
            limit_msg = (
                f"Maximum clarification attempts ({max_attempts}) reached without "
                "complete search parameters."
            )
            return {
                "clarification_needed": True,
                "clarification_question": (
                    f"{limit_msg} Please start a new session with both a specific "
                    "job role and location."
                ),
                "workflow_status": "max_attempts_exceeded",
                "search_params": {},
                "job_postings": [],
                "validation_errors": combined_validation,
                "errors": [limit_msg],
            }

        question = state.get("clarification_question") or _build_clarification_question(
            role, location
        )
        return {
            "clarification_needed": True,
            "clarification_question": question,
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
        "clarification_needed": False,
        "clarification_question": None,
        "workflow_status": "in_progress",
        "validation_errors": [],
    }


def route_after_validation(
    state: AgentState,
) -> Literal["clarification_node", "prepare_search", "__end__"]:
    """Route validated requests to search prep, incomplete ones to HITL, or exit on terminal errors."""
    if state.get("workflow_status") in {"failed", "max_attempts_exceeded"}:
        return "__end__"
    if (
        state.get("clarification_needed")
        or state.get("validation_errors")
        or not state.get("role")
        or not state.get("location")
    ):
        return "clarification_node"
    return "prepare_search"


def clarification_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() and process the user's resumed answer.

    This node is safe for re-execution on resume: no non-idempotent side effects
    occur prior to calling `interrupt()`.
    """
    settings = get_settings()
    current_attempts = int(state.get("clarification_attempts") or 0)
    missing_fields = _determine_missing_fields(state)
    question = state.get("clarification_question") or _build_clarification_question(
        state.get("role"),
        state.get("location"),
    )

    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    thread_id = configurable.get("thread_id")

    payload: dict[str, Any] = {
        "question": question,
        "missing_fields": missing_fields,
        "current_role": state.get("role"),
        "current_location": state.get("location"),
        "attempt": current_attempts + 1,
        "max_attempts": settings.max_clarification_attempts,
    }
    if thread_id is not None:
        payload["thread_id"] = thread_id

    user_response = interrupt(payload)

    next_attempt = current_attempts + 1
    answers = dict(state.get("clarification_answers") or {})
    answers[f"attempt_{next_attempt}"] = (
        user_response if isinstance(user_response, str) else repr(user_response)
    )

    field_updates, parse_errors = _parse_clarification_response(
        user_response=user_response,
        state=state,
        missing_fields=missing_fields,
    )

    if parse_errors:
        return {
            "clarification_attempts": next_attempt,
            "clarification_payload": payload,
            "clarification_answers": answers,
            "clarification_needed": True,
            "clarification_question": None,
            "validation_errors": parse_errors,
            "search_params": {},
            "job_postings": [],
        }

    return {
        **field_updates,
        "clarification_attempts": next_attempt,
        "clarification_payload": payload,
        "clarification_answers": answers,
        "clarification_needed": False,
        "clarification_question": None,
        "validation_errors": [],
        "search_params": {},
        "job_postings": [],
    }


def prepare_search_node(state: AgentState) -> dict[str, Any]:
    """Construct normalized search parameters before invoking job retrieval."""
    validated = TalentSearchRequest(
        role=state["role"],  # type: ignore[arg-type]
        location=state["location"],  # type: ignore[arg-type]
        experience_level=state.get("experience_level"),
        employment_type=state.get("employment_type"),
    )
    return {
        "role": validated.role,
        "location": validated.location,
        "experience_level": validated.experience_level,
        "employment_type": validated.employment_type,
        "clarification_needed": False,
        "clarification_question": None,
        "workflow_status": "in_progress",
        "validation_errors": [],
        "search_params": validated.model_dump(exclude_none=True),
        "search_metadata": {},
        "job_postings": [],
    }


def fetch_jobs_node(state: AgentState) -> dict[str, Any]:
    """Invoke the LangChain Adzuna @tool deterministically using validated search_params."""
    search_params = state.get("search_params") or {}
    if not search_params.get("role") or not search_params.get("location"):
        return {
            "workflow_status": "failed",
            "job_postings": [],
            "errors": ["Cannot fetch jobs without validated role and location."],
        }

    try:
        tool_result = search_adzuna_jobs.invoke(search_params)
    except Exception as exc:  # noqa: BLE001
        return {
            "workflow_status": "failed",
            "job_postings": [],
            "errors": [f"Job search tool failed: {exc}"],
        }

    if not isinstance(tool_result, dict) or not tool_result.get("ok"):
        tool_errors = (
            list(tool_result.get("errors", []))
            if isinstance(tool_result, dict)
            else ["Job search tool returned unexpected response."]
        )
        return {
            "workflow_status": "failed",
            "job_postings": [],
            "search_metadata": (
                dict(tool_result.get("metadata", {}))
                if isinstance(tool_result, dict)
                else {}
            ),
            "errors": tool_errors or ["Adzuna job search failed."],
        }

    updates: dict[str, Any] = {
        "job_postings": list(tool_result.get("postings") or []),
        "search_metadata": dict(tool_result.get("metadata") or {}),
    }
    tool_errors = list(tool_result.get("errors") or [])
    if tool_errors:
        updates["errors"] = tool_errors
    return updates


def route_after_fetch(state: AgentState) -> Literal["normalize", "__end__"]:
    """Stop cleanly on failed job retrieval instead of masking errors."""
    if state.get("workflow_status") == "failed":
        return "__end__"
    return "normalize"


def normalize_node(state: AgentState) -> dict[str, Any]:
    """Validate and normalize job postings stored in AgentState."""
    raw_postings = state.get("job_postings") or []
    normalized, warnings = normalize_adzuna_records(raw_postings)
    updates: dict[str, Any] = {
        "job_postings": [posting.model_dump(mode="json") for posting in normalized],
    }
    if warnings:
        updates["errors"] = warnings
    return updates


def deduplicate_node(state: AgentState) -> dict[str, Any]:
    """Deduplicate normalized job postings and finalize retrieval metadata."""
    postings = state.get("job_postings") or []
    unique, raw_count, unique_count = deduplicate_job_postings(postings)

    metadata = dict(state.get("search_metadata") or {})
    if "raw_result_count" not in metadata:
        metadata["raw_result_count"] = raw_count
    metadata["unique_result_count"] = unique_count

    return {
        "job_postings": unique,
        "search_metadata": metadata,
    }


def analyze_market_node(state: AgentState) -> dict[str, Any]:
    """Run deterministic Stage 5 analyzers on unique normalized job postings."""
    postings = state.get("job_postings") or []
    analysis = run_market_analysis(
        postings,
        search_params=state.get("search_params"),
        search_metadata=state.get("search_metadata"),
    )
    return {"analysis_results": analysis}


def build_report_node(state: AgentState) -> dict[str, Any]:
    """Assemble and validate the final TalentMarketReport into AgentState."""
    postings = state.get("job_postings") or []
    report = build_market_report(
        postings,
        search_params=state.get("search_params"),
        search_metadata=state.get("search_metadata"),
        precomputed_analysis=state.get("analysis_results") or None,
    )
    return {
        "final_report": report.model_dump(mode="json"),
        "workflow_status": "completed",
    }
