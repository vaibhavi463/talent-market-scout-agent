"""Deterministic Stage 1, 2 & 3 unit and HITL workflow tests (with mocked Gemini)."""

import json
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import ValidationError

import run
from app.agent import nodes
from app.agent.graph import build_graph, graph
from app.tools import job_search
from app.tools.adzuna_client import AdzunaFetchResult
from app.agent.nodes import route_after_validation
from app.agent.session import (
    InvalidResumeInputError,
    InvalidThreadIdError,
    SessionAlreadyCompletedError,
    SessionConflictError,
    SessionNotFoundError,
    build_thread_config,
    extract_interrupt_payload,
    generate_thread_id,
    get_session_status,
    is_interrupted,
    resume_workflow,
    start_workflow,
)
from app.agent.state import create_initial_state
from app.core.config import ConfigurationError, Settings, get_settings
from app.prompts.request_analysis import build_request_analysis_messages
from app.schemas.report import (
    EmployerDemand,
    SalaryStatistics,
    SkillDemand,
    TalentMarketReport,
)
from app.schemas.request import RequestExtractionResult, TalentSearchRequest


class _StubAnalyzer:
    """Deterministic test double for Gemini structured-output runnables."""

    def __init__(self, response: Any = None, exc: Exception | None = None) -> None:
        self._response = response
        self._exc = exc
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self._exc is not None:
            raise self._exc
        return self._response


def _fresh_config() -> dict[str, dict[str, str]]:
    """Create a unique thread-scoped LangGraph config for isolated test runs."""
    return build_thread_config(generate_thread_id())


class _EmptyAdzunaClientStub:
    """Default Stage 1-3 test double returning empty Adzuna results with no network calls."""

    def search_jobs(self, **kwargs: Any) -> AdzunaFetchResult:
        return AdzunaFetchResult(raw_results=[], total_available=0, pages_fetched=1)


@pytest.fixture(autouse=True)
def _isolate_settings_and_mock_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent accidental live network calls and isolate cached Settings across tests."""
    get_settings.cache_clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "test-mock-api-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-adzuna-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-adzuna-key")
    monkeypatch.setenv("ENABLE_LLM_INSIGHTS", "false")

    default_stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location=None,
            is_ambiguous=False,
            clarification_question=None,
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: default_stub)
    monkeypatch.setattr(
        job_search, "_create_adzuna_client", lambda _settings: _EmptyAdzunaClientStub()
    )
    yield
    get_settings.cache_clear()


def test_graph_compiles_with_checkpointer_and_is_invocable() -> None:
    """Graph compiles cleanly with MemorySaver checkpointer and executes end-to-end."""
    compiled = build_graph(checkpointer=MemorySaver())
    assert compiled.checkpointer is not None
    assert callable(getattr(compiled, "invoke", None))

    result = compiled.invoke(
        create_initial_state(
            user_query="Scout Staff Data Scientist in Boston",
            role="Staff Data Scientist",
            location="Boston",
        ),
        config=_fresh_config(),
    )
    assert result["clarification_needed"] is False
    assert result["workflow_status"] == "completed"
    assert result["search_params"] == {
        "role": "Staff Data Scientist",
        "location": "Boston",
    }
    assert result["job_postings"] == []
    assert result["final_report"] is not None
    assert result["final_report"]["job_count"] == 0


def test_graph_invocation_updates_state_for_valid_input() -> None:
    """Valid inputs normalize whitespace, pass validation, and populate search_params."""
    initial_state = create_initial_state(
        user_query="  Find Data Engineer roles in Berlin  ",
        role="  Data Engineer ",
        location=" Berlin, Germany ",
    )

    result = graph.invoke(initial_state, config=_fresh_config())

    assert result["user_query"] == "Find Data Engineer roles in Berlin"
    assert result["role"] == "Data Engineer"
    assert result["location"] == "Berlin, Germany"
    assert result["clarification_needed"] is False
    assert result["workflow_status"] == "completed"
    assert result["errors"] == []
    assert result["validation_errors"] == []
    assert result["search_params"] == {
        "role": "Data Engineer",
        "location": "Berlin, Germany",
    }
    assert result["job_postings"] == []


def test_graph_invocation_with_minimal_partial_state() -> None:
    """Graph initializes missing container fields safely when given partial state."""
    result = graph.invoke(
        {
            "user_query": "Scout Machine Learning Engineer in Toronto",
            "role": "Machine Learning Engineer",
            "location": "Toronto",
        },
        config=_fresh_config(),
    )

    assert result["clarification_needed"] is False
    assert result["clarification_answers"] == {}
    assert result["job_postings"] == []
    assert result["errors"] == []
    assert result["final_report"] is not None


def test_graph_invocations_do_not_share_mutable_state() -> None:
    """Two independent graph.invoke() runs must keep all mutable containers isolated."""
    shared_input = {
        "user_query": "Scout Backend Engineer in Dublin",
        "role": "Backend Engineer",
        "location": "Dublin",
    }

    first_result = graph.invoke(shared_input, config=_fresh_config())
    first_result["search_params"]["injected"] = "mutated"
    first_result["clarification_answers"]["q1"] = "answer1"
    first_result["job_postings"].append({"title": "Mutated Posting"})
    first_result["errors"].append("Mutated Error")

    second_result = graph.invoke(shared_input, config=_fresh_config())

    assert "injected" not in second_result["search_params"]
    assert second_result["clarification_answers"] == {}
    assert second_result["job_postings"] == []
    assert second_result["errors"] == []


def test_clear_role_and_location_extraction_routes_to_prepare_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clear natural-language query extracts parameters and prepares search params."""
    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role="  Python Developer ",
            location=" London ",
            experience_level=" Senior ",
            employment_type=" Full-time ",
            is_ambiguous=False,
            clarification_question=None,
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    result = graph.invoke(
        create_initial_state(
            user_query="Find the hiring market for senior Python developers in London."
        ),
        config=_fresh_config(),
    )

    assert len(stub.calls) == 1
    assert not is_interrupted(result)
    assert result["clarification_needed"] is False
    assert result["clarification_question"] is None
    assert result["workflow_status"] == "completed"
    assert result["errors"] == []
    assert result["validation_errors"] == []
    assert result["job_postings"] == []
    assert result["search_params"] == {
        "role": "Python Developer",
        "location": "London",
        "experience_level": "Senior",
        "employment_type": "Full-time",
    }


def test_missing_role_extraction_pauses_at_interrupt_and_resumes_with_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing role pauses at interrupt() with payload and completes after valid role resume."""
    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location="Germany",
            is_ambiguous=True,
            clarification_question="Which software role in Germany are you interested in?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    thread_id, paused = start_workflow(user_query="Find software jobs in Germany.")

    assert is_interrupted(paused)
    assert paused["role"] is None
    assert paused["location"] == "Germany"
    assert paused["clarification_needed"] is True
    assert paused["search_params"] == {}
    assert paused["job_postings"] == []

    payload = extract_interrupt_payload(paused)
    assert payload is not None
    assert payload["question"] == "Which software role in Germany are you interested in?"
    assert payload["missing_fields"] == ["role"]
    assert payload["current_role"] is None
    assert payload["current_location"] == "Germany"
    assert payload["thread_id"] == thread_id

    status_before = get_session_status(thread_id)
    assert status_before["status"] == "paused"
    assert status_before["is_paused"] is True

    resumed = resume_workflow(thread_id, "Python Backend Developer.")

    assert not is_interrupted(resumed)
    assert resumed["user_query"] == "Find software jobs in Germany."
    assert resumed["role"] == "Python Backend Developer"
    assert resumed["location"] == "Germany"
    assert resumed["clarification_needed"] is False
    assert resumed["workflow_status"] == "completed"
    assert resumed["search_params"] == {
        "role": "Python Backend Developer",
        "location": "Germany",
    }
    assert resumed["job_postings"] == []
    assert resumed["final_report"] is not None
    assert len(stub.calls) == 1  # Resume must not re-run analyze_request and overwrite user answer.


def test_missing_location_extraction_pauses_and_resumes_with_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing location pauses at interrupt() and completes when user supplies location."""
    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role="Python developer",
            location=None,
            is_ambiguous=True,
            clarification_question="Which location should I search in?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    thread_id, paused = start_workflow(user_query="Find Python developer jobs.")

    assert is_interrupted(paused)
    payload = extract_interrupt_payload(paused)
    assert payload is not None
    assert payload["missing_fields"] == ["location"]
    assert payload["current_role"] == "Python developer"
    assert payload["current_location"] is None

    resumed = resume_workflow(thread_id, "London, UK.")

    assert not is_interrupted(resumed)
    assert resumed["user_query"] == "Find Python developer jobs."
    assert resumed["role"] == "Python developer"
    assert resumed["location"] == "London, UK"
    assert resumed["workflow_status"] == "completed"
    assert resumed["search_params"] == {
        "role": "Python developer",
        "location": "London, UK",
    }
    assert resumed["job_postings"] == []


@pytest.mark.parametrize(
    "resume_answer",
    [
        "Senior Data Engineer in Berlin, Germany",
        {"role": "Senior Data Engineer", "location": "Berlin, Germany"},
    ],
)
def test_resume_supplying_both_fields_in_single_response(
    monkeypatch: pytest.MonkeyPatch,
    resume_answer: Any,
) -> None:
    """A single clarification answer supplying both role and location completes the workflow."""
    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location=None,
            is_ambiguous=True,
            clarification_question="Which role and location should I search?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    thread_id, paused = start_workflow(user_query="Find jobs.")
    assert is_interrupted(paused)
    payload = extract_interrupt_payload(paused)
    assert payload is not None
    assert payload["missing_fields"] == ["role", "location"]

    resumed = resume_workflow(thread_id, resume_answer)
    assert not is_interrupted(resumed)
    assert resumed["workflow_status"] == "completed"
    assert resumed["search_params"] == {
        "role": "Senior Data Engineer",
        "location": "Berlin, Germany",
    }
    assert resumed["job_postings"] == []


def test_multiple_clarification_cycles_preserve_original_query_and_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workflow handles incomplete first answer, loops for second question, and completes."""
    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location=None,
            is_ambiguous=True,
            clarification_question="Which job role and location would you like to scout?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    thread_id, pause_1 = start_workflow(user_query="Analyze tech hiring.")
    assert is_interrupted(pause_1)

    # Cycle 1: User gives only role, location is still missing -> pauses again!
    pause_2 = resume_workflow(thread_id, "Data Engineer")
    assert is_interrupted(pause_2)
    payload_2 = extract_interrupt_payload(pause_2)
    assert payload_2 is not None
    assert payload_2["current_role"] == "Data Engineer"
    assert payload_2["current_location"] is None
    assert payload_2["missing_fields"] == ["location"]
    assert payload_2["attempt"] == 2
    assert "Data Engineer" in payload_2["question"]

    # Cycle 2: User supplies location -> completes without re-invoking Gemini!
    completed = resume_workflow(thread_id, "Munich, Germany")
    assert not is_interrupted(completed)
    assert completed["user_query"] == "Analyze tech hiring."
    assert completed["clarification_attempts"] == 2
    assert completed["clarification_answers"] == {
        "attempt_1": "Data Engineer",
        "attempt_2": "Munich, Germany",
    }
    assert completed["workflow_status"] == "completed"
    assert completed["search_params"] == {
        "role": "Data Engineer",
        "location": "Munich, Germany",
    }
    assert completed["job_postings"] == []
    assert len(stub.calls) == 1


def test_incomplete_clarification_response_reprompts_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vague or still-incomplete user answers reprompt cleanly instead of inventing fields."""
    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location="Germany",
            is_ambiguous=True,
            clarification_question="Which specific software role in Germany?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    thread_id, pause_1 = start_workflow(user_query="Find software jobs in Germany.")
    assert is_interrupted(pause_1)

    pause_2 = resume_workflow(thread_id, "software jobs")
    assert is_interrupted(pause_2)
    assert pause_2["role"] is None
    assert pause_2["location"] == "Germany"
    assert pause_2["clarification_attempts"] == 1

    completed = resume_workflow(thread_id, "Backend Python Engineer")
    assert not is_interrupted(completed)
    assert completed["search_params"] == {
        "role": "Backend Python Engineer",
        "location": "Germany",
    }


def test_maximum_clarification_attempts_terminates_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceeding max_clarification_attempts exits cleanly instead of looping forever."""
    monkeypatch.setenv("MAX_CLARIFICATION_ATTEMPTS", "2")
    get_settings.cache_clear()

    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location="Germany",
            is_ambiguous=True,
            clarification_question="Which role in Germany?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    thread_id, pause_1 = start_workflow(user_query="Find software jobs in Germany.")
    assert is_interrupted(pause_1)

    pause_2 = resume_workflow(thread_id, "idk")
    assert is_interrupted(pause_2)
    assert pause_2["clarification_attempts"] == 1

    final_state = resume_workflow(thread_id, "not sure")
    assert not is_interrupted(final_state)
    assert final_state["workflow_status"] == "max_attempts_exceeded"
    assert final_state["clarification_needed"] is True
    assert final_state["clarification_attempts"] == 2
    assert final_state["search_params"] == {}
    assert final_state["job_postings"] == []
    assert any("Maximum clarification attempts" in err for err in final_state["errors"])


def test_explicit_user_provided_fields_are_not_overwritten_on_resume() -> None:
    """Explicit role provided upfront is preserved even if resume dict includes another role."""
    thread_id, paused = start_workflow(
        user_query="Scout roles",
        role="Staff Python Engineer",
        location=None,
    )
    assert is_interrupted(paused)

    resumed = resume_workflow(
        thread_id,
        {"role": "Junior Intern", "location": "Remote"},
    )
    assert not is_interrupted(resumed)
    assert resumed["role"] == "Staff Python Engineer"
    assert resumed["location"] == "Remote"
    assert resumed["search_params"] == {
        "role": "Staff Python Engineer",
        "location": "Remote",
    }


def test_different_thread_ids_maintain_isolated_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent paused threads maintain completely separate state per thread_id."""
    stub_germany = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location="Germany",
            is_ambiguous=True,
            clarification_question="Which role in Germany?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub_germany)
    tid_a, paused_a = start_workflow(user_query="Jobs in Germany")
    assert is_interrupted(paused_a)

    stub_canada = _StubAnalyzer(
        response=RequestExtractionResult(
            role="ML Engineer",
            location=None,
            is_ambiguous=True,
            clarification_question="Which city in Canada?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub_canada)
    tid_b, paused_b = start_workflow(user_query="ML Engineer roles")
    assert is_interrupted(paused_b)

    assert tid_a != tid_b
    done_a = resume_workflow(tid_a, "Platform Engineer")
    done_b = resume_workflow(tid_b, "Toronto, Canada")

    assert done_a["search_params"] == {"role": "Platform Engineer", "location": "Germany"}
    assert done_b["search_params"] == {"role": "ML Engineer", "location": "Toronto, Canada"}


def test_resume_unknown_or_invalid_thread_id_raises_session_error() -> None:
    """Unknown, missing, or malformed thread IDs raise explicit SessionError types."""
    with pytest.raises(InvalidThreadIdError):
        build_thread_config("")
    with pytest.raises(InvalidThreadIdError):
        build_thread_config("   ")
    with pytest.raises(InvalidThreadIdError):
        resume_workflow("", "London")  # type: ignore[arg-type]
    with pytest.raises(SessionNotFoundError):
        resume_workflow("nonexistent-thread-999", "London")
    assert get_session_status("nonexistent-thread-999")["status"] == "unknown"


def test_completed_workflow_cannot_be_resumed() -> None:
    """Attempting to resume an already completed session raises SessionAlreadyCompletedError."""
    thread_id, completed = start_workflow(
        user_query="Senior Go Engineer in Amsterdam",
        role="Senior Go Engineer",
        location="Amsterdam",
    )
    assert not is_interrupted(completed)
    assert get_session_status(thread_id)["status"] == "completed"

    with pytest.raises(SessionAlreadyCompletedError):
        resume_workflow(thread_id, "Something else")


def test_duplicate_thread_id_and_question_mismatch_prevent_accidental_resume() -> None:
    """Session helpers reject duplicate start thread IDs and mismatched clarification prompts."""
    thread_id, paused = start_workflow(
        user_query="Find roles in Spain",
        role=None,
        location="Spain",
    )
    assert is_interrupted(paused)

    with pytest.raises(SessionConflictError):
        start_workflow(
            user_query="Another query",
            thread_id=thread_id,
            role="Engineer",
            location="USA",
        )

    with pytest.raises(SessionConflictError):
        resume_workflow(
            thread_id,
            "Data Analyst",
            expected_question="Wrong prompt from another session",
        )


@pytest.mark.parametrize("bad_resume", [None, "", "   ", 123, {}])
def test_session_rejects_invalid_resume_inputs_and_preserves_paused_session(
    bad_resume: object,
) -> None:
    """Invalid resume payloads raise InvalidResumeInputError without corrupting the session."""
    thread_id, paused = start_workflow(
        user_query="Find roles in France",
        role=None,
        location="France",
    )
    assert is_interrupted(paused)

    with pytest.raises(InvalidResumeInputError):
        resume_workflow(thread_id, bad_resume)

    assert get_session_status(thread_id)["status"] == "paused"
    resumed = resume_workflow(thread_id, "Backend Engineer")
    assert resumed["workflow_status"] == "completed"
    assert resumed["search_params"] == {"role": "Backend Engineer", "location": "France"}


@pytest.mark.parametrize("bad_clarification", ["", "   ", 123])
def test_direct_graph_resume_handles_blank_or_non_string_clarification(
    bad_clarification: object,
) -> None:
    """Direct Command(resume=...) with blank or non-string input increments attempts and reprompts."""
    thread_id, paused = start_workflow(
        user_query="Find roles in France",
        role=None,
        location="France",
    )
    assert is_interrupted(paused)

    cfg = build_thread_config(thread_id)
    reprompted = graph.invoke(Command(resume=bad_clarification), config=cfg)
    assert is_interrupted(reprompted)
    assert reprompted["clarification_attempts"] == 1


def test_ambiguous_job_title_routes_to_clarification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous requests pause at clarification even if partial text was extracted."""
    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role="software jobs",
            location="UK",
            is_ambiguous=True,
            clarification_question="Could you specify the exact software engineering role (e.g., Backend Engineer)?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    result = graph.invoke(
        create_initial_state(user_query="Find software jobs in the UK."),
        config=_fresh_config(),
    )

    assert is_interrupted(result)
    assert result["clarification_needed"] is True
    assert "software" in (result["clarification_question"] or "").lower()
    assert result["search_params"] == {}
    assert result["job_postings"] == []


@pytest.mark.parametrize(
    "malformed_response",
    [
        None,
        "unexpected-plain-text",
        {"role": 12345, "location": ["London"]},
    ],
)
def test_malformed_or_none_llm_output_handled_gracefully(
    monkeypatch: pytest.MonkeyPatch,
    malformed_response: object,
) -> None:
    """Malformed or empty Gemini responses record an error and avoid search preparation."""
    stub = _StubAnalyzer(response=malformed_response)
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    result = graph.invoke(
        create_initial_state(user_query="Find senior Python developers in London."),
        config=_fresh_config(),
    )

    assert not is_interrupted(result)
    assert result["workflow_status"] == "failed"
    assert result["clarification_needed"] is True
    assert result["search_params"] == {}
    assert result["job_postings"] == []
    assert any("Gemini request analysis failed:" in err for err in result["errors"])


def test_gemini_api_failure_routes_to_clarification_and_records_sanitized_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """API exceptions or timeouts never crash the graph or expose API keys."""
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-key-to-redact")
    get_settings.cache_clear()

    failing_stub = _StubAnalyzer(
        exc=TimeoutError("Request timed out using key=secret-key-to-redact")
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: failing_stub)

    result = graph.invoke(
        create_initial_state(user_query="Find senior Python developers in London."),
        config=_fresh_config(),
    )

    assert not is_interrupted(result)
    assert result["workflow_status"] == "failed"
    assert result["clarification_needed"] is True
    assert result["search_params"] == {}
    assert result["job_postings"] == []
    assert any("Gemini request analysis failed:" in err for err in result["errors"])
    assert all("secret-key-to-redact" not in err for err in result["errors"])
    assert "secret-key-to-redact" not in (result["clarification_question"] or "")


def test_missing_api_key_routes_to_clarification_with_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing GOOGLE_API_KEY records ConfigurationError and never fakes LLM success."""
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    get_settings.cache_clear()

    result = graph.invoke(
        create_initial_state(user_query="Find senior Python developers in London."),
        config=_fresh_config(),
    )

    assert not is_interrupted(result)
    assert result["workflow_status"] == "failed"
    assert result["clarification_needed"] is True
    assert result["search_params"] == {}
    assert result["job_postings"] == []
    assert any("Configuration error:" in err for err in result["errors"])
    assert "GOOGLE_API_KEY" in (result["clarification_question"] or "")


def test_conditional_routing_selects_clarification_or_prepare_search() -> None:
    """Routing helper inspects current-turn flags/validation_errors, not historical errors."""
    complete_state = create_initial_state(
        user_query="Senior Python Engineer in London",
        role="Senior Python Engineer",
        location="London",
    )
    assert route_after_validation(complete_state) == "prepare_search"

    ambiguous_state = dict(complete_state, clarification_needed=True)
    assert route_after_validation(ambiguous_state) == "clarification_node"  # type: ignore[arg-type]

    validation_err_state = dict(
        complete_state, validation_errors=["Missing required field: role."]
    )
    assert route_after_validation(validation_err_state) == "clarification_node"  # type: ignore[arg-type]

    historical_err_state = dict(
        complete_state, errors=["Prior transient error from earlier turn"]
    )
    assert route_after_validation(historical_err_state) == "prepare_search"  # type: ignore[arg-type]

    failed_state = dict(complete_state, workflow_status="failed")
    assert route_after_validation(failed_state) == "__end__"  # type: ignore[arg-type]

    maxed_state = dict(complete_state, workflow_status="max_attempts_exceeded")
    assert route_after_validation(maxed_state) == "__end__"  # type: ignore[arg-type]

    incomplete_state = create_initial_state(user_query="In London", role=None, location="London")
    assert route_after_validation(incomplete_state) == "clarification_node"


def test_reused_state_with_historical_errors_routes_valid_request_to_prepare_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Append-only errors from an earlier failure must not block a valid subsequent run."""
    failing_stub = _StubAnalyzer(exc=TimeoutError("Transient timeout"))
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: failing_stub)

    first_result = graph.invoke(
        create_initial_state(user_query="Find senior Python developers in London."),
        config=_fresh_config(),
    )
    assert first_result["clarification_needed"] is True
    assert len(first_result["errors"]) >= 1

    success_stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role="Python Developer",
            location="London",
            experience_level="Senior",
            is_ambiguous=False,
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: success_stub)

    reused_state = dict(
        first_result,
        user_query="Find senior Python developers in London.",
        role=None,
        location=None,
    )
    second_result = graph.invoke(reused_state, config=_fresh_config())  # type: ignore[arg-type]

    assert second_result["clarification_needed"] is False
    assert second_result["workflow_status"] == "completed"
    assert second_result["validation_errors"] == []
    assert second_result["search_params"] == {
        "role": "Python Developer",
        "location": "London",
        "experience_level": "Senior",
    }
    assert len(second_result["errors"]) >= 1


def test_historical_errors_do_not_block_valid_resumed_request_on_same_thread() -> None:
    """A thread carrying historical errors completes cleanly once valid fields are resumed."""
    cfg = _fresh_config()
    initial = create_initial_state(
        user_query="Scout roles",
        role=None,
        location="Germany",
    )
    initial["errors"] = ["Prior non-fatal diagnostic note"]

    paused = graph.invoke(initial, config=cfg)
    assert is_interrupted(paused)

    resumed = graph.invoke(Command(resume="Python Backend Developer"), config=cfg)
    assert not is_interrupted(resumed)
    assert resumed["workflow_status"] == "completed"
    assert resumed["search_params"] == {
        "role": "Python Backend Developer",
        "location": "Germany",
    }
    assert "Prior non-fatal diagnostic note" in resumed["errors"]


def test_search_parameter_normalization_and_no_fabricated_postings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prepared search_params are stripped/normalized and job_postings remains empty."""
    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role="  Data Platform Engineer  ",
            location="  Remote  ",
            experience_level="  Staff ",
            employment_type=None,
            is_ambiguous=False,
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    result = graph.invoke(
        create_initial_state(user_query="Looking for remote staff data platform engineers"),
        config=_fresh_config(),
    )

    assert result["search_params"] == {
        "role": "Data Platform Engineer",
        "location": "Remote",
        "experience_level": "Staff",
    }
    assert result["job_postings"] == []


@pytest.mark.parametrize(
    ("user_query", "role", "location", "expected_error_fragment"),
    [
        ("Find Python roles", None, "London", "role"),
        ("Find Python roles", "Python Engineer", None, "location"),
        ("   ", "Python Engineer", "London", "user_query"),
        ("Find A in B", "A", "London", "Validation error"),
    ],
)
def test_graph_handles_missing_or_invalid_inputs(
    user_query: str,
    role: str | None,
    location: str | None,
    expected_error_fragment: str,
) -> None:
    """Incomplete or invalid inputs trigger clarification_needed and record errors."""
    state = create_initial_state(user_query=user_query, role=role, location=location)
    result = graph.invoke(state, config=_fresh_config())

    assert result["clarification_needed"] is True
    assert result["search_params"] == {}
    assert len(result["errors"]) >= 1
    assert any(expected_error_fragment in msg for msg in result["errors"])


@pytest.mark.parametrize("bad_user_query", [None, 123, ["Find jobs"]])
def test_graph_handles_none_and_non_string_user_query_without_crashing(
    bad_user_query: object,
) -> None:
    """Graph gracefully records an error when user_query is None or a non-string."""
    result = graph.invoke(
        {
            "user_query": bad_user_query,
            "role": "Python Engineer",
            "location": "London",
        },
        config=_fresh_config(),
    )

    assert result["clarification_needed"] is True
    assert result["search_params"] == {}
    assert len(result["errors"]) >= 1


@pytest.mark.parametrize(
    ("bad_role", "bad_location"),
    [
        (123, "London"),
        ("Python Engineer", ["London"]),
        ({"title": "Engineer"}, 42),
    ],
)
def test_graph_handles_non_string_role_and_location_without_crashing(
    bad_role: object,
    bad_location: object,
) -> None:
    """Graph gracefully handles non-string role and location values."""
    result = graph.invoke(
        {
            "user_query": "Scout engineering market",
            "role": bad_role,
            "location": bad_location,
        },
        config=_fresh_config(),
    )

    assert result["clarification_needed"] is True
    assert result["search_params"] == {}
    assert any("Invalid type" in err for err in result["errors"])


def test_request_extraction_result_normalizes_placeholder_strings() -> None:
    """Placeholder values from LLM output normalize cleanly to None."""
    parsed = RequestExtractionResult(
        role="null",
        location="  ",
        experience_level="N/A",
        employment_type="unknown",
        is_ambiguous=True,
        clarification_question="  Which role and location? ",
    )
    assert parsed.role is None
    assert parsed.location is None
    assert parsed.experience_level is None
    assert parsed.employment_type is None
    assert parsed.clarification_question == "Which role and location?"


def test_request_analysis_prompt_contains_grounding_rules() -> None:
    """Prompt explicitly forbids inventing roles or locations."""
    messages = build_request_analysis_messages("Find software jobs.")
    assert len(messages) == 2
    system_text = str(messages[0].content).lower()
    assert "never guess" in system_text
    assert "null" in system_text
    assert "Find software jobs." in str(messages[1].content)


def test_talent_search_request_validates_required_and_optional_fields() -> None:
    """TalentSearchRequest accepts valid data and strips surrounding whitespace."""
    req = TalentSearchRequest(
        role="  Backend Engineer  ",
        location="  Remote ",
        experience_level=" Senior ",
        employment_type=" Full-time ",
    )
    assert req.role == "Backend Engineer"
    assert req.location == "Remote"
    assert req.experience_level == "Senior"
    assert req.employment_type == "Full-time"


def test_talent_search_request_rejects_invalid_inputs() -> None:
    """Blank or undersized required/optional strings raise ValidationError."""
    with pytest.raises(ValidationError):
        TalentSearchRequest(role="   ", location="London")

    with pytest.raises(ValidationError):
        TalentSearchRequest(role="AI", location="X")

    with pytest.raises(ValidationError):
        TalentSearchRequest(role="AI Engineer", location="London", experience_level="  ")


def test_pydantic_models_reject_missing_required_fields() -> None:
    """Required fields omitted from request or report models raise ValidationError."""
    with pytest.raises(ValidationError):
        TalentSearchRequest(location="London")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        TalentSearchRequest(role="Data Scientist")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        TalentMarketReport(job_count=0, hiring_outlook="Neutral")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        TalentMarketReport(market_summary="Summary", hiring_outlook="Neutral")  # type: ignore[call-arg]


def test_talent_market_report_schema_validation_and_invalid_values() -> None:
    """TalentMarketReport validates nested structures and rejects invalid counts/summaries."""
    report = TalentMarketReport(
        market_summary="Zero postings evaluated in schema unit test.",
        job_count=0,
        salary_statistics=SalaryStatistics(
            currency="GBP",
            min_salary=50000,
            max_salary=90000,
            median_salary=70000,
            mean_salary=72000,
            sample_size=2,
        ),
        top_skills=[SkillDemand(skill="Python", mention_count=1, share_percentage=50.0)],
        top_employers=[EmployerDemand(employer_name="Example Corp", open_roles=1)],
        hiring_outlook="Pending Stage 5 live data analysis.",
        data_limitations=["Schema validation test payload only."],
    )
    assert report.salary_statistics.currency == "GBP"

    with pytest.raises(ValidationError):
        TalentMarketReport(
            market_summary="Valid summary",
            job_count=-1,
            hiring_outlook="Neutral",
        )

    with pytest.raises(ValidationError):
        TalentMarketReport(
            market_summary="   ",
            job_count=5,
            hiring_outlook="Neutral",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"skill": "   ", "mention_count": 1},
        {"skill": "Python", "mention_count": 0},
        {"skill": "Python", "mention_count": -2},
        {"skill": "Python", "mention_count": 1, "share_percentage": -0.1},
        {"skill": "Python", "mention_count": 1, "share_percentage": 100.5},
    ],
)
def test_skill_demand_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    """SkillDemand rejects blank skill names, non-positive counts, and out-of-range shares."""
    with pytest.raises(ValidationError):
        SkillDemand(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"employer_name": "   ", "open_roles": 1},
        {"employer_name": "Acme Corp", "open_roles": 0},
        {"employer_name": "Acme Corp", "open_roles": -3},
    ],
)
def test_employer_demand_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    """EmployerDemand rejects blank names and non-positive role counts."""
    with pytest.raises(ValidationError):
        EmployerDemand(**kwargs)  # type: ignore[arg-type]


def test_salary_statistics_validates_min_max_mean_and_median_bounds() -> None:
    """SalaryStatistics enforces min <= max and keeps median/mean inside [min, max]."""
    valid = SalaryStatistics(
        min_salary=60000,
        max_salary=100000,
        median_salary=80000,
        mean_salary=82000,
        sample_size=10,
    )
    assert valid.median_salary == 80000

    with pytest.raises(ValidationError):
        SalaryStatistics(min_salary=100000, max_salary=80000)

    with pytest.raises(ValidationError):
        SalaryStatistics(min_salary=60000, max_salary=100000, median_salary=55000)

    with pytest.raises(ValidationError):
        SalaryStatistics(min_salary=60000, max_salary=100000, median_salary=105000)

    with pytest.raises(ValidationError):
        SalaryStatistics(min_salary=60000, max_salary=100000, mean_salary=59000)

    with pytest.raises(ValidationError):
        SalaryStatistics(min_salary=60000, max_salary=100000, mean_salary=120000)


def test_settings_never_expose_secrets_and_validate_when_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings mask GOOGLE_API_KEY in logs and raise ConfigurationError when missing."""
    get_settings.cache_clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret-test-value")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    settings = Settings(_env_file=None)
    assert "super-secret-test-value" not in repr(settings)
    assert "super-secret-test-value" not in str(settings)
    assert "super-secret-test-value" not in str(settings.safe_summary())
    assert settings.has_google_api_key() is True
    assert settings.require_google_api_key() == "super-secret-test-value"

    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_api_key_here")
    placeholder_settings = Settings(_env_file=None)
    assert placeholder_settings.has_google_api_key() is False
    with pytest.raises(ConfigurationError):
        placeholder_settings.require_google_api_key()


def test_settings_loads_from_temporary_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings reads GOOGLE_API_KEY and GEMINI_MODEL from a `.env` file."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GOOGLE_API_KEY=temp-file-secret-key\nGEMINI_MODEL=gemini-2.5-pro\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)
    assert settings.gemini_model == "gemini-2.5-pro"
    assert settings.has_google_api_key() is True
    assert settings.require_google_api_key() == "temp-file-secret-key"
    assert "temp-file-secret-key" not in repr(settings)


def test_settings_rejects_blank_gemini_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank GEMINI_MODEL raises ValidationError."""
    monkeypatch.setenv("GEMINI_MODEL", "   ")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_run_main_interactive_hitl_workflow_with_mocked_gemini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run.main() pauses on clarification, accepts user input, resumes, and builds report."""
    get_settings.cache_clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-key-must-not-print")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location="Germany",
            is_ambiguous=True,
            clarification_question="Which software role are you interested in?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: stub)

    answers = iter(["Python Backend Developer."])
    exit_code = run.main(
        "Find software jobs in Germany.",
        input_fn=lambda _prompt: next(answers),
        output_dir=tmp_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "secret-key-must-not-print" not in captured.out
    assert "Which software role are you interested in?" in captured.out
    assert "Request validated, job postings retrieved, and market report generated." in captured.out
    params_block = captured.out.split("=== Search Parameters ===", 1)[1].split(
        "=== Search Metadata ===", 1
    )[0]
    parsed_params = json.loads(params_block)
    assert parsed_params == {
        "role": "Python Backend Developer",
        "location": "Germany",
    }


def test_run_main_handles_missing_api_key_gracefully(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run.main() prints a helpful notice and stops cleanly when key is absent."""
    get_settings.cache_clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "")

    exit_code = run.main("Find the hiring market for senior Python developers in London.")
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "GOOGLE_API_KEY is not configured" in captured.out
    assert "=== Workflow Stopped ===" in captured.out
