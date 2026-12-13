"""Deterministic Stage 6 tests for Streamlit UI, session lifecycle, and integration."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from app.agent import nodes
from app.agent.graph import build_graph
from app.core.config import Settings, get_settings
from app.schemas.report import TalentMarketReport
from app.schemas.request import RequestExtractionResult
from app.tools import job_search
from app.tools.adzuna_client import AdzunaClient
from app.ui import ui_service

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py")


class _SequentialGeminiStub:
    """Deterministic stub returning predefined extraction responses."""

    def __init__(self, response: RequestExtractionResult) -> None:
        self.response = response
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> RequestExtractionResult:
        self.calls.append(messages)
        return self.response


def _mock_adzuna_jobs(jobs: list[dict[str, Any]], *, status: int = 200) -> AdzunaClient:
    """Create a deterministic HTTPX-mocked AdzunaClient."""

    def handler(request: httpx.Request) -> httpx.Response:
        if status != 200:
            return httpx.Response(status, json={"error": "upstream failure"})
        if request.url.path.endswith("/1"):
            return httpx.Response(200, json={"count": len(jobs), "results": jobs})
        return httpx.Response(200, json={"count": len(jobs), "results": []})

    settings = Settings(_env_file=None)
    return AdzunaClient.from_settings(settings, transport=httpx.MockTransport(handler))


def _click_button(at: AppTest, label: str) -> None:
    """Click a Streamlit button by its visible label."""
    for btn in at.button:
        if btn.label == label:
            btn.click()
            return
    raise AssertionError(
        f"Button {label!r} not found among {[b.label for b in at.button]}"
    )


def _sample_adzuna_item(job_id: str = "ui-1") -> dict[str, Any]:
    return {
        "id": job_id,
        "title": "Senior Python Developer",
        "company": {"display_name": "UI Test Corp"},
        "location": {"display_name": "London, UK"},
        "description": "Python, FastAPI, Docker, AWS. Per annum.",
        "redirect_url": f"https://www.adzuna.co.uk/jobs/details/{job_id}",
        "created": "2026-12-01T10:00:00Z",
        "contract_type": "permanent",
        "contract_time": "full_time",
        "category": {"label": "IT Jobs"},
        "salary_min": 75000,
        "salary_max": 95000,
        "salary_currency": "GBP",
        "salary_is_predicted": "0",
    }


@pytest.fixture(autouse=True)
def _isolate_ui_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure deterministic offline settings and clear cached settings per test."""
    get_settings.cache_clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "mock-ui-google-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "mock-ui-adzuna-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "mock-ui-adzuna-key")
    monkeypatch.setenv("ADZUNA_RETRY_BACKOFF_SECONDS", "0.0")
    monkeypatch.setenv("ENABLE_LLM_INSIGHTS", "false")
    monkeypatch.setenv("ENABLE_LLM_TOOL_CALLING", "false")
    monkeypatch.setenv("ENABLE_LLM_BATCH_ANALYSIS", "false")
    yield
    get_settings.cache_clear()


def test_streamlit_app_renders_cleanly_without_crashing() -> None:
    """Initial Streamlit page imports, renders, and omits download buttons before a report exists."""
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    assert not at.exception
    assert any("Talent Market Scout Agent" in t.value for t in at.title)
    assert len(at.text_area) == 1
    assert len(at.button) >= 3  # Analyze Market, Use Example Prompt, Load Sample Demo Report, Reset Session


def test_streamlit_request_submission_renders_report_and_does_not_rerun_on_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submitting a complete request runs the graph once, renders report, and avoids rerun duplicates."""
    gemini_stub = _SequentialGeminiStub(
        RequestExtractionResult(
            role="Python Developer",
            location="London, UK",
            is_ambiguous=False,
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _s: gemini_stub)

    client = _mock_adzuna_jobs([_sample_adzuna_item("1"), _sample_adzuna_item("2")])
    monkeypatch.setattr(job_search, "_create_adzuna_client", lambda _s: client)

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    at.text_area(key="query_input").set_value(
        "Analyze the market for Python developers in London, UK."
    )
    _click_button(at, "Analyze Market")
    at.run()

    assert not at.exception
    assert at.session_state["is_demo_mode"] is False
    assert at.session_state["workflow_phase"] == "completed"
    assert len(gemini_stub.calls) == 1
    assert any("Talent Market Brief" in h.value for h in at.header)

    # Triggering an unrelated Streamlit rerun must NOT re-execute the workflow!
    at.run()
    assert not at.exception
    assert len(gemini_stub.calls) == 1


def test_streamlit_clarification_and_multi_round_resume_same_thread_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UI pauses on interrupt(), preserves thread_id across multiple clarification rounds, and completes."""
    gemini_stub = _SequentialGeminiStub(
        RequestExtractionResult(
            role=None,
            location=None,
            is_ambiguous=True,
            clarification_question="Which job role and location would you like to scout?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _s: gemini_stub)
    client = _mock_adzuna_jobs([_sample_adzuna_item("10")])
    monkeypatch.setattr(job_search, "_create_adzuna_client", lambda _s: client)

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    at.text_area(key="query_input").set_value("Find tech jobs.")
    _click_button(at, "Analyze Market")
    at.run()

    assert not at.exception
    assert at.session_state["workflow_phase"] == "waiting_for_clarification"
    first_thread_id = at.session_state["active_thread_id"]
    assert first_thread_id is not None
    assert any("Clarification Needed" in w.value for w in at.warning)

    # Round 1: supply role only -> stays on same thread_id and asks for location
    at.text_input(key="clarification_widget_input").set_value("Python Backend Developer")
    _click_button(at, "Submit Clarification")
    at.run()

    assert not at.exception
    assert at.session_state["workflow_phase"] == "waiting_for_clarification"
    assert at.session_state["active_thread_id"] == first_thread_id

    # Round 2: supply location -> resumes same thread_id and completes report!
    at.text_input(key="clarification_widget_input").set_value("London, UK")
    _click_button(at, "Submit Clarification")
    at.run()

    assert not at.exception
    assert at.session_state["active_thread_id"] == first_thread_id
    assert at.session_state["workflow_phase"] == "completed"
    report = TalentMarketReport.model_validate(at.session_state["workflow_result"]["final_report"])
    assert report.role == "Python Backend Developer"
    assert report.location == "London, UK"
    assert report.job_count == 1
    assert len(gemini_stub.calls) == 3  # Initial analysis + 2 clarification-merge rounds on same thread


def test_streamlit_demo_mode_and_report_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Demo mode visibly labels fixture data and generates valid JSON & Markdown downloads."""
    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()

    _click_button(at, "Load Sample Demo Report")
    at.run()

    assert not at.exception
    assert at.session_state["is_demo_mode"] is True
    assert any("Sample Demo Fixture Mode" in w.value for w in at.warning)

    report = TalentMarketReport.model_validate(at.session_state["workflow_result"]["final_report"])
    downloads = ui_service.prepare_report_downloads(report, is_demo=True)
    parsed_json = json.loads(downloads["json_data"])
    assert parsed_json["job_count"] == 3
    assert any("demo fixture dataset only" in lim.lower() for lim in parsed_json["limitations"])
    assert "# Talent Market Brief:" in downloads["markdown_data"]
    assert "offline demo fixture data" in downloads["markdown_data"].lower()
    assert "mock-ui-google-key" not in downloads["json_data"]
    assert "mock-ui-adzuna-key" not in downloads["markdown_data"]
    assert downloads["json_filename"].startswith("demo_fixture_")


def test_streamlit_handles_empty_search_results_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty Adzuna search completes safely with zero-posting report and no crash."""
    monkeypatch.setattr(
        nodes,
        "_build_request_analyzer",
        lambda _s: _SequentialGeminiStub(
            RequestExtractionResult(role="Rust Engineer", location="Bristol", is_ambiguous=False)
        ),
    )
    monkeypatch.setattr(
        job_search,
        "_create_adzuna_client",
        lambda _s: _mock_adzuna_jobs([]),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()
    at.text_area(key="query_input").set_value("Rust Engineer in Bristol")
    _click_button(at, "Analyze Market")
    at.run()

    assert not at.exception
    assert at.session_state["workflow_phase"] == "completed"
    assert any("Zero job postings were retrieved" in i.value for i in at.info)


def test_missing_credentials_and_api_failures_never_expose_secrets_or_use_demo_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing keys and API failures show sanitized errors without falling back to demo data."""
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    get_settings.cache_clear()

    session_missing: dict[str, Any] = {}
    ui_service.submit_new_request(
        session_missing,
        "Python developer in London",
        target_graph=build_graph(),
    )
    assert session_missing["workflow_phase"] == "failed"
    assert session_missing["is_demo_mode"] is False
    assert session_missing["last_error"] is not None
    assert "GOOGLE_API_KEY" in session_missing["last_error"]

    # API failure containing secrets in exception text must redact them cleanly
    monkeypatch.setenv("GOOGLE_API_KEY", "top-secret-gemini")
    monkeypatch.setenv("ADZUNA_APP_ID", "top-secret-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "top-secret-key")
    get_settings.cache_clear()
    settings = get_settings()

    monkeypatch.setattr(
        nodes,
        "_build_request_analyzer",
        lambda _s: _SequentialGeminiStub(
            RequestExtractionResult(role="Python Engineer", location="London", is_ambiguous=False)
        ),
    )
    monkeypatch.setattr(
        job_search,
        "_create_adzuna_client",
        lambda _s: _mock_adzuna_jobs([], status=503),
    )

    session_api_err: dict[str, Any] = {}
    ui_service.submit_new_request(
        session_api_err,
        "Python Engineer in London",
        target_graph=build_graph(),
        settings=settings,
    )
    assert session_api_err["workflow_phase"] == "failed"
    assert session_api_err["is_demo_mode"] is False
    err_text = session_api_err["last_error"] or ""
    assert "top-secret-gemini" not in err_text
    assert "top-secret-id" not in err_text
    assert "top-secret-key" not in err_text
    assert "Traceback" not in err_text


def test_invalid_report_state_is_handled_safely_without_crashing() -> None:
    """Malformed final_report dicts produce a clear UI error instead of raising ValidationError."""
    report, error = ui_service.validate_report_state({"final_report": {"bad": "data"}})
    assert report is None
    assert error is not None
    assert "failed schema validation" in error

    rows = ui_service.build_jobs_table_rows(
        [{"title": "Dev", "company": None, "location": None, "redirect_url": None}]
    )
    assert rows[0]["Employer"] == "Not listed"
    assert rows[0]["Salary"] == "Not disclosed"


def test_ui_sessions_remain_isolated_across_distinct_browser_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two independent UI session_state dicts maintain distinct thread_ids and isolated results."""
    shared_graph = build_graph()

    monkeypatch.setattr(
        nodes,
        "_build_request_analyzer",
        lambda _s: _SequentialGeminiStub(
            RequestExtractionResult(role=None, location="Germany", is_ambiguous=True)
        ),
    )
    session_a: dict[str, Any] = {}
    ui_service.submit_new_request(session_a, "Jobs in Germany", target_graph=shared_graph)

    monkeypatch.setattr(
        nodes,
        "_build_request_analyzer",
        lambda _s: _SequentialGeminiStub(
            RequestExtractionResult(role="ML Engineer", location=None, is_ambiguous=True)
        ),
    )
    session_b: dict[str, Any] = {}
    ui_service.submit_new_request(session_b, "ML Engineer roles", target_graph=shared_graph)

    assert session_a["active_thread_id"] != session_b["active_thread_id"]

    monkeypatch.setattr(
        job_search,
        "_create_adzuna_client",
        lambda _s: _mock_adzuna_jobs([]),
    )
    ui_service.submit_clarification_answer(
        session_a, "Backend Engineer", target_graph=shared_graph
    )
    ui_service.submit_clarification_answer(
        session_b, "Toronto", target_graph=shared_graph
    )

    assert session_a["workflow_result"]["search_params"] == {
        "role": "Backend Engineer",
        "location": "Germany",
    }
    assert session_b["workflow_result"]["search_params"] == {
        "role": "ML Engineer",
        "location": "Toronto",
    }


def test_streamlit_renders_multi_question_hitl_outlook_recommendations_and_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UI renders 1-3 HITL questions, Hiring Outlook, Recommendations, and confidence tags cleanly."""

    class _MultiStepStub:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, _msgs: Any) -> RequestExtractionResult:
            self.calls += 1
            if self.calls == 1:
                return RequestExtractionResult(
                    role="Engineer",
                    location="Texas",
                    is_ambiguous=True,
                    ambiguous_fields=["role", "location"],
                    clarification_questions=[
                        "Which engineering discipline should I focus on?",
                        "Which city in Texas (e.g., Austin, Dallas, Houston)?",
                    ],
                )
            return RequestExtractionResult(
                role="Software Engineer",
                location="Austin, Texas",
                currency="USD",
                is_ambiguous=False,
            )

    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _s: _MultiStepStub())
    monkeypatch.setattr(
        job_search,
        "_create_adzuna_client",
        lambda _s: _mock_adzuna_jobs([_sample_adzuna_item("u1"), _sample_adzuna_item("u2")]),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()
    at.text_area(key="query_input").set_value("Engineer, Texas")
    _click_button(at, "Analyze Market")
    at.run()

    assert not at.exception
    assert at.session_state["workflow_phase"] == "waiting_for_clarification"
    assert any("Which engineering discipline" in m.value for m in at.markdown)

    at.text_input(key="clarification_widget_input").set_value(
        "Software Engineer in Austin, Texas, USD"
    )
    _click_button(at, "Submit Clarification")
    at.run()

    assert not at.exception
    assert at.session_state["workflow_phase"] == "completed"
    assert any("Talent Market Brief" in h.value for h in at.header)
    assert any("Actionable Recommendations" in m.value for m in at.markdown)
    assert any("confidence" in m.value.lower() for m in at.markdown)


def test_streamlit_sidebar_plan_approval_toggle_and_store_preference_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sidebar toggle enables 2nd HITL plan-approval pause and Store preferences surface cleanly."""
    monkeypatch.setattr(
        nodes,
        "_build_request_analyzer",
        lambda _s: _SequentialGeminiStub(
            RequestExtractionResult(
                role="Data Analyst",
                location="London, UK",
                currency="USD",
                work_mode="remote",
                is_ambiguous=False,
            )
        ),
    )
    monkeypatch.setattr(
        job_search,
        "_create_adzuna_client",
        lambda _s: _mock_adzuna_jobs([_sample_adzuna_item("p1"), _sample_adzuna_item("p2")]),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()
    at.sidebar.text_input(key="user_id").set_value("demo-recruiter")
    at.sidebar.checkbox(key="enable_plan_approval_pause").set_value(True)
    at.text_area(key="query_input").set_value("Remote Data Analyst in London, UK in USD")
    _click_button(at, "Analyze Market")
    at.run()

    assert not at.exception
    assert at.session_state["workflow_phase"] == "waiting_for_plan_approval"
    assert any("Search Plan Approval Required" in w.value for w in at.warning)

    _click_button(at, "Approve & Run Search")
    at.run()

    assert not at.exception
    assert at.session_state["workflow_phase"] == "completed"
    # Rerunning renders the remembered LangGraph Store preferences in the sidebar
    at.run()
    assert any("Remembered:" in c.value and "USD" in c.value for c in at.sidebar.caption)


def test_streamlit_secrets_sync_populates_missing_env_without_overwriting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_sync_streamlit_secrets_to_env syncs unset Streamlit Cloud secrets cleanly."""
    import os

    from app.ui import streamlit_app

    monkeypatch.delenv("ADZUNA_COUNTRY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "existing-env-model")
    monkeypatch.setattr(
        streamlit_app.st,
        "secrets",
        {"ADZUNA_COUNTRY": "us", "GEMINI_MODEL": "secret-should-not-overwrite"},
    )

    streamlit_app._sync_streamlit_secrets_to_env()

    assert os.environ.get("ADZUNA_COUNTRY") == "us"
    assert os.environ.get("GEMINI_MODEL") == "existing-env-model"
