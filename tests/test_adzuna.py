"""Deterministic Stage 4 tests for Adzuna HTTPX client, normalizer, @tool, and graph."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

import run
from app.agent import nodes
from app.agent.session import is_interrupted, resume_workflow, start_workflow
from app.core.config import ConfigurationError, Settings, get_settings
from app.schemas.job import JobPosting
from app.schemas.request import RequestExtractionResult
from app.tools import job_search
from app.tools.adzuna_client import (
    AdzunaAuthError,
    AdzunaBadRequestError,
    AdzunaClient,
    AdzunaNetworkError,
    AdzunaRateLimitError,
    AdzunaResponseError,
    AdzunaServerError,
)
from app.tools.job_normalizer import (
    deduplicate_job_postings,
    normalize_adzuna_record,
    normalize_adzuna_records,
    strip_html,
)
from app.tools.job_search import search_adzuna_jobs


class _StubAnalyzer:
    """Deterministic test double for Gemini structured extraction."""

    def __init__(self, response: Any) -> None:
        self._response = response

    def invoke(self, _messages: Any) -> Any:
        return self._response


def _sample_raw_job(
    job_id: str = "101",
    title: str = "Senior <strong>Python</strong> Developer",
    company: str | None = "Acme Tech",
    location: str | None = "London, UK",
    description: str | None = "<p>Build <b>scalable</b> APIs &amp; microservices.</p>",
    salary_min: float | None = 70000.0,
    salary_max: float | None = 90000.0,
    salary_currency: str | None = None,
    created: str | None = "2026-12-01T10:30:00Z",
    redirect_url: str | None = "https://www.adzuna.co.uk/jobs/details/101",
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": job_id,
        "title": title,
        "description": description,
        "created": created,
        "redirect_url": redirect_url,
        "contract_type": "permanent",
        "contract_time": "full_time",
        "salary_is_predicted": "0",
        "category": {"label": "IT Jobs"},
        "latitude": 51.5074,
        "longitude": -0.1278,
    }
    if company is not None:
        record["company"] = {"display_name": company}
    if location is not None:
        record["location"] = {"display_name": location}
    if salary_min is not None:
        record["salary_min"] = salary_min
    if salary_max is not None:
        record["salary_max"] = salary_max
    if salary_currency is not None:
        record["salary_currency"] = salary_currency
    return record


@pytest.fixture(autouse=True)
def _reset_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate environment settings and Gemini mocks for all Stage 4 tests."""
    get_settings.cache_clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "mock-google-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "mock-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "mock-app-key")
    monkeypatch.setenv("ADZUNA_COUNTRY", "gb")
    monkeypatch.setenv("ADZUNA_RESULTS_PER_PAGE", "20")
    monkeypatch.setenv("ADZUNA_MAX_PAGES", "3")
    monkeypatch.setenv("ADZUNA_MAX_RETRIES", "1")
    monkeypatch.setenv("ADZUNA_RETRY_BACKOFF_SECONDS", "0.0")
    monkeypatch.setenv("ENABLE_LLM_INSIGHTS", "false")
    monkeypatch.setenv("ENABLE_LLM_TOOL_CALLING", "false")
    monkeypatch.setenv("ENABLE_LLM_BATCH_ANALYSIS", "false")
    yield
    get_settings.cache_clear()


def test_adzuna_client_initialization_and_country_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AdzunaClient validates credentials and Settings enforces supported country codes."""
    with pytest.raises(ValueError):
        AdzunaClient(app_id="", app_key="secret")

    with pytest.raises(ValueError):
        AdzunaClient(app_id="id", app_key="   ")

    monkeypatch.setenv("ADZUNA_COUNTRY", "uk")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("ADZUNA_COUNTRY", "DE")
    settings = Settings(_env_file=None)
    assert settings.adzuna_country == "de"


def test_missing_adzuna_credentials_raise_config_error_and_redact_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing Adzuna keys raise ConfigurationError and secrets never appear in logs/summaries."""
    monkeypatch.setenv("ADZUNA_APP_ID", "my-secret-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "my-secret-key")
    settings = Settings(_env_file=None)
    assert "my-secret-key" not in repr(settings)
    assert "my-secret-key" not in str(settings.safe_summary())
    assert "my-secret-id" not in str(settings.safe_summary())

    monkeypatch.setenv("ADZUNA_APP_ID", "your_adzuna_app_id_here")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    missing = Settings(_env_file=None)
    assert missing.has_adzuna_credentials() is False
    with pytest.raises(ConfigurationError):
        missing.require_adzuna_credentials()


def test_adzuna_client_endpoint_country_and_query_params() -> None:
    """Client requests the official Adzuna URL path and maps supported parameters accurately."""
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json={"count": 1, "results": [_sample_raw_job()]})

    client = AdzunaClient(
        app_id="id-123",
        app_key="key-456",
        country="de",
        results_per_page=15,
        max_pages=2,
        transport=httpx.MockTransport(handler),
    )

    result = client.search_jobs(
        role="Backend Python Engineer",
        location="Berlin",
        employment_type="Full-time",
        salary_min=60000,
        sort_by="salary",
    )

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.url.scheme == "https"
    assert req.url.host == "api.adzuna.com"
    assert req.url.path == "/v1/api/jobs/de/search/1"
    assert req.url.params["app_id"] == "id-123"
    assert req.url.params["app_key"] == "key-456"
    assert req.url.params["what"] == "Backend Python Engineer"
    assert req.url.params["where"] == "Berlin"
    assert req.url.params["results_per_page"] == "15"
    assert req.url.params["full_time"] == "1"
    assert req.url.params["salary_min"] == "60000"
    assert req.url.params["sort_by"] == "salary"
    assert result.pages_fetched == 1
    assert len(result.raw_results) == 1


def test_unsupported_employment_type_is_not_guessed() -> None:
    """Unsupported employment_type strings are omitted instead of guessing Adzuna flags."""
    client = AdzunaClient(app_id="id", app_key="key")
    params = client.build_query_params(
        role="Data Scientist",
        location="London",
        employment_type="Internship",
    )
    assert not any(k in params for k in ("full_time", "part_time", "permanent", "contract"))


def test_adzuna_empty_results_and_missing_optional_fields() -> None:
    """Empty results return cleanly and missing optional fields stay None without fabrication."""
    empty_client = AdzunaClient(
        app_id="id",
        app_key="key",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"count": 0, "results": []})
        ),
    )
    empty_res = empty_client.search_jobs(role="Rust Engineer", location="Bristol")
    assert empty_res.raw_results == []
    assert empty_res.pages_fetched == 1
    assert empty_res.total_available == 0
    assert empty_res.partial_results is False

    minimal_raw = {"id": 999, "title": "Platform Engineer"}
    posting = normalize_adzuna_record(minimal_raw)
    assert posting is not None
    assert posting.provider_job_id == "999"
    assert posting.title == "Platform Engineer"
    assert posting.company is None
    assert posting.location is None
    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.salary_currency is None
    assert posting.redirect_url is None


@pytest.mark.parametrize(
    ("status_code", "expected_exc", "expected_calls"),
    [
        (400, AdzunaBadRequestError, 1),
        (401, AdzunaAuthError, 1),
        (403, AdzunaAuthError, 1),
        (429, AdzunaRateLimitError, 2),
        (503, AdzunaServerError, 2),
    ],
)
def test_adzuna_http_errors_and_retry_policy(
    status_code: int,
    expected_exc: type[Exception],
    expected_calls: int,
) -> None:
    """400/401/403 do not retry; 429/5xx retry up to max_retries then raise cleanly."""
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, json={"error": "failed"})

    client = AdzunaClient(
        app_id="secret-id",
        app_key="secret-key",
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(expected_exc) as exc_info:
        client.search_jobs(role="Python Engineer", location="London")

    assert calls == expected_calls
    assert "secret-id" not in str(exc_info.value)
    assert "secret-key" not in str(exc_info.value)


@pytest.mark.parametrize(
    "payload_response",
    [
        httpx.Response(200, content=b"not-valid-json"),
        httpx.Response(200, json=["unexpected-list"]),
        httpx.Response(200, json={"count": 10, "results": "not-a-list"}),
    ],
)
def test_adzuna_malformed_json_and_schema_raise_response_error(
    payload_response: httpx.Response,
) -> None:
    """Invalid JSON or unexpected response shape raises AdzunaResponseError without retrying."""
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return payload_response

    client = AdzunaClient(
        app_id="id",
        app_key="key",
        max_retries=2,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(AdzunaResponseError):
        client.search_jobs(role="Python Engineer", location="London")
    assert calls == 1


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda req: httpx.ReadTimeout(
            "Timed out requesting https://api.adzuna.com/v1/api/jobs/gb/search/1?app_id=secret-id&app_key=secret-key",
            request=req,
        ),
        lambda req: httpx.ConnectError(
            "Connection refused with app_key=secret-key",
            request=req,
        ),
    ],
)
def test_adzuna_timeouts_and_connection_failures_redact_credentials(
    exc_factory: Any,
) -> None:
    """Timeouts and connection errors raise AdzunaNetworkError with credentials redacted."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_factory(request)

    client = AdzunaClient(
        app_id="secret-id",
        app_key="secret-key",
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(AdzunaNetworkError) as exc_info:
        client.search_jobs(role="Python Engineer", location="London")

    msg = str(exc_info.value)
    assert "secret-id" not in msg
    assert "secret-key" not in msg


def test_adzuna_pagination_max_pages_and_empty_page_stop() -> None:
    """Pagination respects max_pages and stops early when an empty page is returned."""
    pages_requested: list[str] = []

    def handler_max_pages(request: httpx.Request) -> httpx.Response:
        pages_requested.append(request.url.path)
        page_num = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(
            200,
            json={"count": 100, "results": [_sample_raw_job(job_id=f"job-{page_num}")]},
        )

    client_max = AdzunaClient(
        app_id="id",
        app_key="key",
        max_pages=2,
        results_per_page=1,
        transport=httpx.MockTransport(handler_max_pages),
    )
    res_max = client_max.search_jobs(role="Python", location="London")
    assert pages_requested == ["/v1/api/jobs/gb/search/1", "/v1/api/jobs/gb/search/2"]
    assert res_max.pages_fetched == 2
    assert len(res_max.raw_results) == 2

    def handler_empty_page_2(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/1"):
            return httpx.Response(200, json={"count": 10, "results": [_sample_raw_job(job_id="1")]})
        return httpx.Response(200, json={"count": 10, "results": []})

    client_empty = AdzunaClient(
        app_id="id",
        app_key="key",
        max_pages=5,
        transport=httpx.MockTransport(handler_empty_page_2),
    )
    res_empty = client_empty.search_jobs(role="Python", location="London")
    assert res_empty.pages_fetched == 2
    assert len(res_empty.raw_results) == 1
    assert res_empty.partial_results is False


def test_adzuna_partial_results_after_later_page_failure() -> None:
    """A failure on page 2 preserves page 1 results and marks partial_results=True."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/1"):
            return httpx.Response(
                200,
                json={"count": 40, "results": [_sample_raw_job(job_id="page1-job")]},
            )
        return httpx.Response(500, json={"error": "upstream error"})

    client = AdzunaClient(
        app_id="id",
        app_key="key",
        max_pages=3,
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )
    res = client.search_jobs(role="Python", location="London")
    assert res.partial_results is True
    assert res.pages_fetched == 1
    assert len(res.raw_results) == 1
    assert res.raw_results[0]["id"] == "page1-job"
    assert len(res.errors) == 1


def test_job_posting_schema_and_salary_validation() -> None:
    """JobPosting enforces required fields, valid URLs, and non-inverted non-negative salaries."""
    valid = JobPosting(
        provider_job_id="123",
        title="Backend Engineer",
        redirect_url="https://example.com/job/123",
        salary_min=50000,
        salary_max=80000,
    )
    assert valid.salary_min == 50000

    with pytest.raises(ValidationError):
        JobPosting(provider_job_id="123", title="   ")

    with pytest.raises(ValidationError):
        JobPosting(provider_job_id="123", title="Engineer", salary_min=-100)

    with pytest.raises(ValidationError):
        JobPosting(provider_job_id="123", title="Engineer", salary_min=90000, salary_max=70000)

    with pytest.raises(ValidationError):
        JobPosting(provider_job_id="123", title="Engineer", redirect_url="not-a-url")


def test_normalization_strips_html_and_handles_missing_nested_fields() -> None:
    """Normalizer strips HTML, handles missing/malformed company & location, and clears bad salaries."""
    assert strip_html("<p>Hello <b>World</b> &amp; team!</p>") == "Hello World & team!"

    raw = {
        "id": "555",
        "title": "  <i>ML</i> Engineer  ",
        "company": "not-a-dict",
        "location": {},
        "description": "<div>Work on <ul><li>Python</li><li>NLP</li></ul></div>",
        "salary_min": 120000,
        "salary_max": 90000,  # Inverted in raw API -> cleared rather than invented/crashing
        "salary_is_predicted": "1",
        "created": "2026-12-02T08:15:30+02:00",
    }
    posting = normalize_adzuna_record(raw)
    assert posting is not None
    assert posting.title == "ML Engineer"
    assert posting.company is None
    assert posting.location is None
    assert posting.description == "Work on Python NLP"
    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.salary_is_predicted is True
    assert posting.created_at == "2026-12-02T06:15:30Z"


def test_deduplication_primary_id_fallback_key_and_distinct_same_title() -> None:
    """Deduplicator deduplicates by ID and fallback key while keeping distinct same-title jobs."""
    p1 = normalize_adzuna_record(_sample_raw_job(job_id="1", title="Python Engineer", company="Alpha"))
    p1_dup = normalize_adzuna_record(_sample_raw_job(job_id="1", title="Python Engineer", company="Alpha Ltd"))
    p2_same_title = normalize_adzuna_record(_sample_raw_job(job_id="2", title="Python Engineer", company="Beta"))
    assert p1 and p1_dup and p2_same_title

    unique, raw_cnt, uniq_cnt = deduplicate_job_postings([p1, p1_dup, p2_same_title])
    assert raw_cnt == 3
    assert uniq_cnt == 2
    assert [p.provider_job_id for p in unique] == ["1", "2"]

    # Fallback key when provider_job_id is missing on dict records:
    d1 = {
        "title": "  Data Engineer ",
        "company": "Corp A",
        "location": "London",
        "created_at": "2026-12-01",
    }
    d1_dup = {
        "title": "data engineer",
        "company": "corp a",
        "location": "london",
        "created_at": "2026-12-01",
    }
    d2_diff_company = {
        "title": "Data Engineer",
        "company": "Corp B",
        "location": "London",
        "created_at": "2026-12-01",
    }
    uniq_dicts, raw_d, uniq_d = deduplicate_job_postings([d1, d1_dup, d2_diff_company])
    assert raw_d == 3
    assert uniq_d == 2
    assert len(uniq_dicts) == 2


def test_langchain_tool_invocation_returns_structured_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LangChain @tool validates arguments and returns normalized deduplicated results + metadata."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/1"):
            return httpx.Response(
                200,
                json={
                    "count": 3,
                    "results": [
                        _sample_raw_job(job_id="10", title="Python Dev"),
                        _sample_raw_job(job_id="11", title="Backend Dev"),
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "count": 3,
                "results": [
                    _sample_raw_job(job_id="11", title="Backend Dev Duplicate"),
                    _sample_raw_job(job_id="12", title="Python Dev"),
                ],
            },
        )

    settings = Settings(_env_file=None)
    client = AdzunaClient.from_settings(settings, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(job_search, "_create_adzuna_client", lambda _s: client)

    output = search_adzuna_jobs.invoke(
        {"role": "Python Developer", "location": "London", "employment_type": "Permanent"}
    )

    assert output["ok"] is True
    assert output["metadata"]["pages_fetched"] == 2
    assert output["metadata"]["raw_result_count"] == 4
    assert output["metadata"]["unique_result_count"] == 3
    assert output["metadata"]["total_available"] == 3
    assert output["metadata"]["partial_results"] is False
    assert [p["provider_job_id"] for p in output["postings"]] == ["10", "11", "12"]


def test_graph_hitl_resume_followed_by_adzuna_retrieval_and_deduplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end graph pauses for HITL, resumes, fetches paginated Adzuna jobs, normalizes, and deduplicates."""
    gemini_stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role=None,
            location="London",
            is_ambiguous=True,
            clarification_question="Which role in London would you like to search?",
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: gemini_stub)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/1"):
            return httpx.Response(
                200,
                json={
                    "count": 2,
                    "results": [
                        _sample_raw_job(job_id="A1", title="<b>Python</b> Backend Dev"),
                        _sample_raw_job(job_id="A1", title="<b>Python</b> Backend Dev Duplicate"),
                    ],
                },
            )
        return httpx.Response(200, json={"count": 2, "results": []})

    settings = Settings(_env_file=None)
    client = AdzunaClient.from_settings(settings, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(job_search, "_create_adzuna_client", lambda _s: client)

    thread_id, paused = start_workflow(user_query="Find jobs in London")
    assert is_interrupted(paused)

    completed = resume_workflow(thread_id, "Python Backend Developer")
    assert not is_interrupted(completed)
    assert completed["workflow_status"] == "completed"
    assert completed["search_params"] == {
        "role": "Python Backend Developer",
        "location": "London",
    }
    assert completed["search_metadata"]["unique_result_count"] == 1
    assert completed["search_metadata"]["raw_result_count"] >= 2
    assert len(completed["job_postings"]) == 1
    assert completed["job_postings"][0]["title"] == "Python Backend Dev"
    assert completed["final_report"] is not None
    assert completed["final_report"]["job_count"] == 1


def test_graph_fails_safely_when_adzuna_credentials_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing Adzuna credentials fail clearly without fabricating job postings."""
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    get_settings.cache_clear()

    gemini_stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role="Data Engineer",
            location="Manchester",
            is_ambiguous=False,
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: gemini_stub)

    _tid, result = start_workflow(user_query="Find Data Engineer jobs in Manchester")
    assert result["workflow_status"] == "failed"
    assert result["job_postings"] == []
    assert any("Adzuna credentials are missing" in err for err in result["errors"])


def test_run_main_displays_concise_job_summary_without_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run.main() prints unique counts and concise posting summaries without long descriptions or keys."""
    monkeypatch.setenv("ADZUNA_APP_ID", "super-secret-adzuna-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "super-secret-adzuna-key")
    get_settings.cache_clear()

    gemini_stub = _StubAnalyzer(
        response=RequestExtractionResult(
            role="Python Developer",
            location="London",
            is_ambiguous=False,
        )
    )
    monkeypatch.setattr(nodes, "_build_request_analyzer", lambda _settings: gemini_stub)

    long_description = "VERY_LONG_DESCRIPTION_WORD " * 50
    client = AdzunaClient.from_settings(
        Settings(_env_file=None),
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "count": 1,
                    "results": [
                        _sample_raw_job(
                            job_id="777",
                            title="Senior Python Engineer",
                            company="FinTech Co",
                            location="London",
                            description=long_description,
                            redirect_url="https://www.adzuna.co.uk/jobs/details/777",
                        )
                    ],
                },
            )
        ),
    )
    monkeypatch.setattr(job_search, "_create_adzuna_client", lambda _s: client)

    exit_code = run.main("Find Python Developer jobs in London", output_dir=tmp_path)
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "super-secret-adzuna-id" not in out
    assert "super-secret-adzuna-key" not in out
    assert "VERY_LONG_DESCRIPTION_WORD" not in out
    assert "Retrieved Job Postings (1 unique)" in out
    assert "Senior Python Engineer — FinTech Co (London)" in out
    assert "https://www.adzuna.co.uk/jobs/details/777" in out


def test_dynamic_geo_country_resolution_covers_major_markets() -> None:
    """resolve_adzuna_country maps cities, states, and countries across Adzuna markets."""
    from app.core.geo import resolve_adzuna_country

    assert resolve_adzuna_country("Bangalore") == ("in", False)
    assert resolve_adzuna_country("Noida, India") == ("in", False)
    assert resolve_adzuna_country("Austin, Texas") == ("us", False)
    assert resolve_adzuna_country("Texas") == ("us", False)
    assert resolve_adzuna_country("Berlin, Germany") == ("de", False)
    assert resolve_adzuna_country("London, UK") == ("gb", False)
    assert resolve_adzuna_country("Toronto, Canada") == ("ca", False)
    assert resolve_adzuna_country("Sydney") == ("au", False)
    assert resolve_adzuna_country("Remote", fallback="us") == ("us", True)


def test_adzuna_client_passes_max_days_old_and_retries_429_with_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AdzunaClient sends max_days_old and sleeps with Retry-After / exponential backoff on HTTP 429."""
    from app.tools import adzuna_client as ac_mod

    slept: list[float] = []
    monkeypatch.setattr(ac_mod.time, "sleep", lambda sec: slept.append(sec))

    calls = {"n": 0}
    captured_params: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        captured_params.update(dict(request.url.params))
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": "rate limit"})
        return httpx.Response(200, json={"count": 1, "results": [_sample_raw_job(job_id="rl-1")]})

    client = AdzunaClient(
        app_id="id",
        app_key="key",
        country="us",
        max_pages=1,
        max_retries=1,
        retry_backoff_seconds=0.5,
        transport=httpx.MockTransport(handler),
    )
    res = client.search_jobs(role="Software Engineer", location="Austin, Texas", max_days_old=30)

    assert calls["n"] == 2
    assert captured_params.get("max_days_old") == "30"
    assert slept == [1.5]
    assert len(res.raw_results) == 1
