"""Deterministic Stage 5 tests for market analyzers, insights, report builder, and exports."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from app.agent import nodes
from app.agent.graph import graph
from app.agent.session import build_thread_config, generate_thread_id, is_interrupted, resume_workflow, start_workflow
from app.agent.state import create_initial_state
from app.analysis import insights_generator
from app.analysis.demand_analyzer import analyze_demand
from app.analysis.employer_analyzer import analyze_employers
from app.analysis.insights_generator import (
    _GeneratedInsightsOutput,
    _LLMInsightItem,
    generate_market_insights,
)
from app.analysis.report_builder import build_market_report
from app.analysis.report_exporter import (
    export_report_json,
    export_report_markdown,
    save_report_files,
)
from app.analysis.salary_analyzer import analyze_salaries
from app.analysis.skills_analyzer import analyze_skills
from app.core.config import Settings, get_settings
from app.schemas.job import JobPosting
from app.schemas.report import TalentMarketReport
from app.schemas.request import RequestExtractionResult
from app.tools import job_search
from app.tools.adzuna_client import AdzunaClient


def _posting(
    job_id: str,
    title: str = "Senior Python Developer",
    company: str | None = "Acme Corp",
    location: str | None = "London, UK",
    description: str | None = "Build APIs using Python, FastAPI, Docker, and AWS. Per annum.",
    salary_min: float | None = 70000.0,
    salary_max: float | None = 90000.0,
    salary_currency: str | None = "GBP",
    salary_is_predicted: bool | None = False,
    contract_type: str | None = "permanent",
    contract_time: str | None = "full_time",
    category: str | None = "IT Jobs",
) -> JobPosting:
    return JobPosting(
        provider="adzuna",
        provider_job_id=job_id,
        title=title,
        company=company,
        location=location,
        description=description,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=salary_currency,
        salary_is_predicted=salary_is_predicted,
        contract_type=contract_type,
        contract_time=contract_time,
        category=category,
    )


@pytest.fixture(autouse=True)
def _isolate_stage5_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep all Stage 5 tests isolated and offline."""
    get_settings.cache_clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "mock-google-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "mock-adzuna-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "mock-adzuna-key")
    monkeypatch.setenv("ADZUNA_RETRY_BACKOFF_SECONDS", "0.0")
    monkeypatch.setenv("ENABLE_LLM_INSIGHTS", "false")
    monkeypatch.setenv("ENABLE_LLM_TOOL_CALLING", "false")
    monkeypatch.setenv("ENABLE_LLM_BATCH_ANALYSIS", "false")
    yield
    get_settings.cache_clear()


# -------------------- SALARY TESTS --------------------


def test_salary_analyzer_computes_min_max_mean_median_and_excludes_missing() -> None:
    """Computes exact stats from comparable postings and never treats missing salary as 0."""
    postings = [
        _posting("1", salary_min=60000, salary_max=80000),  # midpoint 70000
        _posting("2", salary_min=80000, salary_max=100000),  # midpoint 90000
        _posting("3", salary_min=90000, salary_max=110000),  # midpoint 100000
        _posting("4", salary_min=None, salary_max=None),  # missing
    ]

    result = analyze_salaries(postings, normalize_to_annual=False)
    assert result.total_postings == 4
    assert result.postings_with_salary == 3
    assert result.excluded_count == 1
    assert result.exclusion_reasons["missing_salary"] == 1
    assert result.has_sufficient_data is True

    primary = result.primary_statistics
    assert primary.status == "available"
    assert primary.currency == "GBP"
    assert primary.salary_period == "annual"
    assert primary.sample_size == 3
    assert primary.min_salary == 60000.0
    assert primary.max_salary == 110000.0
    assert primary.median_salary == 90000.0
    assert primary.mean_salary == 86666.67


def test_salary_analyzer_rejects_negative_zero_and_inverted_dict_salaries() -> None:
    """Negative, zero-placeholder, and inverted raw salary records are handled safely."""
    records = [
        {"provider_job_id": "1", "title": "Dev", "salary_min": -5000, "salary_max": 50000},
        {"provider_job_id": "2", "title": "Dev", "salary_min": 90000, "salary_max": 70000},
        {"provider_job_id": "3", "title": "Dev", "salary_min": 0, "salary_max": 0},
    ]
    result = analyze_salaries(records)
    assert result.postings_with_salary == 0
    assert result.excluded_count == 3
    assert result.exclusion_reasons["negative_salary"] == 1
    assert result.exclusion_reasons["inverted_salary_range"] == 1
    assert result.exclusion_reasons["zero_salary_placeholder"] == 1
    assert result.has_sufficient_data is False

    # Zero lower bound with positive upper bound ignores 0 placeholder instead of reporting min=0
    mixed = [
        {"provider_job_id": "4", "title": "Dev", "salary_min": 0, "salary_max": 800000},
        {"provider_job_id": "5", "title": "Dev", "salary_min": 600000, "salary_max": 1000000},
    ]
    mixed_res = analyze_salaries(mixed)
    assert mixed_res.has_sufficient_data is True
    assert mixed_res.primary_statistics.min_salary == 600000.0
    assert mixed_res.primary_statistics.max_salary == 1000000.0


def test_salary_analyzer_separates_currencies_periods_and_predicted_flags() -> None:
    """Never combines distinct currencies, periods, or predicted vs non-predicted salaries."""
    postings = [
        _posting("1", salary_min=70000, salary_max=90000, salary_currency="GBP", salary_is_predicted=False, description="Annual salary"),
        _posting("2", salary_min=80000, salary_max=100000, salary_currency="GBP", salary_is_predicted=False, description="Per annum"),
        _posting("3", salary_min=110000, salary_max=130000, salary_currency="USD", salary_is_predicted=False, description="Annual salary"),
        _posting("4", salary_min=120000, salary_max=140000, salary_currency="USD", salary_is_predicted=False, description="Per year"),
        _posting("5", salary_min=60, salary_max=80, salary_currency="GBP", salary_is_predicted=False, description="Hourly contract rate per hour"),
        _posting("6", salary_min=75000, salary_max=85000, salary_currency="GBP", salary_is_predicted=True, description="Annual salary"),
        _posting("7", salary_min=85000, salary_max=95000, salary_currency="GBP", salary_is_predicted=True, description="Per annum"),
    ]

    result = analyze_salaries(postings, normalize_to_annual=False)
    assert len(result.cohorts) == 4
    # Primary prefers explicit non-predicted cohort over predicted; both GBP and USD have n=2
    assert result.primary_statistics.is_predicted is False
    assert result.primary_statistics.sample_size == 2
    hourly = [c for c in result.cohorts if c.salary_period == "hourly"]
    assert len(hourly) == 1
    assert hourly[0].status == "insufficient_data"
    assert hourly[0].sample_size == 1


def test_salary_analyzer_reports_insufficient_data_for_single_observation() -> None:
    """Single salary observation returns explicit insufficient_data status."""
    result = analyze_salaries([_posting("1", salary_min=70000, salary_max=80000)])
    assert result.has_sufficient_data is False
    assert result.primary_statistics.status == "insufficient_data"
    assert result.primary_statistics.min_salary is None


# -------------------- SKILLS TESTS --------------------


def test_skills_analyzer_normalizes_synonyms_prevents_false_positives_and_counts_once() -> None:
    """Extracts technical & soft skills once per posting without partial-word false positives."""
    postings = [
        _posting(
            "1",
            title="Python Backend Engineer",
            description=(
                "JavaScript, TypeScript, PostgreSQL, k8s, Amazon Web Services, "
                "Python everywhere (python!), teamwork and strong communication."
            ),
        ),
        _posting(
            "2",
            title="Data Engineer",
            description="SQL and Postgres experience with Docker and GCP.",
        ),
        _posting(
            "3",
            title="Frontend Developer",
            description=None,  # Missing description still uses title safely
        ),
        {
            "provider_job_id": "4",
            "title": "",
            "description": "",
        },
    ]

    result = analyze_skills(postings)
    assert result.analyzed_postings == 3
    assert result.postings_with_descriptions == 2
    assert result.excluded_count == 1

    by_name = {s.skill: s for s in result.top_skills}
    # Java must NOT false-positive on JavaScript
    assert "Java" not in by_name
    assert "JavaScript" in by_name
    assert "TypeScript" in by_name
    # SQL must NOT false-positive on PostgreSQL in posting 1, only matches SQL in posting 2
    assert by_name["SQL"].mention_count == 1
    assert by_name["PostgreSQL"].mention_count == 2  # PostgreSQL + Postgres synonym
    assert by_name["Kubernetes"].mention_count == 1  # k8s synonym
    assert by_name["AWS"].mention_count == 1  # Amazon Web Services synonym
    assert by_name["Python"].mention_count == 1  # counted once despite multiple mentions
    assert by_name["Python"].share_percentage == 33.3
    assert by_name["Communication"].category == "soft"
    assert by_name["Collaboration"].category == "soft"


# -------------------- EMPLOYER TESTS --------------------


def test_employer_analyzer_normalizes_keeps_distinct_similar_names_and_handles_missing() -> None:
    """Normalizes casing/whitespace, deduplicates IDs, excludes missing companies, and avoids merging distinct firms."""
    postings = [
        _posting("1", company="  Acme   Corp "),
        _posting("1", company="Acme Corp"),  # Duplicate ID -> counted only once
        _posting("2", company="acme corp"),  # Same employer normalized
        _posting("3", company="Acme Technologies"),  # Distinct company with similar prefix
        _posting("4", company=None),  # Excluded missing employer
    ]

    result = analyze_employers(postings)
    assert result.total_unique_postings == 4
    assert result.unique_employers == 2
    assert result.postings_with_employer == 3
    assert result.excluded_missing_employer == 1

    assert result.top_employers[0].employer_name == "Acme Corp"
    assert result.top_employers[0].open_roles == 2
    assert result.top_employers[0].share_percentage == 50.0
    assert result.top_employers[1].employer_name == "Acme Technologies"
    assert result.top_employers[1].open_roles == 1
    assert result.top_employers[1].share_percentage == 25.0


# -------------------- DEMAND TESTS --------------------


def test_demand_analyzer_counts_dimensions_and_preserves_partial_metadata() -> None:
    """Summarizes counts accurately without inventing categories or claiming trends."""
    postings = [
        _posting("1", title="Senior Python Engineer", location="London", contract_type="permanent", contract_time="full_time", category="IT Jobs"),
        _posting("2", title="Python Engineer", location="Manchester", contract_type=None, contract_time=None, category=None),
    ]
    emp = analyze_employers(postings)
    demand = analyze_demand(
        postings,
        employer_analysis=emp,
        search_metadata={"total_available": 25, "partial_results": True},
    )

    assert demand.unique_retrieved_postings == 2
    assert demand.reported_total_available == 25
    assert demand.partial_results is True
    assert [b.label for b in demand.by_location] == ["London", "Manchester"]
    assert [b.label for b in demand.by_experience_level] == ["Senior"]  # Posting 2 omitted, not guessed
    assert "partial retrieval" in demand.demand_outlook.lower()
    assert "do not measure market growth or decline" in demand.demand_outlook.lower()


# -------------------- REPORT BUILDER, EXPORTS & INSIGHTS TESTS --------------------


def test_report_builder_and_exports_match_deterministic_outputs(tmp_path: Path) -> None:
    """Report JSON & Markdown match analyzer counts accurately and save cleanly."""
    postings = [
        _posting("1", company="Alpha Ltd", salary_min=70000, salary_max=90000),
        _posting("2", company="Alpha Ltd", salary_min=80000, salary_max=100000),
        _posting("3", company="Beta Ltd", salary_min=None, salary_max=None),
    ]
    report = build_market_report(
        postings,
        search_params={"role": "Python Developer", "location": "London"},
        search_metadata={
            "provider": "adzuna",
            "total_available": 10,
            "raw_result_count": 4,
            "unique_result_count": 3,
            "partial_results": True,
        },
        use_llm_insights=False,
    )

    assert report.job_count == 3
    assert report.data_quality.total_retrieved_postings == 4
    assert report.data_quality.postings_with_salary == 2
    assert report.data_quality.partial_results is True
    assert report.salary_statistics.mean_salary == 85000.0
    assert report.top_employers[0].employer_name == "Alpha Ltd"
    assert report.top_employers[0].open_roles == 2

    json_str = export_report_json(report)
    parsed_json = json.loads(json_str)
    assert parsed_json["job_count"] == 3
    assert parsed_json["salary_statistics"]["mean_salary"] == 85000.0

    md_str = export_report_markdown(report)
    assert "## 1. Executive Summary" in md_str
    assert "## 4. Salary Analysis" in md_str
    assert "## 9. Run Notes" in md_str
    assert "### Limitations" in md_str
    assert "Alpha Ltd" in md_str
    assert "Partial retrieval" in md_str

    json_path, md_path = save_report_files(report, output_dir=tmp_path, prefix="test_report")
    assert json_path.exists()
    assert md_path.exists()
    assert json_path.read_text(encoding="utf-8") == json_str


def test_report_builder_empty_dataset_never_fabricates_metrics() -> None:
    """Empty job list produces a valid insufficient-data report with zero fabricated stats."""
    report = build_market_report(
        [],
        search_params={"role": "Rust Engineer", "location": "London"},
        search_metadata={"provider": "adzuna", "raw_result_count": 0, "unique_result_count": 0},
        use_llm_insights=False,
    )

    assert report.job_count == 0
    assert report.salary_statistics.status == "insufficient_data"
    assert report.salary_statistics.min_salary is None
    assert report.top_skills == []
    assert report.top_employers == []
    assert "No unique job postings" in report.market_summary


def test_insights_generator_falls_back_when_gemini_ungrounded_or_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejects ungrounded Gemini numbers or API errors and falls back deterministically."""
    monkeypatch.setenv("ENABLE_LLM_INSIGHTS", "true")
    monkeypatch.setenv("GOOGLE_API_KEY", "mock-key")
    get_settings.cache_clear()

    postings = [_posting("1"), _posting("2")]
    salary = analyze_salaries(postings)
    skills = analyze_skills(postings)
    employers = analyze_employers(postings)
    demand = analyze_demand(postings, employer_analysis=employers)
    from app.analysis.report_builder import _build_data_quality

    dq = _build_data_quality(
        unique_count=2,
        search_metadata={},
        salary_analysis=salary,
        skills_analysis=skills,
        employer_analysis=employers,
    )

    # 1. Ungrounded number (999999) rejected -> deterministic fallback
    class _HallucinatingLLM:
        def invoke(self, _messages: Any) -> _GeneratedInsightsOutput:
            return _GeneratedInsightsOutput(
                market_summary="Average salary is 999999.",
                hiring_outlook="Strong.",
                insights=[
                    _LLMInsightItem(
                        title="Fake",
                        insight="Salaries hit 999999.",
                        supporting_evidence=["invented"],
                    )
                ],
            )

    monkeypatch.setattr(insights_generator, "_build_insights_llm", lambda _s: _HallucinatingLLM())
    summary, _outlook, _recs, insights = generate_market_insights(
        role="Python Developer",
        location="London",
        data_quality=dq,
        salary_analysis=salary,
        skills_analysis=skills,
        employer_analysis=employers,
        hiring_demand=demand,
    )
    assert "999999" not in summary
    assert all(item.source == "deterministic" for item in insights)

    # 2. Valid grounded Gemini response succeeds
    class _GroundedLLM:
        def invoke(self, _messages: Any) -> _GeneratedInsightsOutput:
            return _GeneratedInsightsOutput(
                market_summary="Analyzed 2 postings with mean salary 80000.",
                hiring_outlook="Snapshot shows 2 postings.",
                insights=[
                    _LLMInsightItem(
                        title="Compensation",
                        insight="Across 2 postings, salaries range from 70000 to 90000.",
                        supporting_evidence=["salary_sample_size=2"],
                    )
                ],
            )

    monkeypatch.setattr(insights_generator, "_build_insights_llm", lambda _s: _GroundedLLM())
    summary2, _outlook2, _recs2, insights2 = generate_market_insights(
        role="Python Developer",
        location="London",
        data_quality=dq,
        salary_analysis=salary,
        skills_analysis=skills,
        employer_analysis=employers,
        hiring_demand=demand,
    )
    assert "80000" in summary2
    assert insights2[0].source == "gemini_grounded"


# -------------------- STAGE 5 GRAPH INTEGRATION TESTS --------------------


class _StubGeminiExtractor:
    def __init__(self, response: RequestExtractionResult) -> None:
        self._response = response

    def invoke(self, _messages: Any) -> RequestExtractionResult:
        return self._response


def test_stage5_graph_end_to_end_hitl_and_partial_report_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full Stage 1-5 graph resumes HITL, fetches partial Adzuna results, analyzes, and stores TalentMarketReport."""
    monkeypatch.setattr(
        nodes,
        "_build_request_analyzer",
        lambda _s: _StubGeminiExtractor(
            RequestExtractionResult(
                role=None,
                location="London",
                is_ambiguous=True,
                clarification_question="Which role in London?",
            )
        ),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/1"):
            return httpx.Response(
                200,
                json={
                    "count": 10,
                    "results": [
                        {
                            "id": "job-1",
                            "title": "Senior Python Engineer",
                            "company": {"display_name": "FinCo"},
                            "location": {"display_name": "London"},
                            "description": "Python, FastAPI, AWS. Per annum.",
                            "salary_min": 70000,
                            "salary_max": 90000,
                            "salary_currency": "GBP",
                            "salary_is_predicted": "0",
                        },
                        {
                            "id": "job-2",
                            "title": "Python Backend Engineer",
                            "company": {"display_name": "FinCo"},
                            "location": {"display_name": "London"},
                            "description": "Python, Docker, SQL. Per annum.",
                            "salary_min": 80000,
                            "salary_max": 100000,
                            "salary_currency": "GBP",
                            "salary_is_predicted": "0",
                        },
                    ],
                },
            )
        return httpx.Response(500, json={"error": "page 2 failed"})

    settings = Settings(_env_file=None)
    client = AdzunaClient.from_settings(settings, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(job_search, "_create_adzuna_client", lambda _s: client)

    tid, paused = start_workflow(user_query="Find jobs in London")
    assert is_interrupted(paused)

    completed = resume_workflow(tid, "Python Engineer")
    assert not is_interrupted(completed)
    assert completed["workflow_status"] == "completed"
    assert completed["final_report"] is not None

    report = TalentMarketReport.model_validate(completed["final_report"])
    assert report.job_count == 2
    assert report.data_quality.partial_results is True
    assert report.salary_statistics.mean_salary == 85000.0
    assert report.top_employers[0].employer_name == "FinCo"
    assert report.top_employers[0].open_roles == 2
    assert any("Partial retrieval" in lim for lim in report.limitations)


def test_stage5_graph_historical_errors_do_not_block_valid_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Historical errors in reused state do not prevent Stage 5 report generation."""
    monkeypatch.setattr(
        nodes,
        "_build_request_analyzer",
        lambda _s: _StubGeminiExtractor(
            RequestExtractionResult(role="Data Engineer", location="London", is_ambiguous=False)
        ),
    )
    client = AdzunaClient.from_settings(
        Settings(_env_file=None),
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"count": 0, "results": []})
        ),
    )
    monkeypatch.setattr(job_search, "_create_adzuna_client", lambda _s: client)

    state = create_initial_state(user_query="Find Data Engineer jobs in London")
    state["errors"] = ["Historical diagnostic entry"]
    result = graph.invoke(state, config=build_thread_config(generate_thread_id()))

    assert result["workflow_status"] == "completed"
    assert result["final_report"] is not None
    assert result["final_report"]["job_count"] == 0
    assert "Historical diagnostic entry" in result["errors"]


def test_salary_analyzer_computes_p25_p75_disclosure_rate_annualization_and_fx() -> None:
    """Computes middle 50% (P25-P75), pay disclosure %, hourly->annual x2080, country currency, and FX."""
    postings = [
        _posting("1", salary_min=100000, salary_max=120000, salary_currency=None, description="Annual salary"),
        _posting("2", salary_min=120000, salary_max=140000, salary_currency=None, description="Annual salary"),
        _posting("3", salary_min=140000, salary_max=160000, salary_currency=None, description="Annual salary"),
        _posting("4", salary_min=60, salary_max=80, salary_currency=None, description="Hourly rate per hour"),
        _posting("5", salary_min=None, salary_max=None, salary_currency=None, description="No pay listed"),
    ]
    res = analyze_salaries(
        postings,
        country_code="us",
        target_currency="GBP",
        normalize_to_annual=True,
    )
    assert res.pay_disclosure_rate_pct == 80.0
    assert res.primary_statistics.status == "available"
    assert res.primary_statistics.currency == "GBP"
    assert res.primary_statistics.sample_size == 4
    assert res.primary_statistics.p25_salary is not None
    assert res.primary_statistics.p75_salary is not None
    assert res.primary_statistics.p25_salary <= res.primary_statistics.median_salary <= res.primary_statistics.p75_salary
    assert any("2,080" in note or "annual" in note.lower() for note in res.conversion_assumptions)
    assert any("FX" in note or "Converted USD to GBP" in note for note in res.conversion_assumptions)


def test_demand_analyzer_computes_posting_recency_metrics() -> None:
    """Demand analyzer computes 7d/14d/30d posting recency counts and median posting age."""
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    postings = [
        JobPosting(
            provider="adzuna",
            provider_job_id="r1",
            title="Data Analyst",
            company="CoA",
            location="Bangalore",
            created_at=(now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
        JobPosting(
            provider="adzuna",
            provider_job_id="r2",
            title="Data Analyst",
            company="CoB",
            location="Bangalore",
            created_at=(now - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
        JobPosting(
            provider="adzuna",
            provider_job_id="r3",
            title="Data Analyst",
            company="CoC",
            location="Bangalore",
            created_at=(now - timedelta(days=25)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    ]
    demand = analyze_demand(postings, employer_analysis=analyze_employers(postings))
    assert demand.recency.postings_with_dates == 3
    assert demand.recency.posted_last_7_days == 1
    assert demand.recency.posted_last_14_days == 2
    assert demand.recency.posted_last_30_days == 3
    assert demand.recency.median_posting_age_days is not None
    assert 9.0 <= demand.recency.median_posting_age_days <= 11.0


def test_confidence_tags_and_hiring_outlook_enum_classification() -> None:
    """assign_confidence and build_market_report enforce documented thresholds and HiringOutlook enum."""
    from app.analysis.insights_generator import assign_confidence

    level_high, _ = assign_confidence(25, 30)
    level_med, _ = assign_confidence(10, 12)
    level_low, _ = assign_confidence(3, 4)
    level_downgraded, _ = assign_confidence(25, 30, partial_results=True)

    assert level_high == "High"
    assert level_med == "Medium"
    assert level_low == "Low"
    assert level_downgraded == "Medium"

    postings = [
        _posting(str(i), company=f"Employer {i % 5}", salary_min=70000 + i * 1000, salary_max=90000 + i * 1000)
        for i in range(22)
    ]
    report = build_market_report(
        postings,
        search_params={"role": "Python Developer", "location": "London"},
        search_metadata={"provider": "adzuna", "raw_result_count": 22, "unique_result_count": 22},
        use_llm_insights=False,
    )
    assert report.outlook is not None
    assert report.outlook.rating in {"Favourable", "Competitive", "Hard to fill"}
    assert report.recommendations is not None
    assert report.recommendations.suggested_job_title == "Python Developer"
    assert any(i.confidence == "High" for i in report.market_insights)


def test_salary_analyzer_guards_already_annual_adzuna_pay_and_excludes_predicted_from_disclosure() -> None:
    """Never multiplies already-annual pay on JD prose ('daily standups'/'monthly reports'), and excludes predicted pay from disclosure %."""
    postings = [
        _posting(
            "1",
            salary_min=150000,
            salary_max=190000,
            salary_currency=None,
            salary_is_predicted=False,
            description="Lead daily standups, weekly syncs, and monthly architecture reviews.",
        ),
        _posting(
            "2",
            salary_min=160000,
            salary_max=624000,
            salary_currency=None,
            salary_is_predicted=False,
            description="Competitive pay; hourly support shifts covered by ops team.",
        ),
        _posting(
            "3",
            salary_min=65,
            salary_max=75,
            salary_currency=None,
            salary_is_predicted=False,
            description="Contract role paying $65-$75 per hour.",
        ),
        _posting(
            "4",
            salary_min=140000,
            salary_max=170000,
            salary_currency=None,
            salary_is_predicted=True,
            description="Weekly product meetings and daily deployments.",
        ),
        _posting(
            "5",
            salary_min=145000,
            salary_max=175000,
            salary_currency=None,
            salary_is_predicted=True,
            description="Hourly monitoring tools and monthly releases.",
        ),
    ]

    res = analyze_salaries(postings, country_code="us", normalize_to_annual=True)
    # Only 3 of 5 are explicitly disclosed (60.0%); 2 are provider-predicted.
    assert res.explicit_salary_postings == 3
    assert res.predicted_salary_postings == 2
    assert res.pay_disclosure_rate_pct == 60.0
    # Max must stay at 624,000 (NOT 624,000 * 2,080 = 1.29B!)
    assert res.primary_statistics.max_salary == 624000.0
    assert res.primary_statistics.min_salary == 135200.0  # 65 * 2080
    # Predicted cohort must also stay un-inflated
    pred_cohorts = [c for c in res.cohorts if c.is_predicted is True]
    assert len(pred_cohorts) == 1
    assert pred_cohorts[0].max_salary == 175000.0


def test_grounded_insights_accept_structural_window_and_percentile_numbers_and_clean_outlook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Grounded Gemini prose mentioning 'middle 50%' and 'last 14 days' passes; 500-posting senior outlook is not called 'Thin'."""
    from app.analysis.insights_generator import classify_hiring_outlook

    monkeypatch.setenv("ENABLE_LLM_INSIGHTS", "true")
    monkeypatch.setenv("GOOGLE_API_KEY", "mock-key")
    get_settings.cache_clear()

    postings = [
        _posting(
            str(i),
            title="Senior Software Engineer" if i % 2 == 0 else "Software Engineer",
            company=f"Company {i % 10}",
            salary_min=130000,
            salary_max=190000,
            salary_currency="USD",
            salary_is_predicted=False,
        )
        for i in range(30)
    ]
    salary = analyze_salaries(postings, country_code="us")
    skills = analyze_skills(postings)
    employers = analyze_employers(postings)
    demand = analyze_demand(postings, employer_analysis=employers)

    outlook = classify_hiring_outlook(
        hiring_demand=demand,
        employer_analysis=employers,
        salary_analysis=salary,
    )
    assert outlook.rating == "Hard to fill"
    assert "thin" not in outlook.reason.lower()
    assert "senior-skewed" in outlook.reason.lower()

    from app.analysis.report_builder import _build_data_quality

    dq = _build_data_quality(
        unique_count=30,
        search_metadata={},
        salary_analysis=salary,
        skills_analysis=skills,
        employer_analysis=employers,
    )

    class _StructuralNumbersLLM:
        def invoke(self, _messages: Any) -> _GeneratedInsightsOutput:
            return _GeneratedInsightsOutput(
                market_summary="Analyzed 30 postings with median pay 160,000 and middle 50% from 160,000 to 160,000 over the last 14 days.",
                hiring_outlook="High senior share across 10 competing employers makes this role harder to fill.",
                insights=[
                    _LLMInsightItem(
                        title="Compensation",
                        insight="Middle 50% sits between 160,000 and 160,000 across 30 postings.",
                        posting_count=30,
                        supporting_evidence=["n=30"],
                    )
                ],
            )

    monkeypatch.setattr(insights_generator, "_build_insights_llm", lambda _s: _StructuralNumbersLLM())
    summary, _out, _recs, insights = generate_market_insights(
        role="Software Engineer",
        location="Austin, Texas",
        data_quality=dq,
        salary_analysis=salary,
        skills_analysis=skills,
        employer_analysis=employers,
        hiring_demand=demand,
    )
    assert "middle 50%" in summary.lower()
    assert insights[0].source == "gemini_grounded"


def test_markdown_exporter_omits_evidence_na_and_skill_normalizer_capitalizes_lowercase() -> None:
    """Markdown omits 'Evidence: N/A' when empty and canonicalize_skill_label title-cases plain words."""
    from app.analysis.skills_analyzer import canonicalize_skill_label
    from app.schemas.report import MarketInsight

    assert canonicalize_skill_label("automation", {}) == "Automation"
    assert canonicalize_skill_label("dbt", {}) == "dbt"
    assert canonicalize_skill_label("PyTorch", {}) == "PyTorch"

    report = build_market_report(
        [_posting("1"), _posting("2")],
        search_params={"role": "Python Developer", "location": "London"},
        search_metadata={"provider": "adzuna", "raw_result_count": 2, "unique_result_count": 2},
        use_llm_insights=False,
    )
    report.market_insights = [
        MarketInsight(
            title="Test Insight",
            insight="Backed by 2 postings.",
            confidence="Low",
            posting_count=2,
            confidence_reason="Directional only: backed by 2 postings (<5 threshold).",
            supporting_evidence=[],
            source="gemini_grounded",
        )
    ]
    md = export_report_markdown(report)
    assert "Evidence: N/A" not in md
    assert "Directional only: backed by 2 postings" in md
