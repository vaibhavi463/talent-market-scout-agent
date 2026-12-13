"""Assemble and validate the complete Stage 5 TalentMarketReport."""

from datetime import datetime, timezone
from typing import Any, Optional, Sequence, Union

from app.analysis.demand_analyzer import analyze_demand
from app.analysis.employer_analyzer import analyze_employers
from app.analysis.insights_generator import generate_market_insights
from app.analysis.salary_analyzer import analyze_salaries
from app.analysis.skills_analyzer import analyze_skills
from app.core.config import Settings
from app.schemas.job import JobPosting
from app.schemas.report import (
    DataQualityReport,
    EmployerAnalysis,
    SalaryAnalysis,
    SkillsAnalysis,
    TalentMarketReport,
)
from app.tools.job_normalizer import deduplicate_job_postings


def _build_data_quality(
    *,
    unique_count: int,
    search_metadata: dict[str, Any],
    salary_analysis: SalaryAnalysis,
    skills_analysis: SkillsAnalysis,
    employer_analysis: EmployerAnalysis,
) -> DataQualityReport:
    raw_retrieved = search_metadata.get("raw_result_count")
    total_retrieved = (
        raw_retrieved
        if isinstance(raw_retrieved, int) and raw_retrieved >= unique_count
        else unique_count
    )

    exclusion_reasons: dict[str, dict[str, int]] = {}
    if salary_analysis.exclusion_reasons:
        exclusion_reasons["salary"] = salary_analysis.exclusion_reasons
    if skills_analysis.excluded_count > 0:
        exclusion_reasons["skills"] = {"missing_title_and_description": skills_analysis.excluded_count}
    if employer_analysis.excluded_missing_employer > 0:
        exclusion_reasons["employer"] = {
            "missing_company_name": employer_analysis.excluded_missing_employer
        }

    return DataQualityReport(
        total_retrieved_postings=total_retrieved,
        unique_postings=unique_count,
        postings_with_salary=salary_analysis.postings_with_salary,
        postings_with_descriptions=skills_analysis.postings_with_descriptions,
        postings_with_employer=employer_analysis.postings_with_employer,
        salary_excluded_count=salary_analysis.excluded_count,
        skills_excluded_count=skills_analysis.excluded_count,
        employer_excluded_count=employer_analysis.excluded_missing_employer,
        exclusion_reasons=exclusion_reasons,
        partial_results=bool(search_metadata.get("partial_results", False)),
    )


def _collect_limitations(
    *,
    data_quality: DataQualityReport,
    salary_analysis: SalaryAnalysis,
    provider: str,
) -> list[str]:
    limitations: list[str] = []

    if "demo_fixture" in provider.lower():
        limitations.append(
            "Sample demo fixture dataset only — not live Adzuna API or Gemini results."
        )

    if data_quality.unique_postings == 0:
        limitations.append(
            "Zero job postings were retrieved; market statistics could not be computed."
        )
    else:
        if data_quality.partial_results:
            limitations.append(
                "Partial retrieval: an upstream pagination failure interrupted collection after earlier pages succeeded."
            )
        if data_quality.unique_postings < 5:
            limitations.append(
                f"Small sample size ({data_quality.unique_postings} unique postings); metrics may not generalize."
            )
        if salary_analysis.excluded_count > 0:
            limitations.append(
                f"{salary_analysis.excluded_count} of {data_quality.unique_postings} postings "
                "lacked valid comparable salary data and were excluded from salary statistics."
            )
        if not salary_analysis.has_sufficient_data:
            limitations.append(
                "Insufficient comparable salary observations within a single currency, period, and prediction cohort."
            )
        if data_quality.postings_with_descriptions < data_quality.unique_postings:
            missing_desc = data_quality.unique_postings - data_quality.postings_with_descriptions
            limitations.append(
                f"{missing_desc} postings lacked descriptions; skill counts rely on available titles/snippets."
            )
        if data_quality.employer_excluded_count > 0:
            limitations.append(
                f"{data_quality.employer_excluded_count} postings lacked employer names and were excluded from employer rankings."
            )

    limitations.append(
        f"Data reflects a single {provider} API snapshot (often snippet-only descriptions) rather than the entire labor market."
    )
    return limitations


def run_market_analysis(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    search_params: Optional[dict[str, Any]] = None,
    search_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run all deterministic Stage 5 analyzers and return serialized intermediate outputs."""
    unique_postings, _, unique_count = deduplicate_job_postings(postings)
    metadata = dict(search_metadata or {})
    params = dict(search_params or {})

    salary_analysis = analyze_salaries(unique_postings)
    skills_analysis = analyze_skills(unique_postings)
    employer_analysis = analyze_employers(unique_postings)
    hiring_demand = analyze_demand(
        unique_postings,
        employer_analysis=employer_analysis,
        search_metadata=metadata,
    )
    data_quality = _build_data_quality(
        unique_count=unique_count,
        search_metadata=metadata,
        salary_analysis=salary_analysis,
        skills_analysis=skills_analysis,
        employer_analysis=employer_analysis,
    )

    return {
        "search_params": params,
        "search_metadata": metadata,
        "data_quality": data_quality.model_dump(),
        "salary_analysis": salary_analysis.model_dump(),
        "skills_analysis": skills_analysis.model_dump(),
        "employer_analysis": employer_analysis.model_dump(),
        "hiring_demand": hiring_demand.model_dump(),
    }


def build_market_report(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    search_params: Optional[dict[str, Any]] = None,
    search_metadata: Optional[dict[str, Any]] = None,
    precomputed_analysis: Optional[dict[str, Any]] = None,
    settings: Optional[Settings] = None,
    use_llm_insights: Optional[bool] = None,
) -> TalentMarketReport:
    """Assemble and validate a complete TalentMarketReport from real retrieved postings."""
    analysis = precomputed_analysis or run_market_analysis(
        postings,
        search_params=search_params,
        search_metadata=search_metadata,
    )

    params = dict(search_params or analysis.get("search_params") or {})
    metadata = dict(search_metadata or analysis.get("search_metadata") or {})
    provider = str(metadata.get("provider") or "adzuna")
    role = params.get("role")
    location = params.get("location")

    data_quality = DataQualityReport.model_validate(analysis["data_quality"])
    salary_analysis = SalaryAnalysis.model_validate(analysis["salary_analysis"])
    skills_analysis = SkillsAnalysis.model_validate(analysis["skills_analysis"])
    employer_analysis = EmployerAnalysis.model_validate(analysis["employer_analysis"])
    hiring_demand = analyze_demand(
        deduplicate_job_postings(postings)[0],
        employer_analysis=employer_analysis,
        search_metadata=metadata,
    )

    market_summary, hiring_outlook, market_insights = generate_market_insights(
        role=role,
        location=location,
        data_quality=data_quality,
        salary_analysis=salary_analysis,
        skills_analysis=skills_analysis,
        employer_analysis=employer_analysis,
        hiring_demand=hiring_demand,
        settings=settings,
        use_llm=use_llm_insights,
    )

    limitations = _collect_limitations(
        data_quality=data_quality,
        salary_analysis=salary_analysis,
        provider=provider,
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return TalentMarketReport(
        report_generated_at=generated_at,
        role=role,
        location=location,
        search_parameters=params,
        provider=provider,
        retrieval_metadata=metadata,
        market_summary=market_summary,
        job_count=data_quality.unique_postings,
        data_quality=data_quality,
        salary_statistics=salary_analysis.primary_statistics,
        salary_analysis=salary_analysis,
        top_skills=skills_analysis.top_skills,
        skill_demand=skills_analysis,
        top_employers=employer_analysis.top_employers,
        employer_demand=employer_analysis,
        hiring_demand=hiring_demand,
        market_insights=market_insights,
        hiring_outlook=hiring_outlook,
        data_limitations=limitations,
        limitations=limitations,
    )


def get_demo_fixture_postings() -> list[dict[str, Any]]:
    """Return clearly labelled sample job postings for offline Stage 5/6 demonstrations."""
    return [
        {
            "provider": "adzuna_demo_fixture",
            "provider_job_id": "demo-1",
            "title": "Senior Python Backend Engineer",
            "company": "Demo FinTech Ltd",
            "location": "London, UK",
            "description": "Build FastAPI services on AWS with PostgreSQL, Docker, and Kubernetes. Per annum.",
            "redirect_url": "https://example.com/jobs/demo-1",
            "created_at": "2026-12-01T10:00:00Z",
            "category": "IT Jobs",
            "contract_type": "permanent",
            "contract_time": "full_time",
            "salary_min": 75000.0,
            "salary_max": 95000.0,
            "salary_is_predicted": False,
            "salary_currency": "GBP",
        },
        {
            "provider": "adzuna_demo_fixture",
            "provider_job_id": "demo-2",
            "title": "Python Data Engineer",
            "company": "Demo Analytics Corp",
            "location": "London, UK",
            "description": "SQL, Python, Docker, and AWS data pipelines with strong communication. Annual salary.",
            "redirect_url": "https://example.com/jobs/demo-2",
            "created_at": "2026-12-02T12:00:00Z",
            "category": "IT Jobs",
            "contract_type": "permanent",
            "contract_time": "full_time",
            "salary_min": 65000.0,
            "salary_max": 85000.0,
            "salary_is_predicted": False,
            "salary_currency": "GBP",
        },
        {
            "provider": "adzuna_demo_fixture",
            "provider_job_id": "demo-3",
            "title": "Lead Python AI Engineer",
            "company": "Demo FinTech Ltd",
            "location": "Remote",
            "description": "LangChain, LangGraph, Python, and leadership experience.",
            "redirect_url": "https://example.com/jobs/demo-3",
            "created_at": "2026-12-03T09:00:00Z",
            "category": "IT Jobs",
            "contract_type": "contract",
            "contract_time": "full_time",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": None,
            "salary_currency": None,
        },
    ]


def build_demo_fixture_report(
    settings: Optional[Settings] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], TalentMarketReport]:
    """Build a deterministic demo fixture dataset, metadata, and TalentMarketReport."""
    postings = get_demo_fixture_postings()
    country = settings.adzuna_country if settings is not None else "gb"
    search_params = {"role": "Python Engineer", "location": "London"}
    search_metadata: dict[str, Any] = {
        "provider": "adzuna_demo_fixture",
        "country": country,
        "total_available": len(postings),
        "pages_fetched": 1,
        "raw_result_count": len(postings),
        "unique_result_count": len(postings),
        "partial_results": False,
    }
    report = build_market_report(
        postings,
        search_params=search_params,
        search_metadata=search_metadata,
        settings=settings,
        use_llm_insights=False,
    )
    return postings, search_metadata, report
