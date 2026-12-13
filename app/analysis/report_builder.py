"""Assemble and validate the complete TalentMarketReport brief."""

from datetime import datetime, timezone
from typing import Any, Optional, Sequence, Union

from app.analysis.demand_analyzer import analyze_demand
from app.analysis.employer_analyzer import analyze_employers
from app.analysis.insights_generator import generate_market_insights
from app.analysis.salary_analyzer import analyze_salaries
from app.analysis.skills_analyzer import analyze_skills, merge_batched_skill_extractions
from app.core.config import Settings
from app.schemas.job import JobPosting
from app.schemas.report import (
    BatchExtractionOutput,
    ClarificationQA,
    DataQualityReport,
    EmployerAnalysis,
    HiringDemandAnalysis,
    RunNotes,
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
    broadening_history: list[str],
    min_threshold: int = 10,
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
        if data_quality.unique_postings < min_threshold:
            limitations.append(
                f"Below target sample size ({data_quality.unique_postings} unique postings vs threshold {min_threshold}); metrics are directional only."
            )
        if broadening_history:
            limitations.append(
                f"Search criteria were broadened ({len(broadening_history)} retry round(s)) to improve posting volume."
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
    search_plan: Optional[dict[str, Any]] = None,
    batch_extractions: Optional[Sequence[Union[BatchExtractionOutput, dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """Run deterministic & batched-LLM analyzers once and return serialized bundle."""
    unique_postings, _, _ = deduplicate_job_postings(postings)
    metadata = dict(search_metadata or {})
    params = dict(search_params or {})
    plan = dict(search_plan or {})

    deduplicated_count = len(unique_postings)
    if batch_extractions:
        skills_analysis, analyzed_pool = merge_batched_skill_extractions(
            unique_postings,
            batch_extractions,
        )
    else:
        skills_analysis = analyze_skills(unique_postings)
        analyzed_pool = list(unique_postings)

    unique_count = len(analyzed_pool)
    filtered_irrelevant_count = max(0, deduplicated_count - unique_count)
    country_code = metadata.get("country") or plan.get("country_code")
    target_currency = params.get("currency") or plan.get("target_currency")

    salary_analysis = analyze_salaries(
        analyzed_pool,
        country_code=country_code,
        target_currency=target_currency,
        normalize_to_annual=True,
    )
    employer_analysis = analyze_employers(analyzed_pool)
    hiring_demand = analyze_demand(
        analyzed_pool,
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
        "search_plan": plan or None,
        "deduplicated_count": deduplicated_count,
        "filtered_irrelevant_count": filtered_irrelevant_count,
        "data_quality": data_quality.model_dump(),
        "salary_analysis": salary_analysis.model_dump(),
        "skills_analysis": skills_analysis.model_dump(),
        "employer_analysis": employer_analysis.model_dump(),
        "hiring_demand": hiring_demand.model_dump(),
    }


def _parse_clarification_qa(history: Optional[Sequence[dict[str, Any]]]) -> list[ClarificationQA]:
    items: list[ClarificationQA] = []
    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        attempt = int(entry.get("attempt") or len(items) + 1)
        raw_q = entry.get("questions")
        questions = (
            [str(q) for q in raw_q if str(q).strip()]
            if isinstance(raw_q, list)
            else ([str(entry["question"])] if entry.get("question") else [])
        )
        answer = str(entry.get("answer") or "")
        items.append(ClarificationQA(attempt=attempt, questions=questions, answer=answer))
    return items


def build_market_report(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    search_params: Optional[dict[str, Any]] = None,
    search_metadata: Optional[dict[str, Any]] = None,
    search_plan: Optional[dict[str, Any]] = None,
    precomputed_analysis: Optional[dict[str, Any]] = None,
    clarification_history: Optional[Sequence[dict[str, Any]]] = None,
    search_retries: int = 0,
    broadening_history: Optional[Sequence[str]] = None,
    tool_calls_log: Optional[Sequence[dict[str, Any]]] = None,
    batches_processed: int = 0,
    recalled_preferences: Optional[dict[str, Any]] = None,
    extra_assumptions: Optional[Sequence[str]] = None,
    settings: Optional[Settings] = None,
    use_llm_insights: Optional[bool] = None,
) -> TalentMarketReport:
    """Assemble and validate a complete TalentMarketReport without duplicating analysis work."""
    analysis = precomputed_analysis or run_market_analysis(
        postings,
        search_params=search_params,
        search_metadata=search_metadata,
        search_plan=search_plan,
    )

    params = dict(search_params or analysis.get("search_params") or {})
    metadata = dict(search_metadata or analysis.get("search_metadata") or {})
    plan = search_plan or analysis.get("search_plan")
    provider = str(metadata.get("provider") or "adzuna")
    role = params.get("role")
    location = params.get("location")

    data_quality = DataQualityReport.model_validate(analysis["data_quality"])
    salary_analysis = SalaryAnalysis.model_validate(analysis["salary_analysis"])
    skills_analysis = SkillsAnalysis.model_validate(analysis["skills_analysis"])
    employer_analysis = EmployerAnalysis.model_validate(analysis["employer_analysis"])
    hiring_demand = HiringDemandAnalysis.model_validate(analysis["hiring_demand"])

    broadening_list = list(broadening_history or [])

    market_summary, outlook, recommendations, market_insights = generate_market_insights(
        role=role,
        location=location,
        data_quality=data_quality,
        salary_analysis=salary_analysis,
        skills_analysis=skills_analysis,
        employer_analysis=employer_analysis,
        hiring_demand=hiring_demand,
        search_retries=search_retries,
        settings=settings,
        use_llm=use_llm_insights,
    )

    min_threshold = (
        int(plan.get("min_postings_threshold", 10))
        if isinstance(plan, dict)
        else (settings.min_postings_threshold if settings is not None else 10)
    )
    limitations = _collect_limitations(
        data_quality=data_quality,
        salary_analysis=salary_analysis,
        provider=provider,
        broadening_history=broadening_list,
        min_threshold=min_threshold,
    )

    assumptions = list(salary_analysis.conversion_assumptions)
    for item in extra_assumptions or []:
        if item and item not in assumptions:
            assumptions.append(item)
    if recalled_preferences:
        assumptions.append(
            f"Recalled saved user preferences from LangGraph Store: {recalled_preferences}."
        )

    deduped_total = max(
        int(metadata.get("unique_result_count") or 0),
        int(analysis.get("deduplicated_count") or 0),
        data_quality.unique_postings,
    )
    analyzed_total = skills_analysis.analyzed_postings or data_quality.unique_postings
    filtered_irrelevant = max(
        int(analysis.get("filtered_irrelevant_count") or 0),
        max(0, deduped_total - data_quality.unique_postings),
    )

    run_notes = RunNotes(
        questions_and_answers=_parse_clarification_qa(clarification_history),
        postings_fetched=data_quality.total_retrieved_postings,
        postings_deduplicated=deduped_total,
        postings_filtered_irrelevant=filtered_irrelevant,
        postings_analyzed=analyzed_total,
        search_retries=search_retries,
        broadening_applied=broadening_list,
        tool_calls_count=len(tool_calls_log or []),
        batches_processed=batches_processed,
        assumptions=assumptions,
        recalled_preferences=dict(recalled_preferences or {}),
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return TalentMarketReport(
        report_generated_at=generated_at,
        role=role,
        location=location,
        search_parameters=params,
        search_plan=plan,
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
        recommendations=recommendations,
        outlook=outlook,
        hiring_outlook=f"{outlook.rating}: {outlook.reason}",
        run_notes=run_notes,
        data_limitations=limitations,
        limitations=limitations,
    )


def get_demo_fixture_postings() -> list[dict[str, Any]]:
    """Return clearly labelled sample job postings for offline demonstrations."""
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
