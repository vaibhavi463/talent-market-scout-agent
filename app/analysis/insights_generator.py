"""Evidence-based market insights generator with Gemini synthesis and deterministic fallback."""

import json
import re
from typing import Any, Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.prompts.market_insights import build_market_insights_messages
from app.schemas.report import (
    DataQualityReport,
    EmployerAnalysis,
    HiringDemandAnalysis,
    MarketInsight,
    SalaryAnalysis,
    SkillsAnalysis,
)

_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
_DISALLOWED_CLAIM_PATTERNS = (
    re.compile(r"\bentire\s+(?:labor|job)\s+market\b", re.IGNORECASE),
    re.compile(r"\bmarket\s+(?:is\s+)?(?:growing|shrinking|declining)\b", re.IGNORECASE),
)


class _LLMInsightItem(BaseModel):
    title: str = Field(..., min_length=1)
    insight: str = Field(..., min_length=1)
    supporting_evidence: list[str] = Field(default_factory=list)


class _GeneratedInsightsOutput(BaseModel):
    market_summary: str = Field(..., min_length=1)
    hiring_outlook: str = Field(..., min_length=1)
    insights: list[_LLMInsightItem] = Field(default_factory=list, min_length=1, max_length=6)


def _build_insights_llm(settings: Settings) -> Any:
    """Build Gemini structured-output runnable for grounded insights synthesis."""
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.require_google_api_key(),
        temperature=settings.gemini_temperature,
        timeout=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )
    return llm.with_structured_output(_GeneratedInsightsOutput)


def generate_deterministic_insights(
    *,
    role: Optional[str],
    location: Optional[str],
    data_quality: DataQualityReport,
    salary_analysis: SalaryAnalysis,
    skills_analysis: SkillsAnalysis,
    employer_analysis: EmployerAnalysis,
    hiring_demand: HiringDemandAnalysis,
) -> tuple[str, str, list[MarketInsight]]:
    """Produce deterministic, fully evidence-backed insights and summaries."""
    role_label = role or "the requested role"
    loc_label = location or "the requested location"
    unique_count = data_quality.unique_postings

    if unique_count == 0:
        summary = (
            f"No unique job postings were retrieved for {role_label} in {loc_label}; "
            "compensation, skills, and employer distributions cannot be calculated."
        )
        outlook = hiring_demand.demand_outlook
        insights = [
            MarketInsight(
                title="Insufficient Dataset Coverage",
                insight=(
                    f"0 unique postings were available for {role_label} in {loc_label}, "
                    "so all quantitative market metrics remain unavailable."
                ),
                supporting_evidence=["unique_postings=0"],
                source="deterministic",
            )
        ]
        return summary, outlook, insights

    insights: list[MarketInsight] = []

    # 1. Sample size & retrieval scope insight
    total_avail = hiring_demand.reported_total_available
    avail_clause = (
        f" out of {total_avail} total listings reported by the provider"
        if total_avail is not None
        else ""
    )
    partial_clause = (
        " Retrieval was partial because a later API page failed."
        if data_quality.partial_results
        else ""
    )
    insights.append(
        MarketInsight(
            title="Retrieved Dataset Scope",
            insight=(
                f"Analyzed {unique_count} unique postings{avail_clause} for "
                f"{role_label} in {loc_label}.{partial_clause}"
            ),
            supporting_evidence=[
                f"unique_postings={unique_count}",
                f"partial_results={data_quality.partial_results}",
            ],
            source="deterministic",
        )
    )

    # 2. Salary insight
    primary_sal = salary_analysis.primary_statistics
    if salary_analysis.has_sufficient_data and primary_sal.status == "available":
        curr = primary_sal.currency or "unspecified currency"
        period = primary_sal.salary_period or "unspecified"
        insights.append(
            MarketInsight(
                title="Observed Compensation Range",
                insight=(
                    f"Across {primary_sal.sample_size} comparable postings ({curr}, "
                    f"{period} period), observed salaries range from "
                    f"{primary_sal.min_salary:,.2f} to {primary_sal.max_salary:,.2f} "
                    f"with a median of {primary_sal.median_salary:,.2f} and mean of "
                    f"{primary_sal.mean_salary:,.2f}."
                ),
                supporting_evidence=[
                    f"salary_sample_size={primary_sal.sample_size}",
                    f"postings_with_salary={salary_analysis.postings_with_salary}/{unique_count}",
                ],
                source="deterministic",
            )
        )
    else:
        insights.append(
            MarketInsight(
                title="Compensation Data Coverage",
                insight=salary_analysis.summary_note,
                supporting_evidence=[
                    f"postings_with_salary={salary_analysis.postings_with_salary}/{unique_count}",
                ],
                source="deterministic",
            )
        )

    # 3. Skills insight
    if skills_analysis.top_skills:
        top_three = ", ".join(
            f"{s.skill} ({s.mention_count}/{skills_analysis.analyzed_postings}, {s.share_percentage}%)"
            for s in skills_analysis.top_skills[:3]
        )
        insights.append(
            MarketInsight(
                title="Most Frequently Mentioned Skills",
                insight=(
                    f"Top skills mentioned in job titles and descriptions across "
                    f"{skills_analysis.analyzed_postings} analyzed postings: {top_three}."
                ),
                supporting_evidence=[
                    f"analyzed_postings={skills_analysis.analyzed_postings}",
                    f"postings_with_descriptions={skills_analysis.postings_with_descriptions}",
                ],
                source="deterministic",
            )
        )

    # 4. Employer insight
    if employer_analysis.top_employers:
        top_emp = ", ".join(
            f"{e.employer_name} ({e.open_roles} postings)"
            for e in employer_analysis.top_employers[:3]
        )
        insights.append(
            MarketInsight(
                title="Employer Activity in Retrieved Dataset",
                insight=(
                    f"Named employers account for {employer_analysis.postings_with_employer} "
                    f"of {unique_count} retrieved postings across "
                    f"{employer_analysis.unique_employers} unique organizations; top "
                    f"counts include {top_emp}."
                ),
                supporting_evidence=[
                    f"unique_employers={employer_analysis.unique_employers}",
                    f"postings_with_employer={employer_analysis.postings_with_employer}/{unique_count}",
                ],
                source="deterministic",
            )
        )

    if unique_count < 5:
        insights.append(
            MarketInsight(
                title="Small Sample Caution",
                insight=(
                    f"Only {unique_count} unique postings were retrieved; findings "
                    "reflect a small snapshot and should not be generalized broadly."
                ),
                supporting_evidence=[f"unique_postings={unique_count}"],
                source="deterministic",
            )
        )

    summary = (
        f"Analyzed {unique_count} unique postings for {role_label} in {loc_label}. "
        f"{salary_analysis.summary_note}"
    )
    if data_quality.partial_results:
        summary += " Note: retrieval was partial due to an upstream pagination failure."

    return summary, hiring_demand.demand_outlook, insights


def _collect_allowed_numbers(payload: dict[str, Any]) -> set[str]:
    """Collect normalized string representations of all deterministic numbers in payload."""
    allowed: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            allowed.add(str(int(obj)) if float(obj).is_integer() else f"{obj:g}")
            allowed.add(f"{obj:.1f}")
            allowed.add(f"{obj:.2f}")
            allowed.add(str(obj))
        elif isinstance(obj, dict):
            for val in obj.values():
                _walk(val)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(payload)
    return allowed


def _is_llm_output_grounded(
    llm_output: _GeneratedInsightsOutput,
    allowed_numbers: set[str],
) -> bool:
    """Reject LLM insights that invent numbers or make disallowed market claims."""
    texts = [llm_output.market_summary, llm_output.hiring_outlook]
    for item in llm_output.insights:
        texts.append(item.insight)

    for text in texts:
        if any(pat.search(text) for pat in _DISALLOWED_CLAIM_PATTERNS):
            return False
        for raw_num in _NUMBER_RE.findall(text):
            normalized_num = raw_num.replace(",", "")
            if normalized_num.endswith(".00"):
                normalized_num_alt = normalized_num[:-3]
            elif normalized_num.endswith(".0"):
                normalized_num_alt = normalized_num[:-2]
            else:
                normalized_num_alt = normalized_num
            if normalized_num not in allowed_numbers and normalized_num_alt not in allowed_numbers:
                return False
    return True


def generate_market_insights(
    *,
    role: Optional[str],
    location: Optional[str],
    data_quality: DataQualityReport,
    salary_analysis: SalaryAnalysis,
    skills_analysis: SkillsAnalysis,
    employer_analysis: EmployerAnalysis,
    hiring_demand: HiringDemandAnalysis,
    settings: Optional[Settings] = None,
    use_llm: Optional[bool] = None,
) -> tuple[str, str, list[MarketInsight]]:
    """Generate grounded market insights, using Gemini when enabled and falling back deterministically."""
    det_summary, det_outlook, det_insights = generate_deterministic_insights(
        role=role,
        location=location,
        data_quality=data_quality,
        salary_analysis=salary_analysis,
        skills_analysis=skills_analysis,
        employer_analysis=employer_analysis,
        hiring_demand=hiring_demand,
    )

    active_settings = settings or get_settings()
    llm_enabled = active_settings.enable_llm_insights if use_llm is None else use_llm

    if (
        not llm_enabled
        or data_quality.unique_postings == 0
        or not active_settings.has_google_api_key()
    ):
        return det_summary, det_outlook, det_insights

    metrics_payload = {
        "role": role,
        "location": location,
        "data_quality": data_quality.model_dump(),
        "salary_analysis": salary_analysis.model_dump(),
        "skills_analysis": {
            "analyzed_postings": skills_analysis.analyzed_postings,
            "postings_with_descriptions": skills_analysis.postings_with_descriptions,
            "top_skills": [s.model_dump() for s in skills_analysis.top_skills[:10]],
        },
        "employer_analysis": employer_analysis.model_dump(),
        "hiring_demand": hiring_demand.model_dump(),
    }
    allowed_numbers = _collect_allowed_numbers(metrics_payload)

    try:
        llm = _build_insights_llm(active_settings)
        raw_out = llm.invoke(build_market_insights_messages(json.dumps(metrics_payload)))
        parsed = (
            raw_out
            if isinstance(raw_out, _GeneratedInsightsOutput)
            else _GeneratedInsightsOutput.model_validate(raw_out)
        )
        if not _is_llm_output_grounded(parsed, allowed_numbers):
            return det_summary, det_outlook, det_insights
    except Exception:  # noqa: BLE001
        return det_summary, det_outlook, det_insights

    grounded_insights = [
        MarketInsight(
            title=item.title,
            insight=item.insight,
            supporting_evidence=item.supporting_evidence,
            source="gemini_grounded",
        )
        for item in parsed.insights
    ]
    return parsed.market_summary, parsed.hiring_outlook, grounded_insights
