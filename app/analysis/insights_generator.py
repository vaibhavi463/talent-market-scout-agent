"""Evidence-based market insights, confidence tagging, recommendations, and outlook synthesis."""

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.llm import create_gemini_chat_model, invoke_structured_with_fallback
from app.prompts.market_insights import build_market_insights_messages
from app.schemas.report import (
    BriefRecommendations,
    ConfidenceLevel,
    DataQualityReport,
    EmployerAnalysis,
    HiringDemandAnalysis,
    HiringOutlook,
    HiringOutlookRating,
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
    posting_count: int = Field(default=0, ge=0)
    supporting_evidence: list[str] = Field(default_factory=list)


class _GeneratedInsightsOutput(BaseModel):
    market_summary: str = Field(..., min_length=1)
    hiring_outlook: str = Field(..., min_length=1)
    insights: list[_LLMInsightItem] = Field(default_factory=list, min_length=1, max_length=6)


def _build_insights_llm(settings: Settings) -> Any:
    """Build Gemini structured-output runnable for grounded brief synthesis."""
    llm = create_gemini_chat_model(settings)
    return llm.with_structured_output(_GeneratedInsightsOutput)


_DEFAULT_BUILD_INSIGHTS_LLM = _build_insights_llm


def assign_confidence(
    posting_count: int,
    total_postings: int,
    *,
    partial_results: bool = False,
    broadened: bool = False,
    predicted_only: bool = False,
) -> tuple[ConfidenceLevel, str]:
    """Deterministically assign High / Medium / Low confidence from explicit sample thresholds."""
    if posting_count < 5 or total_postings == 0:
        return (
            "Low",
            f"Directional only: backed by {posting_count} postings (<5 threshold).",
        )

    coverage = posting_count / max(1, total_postings)
    caveats: list[str] = []
    if coverage < 0.40:
        caveats.append(f"{round(coverage * 100.0, 1)}% coverage (<40%)")
    if partial_results:
        caveats.append("partial API retrieval")
    if broadened:
        caveats.append("search broadening applied")
    if predicted_only:
        caveats.append("provider-predicted salaries")

    if posting_count >= 20 and not caveats:
        return (
            "High",
            f"Backed by {posting_count} postings ({round(coverage * 100.0, 1)}% coverage) from complete retrieval.",
        )

    reason_detail = "; ".join(caveats) if caveats else "5-19 posting sample size"
    return (
        "Medium",
        f"Backed by {posting_count} postings with caveat ({reason_detail}).",
    )


def classify_hiring_outlook(
    *,
    hiring_demand: HiringDemandAnalysis,
    employer_analysis: EmployerAnalysis,
    salary_analysis: SalaryAnalysis,
    search_retries: int = 0,
) -> HiringOutlook:
    """Classify hiring outlook into Favourable / Competitive / Hard to fill with 1-line reason."""
    n = hiring_demand.unique_retrieved_postings
    if n == 0:
        return HiringOutlook(
            rating="Hard to fill",
            reason="Zero matching postings were retrieved in this snapshot, signaling thin visible supply or overly narrow criteria.",
        )

    top_emp_share = (
        employer_analysis.top_employers[0].share_percentage or 0.0
        if employer_analysis.top_employers
        else 0.0
    )
    senior_count = sum(
        b.count
        for b in hiring_demand.by_experience_level
        if b.label in {"Senior", "Lead", "Staff / Principal"}
    )
    senior_share = (senior_count / n) * 100.0
    recency = hiring_demand.recency
    recent_14_pct = (
        (recency.posted_last_14_days / recency.postings_with_dates) * 100.0
        if recency.postings_with_dates > 0
        else 0.0
    )

    rating: HiringOutlookRating
    if n < 10:
        rating = "Hard to fill"
        reason = (
            f"Thin visible supply ({n} unique postings"
            f"{', even after search broadening' if search_retries > 0 else ''}); "
            "expect longer time-to-fill and targeted outbound sourcing."
        )
    elif senior_share >= 40.0 and employer_analysis.unique_employers >= 5:
        rating = "Hard to fill"
        reason = (
            f"Senior-skewed demand ({round(senior_share, 1)}% senior/lead/staff titles across "
            f"{employer_analysis.unique_employers} competing employers in {n} postings); "
            "expect longer time-to-fill or premium pay."
        )
    elif employer_analysis.unique_employers >= 5 and top_emp_share < 40.0 and (
        recent_14_pct >= 30.0 or n >= 20
    ):
        rating = "Competitive"
        reason = (
            f"{n} active postings spread across {employer_analysis.unique_employers} employers "
            f"(explicit pay disclosed on {salary_analysis.pay_disclosure_rate_pct}%), meaning competitive pay and clear skill positioning matter."
        )
    else:
        rating = "Favourable"
        reason = (
            f"{n} retrieved postings across {employer_analysis.unique_employers} employers "
            f"with lower employer fragmentation ({top_emp_share:.1f}% top-employer share)."
        )

    return HiringOutlook(rating=rating, reason=reason)


def build_recommendations(
    *,
    role: Optional[str],
    salary_analysis: SalaryAnalysis,
    skills_analysis: SkillsAnalysis,
) -> BriefRecommendations:
    """Build client-ready recruiting recommendations grounded in analyzed postings."""
    suggested_title = role or "Target Role (confirm specialization)"
    primary = salary_analysis.primary_statistics
    if salary_analysis.has_sufficient_data and primary.status == "available" and primary.p25_salary is not None:
        curr = primary.currency or "Unspecified Currency"
        period = primary.salary_period or "annual"
        salary_band = (
            f"{curr} {primary.p25_salary:,.0f} – {primary.p75_salary:,.0f} / {period} "
            f"(middle 50%, median {primary.median_salary:,.0f}, n={primary.sample_size})"
        )
    else:
        salary_band = (
            "Insufficient disclosed salary observations in retrieved postings — benchmark internally before publishing."
        )

    top_skills = [s.skill for s in skills_analysis.top_skills[:5]]
    skills_phrase = (
        f"Lead the job description with {', '.join(top_skills[:3])}"
        if top_skills
        else "Clarify must-have domain skills directly with the hiring manager"
    )
    rationale = (
        f"{skills_phrase}; recommendations reflect {skills_analysis.analyzed_postings} analyzed postings "
        f"and {salary_analysis.pay_disclosure_rate_pct}% salary disclosure rate."
    )
    return BriefRecommendations(
        suggested_job_title=suggested_title,
        salary_band=salary_band,
        top_skills_to_lead_with=top_skills,
        rationale=rationale,
    )


def generate_deterministic_insights(
    *,
    role: Optional[str],
    location: Optional[str],
    data_quality: DataQualityReport,
    salary_analysis: SalaryAnalysis,
    skills_analysis: SkillsAnalysis,
    employer_analysis: EmployerAnalysis,
    hiring_demand: HiringDemandAnalysis,
    search_retries: int = 0,
) -> tuple[str, HiringOutlook, BriefRecommendations, list[MarketInsight]]:
    """Produce deterministic, confidence-tagged insights, recommendations, and outlook."""
    role_label = role or "the requested role"
    loc_label = location or "the requested location"
    unique_count = data_quality.unique_postings
    broadened = search_retries > 0

    outlook = classify_hiring_outlook(
        hiring_demand=hiring_demand,
        employer_analysis=employer_analysis,
        salary_analysis=salary_analysis,
        search_retries=search_retries,
    )
    recommendations = build_recommendations(
        role=role,
        salary_analysis=salary_analysis,
        skills_analysis=skills_analysis,
    )

    if unique_count == 0:
        summary = (
            f"No unique job postings were retrieved for {role_label} in {loc_label}; "
            "compensation, skills, and employer distributions cannot be calculated."
        )
        insights = [
            MarketInsight(
                title="Insufficient Dataset Coverage",
                insight=(
                    f"0 unique postings were available for {role_label} in {loc_label}, "
                    "so all quantitative market metrics remain unavailable."
                ),
                confidence="Low",
                posting_count=0,
                confidence_reason="No matching job postings retrieved.",
                supporting_evidence=["unique_postings=0"],
                source="deterministic",
            )
        ]
        return summary, outlook, recommendations, insights

    insights: list[MarketInsight] = []

    # 1. Demand & Recency insight
    conf_vol, reason_vol = assign_confidence(
        unique_count,
        unique_count,
        partial_results=data_quality.partial_results,
        broadened=broadened,
    )
    avail_clause = (
        f" out of {hiring_demand.reported_total_available} listings reported by the provider"
        if hiring_demand.reported_total_available is not None
        else ""
    )
    recency_clause = (
        f" {hiring_demand.recency.recency_summary}"
        if hiring_demand.recency.postings_with_dates > 0
        else ""
    )
    insights.append(
        MarketInsight(
            title="Demand Volume & Posting Freshness",
            insight=(
                f"Analyzed {unique_count} unique postings{avail_clause} for "
                f"{role_label} in {loc_label}.{recency_clause}"
            ),
            confidence=conf_vol,
            posting_count=unique_count,
            confidence_reason=reason_vol,
            supporting_evidence=[
                f"unique_postings={unique_count}",
                f"posted_last_14_days={hiring_demand.recency.posted_last_14_days}",
                f"partial_results={data_quality.partial_results}",
            ],
            source="deterministic",
        )
    )

    # 2. Compensation insight
    primary_sal = salary_analysis.primary_statistics
    if salary_analysis.has_sufficient_data and primary_sal.status == "available":
        conf_sal, reason_sal = assign_confidence(
            primary_sal.sample_size,
            unique_count,
            partial_results=data_quality.partial_results,
            broadened=broadened,
            predicted_only=(primary_sal.is_predicted is True),
        )
        curr = primary_sal.currency or "unspecified currency"
        period = primary_sal.salary_period or "annual"
        disclosed_cnt = (
            salary_analysis.explicit_salary_postings
            if (salary_analysis.explicit_salary_postings or salary_analysis.predicted_salary_postings)
            else salary_analysis.postings_with_salary
        )
        pred_suffix = (
            f" ({salary_analysis.predicted_salary_postings} additional postings had provider-estimated pay)"
            if salary_analysis.predicted_salary_postings > 0
            else ""
        )
        insights.append(
            MarketInsight(
                title="Compensation Distribution & Pay Transparency",
                insight=(
                    f"Explicit pay is disclosed on {disclosed_cnt} of {unique_count} "
                    f"postings ({salary_analysis.pay_disclosure_rate_pct}%){pred_suffix}. Across {primary_sal.sample_size} "
                    f"comparable {curr} {period} postings, median pay is {primary_sal.median_salary:,.0f} "
                    f"with middle 50% from {primary_sal.p25_salary:,.0f} to {primary_sal.p75_salary:,.0f} "
                    f"(full range {primary_sal.min_salary:,.0f}–{primary_sal.max_salary:,.0f})."
                ),
                confidence=conf_sal,
                posting_count=primary_sal.sample_size,
                confidence_reason=reason_sal,
                supporting_evidence=[
                    f"salary_sample_size={primary_sal.sample_size}",
                    f"explicit_pay_disclosure_rate={salary_analysis.pay_disclosure_rate_pct}%",
                ],
                source="deterministic",
            )
        )
    else:
        insights.append(
            MarketInsight(
                title="Compensation Data Coverage",
                insight=salary_analysis.summary_note,
                confidence="Low",
                posting_count=salary_analysis.postings_with_salary,
                confidence_reason="Insufficient comparable salary disclosures.",
                supporting_evidence=[
                    f"postings_with_salary={salary_analysis.postings_with_salary}/{unique_count}"
                ],
                source="deterministic",
            )
        )

    # 3. Skills insight
    if skills_analysis.top_skills:
        conf_sk, reason_sk = assign_confidence(
            skills_analysis.analyzed_postings,
            unique_count,
            partial_results=data_quality.partial_results,
            broadened=broadened,
        )
        top_three = ", ".join(
            f"{s.skill} ({s.mention_count}/{skills_analysis.analyzed_postings}, {s.share_percentage}%)"
            for s in skills_analysis.top_skills[:3]
        )
        insights.append(
            MarketInsight(
                title="Most Frequently Mentioned Skills",
                insight=(
                    f"Top skills mentioned in job postings across {skills_analysis.analyzed_postings} "
                    f"analyzed listings: {top_three}."
                ),
                confidence=conf_sk,
                posting_count=skills_analysis.analyzed_postings,
                confidence_reason=reason_sk,
                supporting_evidence=[
                    f"analyzed_postings={skills_analysis.analyzed_postings}",
                    f"extraction_method={skills_analysis.extraction_method}",
                ],
                source="deterministic",
            )
        )

    # 4. Employer insight
    if employer_analysis.top_employers:
        conf_emp, reason_emp = assign_confidence(
            employer_analysis.postings_with_employer,
            unique_count,
            partial_results=data_quality.partial_results,
            broadened=broadened,
        )
        top_emp = ", ".join(
            f"{e.employer_name} ({e.open_roles} postings, {e.share_percentage}%)"
            for e in employer_analysis.top_employers[:3]
        )
        insights.append(
            MarketInsight(
                title="Active Hiring Employers in Retrieved Dataset",
                insight=(
                    f"Named employers cover {employer_analysis.postings_with_employer} of "
                    f"{unique_count} retrieved postings across {employer_analysis.unique_employers} "
                    f"organizations; leading counts include {top_emp}."
                ),
                confidence=conf_emp,
                posting_count=employer_analysis.postings_with_employer,
                confidence_reason=reason_emp,
                supporting_evidence=[
                    f"unique_employers={employer_analysis.unique_employers}",
                    f"postings_with_employer={employer_analysis.postings_with_employer}/{unique_count}",
                ],
                source="deterministic",
            )
        )

    top_skill_names = ", ".join(s.skill for s in skills_analysis.top_skills[:3])
    skills_sentence = (
        f" Leading skills mentioned include {top_skill_names}."
        if top_skill_names
        else ""
    )
    summary = (
        f"Analyzed {unique_count} unique postings across {employer_analysis.unique_employers} "
        f"employers for {role_label} in {loc_label}. "
        f"{salary_analysis.summary_note}{skills_sentence}"
    )
    if data_quality.partial_results:
        summary += " Note: retrieval was partial due to an upstream pagination failure."

    return summary, outlook, recommendations, insights


def _collect_allowed_numbers(payload: dict[str, Any]) -> set[str]:
    """Collect normalized string representations of all deterministic numbers and structural constants."""
    # Structural window/percentile labels ("last 7/14/30 days", "middle 50%", "P25/P75", "100%")
    allowed: set[str] = {"7", "14", "25", "30", "50", "75", "100"}

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            rounded_int = str(int(round(obj)))
            allowed.add(rounded_int)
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
    search_retries: int = 0,
    settings: Optional[Settings] = None,
    use_llm: Optional[bool] = None,
) -> tuple[str, HiringOutlook, BriefRecommendations, list[MarketInsight]]:
    """Generate confidence-tagged insights, outlook, and recommendations with deterministic fallback."""
    det_summary, det_outlook, det_recs, det_insights = generate_deterministic_insights(
        role=role,
        location=location,
        data_quality=data_quality,
        salary_analysis=salary_analysis,
        skills_analysis=skills_analysis,
        employer_analysis=employer_analysis,
        hiring_demand=hiring_demand,
        search_retries=search_retries,
    )

    active_settings = settings or get_settings()
    llm_enabled = active_settings.enable_llm_insights if use_llm is None else use_llm

    if (
        not llm_enabled
        or data_quality.unique_postings == 0
        or not active_settings.has_google_api_key()
    ):
        return det_summary, det_outlook, det_recs, det_insights

    metrics_payload = {
        "role": role,
        "location": location,
        "hiring_outlook_rating": det_outlook.rating,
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
        # Use _build_insights_llm directly when monkeypatched in tests; otherwise use fallback helper.
        if _build_insights_llm is not _DEFAULT_BUILD_INSIGHTS_LLM:
            llm = _build_insights_llm(active_settings)
            raw_out = llm.invoke(build_market_insights_messages(json.dumps(metrics_payload)))
            parsed = (
                raw_out
                if isinstance(raw_out, _GeneratedInsightsOutput)
                else _GeneratedInsightsOutput.model_validate(raw_out)
            )
        else:
            parsed, _model = invoke_structured_with_fallback(
                build_market_insights_messages(json.dumps(metrics_payload)),
                _GeneratedInsightsOutput,
                active_settings,
            )
        if not _is_llm_output_grounded(parsed, allowed_numbers):
            return det_summary, det_outlook, det_recs, det_insights
    except Exception:  # noqa: BLE001
        return det_summary, det_outlook, det_recs, det_insights

    grounded_insights: list[MarketInsight] = []
    for item in parsed.insights:
        count = item.posting_count if item.posting_count > 0 else data_quality.unique_postings
        combined_lower = f"{item.title} {item.insight}".lower()
        is_salary_insight = any(
            kw in combined_lower for kw in ("salary", "compensation", "pay ", "pay,", "pay.")
        )
        predicted_only = False
        if is_salary_insight:
            sal_n = (
                salary_analysis.primary_statistics.sample_size
                if salary_analysis.primary_statistics.sample_size > 0
                else salary_analysis.explicit_salary_postings
            )
            count = min(count, sal_n) if sal_n > 0 else 0
            predicted_only = salary_analysis.primary_statistics.is_predicted is True
        conf, conf_reason = assign_confidence(
            count,
            data_quality.unique_postings,
            partial_results=data_quality.partial_results,
            broadened=search_retries > 0,
            predicted_only=predicted_only,
        )
        grounded_insights.append(
            MarketInsight(
                title=item.title,
                insight=item.insight,
                confidence=conf,
                posting_count=count,
                confidence_reason=conf_reason,
                supporting_evidence=item.supporting_evidence,
                source="gemini_grounded",
            )
        )

    raw_reason = parsed.hiring_outlook.strip()
    outlook_reason = (
        raw_reason
        if len(raw_reason) >= 20
        and raw_reason.lower() not in {"favourable", "favorable", "competitive", "hard to fill"}
        else det_outlook.reason
    )
    grounded_outlook = HiringOutlook(
        rating=det_outlook.rating,
        reason=outlook_reason,
    )
    return parsed.market_summary, grounded_outlook, det_recs, grounded_insights
