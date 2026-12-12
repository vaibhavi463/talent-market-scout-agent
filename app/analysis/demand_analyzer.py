"""Descriptive hiring-demand analysis from retrieved job postings and API metadata."""

from collections import defaultdict
import re
from typing import Any, Optional, Sequence, Union

from app.schemas.job import JobPosting
from app.schemas.report import BreakdownCount, EmployerAnalysis, HiringDemandAnalysis
from app.tools.job_normalizer import deduplicate_job_postings

_SENIORITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Intern", re.compile(r"\b(?:intern|internship)\b", re.IGNORECASE)),
    ("Junior", re.compile(r"\b(?:junior|jr\.?|entry[\s-]+level|graduate)\b", re.IGNORECASE)),
    ("Mid-level", re.compile(r"\b(?:mid[\s-]+level|intermediate)\b", re.IGNORECASE)),
    ("Senior", re.compile(r"\b(?:senior|sr\.?)\b", re.IGNORECASE)),
    ("Lead", re.compile(r"\b(?:tech\s+lead|team\s+lead|lead)\b", re.IGNORECASE)),
    ("Staff / Principal", re.compile(r"\b(?:staff|principal|distinguished)\b", re.IGNORECASE)),
)


def _get_field(record: Union[JobPosting, dict[str, Any]], key: str) -> Any:
    if isinstance(record, JobPosting):
        return getattr(record, key, None)
    return record.get(key)


def _to_breakdowns(counts: dict[str, int], denominator: int, limit: int = 10) -> list[BreakdownCount]:
    if denominator <= 0 or not counts:
        return []
    items = [
        BreakdownCount(
            label=label,
            count=count,
            share_percentage=round((count / denominator) * 100.0, 1),
        )
        for label, count in counts.items()
    ]
    items.sort(key=lambda item: (-item.count, item.label.lower()))
    return items[:limit]


def _extract_explicit_experience_level(title: Any) -> Optional[str]:
    """Extract seniority label only when explicitly stated in the job title."""
    if not isinstance(title, str) or not title.strip():
        return None
    for label, pattern in _SENIORITY_PATTERNS:
        if pattern.search(title):
            return label
    return None


def analyze_demand(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    employer_analysis: EmployerAnalysis,
    search_metadata: Optional[dict[str, Any]] = None,
) -> HiringDemandAnalysis:
    """Summarize descriptive demand distributions without making unverified trend claims."""
    unique_postings, _, unique_count = deduplicate_job_postings(postings)
    metadata = search_metadata or {}

    raw_total = metadata.get("total_available")
    reported_total = raw_total if isinstance(raw_total, int) and raw_total >= 0 else None
    partial_results = bool(metadata.get("partial_results", False))

    if unique_count == 0:
        outlook = "No matching job postings were retrieved in this snapshot; hiring demand cannot be assessed."
        if partial_results:
            outlook += " Retrieval terminated with partial/failed pagination."
        return HiringDemandAnalysis(
            unique_retrieved_postings=0,
            reported_total_available=reported_total,
            partial_results=partial_results,
            demand_outlook=outlook,
        )

    employment_counts: dict[str, int] = defaultdict(int)
    category_counts: dict[str, int] = defaultdict(int)
    location_counts: dict[str, int] = defaultdict(int)
    experience_counts: dict[str, int] = defaultdict(int)

    for record in unique_postings:
        contract_time = _get_field(record, "contract_time")
        contract_type = _get_field(record, "contract_type")
        for val in (contract_time, contract_type):
            if isinstance(val, str) and val.strip():
                label = val.strip().replace("_", " ").title()
                employment_counts[label] += 1

        category = _get_field(record, "category")
        if isinstance(category, str) and category.strip():
            category_counts[category.strip()] += 1

        location = _get_field(record, "location")
        if isinstance(location, str) and location.strip():
            location_counts[location.strip()] += 1

        exp_label = _extract_explicit_experience_level(_get_field(record, "title"))
        if exp_label is not None:
            experience_counts[exp_label] += 1

    by_employer = [
        BreakdownCount(
            label=emp.employer_name,
            count=emp.open_roles,
            share_percentage=(
                emp.share_percentage
                if emp.share_percentage is not None
                else round((emp.open_roles / unique_count) * 100.0, 1)
            ),
        )
        for emp in employer_analysis.top_employers
    ]

    total_note = (
        f" out of {reported_total} reported by the provider"
        if reported_total is not None
        else ""
    )
    partial_note = " (partial retrieval due to pagination error)" if partial_results else ""
    outlook = (
        f"Snapshot captures {unique_count} unique postings{total_note}{partial_note} "
        f"across {employer_analysis.unique_employers} named employers. "
        "Single-snapshot counts reflect current listings only and do not measure market growth or decline."
    )

    return HiringDemandAnalysis(
        unique_retrieved_postings=unique_count,
        reported_total_available=reported_total,
        partial_results=partial_results,
        by_employer=by_employer,
        by_employment_type=_to_breakdowns(employment_counts, unique_count),
        by_category=_to_breakdowns(category_counts, unique_count),
        by_location=_to_breakdowns(location_counts, unique_count),
        by_experience_level=_to_breakdowns(experience_counts, unique_count),
        demand_outlook=outlook,
    )
