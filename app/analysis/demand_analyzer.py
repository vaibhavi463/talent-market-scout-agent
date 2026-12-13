"""Descriptive hiring-demand and posting-recency analysis from retrieved postings."""

from collections import defaultdict
from datetime import datetime, timezone
import re
import statistics
from typing import Any, Optional, Sequence, Union

from app.schemas.job import JobPosting
from app.schemas.report import (
    BreakdownCount,
    EmployerAnalysis,
    HiringDemandAnalysis,
    RecencyMetrics,
)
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


def _parse_iso_datetime(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    cleaned = value.strip()
    try:
        iso_str = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
        parsed = datetime.fromisoformat(iso_str)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return None


def analyze_recency(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    reference_time: Optional[datetime] = None,
) -> RecencyMetrics:
    """Compute posting freshness metrics (7d/14d/30d counts and median age in days)."""
    now = (reference_time or datetime.now(timezone.utc)).astimezone(timezone.utc)
    parsed_dates: list[datetime] = []

    for record in postings:
        dt = _parse_iso_datetime(_get_field(record, "created_at"))
        if dt is not None:
            parsed_dates.append(dt)

    if not parsed_dates:
        return RecencyMetrics()

    ages_days = [max(0.0, (now - dt).total_seconds() / 86400.0) for dt in parsed_dates]
    last_7 = sum(1 for age in ages_days if age <= 7.0)
    last_14 = sum(1 for age in ages_days if age <= 14.0)
    last_30 = sum(1 for age in ages_days if age <= 30.0)
    median_age = round(statistics.median(ages_days), 1)

    newest = max(parsed_dates).strftime("%Y-%m-%dT%H:%M:%SZ")
    oldest = min(parsed_dates).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = len(parsed_dates)
    pct_14 = round((last_14 / n) * 100.0, 1)

    summary = (
        f"{last_14} of {n} dated postings ({pct_14}%) were posted in the last 14 days "
        f"({last_7} in last 7 days, {last_30} in last 30 days); median posting age is {median_age} days."
    )
    return RecencyMetrics(
        postings_with_dates=n,
        posted_last_7_days=last_7,
        posted_last_14_days=last_14,
        posted_last_30_days=last_30,
        median_posting_age_days=median_age,
        newest_posting_date=newest,
        oldest_posting_date=oldest,
        recency_summary=summary,
    )


def analyze_demand(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    employer_analysis: EmployerAnalysis,
    search_metadata: Optional[dict[str, Any]] = None,
    reference_time: Optional[datetime] = None,
) -> HiringDemandAnalysis:
    """Summarize descriptive demand and recency indicators without unverified trend claims."""
    unique_postings, _, unique_count = deduplicate_job_postings(postings)
    metadata = search_metadata or {}

    raw_total = metadata.get("total_available")
    reported_total = raw_total if isinstance(raw_total, int) and raw_total >= 0 else None
    partial_results = bool(metadata.get("partial_results", False))
    recency = analyze_recency(unique_postings, reference_time=reference_time)

    if unique_count == 0:
        outlook = "No matching job postings were retrieved in this snapshot; hiring demand cannot be assessed."
        if partial_results:
            outlook += " Retrieval terminated with partial/failed pagination."
        return HiringDemandAnalysis(
            unique_retrieved_postings=0,
            reported_total_available=reported_total,
            partial_results=partial_results,
            recency=recency,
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
        recency=recency,
        by_employer=by_employer,
        by_employment_type=_to_breakdowns(employment_counts, unique_count),
        by_category=_to_breakdowns(category_counts, unique_count),
        by_location=_to_breakdowns(location_counts, unique_count),
        by_experience_level=_to_breakdowns(experience_counts, unique_count),
        demand_outlook=outlook,
    )
