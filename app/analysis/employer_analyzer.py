"""Deterministic employer activity analysis across unique retrieved postings."""

from collections import defaultdict
import re
from typing import Any, Sequence, Union

from app.schemas.job import JobPosting
from app.schemas.report import EmployerAnalysis, EmployerDemand
from app.tools.job_normalizer import deduplicate_job_postings

_WHITESPACE_RE = re.compile(r"\s+")


def _extract_company(record: Union[JobPosting, dict[str, Any]]) -> Any:
    if isinstance(record, JobPosting):
        return record.company
    return record.get("company")


def analyze_employers(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    top_n: int = 10,
) -> EmployerAnalysis:
    """Compute employer posting counts and shares without merging distinct organizations."""
    unique_postings, _, unique_count = deduplicate_job_postings(postings)
    if unique_count == 0:
        return EmployerAnalysis()

    counts: dict[str, int] = defaultdict(int)
    display_names: dict[str, str] = {}
    excluded_missing = 0
    postings_with_employer = 0

    for record in unique_postings:
        raw_company = _extract_company(record)
        if not isinstance(raw_company, str):
            excluded_missing += 1
            continue
        cleaned_display = _WHITESPACE_RE.sub(" ", raw_company).strip()
        if not cleaned_display:
            excluded_missing += 1
            continue

        norm_key = cleaned_display.casefold()
        if norm_key not in display_names:
            display_names[norm_key] = cleaned_display
        counts[norm_key] += 1
        postings_with_employer += 1

    ranked = [
        EmployerDemand(
            employer_name=display_names[key],
            open_roles=count,
            share_percentage=round((count / unique_count) * 100.0, 1),
        )
        for key, count in counts.items()
    ]
    ranked.sort(key=lambda item: (-item.open_roles, item.employer_name.lower()))

    return EmployerAnalysis(
        unique_employers=len(counts),
        postings_with_employer=postings_with_employer,
        excluded_missing_employer=excluded_missing,
        total_unique_postings=unique_count,
        top_employers=ranked[:top_n],
        methodology_note=(
            f"Reflects employer posting activity across {unique_count} unique retrieved "
            f"postings ({postings_with_employer} with named employers; {excluded_missing} "
            "excluded due to missing employer names), not the entire labor market."
        ),
    )
