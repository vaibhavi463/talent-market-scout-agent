"""Deterministic salary analysis grouped strictly by comparable cohorts."""

from collections import defaultdict
import re
import statistics
from typing import Any, Optional, Sequence, Union

from app.schemas.job import JobPosting
from app.schemas.report import SalaryAnalysis, SalaryStatistics

MIN_COMPARABLE_SAMPLE_SIZE = 2

_PERIOD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hourly", re.compile(r"\b(?:per\s+hour|hourly|/\s*hr|/\s*hour|p\.h\.)\b", re.IGNORECASE)),
    ("daily", re.compile(r"\b(?:per\s+day|daily|/\s*day|p\.d\.)\b", re.IGNORECASE)),
    ("weekly", re.compile(r"\b(?:per\s+week|weekly|/\s*week|p\.w\.)\b", re.IGNORECASE)),
    ("monthly", re.compile(r"\b(?:per\s+month|monthly|/\s*month|p\.m\.)\b", re.IGNORECASE)),
    (
        "annual",
        re.compile(
            r"\b(?:per\s+annum|annual(?:ly)?|per\s+year|/\s*year|/\s*annum|p\.a\.)\b",
            re.IGNORECASE,
        ),
    ),
)


def _extract_field(record: Union[JobPosting, dict[str, Any]], name: str) -> Any:
    if isinstance(record, JobPosting):
        return getattr(record, name, None)
    return record.get(name)


def _detect_salary_period(record: Union[JobPosting, dict[str, Any]]) -> str:
    """Detect explicit salary period from field or text; return 'unspecified' if unclear."""
    explicit_period = _extract_field(record, "salary_period")
    if isinstance(explicit_period, str) and explicit_period.strip():
        return explicit_period.strip().lower()

    text = " ".join(
        part
        for part in (
            _extract_field(record, "title") or "",
            _extract_field(record, "description") or "",
        )
        if isinstance(part, str) and part.strip()
    )
    if not text:
        return "unspecified"

    matched_periods = [
        period for period, pattern in _PERIOD_PATTERNS if pattern.search(text)
    ]
    if len(matched_periods) == 1:
        return matched_periods[0]
    return "unspecified"


def _coerce_numeric(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def analyze_salaries(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    min_sample_size: int = MIN_COMPARABLE_SAMPLE_SIZE,
) -> SalaryAnalysis:
    """Compute salary statistics without mixing currencies, periods, or predicted flags."""
    total_postings = len(postings)
    exclusion_reasons: dict[str, int] = defaultdict(int)
    grouped: dict[
        tuple[Optional[str], str, Optional[bool]],
        list[tuple[float, float, float]],
    ] = defaultdict(list)

    valid_salary_postings = 0

    for record in postings:
        raw_min = _extract_field(record, "salary_min")
        raw_max = _extract_field(record, "salary_max")

        if raw_min is None and raw_max is None:
            exclusion_reasons["missing_salary"] += 1
            continue

        s_min = _coerce_numeric(raw_min)
        s_max = _coerce_numeric(raw_max)

        if (raw_min is not None and s_min is None) or (raw_max is not None and s_max is None):
            exclusion_reasons["invalid_salary"] += 1
            continue
        if (s_min is not None and s_min < 0) or (s_max is not None and s_max < 0):
            exclusion_reasons["negative_salary"] += 1
            continue
        if s_min is not None and s_max is not None and s_min > s_max:
            exclusion_reasons["inverted_salary_range"] += 1
            continue
        if (s_min is None or s_min == 0) and (s_max is None or s_max == 0):
            exclusion_reasons["zero_salary_placeholder"] += 1
            continue
        if s_min == 0:
            s_min = None
        if s_max == 0:
            s_max = None

        if s_min is not None and s_max is not None:
            low, high, midpoint = s_min, s_max, (s_min + s_max) / 2.0
        elif s_min is not None:
            low = high = midpoint = s_min
        else:
            assert s_max is not None
            low = high = midpoint = s_max

        raw_currency = _extract_field(record, "salary_currency")
        currency = (
            raw_currency.strip().upper()
            if isinstance(raw_currency, str) and raw_currency.strip()
            else None
        )
        period = _detect_salary_period(record)
        is_predicted = _extract_field(record, "salary_is_predicted")
        if not isinstance(is_predicted, bool):
            is_predicted = None

        grouped[(currency, period, is_predicted)].append((low, high, midpoint))
        valid_salary_postings += 1

    cohorts: list[SalaryStatistics] = []
    for (currency, period, is_predicted), entries in sorted(
        grouped.items(),
        key=lambda item: (
            len(item[1]) * -1,
            item[0][0] or "~",
            item[0][1],
            str(item[0][2]),
        ),
    ):
        n = len(entries)
        if n < min_sample_size:
            cohorts.append(
                SalaryStatistics(
                    currency=currency,
                    salary_period=period,
                    is_predicted=is_predicted,
                    sample_size=n,
                    status="insufficient_data",
                    note=(
                        f"Insufficient comparable sample size ({n} observation; "
                        f"at least {min_sample_size} required)."
                    ),
                )
            )
            continue

        lows = [entry[0] for entry in entries]
        highs = [entry[1] for entry in entries]
        midpoints = [entry[2] for entry in entries]

        min_val = round(min(lows), 2)
        max_val = round(max(highs), 2)
        mean_val = round(statistics.mean(midpoints), 2)
        median_val = round(statistics.median(midpoints), 2)

        # Ensure rounding never breaches boundary invariants.
        mean_val = max(min_val, min(max_val, mean_val))
        median_val = max(min_val, min(max_val, median_val))

        pred_label = (
            "predicted"
            if is_predicted is True
            else ("explicitly reported" if is_predicted is False else "unspecified prediction status")
        )
        curr_label = currency or "unspecified currency"
        cohorts.append(
            SalaryStatistics(
                currency=currency,
                salary_period=period,
                is_predicted=is_predicted,
                min_salary=min_val,
                max_salary=max_val,
                median_salary=median_val,
                mean_salary=mean_val,
                sample_size=n,
                status="available",
                note=(
                    f"Computed across {n} comparable postings ({curr_label}, "
                    f"{period} period, {pred_label})."
                ),
            )
        )

    available_cohorts = [c for c in cohorts if c.status == "available"]
    explicit_available = [c for c in available_cohorts if c.is_predicted is False]

    if explicit_available:
        primary = max(explicit_available, key=lambda c: c.sample_size)
    elif available_cohorts:
        primary = max(available_cohorts, key=lambda c: c.sample_size)
    else:
        primary = SalaryStatistics(
            currency=cohorts[0].currency if len(cohorts) == 1 else None,
            salary_period=cohorts[0].salary_period if len(cohorts) == 1 else None,
            is_predicted=cohorts[0].is_predicted if len(cohorts) == 1 else None,
            sample_size=0,
            status="insufficient_data",
            note=(
                "No comparable salary cohort met the minimum sample threshold "
                f"of {min_sample_size} postings."
            ),
        )

    excluded_count = total_postings - valid_salary_postings
    has_sufficient = bool(available_cohorts)
    if total_postings == 0:
        summary_note = "No job postings available for salary analysis."
    elif not has_sufficient:
        summary_note = (
            f"{valid_salary_postings} of {total_postings} postings included numeric "
            f"salaries, but no comparable currency/period/prediction cohort reached "
            f"{min_sample_size} observations."
        )
    else:
        summary_note = (
            f"Primary cohort covers {primary.sample_size} of {total_postings} postings "
            f"({primary.currency or 'unspecified currency'}, "
            f"{primary.salary_period or 'unspecified'} period)."
        )

    return SalaryAnalysis(
        primary_statistics=primary,
        cohorts=cohorts,
        total_postings=total_postings,
        postings_with_salary=valid_salary_postings,
        excluded_count=excluded_count,
        exclusion_reasons=dict(exclusion_reasons),
        has_sufficient_data=has_sufficient,
        summary_note=summary_note,
    )
