"""Deterministic salary analysis with P25-P75 middle 50%, annualization, and currency support."""

from collections import defaultdict
import re
import statistics
from typing import Any, Optional, Sequence, Union

from app.core.geo import convert_currency, currency_for_country
from app.schemas.job import JobPosting
from app.schemas.report import SalaryAnalysis, SalaryStatistics

MIN_COMPARABLE_SAMPLE_SIZE = 2

_PERIOD_TO_ANNUAL_MULTIPLIER: dict[str, tuple[float, str]] = {
    "annual": (1.0, "annual"),
    "monthly": (12.0, "12 months/year"),
    "weekly": (52.0, "52 weeks/year"),
    "daily": (260.0, "260 working days/year"),
    "hourly": (2080.0, "2,080 working hours/year"),
}

_LOW_RATE_HOURLY_CURRENCIES = {"USD", "GBP", "EUR", "CAD", "AUD", "NZD", "SGD", "CHF"}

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


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linear-interpolation percentile guaranteed to stay within [min, max]."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = fraction * (len(sorted_values) - 1)
    lower = int(idx)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = idx - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def analyze_salaries(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    min_sample_size: int = MIN_COMPARABLE_SAMPLE_SIZE,
    country_code: Optional[str] = None,
    target_currency: Optional[str] = None,
    normalize_to_annual: bool = True,
) -> SalaryAnalysis:
    """Compute salary statistics (min, P25, median, P75, mean, max) and pay disclosure rate."""
    total_postings = len(postings)
    exclusion_reasons: dict[str, int] = defaultdict(int)
    conversion_counts: dict[str, int] = defaultdict(int)
    fx_notes: set[str] = set()
    inferred_currency_count = 0

    default_country_currency = currency_for_country(country_code) if country_code else None
    normalized_target_currency = (
        target_currency.strip().upper()
        if isinstance(target_currency, str) and len(target_currency.strip()) == 3
        else None
    )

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
            low, high = s_min, s_max
        elif s_min is not None:
            low = high = s_min
        else:
            assert s_max is not None
            low = high = s_max

        raw_currency = _extract_field(record, "salary_currency")
        if isinstance(raw_currency, str) and raw_currency.strip():
            currency: Optional[str] = raw_currency.strip().upper()
        elif default_country_currency is not None:
            currency = default_country_currency
            inferred_currency_count += 1
        else:
            currency = None

        period = _detect_salary_period(record)

        # Normalize sub-annual periods to annual when normalize_to_annual is enabled.
        if normalize_to_annual:
            if period in _PERIOD_TO_ANNUAL_MULTIPLIER and period != "annual":
                mult, desc = _PERIOD_TO_ANNUAL_MULTIPLIER[period]
                low *= mult
                high *= mult
                conversion_counts[f"Converted {period} rates to annual assuming {desc}"] += 1
                period = "annual"
            elif (
                period == "unspecified"
                and currency in _LOW_RATE_HOURLY_CURRENCIES
                and high < 500.0
            ):
                low *= 2080.0
                high *= 2080.0
                conversion_counts[
                    "Treated unspecified rates under 500 as hourly and annualized (×2,080 hours/year)"
                ] += 1
                period = "annual"
            elif period == "unspecified":
                period = "annual"
                conversion_counts[
                    "Treated postings without an explicit pay period as annual salaries"
                ] += 1

        # Optional target currency conversion when user requested a specific currency.
        if normalized_target_currency and currency and currency != normalized_target_currency:
            conv_low, fx_note = convert_currency(low, currency, normalized_target_currency)
            conv_high, _ = convert_currency(high, currency, normalized_target_currency)
            if conv_low is not None and conv_high is not None:
                low, high = conv_low, conv_high
                currency = normalized_target_currency
                if fx_note:
                    fx_notes.add(fx_note)

        midpoint = (low + high) / 2.0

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
        midpoints = sorted(entry[2] for entry in entries)

        min_val = round(min(lows), 2)
        max_val = round(max(highs), 2)
        p25_val = round(_percentile(midpoints, 0.25), 2)
        median_val = round(statistics.median(midpoints), 2)
        p75_val = round(_percentile(midpoints, 0.75), 2)
        mean_val = round(statistics.mean(midpoints), 2)

        # Guarantee rounding preserves min <= p25 <= median <= p75 <= max and min <= mean <= max.
        p25_val = max(min_val, min(median_val, p25_val))
        median_val = max(p25_val, min(max_val, median_val))
        p75_val = max(median_val, min(max_val, p75_val))
        mean_val = max(min_val, min(max_val, mean_val))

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
                p25_salary=p25_val,
                median_salary=median_val,
                p75_salary=p75_val,
                mean_salary=mean_val,
                max_salary=max_val,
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
            currency=cohorts[0].currency if len(cohorts) == 1 else (normalized_target_currency or default_country_currency),
            salary_period=cohorts[0].salary_period if len(cohorts) == 1 else ("annual" if normalize_to_annual else None),
            is_predicted=cohorts[0].is_predicted if len(cohorts) == 1 else None,
            sample_size=0,
            status="insufficient_data",
            note=(
                "No comparable salary cohort met the minimum sample threshold "
                f"of {min_sample_size} postings."
            ),
        )

    excluded_count = total_postings - valid_salary_postings
    pay_disclosure_rate = (
        round((valid_salary_postings / total_postings) * 100.0, 1)
        if total_postings > 0
        else 0.0
    )

    assumptions: list[str] = []
    if inferred_currency_count > 0 and default_country_currency and country_code:
        assumptions.append(
            f"Inferred currency {default_country_currency} from Adzuna country endpoint "
            f"'{country_code}' for {inferred_currency_count} postings omitting salary_currency."
        )
    for label, count in sorted(conversion_counts.items()):
        assumptions.append(f"{label} ({count} postings).")
    assumptions.extend(sorted(fx_notes))

    has_sufficient = bool(available_cohorts)
    if total_postings == 0:
        summary_note = "No job postings available for salary analysis."
    elif not has_sufficient:
        summary_note = (
            f"{valid_salary_postings} of {total_postings} postings ({pay_disclosure_rate}%) "
            f"included numeric salaries, but no comparable cohort reached {min_sample_size} observations."
        )
    else:
        curr_txt = primary.currency or "unspecified currency"
        summary_note = (
            f"Pay disclosed on {valid_salary_postings} of {total_postings} postings "
            f"({pay_disclosure_rate}%). Primary cohort (n={primary.sample_size}, {curr_txt} "
            f"{primary.salary_period or 'annual'}): median {primary.median_salary:,.0f}, "
            f"middle 50% {primary.p25_salary:,.0f}–{primary.p75_salary:,.0f}."
        )

    return SalaryAnalysis(
        primary_statistics=primary,
        cohorts=cohorts,
        target_currency=primary.currency or normalized_target_currency or default_country_currency,
        target_period="annual" if normalize_to_annual else (primary.salary_period or "unspecified"),
        pay_disclosure_rate_pct=pay_disclosure_rate,
        conversion_assumptions=assumptions,
        total_postings=total_postings,
        postings_with_salary=valid_salary_postings,
        excluded_count=excluded_count,
        exclusion_reasons=dict(exclusion_reasons),
        has_sufficient_data=has_sufficient,
        summary_note=summary_note,
    )
