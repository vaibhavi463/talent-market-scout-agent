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

# Maximum plausible raw sub-annual upper bound before refusing to multiply already-annual pay.
# Adzuna's API typically pre-annualizes salary_min/salary_max; these caps prevent inflating
# annual salaries (e.g. $180,000 or INR 2,000,000) when a description mentions pay words.
_STANDARD_SUB_ANNUAL_CAPS: dict[str, float] = {
    "hourly": 500.0,
    "daily": 3000.0,
    "weekly": 8000.0,
    "monthly": 25000.0,
}
_HIGH_DENOM_SUB_ANNUAL_CAPS: dict[str, float] = {
    "hourly": 5000.0,
    "daily": 30000.0,
    "weekly": 100000.0,
    "monthly": 300000.0,
}

# Require explicit compensation/rate context for sub-annual periods so everyday JD phrases
# like "daily standups", "weekly sync", or "monthly reports" never trigger false annualization.
_PERIOD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hourly",
        re.compile(
            r"(?:\bper\s+hour\b|/\s*(?:hr|hour)\b|\bp\.h\.\b|"
            r"\bhourly\s+(?:rate|pay|wage|salary|compensation|contract\s+rate)\b|"
            r"\b(?:rate|pay|wage|salary|compensation)\s+(?:is\s+|of\s+)?hourly\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "daily",
        re.compile(
            r"(?:\bper\s+day\b|/\s*day\b|\bp\.d\.\b|"
            r"\bdaily\s+(?:rate|pay|wage|salary|compensation|contract\s+rate)\b|"
            r"\bday\s+rate\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "weekly",
        re.compile(
            r"(?:\bper\s+week\b|/\s*(?:wk|week)\b|\bp\.w\.\b|"
            r"\bweekly\s+(?:rate|pay|wage|salary|compensation)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "monthly",
        re.compile(
            r"(?:\bper\s+month\b|/\s*(?:mo|month)\b|\bp\.m\.\b|"
            r"\bmonthly\s+(?:rate|pay|wage|salary|compensation|stipend)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "annual",
        re.compile(
            r"(?:\bper\s+annum\b|\bper\s+year\b|/\s*(?:yr|year|annum)\b|\bp\.a\.\b|"
            r"\bannual(?:ly)?\s+(?:salary|pay|compensation|package|base)\b|"
            r"\b(?:salary|pay|compensation|package)\s+(?:is\s+)?annual(?:ly)?\b|\bannual\s+salary\b)",
            re.IGNORECASE,
        ),
    ),
)


def _extract_field(record: Union[JobPosting, dict[str, Any]], name: str) -> Any:
    if isinstance(record, JobPosting):
        return getattr(record, name, None)
    return record.get(name)


def _detect_salary_period(record: Union[JobPosting, dict[str, Any]]) -> tuple[str, bool]:
    """Detect salary period from explicit field or pay-context text.

    Returns:
        `(period, is_explicit_field)` where `is_explicit_field` is True only if
        the posting explicitly provided a `salary_period` attribute.
    """
    explicit_period = _extract_field(record, "salary_period")
    if isinstance(explicit_period, str) and explicit_period.strip():
        return explicit_period.strip().lower(), True

    text = " ".join(
        part
        for part in (
            _extract_field(record, "title") or "",
            _extract_field(record, "description") or "",
        )
        if isinstance(part, str) and part.strip()
    )
    if not text:
        return "unspecified", False

    matched_periods = [
        period for period, pattern in _PERIOD_PATTERNS if pattern.search(text)
    ]
    if len(matched_periods) == 1:
        return matched_periods[0], False
    return "unspecified", False


def _sub_annual_cap(period: str, currency: Optional[str]) -> Optional[float]:
    """Return plausible maximum raw upper bound for a sub-annual period in `currency`."""
    if currency in _LOW_RATE_HOURLY_CURRENCIES or currency is None:
        return _STANDARD_SUB_ANNUAL_CAPS.get(period)
    return _HIGH_DENOM_SUB_ANNUAL_CAPS.get(period)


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


def _plural_postings(count: int) -> str:
    return f"{count} posting" if count == 1 else f"{count} postings"


def analyze_salaries(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    min_sample_size: int = MIN_COMPARABLE_SAMPLE_SIZE,
    country_code: Optional[str] = None,
    target_currency: Optional[str] = None,
    normalize_to_annual: bool = True,
) -> SalaryAnalysis:
    """Compute salary statistics (min, P25, median, P75, mean, max) and explicit pay disclosure rate."""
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
    explicit_salary_postings = 0
    predicted_salary_postings = 0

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

        period, is_explicit_period = _detect_salary_period(record)

        # Normalize sub-annual periods to annual when enabled, guarding against multiplying
        # figures that Adzuna already pre-annualized.
        if normalize_to_annual:
            if period in _PERIOD_TO_ANNUAL_MULTIPLIER and period != "annual":
                cap = _sub_annual_cap(period, currency)
                if is_explicit_period or cap is None or high < cap:
                    mult, desc = _PERIOD_TO_ANNUAL_MULTIPLIER[period]
                    low *= mult
                    high *= mult
                    conversion_counts[
                        f"Converted {period} rates to annual assuming {desc}"
                    ] += 1
                else:
                    conversion_counts[
                        "Kept already-annualized provider figures without re-multiplying by sub-annual text mentions"
                    ] += 1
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
        if is_predicted is True:
            predicted_salary_postings += 1
        else:
            explicit_salary_postings += 1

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
    # Pay disclosure rate measures explicit employer-disclosed pay (excluding provider-predicted estimates).
    pay_disclosure_rate = (
        round((explicit_salary_postings / total_postings) * 100.0, 1)
        if total_postings > 0
        else 0.0
    )

    assumptions: list[str] = []
    if inferred_currency_count > 0 and default_country_currency and country_code:
        assumptions.append(
            f"Inferred currency {default_country_currency} from Adzuna country endpoint "
            f"'{country_code}' for {_plural_postings(inferred_currency_count)} omitting salary_currency."
        )
    for label, count in sorted(conversion_counts.items()):
        assumptions.append(f"{label} ({_plural_postings(count)}).")
    if predicted_salary_postings > 0:
        assumptions.append(
            f"Excluded {_plural_postings(predicted_salary_postings)} with provider-predicted salaries "
            "from explicit pay disclosure rate."
        )
    assumptions.extend(sorted(fx_notes))

    has_sufficient = bool(available_cohorts)
    pred_clause = (
        f"; {predicted_salary_postings} additional postings carried provider-estimated pay"
        if predicted_salary_postings > 0
        else ""
    )
    if total_postings == 0:
        summary_note = "No job postings available for salary analysis."
    elif not has_sufficient:
        summary_note = (
            f"Explicit pay disclosed on {explicit_salary_postings} of {total_postings} postings "
            f"({pay_disclosure_rate}%){pred_clause}, but no comparable cohort reached "
            f"{min_sample_size} observations."
        )
    else:
        curr_txt = primary.currency or "unspecified currency"
        summary_note = (
            f"Explicit pay disclosed on {explicit_salary_postings} of {total_postings} postings "
            f"({pay_disclosure_rate}%){pred_clause}. Primary cohort (n={primary.sample_size}, {curr_txt} "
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
        explicit_salary_postings=explicit_salary_postings,
        predicted_salary_postings=predicted_salary_postings,
        excluded_count=excluded_count,
        exclusion_reasons=dict(exclusion_reasons),
        has_sufficient_data=has_sufficient,
        summary_note=summary_note,
    )
