"""Normalization and deterministic deduplication for Adzuna job postings."""

from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
import re
from typing import Any, Optional, Sequence, Union

from pydantic import AnyHttpUrl, TypeAdapter, ValidationError

from app.schemas.job import JobPosting

_WHITESPACE_RE = re.compile(r"\s+")
_URL_ADAPTER = TypeAdapter(AnyHttpUrl)


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML stripper preserving spacing between tags."""

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def strip_html(text: Optional[str]) -> Optional[str]:
    """Strip HTML tags, decode HTML entities, and normalize whitespace."""
    if text is None or not isinstance(text, str):
        return None
    extractor = _HTMLTextExtractor()
    extractor.feed(text)
    extractor.close()
    cleaned = _WHITESPACE_RE.sub(" ", unescape(extractor.get_text())).strip()
    return cleaned if cleaned else None


def normalize_timestamp(value: Any) -> Optional[str]:
    """Normalize ISO-8601 date/time strings into consistent UTC ISO format."""
    if value is None or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        iso_candidate = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
        parsed = datetime.fromisoformat(iso_candidate)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc)
            return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
        return parsed.isoformat()
    except ValueError:
        return cleaned


def _extract_nested_name(raw: dict[str, Any], key: str, nested_key: str) -> Optional[str]:
    """Safely extract a stripped string from a nested dictionary field."""
    container = raw.get(key)
    if not isinstance(container, dict):
        return None
    val = container.get(nested_key)
    if not isinstance(val, str):
        return None
    cleaned = _WHITESPACE_RE.sub(" ", val).strip()
    return cleaned if cleaned else None


def _coerce_optional_float(value: Any) -> Optional[float]:
    """Convert numeric values to float; return None for missing or non-numeric inputs."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_optional_bool(value: Any) -> Optional[bool]:
    """Convert Adzuna boolean/flag values ('0'/'1'/bool) into Optional[bool]."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes"}:
            return True
        if lowered in {"0", "false", "no"}:
            return False
    return None


def _coerce_valid_url(value: Any) -> Optional[str]:
    """Return a validated HTTP/HTTPS URL string or None if absent/invalid."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        validated = _URL_ADAPTER.validate_python(value.strip())
        return str(validated)
    except ValidationError:
        return None


def _coerce_optional_str(value: Any) -> Optional[str]:
    """Normalize a simple optional string field without inventing defaults."""
    if not isinstance(value, str):
        return None
    cleaned = _WHITESPACE_RE.sub(" ", value).strip()
    return cleaned if cleaned else None


def normalize_adzuna_record(raw: dict[str, Any]) -> Optional[JobPosting]:
    """Convert a raw Adzuna API posting dictionary into a validated JobPosting."""
    if not isinstance(raw, dict):
        return None

    raw_id = raw.get("id")
    provider_job_id = str(raw_id).strip() if raw_id is not None else ""
    title = strip_html(raw.get("title")) if isinstance(raw.get("title"), str) else None

    if not provider_job_id or not title:
        return None

    salary_min = _coerce_optional_float(raw.get("salary_min"))
    salary_max = _coerce_optional_float(raw.get("salary_max"))
    if salary_min is not None and salary_min <= 0:
        salary_min = None
    if salary_max is not None and salary_max <= 0:
        salary_max = None
    if salary_min is not None and salary_max is not None and salary_min > salary_max:
        salary_min, salary_max = None, None

    latitude = _coerce_optional_float(raw.get("latitude"))
    longitude = _coerce_optional_float(raw.get("longitude"))
    if latitude is not None and not (-90.0 <= latitude <= 90.0):
        latitude = None
    if longitude is not None and not (-180.0 <= longitude <= 180.0):
        longitude = None

    return JobPosting(
        provider="adzuna",
        provider_job_id=provider_job_id,
        title=title,
        company=_extract_nested_name(raw, "company", "display_name"),
        location=_extract_nested_name(raw, "location", "display_name"),
        description=strip_html(raw.get("description")),
        redirect_url=_coerce_valid_url(raw.get("redirect_url")),  # type: ignore[arg-type]
        created_at=normalize_timestamp(raw.get("created")),
        category=_extract_nested_name(raw, "category", "label"),
        contract_type=_coerce_optional_str(raw.get("contract_type")),
        contract_time=_coerce_optional_str(raw.get("contract_time")),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=_coerce_optional_bool(raw.get("salary_is_predicted")),
        salary_currency=_coerce_optional_str(raw.get("salary_currency")),
        latitude=latitude,
        longitude=longitude,
    )


def normalize_adzuna_records(
    raw_records: Sequence[Any],
) -> tuple[list[JobPosting], list[str]]:
    """Normalize a list of raw Adzuna items, skipping malformed records with warnings."""
    normalized: list[JobPosting] = []
    warnings: list[str] = []

    for idx, item in enumerate(raw_records):
        if isinstance(item, JobPosting):
            normalized.append(item)
            continue
        if isinstance(item, dict) and "provider_job_id" in item and "id" not in item:
            try:
                normalized.append(JobPosting.model_validate(item))
                continue
            except ValidationError as exc:
                warnings.append(f"Skipped invalid normalized posting at index {idx}: {exc.errors()[0]['msg']}")
                continue
        if not isinstance(item, dict):
            warnings.append(f"Skipped non-dict job record at index {idx}.")
            continue
        try:
            posting = normalize_adzuna_record(item)
        except ValidationError as exc:
            warnings.append(f"Skipped invalid job record at index {idx}: {exc.errors()[0]['msg']}")
            continue
        if posting is None:
            warnings.append(f"Skipped job record at index {idx} missing required id or title.")
            continue
        normalized.append(posting)

    return normalized, warnings


def _norm_key_part(value: Any) -> str:
    """Normalize a string component for fallback deduplication keys."""
    if value is None:
        return ""
    return _WHITESPACE_RE.sub(" ", str(value)).strip().lower()


def _dedup_key(record: Union[JobPosting, dict[str, Any]]) -> tuple[str, ...]:
    """Compute primary (provider, provider_job_id) key or fallback composite key."""
    if isinstance(record, JobPosting):
        provider = _norm_key_part(record.provider) or "adzuna"
        provider_id = record.provider_job_id.strip()
        if provider_id:
            return ("id", provider, provider_id)
        return (
            "fallback",
            _norm_key_part(record.title),
            _norm_key_part(record.company),
            _norm_key_part(record.location),
            _norm_key_part(record.created_at or record.redirect_url),
        )

    provider = _norm_key_part(record.get("provider")) or "adzuna"
    provider_id = _norm_key_part(record.get("provider_job_id"))
    if provider_id:
        return ("id", provider, provider_id)

    return (
        "fallback",
        _norm_key_part(record.get("title")),
        _norm_key_part(record.get("company")),
        _norm_key_part(record.get("location")),
        _norm_key_part(record.get("created_at") or record.get("redirect_url")),
    )


def deduplicate_job_postings(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
) -> tuple[list[Any], int, int]:
    """Deduplicate normalized postings deterministically while keeping first valid record."""
    seen: set[tuple[str, ...]] = set()
    unique: list[Any] = []

    for record in postings:
        key = _dedup_key(record)
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)

    return unique, len(postings), len(unique)
