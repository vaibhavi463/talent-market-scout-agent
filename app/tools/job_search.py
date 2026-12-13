"""LangChain @tool wrapper for searching and normalizing Adzuna job postings."""

from typing import Any, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import SUPPORTED_ADZUNA_COUNTRIES, ConfigurationError, Settings, get_settings
from app.core.geo import resolve_adzuna_country
from app.schemas.job import JobSearchMetadata
from app.tools.adzuna_client import AdzunaAPIError, AdzunaClient
from app.tools.job_normalizer import deduplicate_job_postings, normalize_adzuna_records


class JobSearchInput(BaseModel):
    """Validated input schema for the LangChain Adzuna job-search tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Target job title or keyword query (e.g., 'Data Analyst', 'Software Engineer').",
    )
    location: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Target city, metro area, state, or 'Remote' (e.g., 'Bangalore', 'Austin, Texas').",
    )
    country: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=2,
        description=(
            "Explicit 2-letter Adzuna country code matching the location "
            "(e.g., 'in' for India, 'us' for United States, 'gb' for UK, 'de' for Germany)."
        ),
    )
    max_days_old: Optional[int] = Field(
        default=None,
        ge=1,
        le=365,
        description="Maximum age of job postings in days (e.g., 30, 60, or 90).",
    )
    max_pages: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Maximum number of paginated Adzuna result pages to retrieve for this query.",
    )
    experience_level: Optional[str] = Field(
        default=None,
        description="Optional seniority context (e.g., 'Senior', 'Mid-level').",
    )
    employment_type: Optional[str] = Field(
        default=None,
        description="Optional employment filter ('Full-time', 'Part-time', 'Permanent', 'Contract').",
    )
    salary_min: Optional[int] = Field(default=None, ge=0, description="Optional minimum salary.")
    salary_max: Optional[int] = Field(default=None, ge=0, description="Optional maximum salary.")
    sort_by: Optional[str] = Field(default=None, description="Optional Adzuna sort_by field.")

    @field_validator("role", "location")
    @classmethod
    def _reject_blank(cls, value: str, info) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} cannot be blank.")
        return cleaned

    @field_validator("country")
    @classmethod
    def _validate_country(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if cleaned not in SUPPORTED_ADZUNA_COUNTRIES:
            raise ValueError(f"Unsupported Adzuna country '{value}'.")
        return cleaned


def _create_adzuna_client(settings: Settings) -> AdzunaClient:
    """Build an AdzunaClient from settings (extracted for clean test mocking)."""
    return AdzunaClient.from_settings(settings)


def execute_adzuna_search(
    search_input: JobSearchInput,
    *,
    settings: Optional[Settings] = None,
    client: Optional[AdzunaClient] = None,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """Execute Adzuna job retrieval, returning normalized postings, metadata, and safe errors."""
    active_settings = settings or get_settings()
    if search_input.country:
        active_country = search_input.country
    else:
        active_country, _ = resolve_adzuna_country(
            search_input.location,
            fallback=active_settings.adzuna_country,
        )

    base_meta = JobSearchMetadata(country=active_country)

    try:
        active_client = client or _create_adzuna_client(active_settings)
        fetch_result = active_client.search_jobs(
            role=search_input.role,
            location=search_input.location,
            country=active_country,
            employment_type=search_input.employment_type,
            max_days_old=search_input.max_days_old,
            max_pages=search_input.max_pages,
            salary_min=search_input.salary_min,
            salary_max=search_input.salary_max,
            sort_by=search_input.sort_by,
        )
    except ConfigurationError as exc:
        return {
            "ok": False,
            "raw_results": [],
            "postings": [],
            "metadata": base_meta.model_dump(),
            "errors": [f"Configuration error: {exc}"],
        }
    except AdzunaAPIError as exc:
        return {
            "ok": False,
            "raw_results": [],
            "postings": [],
            "metadata": base_meta.model_dump(),
            "errors": [f"Adzuna API error: {exc}"],
        }

    normalized, norm_warnings = normalize_adzuna_records(fetch_result.raw_results)
    if deduplicate:
        final_postings, _raw_cnt, unique_count = deduplicate_job_postings(normalized)
    else:
        final_postings = normalized
        unique_count = len(normalized)

    metadata = JobSearchMetadata(
        provider="adzuna",
        country=fetch_result.country or active_country,
        total_available=fetch_result.total_available,
        pages_fetched=fetch_result.pages_fetched,
        raw_result_count=len(fetch_result.raw_results),
        unique_result_count=unique_count,
        partial_results=fetch_result.partial_results,
    )

    return {
        "ok": True,
        "raw_results": fetch_result.raw_results,
        "postings": [p.model_dump(mode="json") for p in final_postings],
        "metadata": metadata.model_dump(),
        "errors": fetch_result.errors + norm_warnings,
    }


@tool("search_adzuna_jobs", args_schema=JobSearchInput)
def search_adzuna_jobs(
    role: str,
    location: str,
    country: Optional[str] = None,
    max_days_old: Optional[int] = None,
    max_pages: Optional[int] = None,
    experience_level: Optional[str] = None,
    employment_type: Optional[str] = None,
    salary_min: Optional[int] = None,
    salary_max: Optional[int] = None,
    sort_by: Optional[str] = None,
) -> dict[str, Any]:
    """Search real job postings from the Adzuna Jobs API for a role, location, and country.

    Always pass the 2-letter Adzuna `country` matching the location ('in' for India,
    'us' for United States, 'gb' for UK, 'de' for Germany, etc.) and `max_days_old`
    for posting recency (e.g., 30, 60, or 90 days).
    """
    validated = JobSearchInput(
        role=role,
        location=location,
        country=country,
        max_days_old=max_days_old,
        max_pages=max_pages,
        experience_level=experience_level,
        employment_type=employment_type,
        salary_min=salary_min,
        salary_max=salary_max,
        sort_by=sort_by,
    )
    result = execute_adzuna_search(validated, deduplicate=True)
    return {
        "ok": result["ok"],
        "postings": result["postings"],
        "metadata": result["metadata"],
        "errors": result["errors"],
    }
