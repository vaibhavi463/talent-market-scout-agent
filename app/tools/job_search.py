"""LangChain @tool wrapper for searching and normalizing Adzuna job postings."""

from typing import Any, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import ConfigurationError, Settings, get_settings
from app.schemas.job import JobSearchMetadata
from app.tools.adzuna_client import AdzunaAPIError, AdzunaClient
from app.tools.job_normalizer import deduplicate_job_postings, normalize_adzuna_records


class JobSearchInput(BaseModel):
    """Validated input schema for the LangChain Adzuna job-search tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(..., min_length=2, max_length=120, description="Target job role.")
    location: str = Field(..., min_length=2, max_length=120, description="Target location.")
    experience_level: Optional[str] = Field(
        default=None,
        description="Optional seniority filter (preserved in search context).",
    )
    employment_type: Optional[str] = Field(
        default=None,
        description="Optional employment filter mapped to Adzuna flags when supported.",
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


def _create_adzuna_client(settings: Settings) -> AdzunaClient:
    """Build an AdzunaClient from settings (extracted for clean test mocking)."""
    return AdzunaClient.from_settings(settings)


def execute_adzuna_search(
    search_input: JobSearchInput,
    *,
    settings: Optional[Settings] = None,
    client: Optional[AdzunaClient] = None,
) -> dict[str, Any]:
    """Execute Adzuna job retrieval, returning raw postings, metadata, and safe errors."""
    active_settings = settings or get_settings()
    base_meta = JobSearchMetadata(country=active_settings.adzuna_country)

    try:
        active_client = client or _create_adzuna_client(active_settings)
        fetch_result = active_client.search_jobs(
            role=search_input.role,
            location=search_input.location,
            employment_type=search_input.employment_type,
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
    unique, raw_count, unique_count = deduplicate_job_postings(normalized)

    metadata = JobSearchMetadata(
        provider="adzuna",
        country=active_settings.adzuna_country,
        total_available=fetch_result.total_available,
        pages_fetched=fetch_result.pages_fetched,
        raw_result_count=len(fetch_result.raw_results),
        unique_result_count=unique_count,
        partial_results=fetch_result.partial_results,
    )

    return {
        "ok": True,
        "raw_results": fetch_result.raw_results,
        "postings": [p.model_dump(mode="json") for p in unique],
        "metadata": metadata.model_dump(),
        "errors": fetch_result.errors + norm_warnings,
    }


@tool("search_adzuna_jobs", args_schema=JobSearchInput)
def search_adzuna_jobs(
    role: str,
    location: str,
    experience_level: Optional[str] = None,
    employment_type: Optional[str] = None,
    salary_min: Optional[int] = None,
    salary_max: Optional[int] = None,
    sort_by: Optional[str] = None,
) -> dict[str, Any]:
    """Search real job postings from the Adzuna Jobs API for a validated role and location."""
    validated = JobSearchInput(
        role=role,
        location=location,
        experience_level=experience_level,
        employment_type=employment_type,
        salary_min=salary_min,
        salary_max=salary_max,
        sort_by=sort_by,
    )
    result = execute_adzuna_search(validated)
    return {
        "ok": result["ok"],
        "postings": result["postings"],
        "metadata": result["metadata"],
        "errors": result["errors"],
    }
