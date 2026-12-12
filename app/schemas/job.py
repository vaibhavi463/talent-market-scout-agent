"""Pydantic schemas for normalized job postings and search metadata."""

from typing import Optional

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator, model_validator


class JobPosting(BaseModel):
    """Normalized job advertisement schema derived from an external jobs provider."""

    model_config = ConfigDict(str_strip_whitespace=True)

    provider: str = Field(
        default="adzuna",
        min_length=1,
        description="Source jobs API provider identifier.",
    )
    provider_job_id: str = Field(
        ...,
        min_length=1,
        description="Unique job identifier assigned by the upstream provider.",
    )
    title: str = Field(
        ...,
        min_length=1,
        description="Normalized job posting title.",
    )
    company: Optional[str] = Field(
        default=None,
        description="Hiring employer or recruiter name if supplied.",
    )
    location: Optional[str] = Field(
        default=None,
        description="Display location string supplied by the provider.",
    )
    description: Optional[str] = Field(
        default=None,
        description="Plain-text job description or snippet with HTML removed.",
    )
    redirect_url: Optional[AnyHttpUrl] = Field(
        default=None,
        description="Canonical provider URL for viewing or applying to the posting.",
    )
    created_at: Optional[str] = Field(
        default=None,
        description="Normalized ISO-8601 publication timestamp if supplied.",
    )
    category: Optional[str] = Field(
        default=None,
        description="Job category label supplied by the provider.",
    )
    contract_type: Optional[str] = Field(
        default=None,
        description="Contract type such as permanent or contract if supplied.",
    )
    contract_time: Optional[str] = Field(
        default=None,
        description="Working schedule such as full_time or part_time if supplied.",
    )
    salary_min: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum advertised salary if supplied.",
    )
    salary_max: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum advertised salary if supplied.",
    )
    salary_is_predicted: Optional[bool] = Field(
        default=None,
        description="Whether the salary figure is estimated by the provider.",
    )
    salary_currency: Optional[str] = Field(
        default=None,
        min_length=3,
        max_length=10,
        description="Explicit currency code only when supplied by the provider.",
    )
    latitude: Optional[float] = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="Geographic latitude if supplied.",
    )
    longitude: Optional[float] = Field(
        default=None,
        ge=-180.0,
        le=180.0,
        description="Geographic longitude if supplied.",
    )

    @field_validator("provider", "provider_job_id", "title")
    @classmethod
    def _reject_blank_required(cls, value: str, info) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def _validate_salary_bounds(self) -> "JobPosting":
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("salary_min cannot exceed salary_max.")
        return self


class JobSearchMetadata(BaseModel):
    """Execution metadata describing a real jobs API retrieval run."""

    provider: str = Field(default="adzuna", min_length=1)
    country: str = Field(..., min_length=2, max_length=2)
    total_available: Optional[int] = Field(default=None, ge=0)
    pages_fetched: int = Field(default=0, ge=0)
    raw_result_count: int = Field(default=0, ge=0)
    unique_result_count: int = Field(default=0, ge=0)
    partial_results: bool = Field(default=False)
