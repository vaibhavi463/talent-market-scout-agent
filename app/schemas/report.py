"""Pydantic output schemas for structured talent market intelligence reports."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SalaryStatistics(BaseModel):
    """Aggregated compensation metrics derived from retrieved job postings."""

    model_config = ConfigDict(str_strip_whitespace=True)

    currency: Optional[str] = Field(
        default=None,
        min_length=3,
        max_length=10,
        description="ISO currency code when salary data is available (e.g., 'GBP', 'USD').",
    )
    min_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum observed annual salary.",
    )
    max_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum observed annual salary.",
    )
    median_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Median observed annual salary.",
    )
    mean_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Mean observed annual salary.",
    )
    sample_size: int = Field(
        default=0,
        ge=0,
        description="Number of job postings that included explicit salary data.",
    )

    @model_validator(mode="after")
    def _validate_salary_bounds(self) -> "SalaryStatistics":
        if (
            self.min_salary is not None
            and self.max_salary is not None
            and self.min_salary > self.max_salary
        ):
            raise ValueError("min_salary cannot exceed max_salary.")

        for stat_name, stat_value in (
            ("median_salary", self.median_salary),
            ("mean_salary", self.mean_salary),
        ):
            if stat_value is None:
                continue
            if self.min_salary is not None and stat_value < self.min_salary:
                raise ValueError(f"{stat_name} cannot be less than min_salary.")
            if self.max_salary is not None and stat_value > self.max_salary:
                raise ValueError(f"{stat_name} cannot exceed max_salary.")

        return self


class SkillDemand(BaseModel):
    """Frequency and share of a skill appearing across analyzed postings."""

    model_config = ConfigDict(str_strip_whitespace=True)

    skill: str = Field(..., min_length=1, description="Normalized skill name.")
    mention_count: int = Field(..., ge=1, description="Number of postings mentioning this skill.")
    share_percentage: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Percentage of analyzed postings referencing this skill.",
    )


class EmployerDemand(BaseModel):
    """Hiring activity summary for an individual employer."""

    model_config = ConfigDict(str_strip_whitespace=True)

    employer_name: str = Field(..., min_length=1, description="Normalized company or employer name.")
    open_roles: int = Field(..., ge=1, description="Count of active postings from this employer.")


class TalentMarketReport(BaseModel):
    """Structured market intelligence report produced at the end of Stage 5."""

    model_config = ConfigDict(str_strip_whitespace=True)

    market_summary: str = Field(
        ...,
        min_length=1,
        description="Concise synthesis of current market conditions for the target role and location.",
    )
    job_count: int = Field(
        ...,
        ge=0,
        description="Total number of deduplicated job postings analyzed.",
    )
    salary_statistics: SalaryStatistics = Field(
        default_factory=SalaryStatistics,
        description="Observed compensation distribution across postings with salary data.",
    )
    top_skills: list[SkillDemand] = Field(
        default_factory=list,
        description="Most frequently requested skills ranked by mention count.",
    )
    top_employers: list[EmployerDemand] = Field(
        default_factory=list,
        description="Employers with the highest number of matching open roles.",
    )
    hiring_outlook: str = Field(
        ...,
        min_length=1,
        description="Grounded assessment of hiring demand and competitiveness.",
    )
    data_limitations: list[str] = Field(
        default_factory=list,
        description="Explicit caveats such as sample size limits or missing salary disclosures.",
    )
