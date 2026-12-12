"""Pydantic output schemas for structured talent market intelligence reports."""

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SalaryStatistics(BaseModel):
    """Aggregated compensation metrics for a comparable cohort of job postings."""

    model_config = ConfigDict(str_strip_whitespace=True)

    currency: Optional[str] = Field(
        default=None,
        min_length=3,
        max_length=10,
        description="Explicit currency code when supplied (never inferred).",
    )
    salary_period: Optional[str] = Field(
        default=None,
        description="Salary period such as 'annual', 'hourly', 'daily', 'monthly', or 'unspecified'.",
    )
    is_predicted: Optional[bool] = Field(
        default=None,
        description="Whether this cohort reflects provider-predicted (True) or explicit (False) salaries.",
    )
    min_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum observed salary in this comparable cohort.",
    )
    max_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum observed salary in this comparable cohort.",
    )
    median_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Median observed salary in this comparable cohort.",
    )
    mean_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Mean observed salary in this comparable cohort.",
    )
    sample_size: int = Field(
        default=0,
        ge=0,
        description="Number of job postings in this comparable salary cohort.",
    )
    status: str = Field(
        default="insufficient_data",
        description="'available' when comparable sample size is sufficient, else 'insufficient_data'.",
    )
    note: Optional[str] = Field(
        default=None,
        description="Contextual note explaining cohort scope or insufficiency.",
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


class SalaryAnalysis(BaseModel):
    """Complete compensation analysis separated by currency, period, and prediction flag."""

    primary_statistics: SalaryStatistics = Field(
        default_factory=SalaryStatistics,
        description="Primary comparable cohort (preferring explicit non-predicted salaries).",
    )
    cohorts: list[SalaryStatistics] = Field(
        default_factory=list,
        description="All comparable salary cohorts separated by currency, period, and prediction flag.",
    )
    total_postings: int = Field(default=0, ge=0)
    postings_with_salary: int = Field(default=0, ge=0)
    excluded_count: int = Field(default=0, ge=0)
    exclusion_reasons: dict[str, int] = Field(default_factory=dict)
    has_sufficient_data: bool = Field(default=False)
    summary_note: str = Field(default="Insufficient salary data in retrieved postings.")


class SkillDemand(BaseModel):
    """Frequency and share of a skill mentioned across analyzed postings."""

    model_config = ConfigDict(str_strip_whitespace=True)

    skill: str = Field(..., min_length=1, description="Normalized skill name.")
    mention_count: int = Field(..., ge=1, description="Number of postings mentioning this skill.")
    share_percentage: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Percentage of analyzed postings referencing this skill.",
    )
    category: str = Field(
        default="technical",
        description="Skill classification: 'technical' or 'soft'.",
    )
    denominator: Optional[int] = Field(
        default=None,
        ge=0,
        description="Total postings inspected for skill extraction.",
    )


class SkillsAnalysis(BaseModel):
    """Skill demand breakdown separated into technical and soft skills."""

    technical_skills: list[SkillDemand] = Field(default_factory=list)
    soft_skills: list[SkillDemand] = Field(default_factory=list)
    top_skills: list[SkillDemand] = Field(default_factory=list)
    analyzed_postings: int = Field(default=0, ge=0)
    postings_with_descriptions: int = Field(default=0, ge=0)
    excluded_count: int = Field(default=0, ge=0)
    methodology_note: str = Field(
        default=(
            "Skills are counted at most once per posting from available titles and "
            "description snippets; mentions do not imply mandatory requirements."
        )
    )


class EmployerDemand(BaseModel):
    """Hiring activity summary for an individual employer in the retrieved dataset."""

    model_config = ConfigDict(str_strip_whitespace=True)

    employer_name: str = Field(..., min_length=1, description="Normalized company or employer name.")
    open_roles: int = Field(..., ge=1, description="Count of retrieved postings from this employer.")
    share_percentage: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Percentage share of unique retrieved postings.",
    )


class EmployerAnalysis(BaseModel):
    """Employer concentration and activity summary across retrieved postings."""

    unique_employers: int = Field(default=0, ge=0)
    postings_with_employer: int = Field(default=0, ge=0)
    excluded_missing_employer: int = Field(default=0, ge=0)
    total_unique_postings: int = Field(default=0, ge=0)
    top_employers: list[EmployerDemand] = Field(default_factory=list)
    methodology_note: str = Field(
        default="Counts reflect employer activity within the retrieved dataset only."
    )


class BreakdownCount(BaseModel):
    """Deterministic count and share entry for a hiring-demand dimension."""

    model_config = ConfigDict(str_strip_whitespace=True)

    label: str = Field(..., min_length=1)
    count: int = Field(..., ge=1)
    share_percentage: float = Field(..., ge=0.0, le=100.0)


class HiringDemandAnalysis(BaseModel):
    """Descriptive hiring-demand indicators derived strictly from retrieved postings."""

    unique_retrieved_postings: int = Field(default=0, ge=0)
    reported_total_available: Optional[int] = Field(default=None, ge=0)
    partial_results: bool = Field(default=False)
    by_employer: list[BreakdownCount] = Field(default_factory=list)
    by_employment_type: list[BreakdownCount] = Field(default_factory=list)
    by_category: list[BreakdownCount] = Field(default_factory=list)
    by_location: list[BreakdownCount] = Field(default_factory=list)
    by_experience_level: list[BreakdownCount] = Field(default_factory=list)
    demand_outlook: str = Field(
        default="Insufficient postings to evaluate hiring demand in this snapshot."
    )


class DataQualityReport(BaseModel):
    """Dataset coverage and exclusion metrics across Stage 5 analyzers."""

    total_retrieved_postings: int = Field(default=0, ge=0)
    unique_postings: int = Field(default=0, ge=0)
    postings_with_salary: int = Field(default=0, ge=0)
    postings_with_descriptions: int = Field(default=0, ge=0)
    postings_with_employer: int = Field(default=0, ge=0)
    salary_excluded_count: int = Field(default=0, ge=0)
    skills_excluded_count: int = Field(default=0, ge=0)
    employer_excluded_count: int = Field(default=0, ge=0)
    exclusion_reasons: dict[str, dict[str, int]] = Field(default_factory=dict)
    partial_results: bool = Field(default=False)


class MarketInsight(BaseModel):
    """Evidence-backed analytical observation grounded in deterministic metrics."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=1)
    insight: str = Field(..., min_length=1)
    supporting_evidence: list[str] = Field(default_factory=list)
    source: str = Field(default="deterministic")


class TalentMarketReport(BaseModel):
    """Structured market intelligence report produced at the end of Stage 5."""

    model_config = ConfigDict(str_strip_whitespace=True)

    report_generated_at: Optional[str] = Field(
        default=None,
        description="UTC ISO-8601 timestamp when the report was generated.",
    )
    role: Optional[str] = Field(default=None, description="Target job role researched.")
    location: Optional[str] = Field(default=None, description="Target location researched.")
    search_parameters: dict[str, Any] = Field(default_factory=dict)
    provider: str = Field(default="adzuna")
    retrieval_metadata: dict[str, Any] = Field(default_factory=dict)

    market_summary: str = Field(
        ...,
        min_length=1,
        description="Concise synthesis of observed dataset conditions for the target role and location.",
    )
    job_count: int = Field(
        ...,
        ge=0,
        description="Total number of unique deduplicated job postings analyzed.",
    )
    data_quality: DataQualityReport = Field(default_factory=DataQualityReport)
    salary_statistics: SalaryStatistics = Field(
        default_factory=SalaryStatistics,
        description="Primary comparable salary statistics summary.",
    )
    salary_analysis: SalaryAnalysis = Field(default_factory=SalaryAnalysis)
    top_skills: list[SkillDemand] = Field(
        default_factory=list,
        description="Most frequently mentioned skills ranked by mention count.",
    )
    skill_demand: SkillsAnalysis = Field(default_factory=SkillsAnalysis)
    top_employers: list[EmployerDemand] = Field(
        default_factory=list,
        description="Employers with the highest number of matching postings in the dataset.",
    )
    employer_demand: EmployerAnalysis = Field(default_factory=EmployerAnalysis)
    hiring_demand: HiringDemandAnalysis = Field(default_factory=HiringDemandAnalysis)
    market_insights: list[MarketInsight] = Field(default_factory=list)
    hiring_outlook: str = Field(
        ...,
        min_length=1,
        description="Grounded assessment of observed hiring demand and coverage limits.",
    )
    data_limitations: list[str] = Field(
        default_factory=list,
        description="Explicit caveats such as sample size limits or missing salary disclosures.",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="Explicit Stage 5 report limitations list.",
    )
