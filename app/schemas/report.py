"""Pydantic output schemas for structured talent market intelligence briefs."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


class PostingSkillExtraction(BaseModel):
    """Per-posting skill and relevance extraction returned by batched LLM analysis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    posting_id: str = Field(..., min_length=1)
    is_relevant: bool = Field(default=True)
    skills: list[str] = Field(default_factory=list)


class BatchExtractionOutput(BaseModel):
    """Structured output for one parallel posting analysis batch."""

    model_config = ConfigDict(str_strip_whitespace=True)

    batch_id: int = Field(default=0, ge=0)
    extractions: list[PostingSkillExtraction] = Field(default_factory=list)
    synonym_merges: dict[str, str] = Field(default_factory=dict)


class SalaryStatistics(BaseModel):
    """Aggregated compensation metrics for a comparable cohort of job postings."""

    model_config = ConfigDict(str_strip_whitespace=True)

    currency: Optional[str] = Field(
        default=None,
        min_length=3,
        max_length=10,
        description="ISO-4217 currency code for this compensation cohort.",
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
    p25_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="25th percentile salary (lower bound of middle 50%).",
    )
    median_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Median observed salary in this comparable cohort.",
    )
    p75_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="75th percentile salary (upper bound of middle 50%).",
    )
    mean_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Mean observed salary in this comparable cohort.",
    )
    max_salary: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum observed salary in this comparable cohort.",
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
            ("p25_salary", self.p25_salary),
            ("median_salary", self.median_salary),
            ("p75_salary", self.p75_salary),
            ("mean_salary", self.mean_salary),
        ):
            if stat_value is None:
                continue
            if self.min_salary is not None and stat_value < self.min_salary:
                raise ValueError(f"{stat_name} cannot be less than min_salary.")
            if self.max_salary is not None and stat_value > self.max_salary:
                raise ValueError(f"{stat_name} cannot exceed max_salary.")

        if (
            self.p25_salary is not None
            and self.median_salary is not None
            and self.p25_salary > self.median_salary
        ):
            raise ValueError("p25_salary cannot exceed median_salary.")
        if (
            self.median_salary is not None
            and self.p75_salary is not None
            and self.median_salary > self.p75_salary
        ):
            raise ValueError("median_salary cannot exceed p75_salary.")

        return self


class SalaryAnalysis(BaseModel):
    """Complete compensation analysis normalized to one currency and annual period."""

    primary_statistics: SalaryStatistics = Field(
        default_factory=SalaryStatistics,
        description="Primary comparable cohort (preferring explicit non-predicted annual salaries).",
    )
    cohorts: list[SalaryStatistics] = Field(
        default_factory=list,
        description="All comparable salary cohorts separated by currency, period, and prediction flag.",
    )
    target_currency: Optional[str] = Field(default=None)
    target_period: str = Field(default="annual")
    pay_disclosure_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    conversion_assumptions: list[str] = Field(default_factory=list)
    total_postings: int = Field(default=0, ge=0)
    postings_with_salary: int = Field(default=0, ge=0)
    explicit_salary_postings: int = Field(default=0, ge=0)
    predicted_salary_postings: int = Field(default=0, ge=0)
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
        description="Skill classification: 'technical', 'soft', or 'domain'.",
    )
    denominator: Optional[int] = Field(
        default=None,
        ge=0,
        description="Total postings inspected for skill extraction.",
    )


class SkillsAnalysis(BaseModel):
    """Skill demand breakdown separated into technical/domain and soft skills."""

    technical_skills: list[SkillDemand] = Field(default_factory=list)
    soft_skills: list[SkillDemand] = Field(default_factory=list)
    top_skills: list[SkillDemand] = Field(default_factory=list)
    analyzed_postings: int = Field(default=0, ge=0)
    postings_with_descriptions: int = Field(default=0, ge=0)
    excluded_count: int = Field(default=0, ge=0)
    extraction_method: str = Field(default="taxonomy_regex")
    synonym_merges: dict[str, str] = Field(default_factory=dict)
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


class RecencyMetrics(BaseModel):
    """Posting freshness and age distribution derived from normalized created_at dates."""

    postings_with_dates: int = Field(default=0, ge=0)
    posted_last_7_days: int = Field(default=0, ge=0)
    posted_last_14_days: int = Field(default=0, ge=0)
    posted_last_30_days: int = Field(default=0, ge=0)
    median_posting_age_days: Optional[float] = Field(default=None, ge=0.0)
    newest_posting_date: Optional[str] = Field(default=None)
    oldest_posting_date: Optional[str] = Field(default=None)
    recency_summary: str = Field(default="Posting publication dates were unavailable.")


class HiringDemandAnalysis(BaseModel):
    """Descriptive hiring-demand and recency indicators derived from retrieved postings."""

    unique_retrieved_postings: int = Field(default=0, ge=0)
    reported_total_available: Optional[int] = Field(default=None, ge=0)
    partial_results: bool = Field(default=False)
    recency: RecencyMetrics = Field(default_factory=RecencyMetrics)
    by_employer: list[BreakdownCount] = Field(default_factory=list)
    by_employment_type: list[BreakdownCount] = Field(default_factory=list)
    by_category: list[BreakdownCount] = Field(default_factory=list)
    by_location: list[BreakdownCount] = Field(default_factory=list)
    by_experience_level: list[BreakdownCount] = Field(default_factory=list)
    demand_outlook: str = Field(
        default="Insufficient postings to evaluate hiring demand in this snapshot."
    )


class DataQualityReport(BaseModel):
    """Dataset coverage and exclusion metrics across market analyzers."""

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
    """Evidence-backed analytical observation with explicit confidence tag and backing count."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=1)
    insight: str = Field(..., min_length=1)
    confidence: ConfidenceLevel = Field(
        default="Low",
        description="Evidence confidence level: High, Medium, or Low.",
    )
    posting_count: int = Field(
        default=0,
        ge=0,
        description="Number of postings backing this insight.",
    )
    confidence_reason: str = Field(
        default="",
        description="Explicit justification for the assigned confidence level.",
    )
    supporting_evidence: list[str] = Field(default_factory=list)
    source: str = Field(default="deterministic")


class BriefRecommendations(BaseModel):
    """Actionable recruiting recommendations grounded in analyzed postings."""

    model_config = ConfigDict(str_strip_whitespace=True)

    suggested_job_title: str = Field(..., min_length=1)
    salary_band: str = Field(..., min_length=1)
    top_skills_to_lead_with: list[str] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)


class HiringOutlook(BaseModel):
    """Structured hiring outlook rating paired with a concise one-line rationale."""

    model_config = ConfigDict(str_strip_whitespace=True)

    rating: HiringOutlookRating
    reason: str = Field(..., min_length=1)


class ClarificationQA(BaseModel):
    """Recorded human-in-the-loop question and answer exchange."""

    model_config = ConfigDict(str_strip_whitespace=True)

    attempt: int = Field(..., ge=1)
    questions: list[str] = Field(default_factory=list)
    answer: str = Field(default="")


class RunNotes(BaseModel):
    """Transparent audit trail of clarifications, retries, tool calls, and assumptions."""

    questions_and_answers: list[ClarificationQA] = Field(default_factory=list)
    postings_fetched: int = Field(default=0, ge=0)
    postings_deduplicated: int = Field(default=0, ge=0)
    postings_filtered_irrelevant: int = Field(default=0, ge=0)
    postings_analyzed: int = Field(default=0, ge=0)
    search_retries: int = Field(default=0, ge=0)
    broadening_applied: list[str] = Field(default_factory=list)
    tool_calls_count: int = Field(default=0, ge=0)
    batches_processed: int = Field(default=0, ge=0)
    assumptions: list[str] = Field(default_factory=list)
    recalled_preferences: dict[str, Any] = Field(default_factory=dict)
    confidence_thresholds: dict[str, str] = Field(
        default_factory=lambda: {
            "High": ">=20 backing postings, >=40% coverage, complete non-partial retrieval",
            "Medium": "5-19 backing postings, or >=20 postings with <40% coverage / partial retrieval / broadening",
            "Low": "<5 backing postings or insufficient comparable observations",
        }
    )


class TalentMarketReport(BaseModel):
    """Structured market intelligence brief containing all five assessment sections."""

    model_config = ConfigDict(str_strip_whitespace=True)

    report_generated_at: Optional[str] = Field(
        default=None,
        description="UTC ISO-8601 timestamp when the report was generated.",
    )
    role: Optional[str] = Field(default=None, description="Target job role researched.")
    location: Optional[str] = Field(default=None, description="Target location researched.")
    search_parameters: dict[str, Any] = Field(default_factory=dict)
    search_plan: Optional[dict[str, Any]] = Field(default=None)
    provider: str = Field(default="adzuna")
    retrieval_metadata: dict[str, Any] = Field(default_factory=dict)

    # 1. Summary
    market_summary: str = Field(
        ...,
        min_length=1,
        description="2-3 sentence client-ready synthesis of observed market conditions.",
    )
    job_count: int = Field(
        ...,
        ge=0,
        description="Total number of unique deduplicated job postings analyzed.",
    )

    # 2. Insights (with Confidence tags & posting counts)
    market_insights: list[MarketInsight] = Field(default_factory=list)

    # 3. Recommendations
    recommendations: Optional[BriefRecommendations] = Field(default=None)

    # 4. Hiring Outlook (3-value enum + one-line reason; hiring_outlook retained for back-compat)
    outlook: Optional[HiringOutlook] = Field(default=None)
    hiring_outlook: str = Field(
        ...,
        min_length=1,
        description="One-line grounded hiring outlook summary.",
    )

    # 5. Run Notes & Limitations
    run_notes: RunNotes = Field(default_factory=RunNotes)
    limitations: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)

    # Supporting structured analytics
    data_quality: DataQualityReport = Field(default_factory=DataQualityReport)
    salary_statistics: SalaryStatistics = Field(default_factory=SalaryStatistics)
    salary_analysis: SalaryAnalysis = Field(default_factory=SalaryAnalysis)
    top_skills: list[SkillDemand] = Field(default_factory=list)
    skill_demand: SkillsAnalysis = Field(default_factory=SkillsAnalysis)
    top_employers: list[EmployerDemand] = Field(default_factory=list)
    employer_demand: EmployerAnalysis = Field(default_factory=EmployerAnalysis)
    hiring_demand: HiringDemandAnalysis = Field(default_factory=HiringDemandAnalysis)
