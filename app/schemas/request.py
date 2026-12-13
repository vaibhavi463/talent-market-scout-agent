"""Pydantic request, extraction, and search-planning schemas."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import SUPPORTED_ADZUNA_COUNTRIES

_VALID_WORK_MODES = {
    "remote": "remote",
    "wfh": "remote",
    "work from home": "remote",
    "hybrid": "hybrid",
    "on-site": "on-site",
    "onsite": "on-site",
    "on site": "on-site",
    "in-office": "on-site",
    "in office": "on-site",
}


def _validate_non_blank_text(value: Optional[str], field_name: str) -> Optional[str]:
    """Ensure optional or required string values are not blank when provided."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank.")
    return cleaned


def _blank_to_none(value: Optional[str]) -> Optional[str]:
    """Normalize empty or placeholder strings from LLM output to None."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"null", "none", "n/a", "unknown"}:
        return None
    return cleaned


def _normalize_work_mode(value: Optional[str]) -> Optional[str]:
    cleaned = _blank_to_none(value)
    if cleaned is None:
        return None
    return _VALID_WORK_MODES.get(cleaned.lower(), cleaned.lower())


def _normalize_currency(value: Optional[str]) -> Optional[str]:
    cleaned = _blank_to_none(value)
    if cleaned is None:
        return None
    upper = cleaned.upper()
    symbol_map = {"$": "USD", "£": "GBP", "€": "EUR", "₹": "INR"}
    upper = symbol_map.get(upper, upper)
    if len(upper) == 3 and upper.isalpha():
        return upper
    return None


class TalentSearchRequest(BaseModel):
    """Validated hiring search request used before planning and calling job tools."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Target job title or role to scout (e.g., 'Data Analyst').",
    )
    location: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Target hiring city, metro, region, or 'Remote'.",
    )
    experience_level: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=60,
        description="Optional seniority filter (e.g., 'Senior', 'Mid-level').",
    )
    employment_type: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=60,
        description="Optional employment arrangement (e.g., 'Full-time', 'Contract').",
    )
    work_mode: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=30,
        description="Optional work arrangement ('remote', 'hybrid', or 'on-site').",
    )
    currency: Optional[str] = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="Optional ISO-4217 currency preference (e.g., 'USD', 'INR', 'GBP').",
    )

    @field_validator("role", "location")
    @classmethod
    def _reject_blank_required(cls, value: str, info) -> str:
        cleaned = _validate_non_blank_text(value, info.field_name)
        assert cleaned is not None
        return cleaned

    @field_validator("experience_level", "employment_type")
    @classmethod
    def _reject_blank_optional(cls, value: Optional[str], info) -> Optional[str]:
        return _validate_non_blank_text(value, info.field_name)

    @field_validator("work_mode", mode="before")
    @classmethod
    def _clean_work_mode(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("work_mode cannot be blank.")
            return _normalize_work_mode(value)
        return value

    @field_validator("currency", mode="before")
    @classmethod
    def _clean_currency(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("currency cannot be blank.")
            normalized = _normalize_currency(cleaned)
            if normalized is None:
                raise ValueError("currency must be a 3-letter ISO-4217 code (e.g., USD, INR, GBP).")
            return normalized
        return value


class RequestExtractionResult(BaseModel):
    """Structured extraction output returned by Gemini when parsing user queries."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: Optional[str] = Field(
        default=None,
        description="Specific job title or role explicitly stated by the user, or null.",
    )
    location: Optional[str] = Field(
        default=None,
        description="Specific geographic location or 'Remote' stated by the user, or null.",
    )
    experience_level: Optional[str] = Field(
        default=None,
        description="Seniority level explicitly stated by the user, or null.",
    )
    employment_type: Optional[str] = Field(
        default=None,
        description="Employment type (e.g., Full-time, Contract) explicitly stated, or null.",
    )
    work_mode: Optional[str] = Field(
        default=None,
        description="Work mode preference ('remote', 'hybrid', 'on-site') if stated, or null.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Preferred 3-letter ISO-4217 currency code (e.g., USD, INR, GBP) if stated, or null.",
    )
    is_ambiguous: bool = Field(
        default=False,
        description="True when role or location is missing, overly broad (e.g., 'Engineer', 'Texas'), or unclear.",
    )
    ambiguous_fields: list[str] = Field(
        default_factory=list,
        description="List of fields that are missing or too broad (e.g., ['role', 'location']).",
    )
    clarification_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 concise, targeted clarifying questions when is_ambiguous is true.",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Primary clarifying question (auto-populated from clarification_questions).",
    )

    @field_validator(
        "role",
        "location",
        "experience_level",
        "employment_type",
        "clarification_question",
        mode="before",
    )
    @classmethod
    def _normalize_nullable_strings(cls, value: Optional[str]) -> Optional[str]:
        return _blank_to_none(value) if isinstance(value, str) or value is None else value

    @field_validator("work_mode", mode="before")
    @classmethod
    def _normalize_extracted_work_mode(cls, value: Optional[str]) -> Optional[str]:
        return _normalize_work_mode(value) if isinstance(value, str) or value is None else value

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_extracted_currency(cls, value: Optional[str]) -> Optional[str]:
        return _normalize_currency(value) if isinstance(value, str) or value is None else value

    @model_validator(mode="after")
    def _sync_clarification_questions(self) -> "RequestExtractionResult":
        cleaned_questions = [q.strip() for q in self.clarification_questions if isinstance(q, str) and q.strip()][:3]
        if not cleaned_questions and self.clarification_question:
            cleaned_questions = [self.clarification_question]
        self.clarification_questions = cleaned_questions
        if not self.clarification_question and cleaned_questions:
            self.clarification_question = cleaned_questions[0]
        return self


class SearchPlan(BaseModel):
    """Structured search plan drafted prior to LLM tool calling."""

    model_config = ConfigDict(str_strip_whitespace=True)

    primary_role: str = Field(..., min_length=2, max_length=120)
    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="1 to 4 targeted title variants to query across the jobs API.",
    )
    location: str = Field(..., min_length=2, max_length=120)
    country_code: str = Field(
        default="gb",
        min_length=2,
        max_length=2,
        description="2-letter Adzuna country code resolved from location.",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Lookback window in days for posting freshness.",
    )
    target_postings: int = Field(
        default=60,
        ge=10,
        le=300,
        description="Target number of unique postings to collect.",
    )
    min_postings_threshold: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Minimum postings required before broadening the search.",
    )
    employment_type: Optional[str] = Field(default=None)
    work_mode: Optional[str] = Field(default=None)
    target_currency: str = Field(
        default="USD",
        min_length=3,
        max_length=3,
        description="Target ISO-4217 currency for normalized compensation reporting.",
    )
    rationale: str = Field(
        default="Search plan targeting primary role and close title variants.",
        min_length=1,
    )

    @field_validator("country_code")
    @classmethod
    def _validate_country_code(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in SUPPORTED_ADZUNA_COUNTRIES:
            raise ValueError(f"Unsupported Adzuna country_code '{value}'.")
        return cleaned

    @field_validator("target_currency")
    @classmethod
    def _validate_target_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError("target_currency must be a 3-letter ISO-4217 code.")
        return cleaned
