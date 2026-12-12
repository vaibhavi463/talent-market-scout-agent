"""Pydantic request and LLM extraction schemas for talent market search."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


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


class TalentSearchRequest(BaseModel):
    """Validated hiring search request used before calling external job tools."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Target job title or role to scout (e.g., 'Backend Engineer').",
    )
    location: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Target hiring city, region, country, or 'Remote'.",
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


class RequestExtractionResult(BaseModel):
    """Structured extraction output returned by Gemini when parsing user queries."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: Optional[str] = Field(
        default=None,
        description="Specific job title or role explicitly stated by the user, or null.",
    )
    location: Optional[str] = Field(
        default=None,
        description="Geographic location or 'Remote' explicitly stated by the user, or null.",
    )
    experience_level: Optional[str] = Field(
        default=None,
        description="Seniority level explicitly stated by the user, or null.",
    )
    employment_type: Optional[str] = Field(
        default=None,
        description="Employment type (e.g. Full-time, Contract) explicitly stated, or null.",
    )
    is_ambiguous: bool = Field(
        default=False,
        description="True when role or location is missing, vague, or overly broad.",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Concise question requesting only the missing or ambiguous details.",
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
