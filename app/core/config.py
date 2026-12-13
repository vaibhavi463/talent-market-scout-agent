"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
from typing import Optional

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDER_KEYS = {
    "",
    "your_google_api_key_here",
    "your-google-api-key-here",
    "your_adzuna_app_id_here",
    "your_adzuna_app_key_here",
    "changeme",
}

SUPPORTED_ADZUNA_COUNTRIES = {
    "at",
    "au",
    "be",
    "br",
    "ca",
    "ch",
    "de",
    "es",
    "fr",
    "gb",
    "in",
    "it",
    "mx",
    "nl",
    "nz",
    "pl",
    "ru",
    "sg",
    "us",
    "za",
}


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


class Settings(BaseSettings):
    """Validated application settings sourced from environment and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    google_api_key: Optional[SecretStr] = Field(
        default=None,
        alias="GOOGLE_API_KEY",
        description="Google Gemini API key. Never logged or serialized in plaintext.",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        alias="GEMINI_MODEL",
        description="Default Gemini model identifier for LLM stages.",
    )
    gemini_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        alias="GEMINI_TEMPERATURE",
        description="Sampling temperature for Gemini structured extraction.",
    )
    gemini_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        alias="GEMINI_TIMEOUT_SECONDS",
        description="Request timeout in seconds for Gemini API calls.",
    )
    gemini_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        alias="GEMINI_MAX_RETRIES",
        description="Maximum automatic retries for transient Gemini API failures.",
    )
    max_clarification_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        alias="MAX_CLARIFICATION_ATTEMPTS",
        description="Maximum Human-in-the-Loop clarification cycles per session.",
    )

    # Adzuna Jobs API settings (Stage 4)
    adzuna_app_id: Optional[str] = Field(
        default=None,
        alias="ADZUNA_APP_ID",
        description="Adzuna API application ID.",
    )
    adzuna_app_key: Optional[SecretStr] = Field(
        default=None,
        alias="ADZUNA_APP_KEY",
        description="Adzuna API application key. Never logged or exposed.",
    )
    adzuna_country: str = Field(
        default="gb",
        alias="ADZUNA_COUNTRY",
        description="Explicit 2-letter Adzuna country code (e.g., 'gb', 'us', 'de').",
    )
    adzuna_results_per_page: int = Field(
        default=20,
        ge=1,
        le=50,
        alias="ADZUNA_RESULTS_PER_PAGE",
        description="Number of job postings requested per Adzuna page (1-50).",
    )
    adzuna_max_pages: int = Field(
        default=3,
        ge=1,
        le=20,
        alias="ADZUNA_MAX_PAGES",
        description="Maximum number of pages fetched per Adzuna search.",
    )
    adzuna_timeout_seconds: float = Field(
        default=20.0,
        gt=0.0,
        alias="ADZUNA_TIMEOUT_SECONDS",
        description="HTTP request timeout in seconds for Adzuna API calls.",
    )
    adzuna_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        alias="ADZUNA_MAX_RETRIES",
        description="Maximum retries for transient Adzuna HTTP failures (429/5xx/network).",
    )

    # Market analysis & reporting settings (Stage 5)
    enable_llm_insights: bool = Field(
        default=True,
        alias="ENABLE_LLM_INSIGHTS",
        description="Enable optional Gemini insight synthesis with deterministic fallback.",
    )
    reports_output_dir: str = Field(
        default="outputs",
        alias="REPORTS_OUTPUT_DIR",
        description="Directory where exported JSON and Markdown reports are saved.",
    )

    @field_validator("gemini_model")
    @classmethod
    def _validate_gemini_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("GEMINI_MODEL must be a non-empty model identifier.")
        return cleaned

    @field_validator("adzuna_country")
    @classmethod
    def _validate_adzuna_country(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in SUPPORTED_ADZUNA_COUNTRIES:
            supported = ", ".join(sorted(SUPPORTED_ADZUNA_COUNTRIES))
            raise ValueError(
                f"Invalid ADZUNA_COUNTRY '{value}'. Expected one of: {supported}."
            )
        return cleaned

    def has_google_api_key(self) -> bool:
        """Return True if a non-placeholder GOOGLE_API_KEY is configured."""
        if self.google_api_key is None:
            return False
        raw = self.google_api_key.get_secret_value().strip()
        return raw.lower() not in _PLACEHOLDER_KEYS

    def require_google_api_key(self) -> str:
        """Return the configured Gemini API key or raise ConfigurationError."""
        if not self.has_google_api_key():
            raise ConfigurationError(
                "GOOGLE_API_KEY is missing or still set to a placeholder. "
                "Set a valid key in your `.env` file before invoking Gemini."
            )
        assert self.google_api_key is not None
        return self.google_api_key.get_secret_value().strip()

    def has_adzuna_credentials(self) -> bool:
        """Return True if both ADZUNA_APP_ID and ADZUNA_APP_KEY are configured."""
        if not self.adzuna_app_id or self.adzuna_app_key is None:
            return False
        app_id = self.adzuna_app_id.strip()
        app_key = self.adzuna_app_key.get_secret_value().strip()
        return (
            app_id.lower() not in _PLACEHOLDER_KEYS
            and app_key.lower() not in _PLACEHOLDER_KEYS
        )

    def require_adzuna_credentials(self) -> tuple[str, str]:
        """Return (app_id, app_key) for Adzuna or raise ConfigurationError."""
        if not self.has_adzuna_credentials():
            raise ConfigurationError(
                "Adzuna credentials are missing or still set to placeholders. "
                "Set ADZUNA_APP_ID and ADZUNA_APP_KEY in your `.env` file before searching jobs."
            )
        assert self.adzuna_app_id is not None
        assert self.adzuna_app_key is not None
        return self.adzuna_app_id.strip(), self.adzuna_app_key.get_secret_value().strip()

    def safe_summary(self) -> dict[str, object]:
        """Return a log-safe configuration summary without exposing secrets."""
        return {
            "gemini_model": self.gemini_model,
            "gemini_temperature": self.gemini_temperature,
            "gemini_timeout_seconds": self.gemini_timeout_seconds,
            "max_clarification_attempts": self.max_clarification_attempts,
            "google_api_key_configured": self.has_google_api_key(),
            "adzuna_country": self.adzuna_country,
            "adzuna_results_per_page": self.adzuna_results_per_page,
            "adzuna_max_pages": self.adzuna_max_pages,
            "adzuna_configured": self.has_adzuna_credentials(),
            "enable_llm_insights": self.enable_llm_insights,
            "reports_output_dir": self.reports_output_dir,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from `.env` and environment."""
    return Settings()
