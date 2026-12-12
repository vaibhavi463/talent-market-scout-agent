"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
from typing import Optional

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDER_KEYS = {
    "",
    "your_google_api_key_here",
    "your-google-api-key-here",
    "changeme",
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
        default="gemini-2.5-flash",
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

    @field_validator("gemini_model")
    @classmethod
    def _validate_gemini_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("GEMINI_MODEL must be a non-empty model identifier.")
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

    def safe_summary(self) -> dict[str, object]:
        """Return a log-safe configuration summary without exposing secrets."""
        return {
            "gemini_model": self.gemini_model,
            "gemini_temperature": self.gemini_temperature,
            "gemini_timeout_seconds": self.gemini_timeout_seconds,
            "max_clarification_attempts": self.max_clarification_attempts,
            "google_api_key_configured": self.has_google_api_key(),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from `.env` and environment."""
    return Settings()
