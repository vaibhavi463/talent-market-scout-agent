"""Centralized Gemini LLM helpers with automatic fallback model and structured-output retry."""

from typing import Any, Optional, Sequence, TypeVar

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from app.core.config import Settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def sanitize_secret(message: str, secret: str) -> str:
    """Redact any accidental occurrence of an API secret from error text."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def create_gemini_chat_model(
    settings: Settings,
    *,
    model_name: Optional[str] = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI client without exposing secrets."""
    target_model = (model_name or settings.gemini_model).strip()
    kwargs: dict[str, Any] = {
        "model": target_model,
        "google_api_key": settings.require_google_api_key(),
        "timeout": settings.gemini_timeout_seconds,
        "max_retries": settings.gemini_max_retries,
    }
    # Gemini 2.5 / 3.x models use fixed sampling defaults; omit temperature to avoid warnings.
    if not target_model.startswith(("gemini-2.5", "gemini-3.")):
        kwargs["temperature"] = settings.gemini_temperature
    return ChatGoogleGenerativeAI(**kwargs)


def _candidate_models(settings: Settings) -> list[str]:
    models = [settings.gemini_model]
    if settings.gemini_fallback_model and settings.gemini_fallback_model != settings.gemini_model:
        models.append(settings.gemini_fallback_model)
    return models


def invoke_structured_with_fallback(
    messages: Sequence[Any],
    schema: type[SchemaT],
    settings: Settings,
) -> tuple[SchemaT, str]:
    """Invoke Gemini structured output, retrying with fallback model on error or bad schema."""
    last_exc: Optional[Exception] = None
    for model_name in _candidate_models(settings):
        try:
            llm = create_gemini_chat_model(settings, model_name=model_name)
            runnable = llm.with_structured_output(schema)
            raw = runnable.invoke(messages)
            if isinstance(raw, schema):
                return raw, model_name
            if isinstance(raw, dict):
                return schema.model_validate(raw), model_name
            raise ValueError(
                f"Model '{model_name}' returned unexpected output type: {type(raw).__name__}."
            )
        except (ValidationError, ValueError, TimeoutError, Exception) as exc:  # noqa: BLE001
            last_exc = exc
            continue

    assert last_exc is not None
    raise last_exc


def invoke_tools_with_fallback(
    messages: Sequence[Any],
    tools: Sequence[Any],
    settings: Settings,
) -> tuple[Any, str]:
    """Invoke Gemini with bound LangChain tools, retrying with fallback model on error."""
    last_exc: Optional[Exception] = None
    for model_name in _candidate_models(settings):
        try:
            llm = create_gemini_chat_model(settings, model_name=model_name)
            bound = llm.bind_tools(list(tools))
            response = bound.invoke(messages)
            return response, model_name
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue

    assert last_exc is not None
    raise last_exc
