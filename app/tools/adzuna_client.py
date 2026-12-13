"""HTTPX client for querying the official Adzuna Jobs Search API."""

from dataclasses import dataclass, field
import re
import time
from typing import Any, Optional

import httpx

from app.core.config import SUPPORTED_ADZUNA_COUNTRIES, Settings

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

_EMPLOYMENT_FLAG_MAP: dict[str, str] = {
    "full-time": "full_time",
    "full time": "full_time",
    "full_time": "full_time",
    "part-time": "part_time",
    "part time": "part_time",
    "part_time": "part_time",
    "permanent": "permanent",
    "perm": "permanent",
    "contract": "contract",
    "contractor": "contract",
}

_QUERY_STRING_RE = re.compile(r"(app_id|app_key)=[^&\s'\"]+", re.IGNORECASE)
_MAX_RETRY_AFTER_SECONDS = 5.0


class AdzunaAPIError(RuntimeError):
    """Base exception for Adzuna API communication and validation errors."""


class AdzunaBadRequestError(AdzunaAPIError):
    """Raised on HTTP 400 invalid search parameters (non-retryable)."""


class AdzunaAuthError(AdzunaAPIError):
    """Raised on HTTP 401 or 403 authentication/authorization failures (non-retryable)."""


class AdzunaRateLimitError(AdzunaAPIError):
    """Raised on HTTP 429 rate-limit responses."""


class AdzunaServerError(AdzunaAPIError):
    """Raised on HTTP 5xx upstream Adzuna server errors."""


class AdzunaNetworkError(AdzunaAPIError):
    """Raised on network timeouts or connection errors."""


class AdzunaResponseError(AdzunaAPIError):
    """Raised when the API returns invalid JSON or an unexpected payload shape."""


@dataclass
class AdzunaFetchResult:
    """Container for raw paginated Adzuna job results and fetch metadata."""

    raw_results: list[dict[str, Any]] = field(default_factory=list)
    total_available: Optional[int] = None
    pages_fetched: int = 0
    partial_results: bool = False
    country: str = "gb"
    errors: list[str] = field(default_factory=list)


def _redact_secrets(message: str, app_id: str, app_key: str) -> str:
    """Strip Adzuna credentials and query-string secrets from error text."""
    redacted = _QUERY_STRING_RE.sub(r"\1=[REDACTED]", message)
    if app_id:
        redacted = redacted.replace(app_id, "[REDACTED]")
    if app_key:
        redacted = redacted.replace(app_key, "[REDACTED]")
    return redacted


def map_employment_type_param(employment_type: Optional[str]) -> dict[str, int]:
    """Map an explicit employment_type string to the supported Adzuna flag, if any."""
    if not employment_type:
        return {}
    key = employment_type.strip().lower()
    flag = _EMPLOYMENT_FLAG_MAP.get(key)
    return {flag: 1} if flag else {}


def _parse_retry_after(response: httpx.Response) -> Optional[float]:
    """Parse numeric HTTP Retry-After header bounded to _MAX_RETRY_AFTER_SECONDS."""
    raw = response.headers.get("Retry-After")
    if not raw:
        return None
    try:
        delay = float(raw.strip())
    except ValueError:
        return None
    if delay < 0:
        return None
    return min(delay, _MAX_RETRY_AFTER_SECONDS)


class AdzunaClient:
    """Synchronous HTTPX client for the Adzuna `/v1/api/jobs/{country}/search/{page}` API."""

    def __init__(
        self,
        *,
        app_id: str,
        app_key: str,
        country: str = "gb",
        results_per_page: int = 50,
        max_pages: int = 5,
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.75,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        if not app_id.strip() or not app_key.strip():
            raise ValueError("Adzuna app_id and app_key must be non-empty.")
        self._app_id = app_id.strip()
        self._app_key = app_key.strip()
        self.country = country.strip().lower()
        self.results_per_page = results_per_page
        self.max_pages = max_pages
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._transport = transport

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> "AdzunaClient":
        """Construct an AdzunaClient from validated application Settings."""
        app_id, app_key = settings.require_adzuna_credentials()
        return cls(
            app_id=app_id,
            app_key=app_key,
            country=settings.adzuna_country,
            results_per_page=settings.adzuna_results_per_page,
            max_pages=settings.adzuna_max_pages,
            timeout_seconds=settings.adzuna_timeout_seconds,
            max_retries=settings.adzuna_max_retries,
            retry_backoff_seconds=settings.adzuna_retry_backoff_seconds,
            transport=transport,
        )

    def _resolve_country(self, country: Optional[str]) -> str:
        active = (country or self.country).strip().lower()
        if active not in SUPPORTED_ADZUNA_COUNTRIES:
            raise AdzunaBadRequestError(
                f"Unsupported Adzuna country code '{active}'."
            )
        return active

    def build_search_url(self, page: int, *, country: Optional[str] = None) -> str:
        """Build the official Adzuna search URL for a 1-based page number."""
        if page < 1:
            raise ValueError("Adzuna page number must be >= 1.")
        active_country = self._resolve_country(country)
        return f"{ADZUNA_BASE_URL}/{active_country}/search/{page}"

    def build_query_params(
        self,
        *,
        role: str,
        location: str,
        employment_type: Optional[str] = None,
        max_days_old: Optional[int] = None,
        salary_min: Optional[int] = None,
        salary_max: Optional[int] = None,
        sort_by: Optional[str] = None,
    ) -> dict[str, Any]:
        """Construct Adzuna query parameters without modifying original role/location."""
        params: dict[str, Any] = {
            "app_id": self._app_id,
            "app_key": self._app_key,
            "results_per_page": self.results_per_page,
            "what": role,
            "where": location,
        }
        params.update(map_employment_type_param(employment_type))
        if max_days_old is not None and max_days_old >= 1:
            params["max_days_old"] = int(max_days_old)
        if salary_min is not None:
            params["salary_min"] = salary_min
        if salary_max is not None:
            params["salary_max"] = salary_max
        if sort_by:
            params["sort_by"] = sort_by.strip()
        return params

    def _parse_response(self, response: httpx.Response, page: int) -> dict[str, Any]:
        """Classify HTTP status codes and validate the JSON response structure."""
        status = response.status_code
        if status == 400:
            raise AdzunaBadRequestError(
                f"Adzuna API rejected search parameters (HTTP 400 on page {page})."
            )
        if status in (401, 403):
            raise AdzunaAuthError(
                f"Adzuna authentication failed (HTTP {status}). Verify ADZUNA_APP_ID and ADZUNA_APP_KEY."
            )
        if status == 429:
            raise AdzunaRateLimitError(
                f"Adzuna API rate limit exceeded (HTTP 429 on page {page})."
            )
        if status >= 500:
            raise AdzunaServerError(
                f"Adzuna API server error (HTTP {status} on page {page})."
            )
        if status >= 400:
            raise AdzunaAPIError(
                f"Adzuna API returned unexpected HTTP {status} on page {page}."
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise AdzunaResponseError(
                f"Adzuna API returned invalid JSON on page {page}."
            ) from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise AdzunaResponseError(
                f"Adzuna API returned unexpected response schema on page {page}."
            )
        return payload

    def _sleep_before_retry(self, attempt: int, retry_after: Optional[float] = None) -> None:
        if self.retry_backoff_seconds <= 0.0:
            return
        delay = (
            retry_after
            if retry_after is not None
            else min(self.retry_backoff_seconds * (2**attempt), _MAX_RETRY_AFTER_SECONDS)
        )
        if delay > 0:
            time.sleep(delay)

    def _fetch_page(
        self,
        client: httpx.Client,
        page: int,
        params: dict[str, Any],
        *,
        country: Optional[str] = None,
    ) -> dict[str, Any]:
        """Fetch a single Adzuna page with bounded backoff retries for transient errors only."""
        url = self.build_search_url(page, country=country)
        last_error: Optional[AdzunaAPIError] = None

        for attempt in range(self.max_retries + 1):
            retry_after: Optional[float] = None
            try:
                response = client.get(url, params=params)
                if response.status_code == 429:
                    retry_after = _parse_retry_after(response)
                return self._parse_response(response, page=page)
            except (AdzunaBadRequestError, AdzunaAuthError, AdzunaResponseError):
                raise
            except (AdzunaRateLimitError, AdzunaServerError) as exc:
                last_error = exc
            except httpx.TimeoutException as exc:
                safe_msg = _redact_secrets(
                    str(exc) or "request timed out", self._app_id, self._app_key
                )
                last_error = AdzunaNetworkError(
                    f"Adzuna request timed out on page {page}: {safe_msg}"
                )
            except httpx.RequestError as exc:
                safe_msg = _redact_secrets(
                    str(exc) or "connection error", self._app_id, self._app_key
                )
                last_error = AdzunaNetworkError(
                    f"Adzuna network error on page {page}: {safe_msg}"
                )

            if attempt >= self.max_retries:
                break
            self._sleep_before_retry(attempt, retry_after=retry_after)

        assert last_error is not None
        raise last_error

    def search_jobs(
        self,
        *,
        role: str,
        location: str,
        country: Optional[str] = None,
        employment_type: Optional[str] = None,
        max_days_old: Optional[int] = None,
        max_pages: Optional[int] = None,
        salary_min: Optional[int] = None,
        salary_max: Optional[int] = None,
        sort_by: Optional[str] = None,
    ) -> AdzunaFetchResult:
        """Fetch bounded paginated job results from Adzuna."""
        active_country = self._resolve_country(country)
        effective_max_pages = max(1, max_pages) if max_pages is not None else self.max_pages
        params = self.build_query_params(
            role=role,
            location=location,
            employment_type=employment_type,
            max_days_old=max_days_old,
            salary_min=salary_min,
            salary_max=salary_max,
            sort_by=sort_by,
        )

        result = AdzunaFetchResult(country=active_country)
        client_kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        with httpx.Client(**client_kwargs) as client:
            for page in range(1, effective_max_pages + 1):
                try:
                    payload = self._fetch_page(
                        client,
                        page=page,
                        params=params,
                        country=active_country,
                    )
                except AdzunaAPIError as exc:
                    if page == 1:
                        raise
                    result.partial_results = True
                    result.errors.append(
                        _redact_secrets(str(exc), self._app_id, self._app_key)
                    )
                    break

                result.pages_fetched += 1
                raw_count = payload.get("count")
                if isinstance(raw_count, int) and raw_count >= 0:
                    result.total_available = raw_count

                page_items = [item for item in payload["results"] if isinstance(item, dict)]
                if not page_items:
                    break

                result.raw_results.extend(page_items)

                if (
                    result.total_available is not None
                    and len(result.raw_results) >= result.total_available
                ):
                    break

        return result
