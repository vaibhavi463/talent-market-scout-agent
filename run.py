"""Stage 4 interactive terminal entry point for the Talent Market Scout Agent."""

import json
import sys
from typing import Any, Callable, Optional

from app.agent.session import (
    SessionError,
    extract_interrupt_payload,
    is_interrupted,
    resume_workflow,
    start_workflow,
)
from app.core.config import ConfigurationError, get_settings

DEFAULT_SAMPLE_QUERY = "Find software jobs in Germany."
MAX_DISPLAY_POSTINGS = 5


def _prompt_initial_query(
    provided_query: Optional[str],
    input_fn: Callable[[str], str],
) -> str:
    """Resolve the initial user query from argument, CLI args, or interactive prompt."""
    if provided_query is not None:
        return provided_query
    cli_query = " ".join(sys.argv[1:]).strip()
    if cli_query:
        return cli_query
    if sys.stdin is not None and sys.stdin.isatty():
        entered = input_fn(f"Enter hiring request [{DEFAULT_SAMPLE_QUERY}]: ").strip()
        return entered or DEFAULT_SAMPLE_QUERY
    return DEFAULT_SAMPLE_QUERY


def _display_results_summary(result: dict[str, Any]) -> None:
    """Print concise search metadata, sample job postings, and any errors safely."""
    metadata = result.get("search_metadata") or {}
    postings = result.get("job_postings") or []
    errors = result.get("errors") or []

    print("\n=== Search Parameters ===")
    print(json.dumps(result.get("search_params", {}), indent=2))

    print("\n=== Search Metadata ===")
    print(json.dumps(metadata, indent=2))

    unique_count = metadata.get("unique_result_count", len(postings))
    print(f"\n=== Retrieved Job Postings ({unique_count} unique) ===")

    if not postings:
        print("No matching job postings were returned.")
    else:
        for idx, job in enumerate(postings[:MAX_DISPLAY_POSTINGS], start=1):
            title = job.get("title") or "Untitled"
            company = job.get("company") or "Company not listed"
            location = job.get("location") or "Location not listed"
            url = job.get("redirect_url") or "No URL"
            print(f"{idx}. {title} — {company} ({location})")
            print(f"   URL: {url}")

        if len(postings) > MAX_DISPLAY_POSTINGS:
            print(f"... and {len(postings) - MAX_DISPLAY_POSTINGS} more unique postings.")

    if errors:
        print("\n=== Diagnostics / Errors ===")
        for err in errors:
            print(f"- {err}")


def main(
    user_query: Optional[str] = None,
    *,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Run the Stage 4 interactive HITL + Adzuna job retrieval workflow."""
    try:
        settings = get_settings()
        query = _prompt_initial_query(user_query, input_fn)

        print("=== Talent Market Scout Agent (Stage 4 — Real Jobs Search) ===")
        print("Configuration summary:", json.dumps(settings.safe_summary(), indent=2))
        print(f"User query: {query}")

        if not settings.has_google_api_key():
            print(
                "\n[Notice] GOOGLE_API_KEY is not configured in `.env`. "
                "Set GOOGLE_API_KEY to enable live Gemini request analysis."
            )
        if not settings.has_adzuna_credentials():
            print(
                "[Notice] ADZUNA_APP_ID / ADZUNA_APP_KEY are not configured in `.env`. "
                "Set both keys to fetch real job advertisements from Adzuna."
            )

        thread_id, result = start_workflow(user_query=query)
        print(f"Session thread_id: {thread_id}")

        while is_interrupted(result):
            payload = extract_interrupt_payload(result) or {}
            question = payload.get("question") or "Please provide the missing details."
            attempt = payload.get("attempt", 1)
            max_attempts = payload.get("max_attempts", settings.max_clarification_attempts)

            print(f"\nAgent (clarification {attempt}/{max_attempts}): {question}")
            try:
                user_answer = input_fn("User: ")
            except EOFError:
                print("\nInput stream closed; pausing session without resuming.")
                return 0

            if user_answer.strip().lower() in {"exit", "quit"}:
                print("Session paused by user.")
                return 0

            try:
                result = resume_workflow(thread_id=thread_id, user_response=user_answer)
            except SessionError as exc:
                print(f"Clarification input error: {exc}")
                continue

        status = result.get("workflow_status")
        if status == "completed":
            print("\nAgent: Request validated and real job postings retrieved.")
            _display_results_summary(result)
        elif status == "max_attempts_exceeded":
            print("\n=== Clarification Limit Reached ===")
            print(result.get("clarification_question") or "Maximum attempts reached.")
        else:
            print("\n=== Workflow Stopped ===")
            print(
                result.get("clarification_question")
                or "Workflow could not complete due to configuration or API errors."
            )
            _display_results_summary(result)

        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 0
    except (ConfigurationError, SessionError) as exc:
        print(f"Session/configuration error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Unexpected execution error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
