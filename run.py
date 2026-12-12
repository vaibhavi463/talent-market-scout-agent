"""Stage 3 interactive terminal entry point for the Talent Market Scout Agent."""

import json
import sys
from typing import Callable, Optional

from app.agent.session import (
    SessionError,
    extract_interrupt_payload,
    is_interrupted,
    resume_workflow,
    start_workflow,
)
from app.core.config import ConfigurationError, get_settings

DEFAULT_SAMPLE_QUERY = "Find software jobs in Germany."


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


def main(
    user_query: Optional[str] = None,
    *,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Run the Stage 3 interactive HITL workflow in the terminal."""
    try:
        settings = get_settings()
        query = _prompt_initial_query(user_query, input_fn)

        print("=== Talent Market Scout Agent (Stage 3 — HITL) ===")
        print("Configuration summary:", json.dumps(settings.safe_summary(), indent=2))
        print(f"User query: {query}")

        if not settings.has_google_api_key():
            print(
                "\n[Notice] GOOGLE_API_KEY is not configured in `.env`. "
                "Add a valid Gemini API key to `.env` to enable live natural-language "
                "extraction. Running graph to demonstrate error handling."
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

        print("\n=== Resulting Agent State ===")
        print(json.dumps(result, indent=2))

        status = result.get("workflow_status")
        if status == "completed":
            print("\nAgent: Request validated. Search parameters prepared.")
            print(json.dumps(result.get("search_params", {}), indent=2))
        elif status == "max_attempts_exceeded":
            print("\n=== Clarification Limit Reached ===")
            print(result.get("clarification_question") or "Maximum attempts reached.")
        else:
            print("\n=== Workflow Stopped ===")
            print(result.get("clarification_question") or "Unable to complete request.")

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
