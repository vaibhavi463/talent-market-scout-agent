"""Stage 5 interactive terminal entry point for the Talent Market Scout Agent."""

import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from app.agent.session import (
    SessionError,
    extract_interrupt_payload,
    is_interrupted,
    resume_workflow,
    start_workflow,
)
from app.analysis.report_builder import build_market_report
from app.analysis.report_exporter import save_report_files
from app.core.config import ConfigurationError, Settings, get_settings
from app.schemas.report import TalentMarketReport

DEFAULT_SAMPLE_QUERY = "Find software jobs in Germany."
MAX_DISPLAY_POSTINGS = 5


def _parse_cli_args(argv: list[str]) -> tuple[bool, str]:
    """Extract optional --demo-fixture flag and CLI query string."""
    use_demo = "--demo-fixture" in argv
    query_parts = [arg for arg in argv if arg != "--demo-fixture"]
    return use_demo, " ".join(query_parts).strip()


def _prompt_initial_query(
    provided_query: Optional[str],
    cli_query: str,
    input_fn: Callable[[str], str],
) -> str:
    """Resolve the initial user query from argument, CLI args, or interactive prompt."""
    if provided_query is not None:
        return provided_query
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


def _display_market_report(
    report: TalentMarketReport,
    *,
    output_dir: str | Path,
    prefix: str = "talent_market_report",
) -> tuple[Path, Path]:
    """Render Stage 5 market report highlights and save JSON/Markdown exports."""
    print("\n=== Stage 5 Market Intelligence Report ===")
    print(f"Unique postings analyzed: {report.job_count}")

    if report.job_count == 0:
        print("Analysis notice: 0 job postings retrieved; market metrics are unavailable.")

    sal = report.salary_statistics
    if sal.status == "available" and sal.min_salary is not None:
        curr = sal.currency or "Unspecified Currency"
        period = sal.salary_period or "unspecified"
        print(
            f"Salary statistics ({curr}, {period}, n={sal.sample_size}): "
            f"min={sal.min_salary:,.2f}, median={sal.median_salary:,.2f}, "
            f"mean={sal.mean_salary:,.2f}, max={sal.max_salary:,.2f}"
        )
    else:
        print(f"Salary statistics (n={sal.sample_size}): {report.salary_analysis.summary_note}")

    print("\nTop Requested Skills:")
    if report.top_skills:
        for skill in report.top_skills[:8]:
            print(
                f"- {skill.skill} [{skill.category}]: {skill.mention_count}/"
                f"{skill.denominator or report.skill_demand.analyzed_postings} "
                f"({skill.share_percentage}%)"
            )
    else:
        print("- None detected in available postings.")

    print("\nLeading Employers (Retrieved Dataset):")
    if report.top_employers:
        for emp in report.top_employers[:5]:
            print(f"- {emp.employer_name}: {emp.open_roles} postings ({emp.share_percentage}%)")
    else:
        print("- No named employers available.")

    print("\nHiring Demand Indicators:")
    print(f"- {report.hiring_demand.demand_outlook}")

    print("\nEvidence-Based Insights:")
    for insight in report.market_insights:
        print(f"- [{insight.source}] {insight.title}: {insight.insight}")

    print("\nDataset Limitations:")
    for lim in report.limitations or report.data_limitations:
        print(f"- {lim}")

    json_path, md_path = save_report_files(report, output_dir=output_dir, prefix=prefix)
    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")
    return json_path, md_path


def _run_demo_fixture(settings: Settings) -> int:
    """Run a clearly labelled Stage 5 fixture demonstration when live keys are absent."""
    print("\n[DEMO FIXTURE MODE — NOT LIVE ADZUNA OR GEMINI API RESULTS]")
    demo_postings = [
        {
            "provider": "adzuna",
            "provider_job_id": "demo-1",
            "title": "Senior Python Backend Engineer",
            "company": "Demo FinTech Ltd",
            "location": "London, UK",
            "description": "Build FastAPI services on AWS with PostgreSQL, Docker, and Kubernetes. Per annum.",
            "redirect_url": "https://example.com/jobs/demo-1",
            "created_at": "2026-12-01T10:00:00Z",
            "category": "IT Jobs",
            "contract_type": "permanent",
            "contract_time": "full_time",
            "salary_min": 75000.0,
            "salary_max": 95000.0,
            "salary_is_predicted": False,
            "salary_currency": "GBP",
        },
        {
            "provider": "adzuna",
            "provider_job_id": "demo-2",
            "title": "Python Data Engineer",
            "company": "Demo Analytics Corp",
            "location": "London, UK",
            "description": "SQL, Python, Docker, and AWS data pipelines with strong communication. Annual salary.",
            "redirect_url": "https://example.com/jobs/demo-2",
            "created_at": "2026-12-02T12:00:00Z",
            "category": "IT Jobs",
            "contract_type": "permanent",
            "contract_time": "full_time",
            "salary_min": 65000.0,
            "salary_max": 85000.0,
            "salary_is_predicted": False,
            "salary_currency": "GBP",
        },
        {
            "provider": "adzuna",
            "provider_job_id": "demo-3",
            "title": "Lead Python AI Engineer",
            "company": "Demo FinTech Ltd",
            "location": "Remote",
            "description": "LangChain, LangGraph, Python, and leadership experience.",
            "redirect_url": "https://example.com/jobs/demo-3",
            "created_at": "2026-12-03T09:00:00Z",
            "category": "IT Jobs",
            "contract_type": "contract",
            "contract_time": "full_time",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": None,
            "salary_currency": None,
        },
    ]
    report = build_market_report(
        demo_postings,
        search_params={"role": "Python Engineer", "location": "London"},
        search_metadata={
            "provider": "adzuna_demo_fixture",
            "country": settings.adzuna_country,
            "total_available": 3,
            "pages_fetched": 1,
            "raw_result_count": 3,
            "unique_result_count": 3,
            "partial_results": False,
        },
        settings=settings,
        use_llm_insights=False,
    )
    _display_market_report(
        report,
        output_dir=settings.reports_output_dir,
        prefix="demo_fixture_market_report",
    )
    return 0


def main(
    user_query: Optional[str] = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_dir: Optional[str | Path] = None,
) -> int:
    """Run the Stage 5 interactive HITL, Adzuna retrieval, and market reporting workflow."""
    try:
        settings = get_settings()
        use_demo, cli_query = _parse_cli_args(sys.argv[1:])

        if use_demo:
            return _run_demo_fixture(settings)

        query = _prompt_initial_query(user_query, cli_query, input_fn)

        print("=== Talent Market Scout Agent (Stage 5 — Market Intelligence) ===")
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
                "Set both keys to fetch real job advertisements from Adzuna "
                "(or pass --demo-fixture to preview Stage 5 report export)."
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
            print("\nAgent: Request validated, job postings retrieved, and market report generated.")
            _display_results_summary(result)
            raw_report = result.get("final_report")
            if raw_report:
                report = TalentMarketReport.model_validate(raw_report)
                _display_market_report(
                    report,
                    output_dir=output_dir or settings.reports_output_dir,
                )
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
