"""Interactive terminal entry point for the Talent Market Scout Agent."""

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
from app.analysis.report_builder import build_demo_fixture_report
from app.analysis.report_exporter import (
    export_report_json,
    export_report_markdown,
    save_report_files,
)
from app.core.config import ConfigurationError, Settings, get_settings
from app.schemas.report import TalentMarketReport

DEFAULT_SAMPLE_QUERY = "Data Analyst, Bangalore"
MAX_DISPLAY_POSTINGS = 5


def _parse_cli_args(argv: list[str]) -> tuple[bool, Optional[str], str]:
    """Extract optional --demo-fixture, --save-sample <name>, and CLI query string."""
    use_demo = False
    save_sample: Optional[str] = None
    query_parts: list[str] = []

    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token == "--demo-fixture":
            use_demo = True
        elif token == "--save-sample" and idx + 1 < len(argv):
            save_sample = argv[idx + 1].strip()
            idx += 1
        elif token.startswith("--save-sample="):
            save_sample = token.split("=", 1)[1].strip()
        else:
            query_parts.append(token)
        idx += 1

    return use_demo, save_sample or None, " ".join(query_parts).strip()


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
    """Print concise search plan, metadata, sample job postings, and any errors safely."""
    metadata = result.get("search_metadata") or {}
    postings = result.get("job_postings") or []
    errors = result.get("errors") or []

    print("\n=== Search Parameters ===")
    print(json.dumps(result.get("search_params", {}), indent=2))

    if result.get("search_plan"):
        print("\n=== Search Plan ===")
        print(json.dumps(result["search_plan"], indent=2))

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


def _save_sample_bundle(
    report: TalentMarketReport,
    sample_name: str,
    user_query: str,
    clarification_history: list[dict[str, Any]],
) -> Path:
    """Persist a submission sample bundle (brief.json, brief.md, and optional Q&A transcript)."""
    target_dir = Path("samples") / sample_name
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "brief.json").write_text(export_report_json(report), encoding="utf-8")
    (target_dir / "brief.md").write_text(export_report_markdown(report), encoding="utf-8")

    if clarification_history:
        lines = [
            f"# Clarification Transcript — {sample_name}",
            "",
            f"- **Initial Request:** `{user_query}`",
            f"- **Resolved Role:** `{report.role}`",
            f"- **Resolved Location:** `{report.location}`",
            "",
            "## Interaction Log",
            "",
        ]
        for entry in clarification_history:
            attempt = entry.get("attempt", 1)
            questions = entry.get("questions") or []
            answer = entry.get("answer", "")
            lines.append(f"### Round {attempt}")
            for idx, q in enumerate(questions, start=1):
                lines.append(f"- **Agent Q{idx}:** {q}")
            lines.append(f"- **User Answer:** {answer}")
            lines.append("")
        (target_dir / "clarification_transcript.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    return target_dir


def _display_market_report(
    report: TalentMarketReport,
    *,
    output_dir: str | Path,
    prefix: str = "talent_market_report",
) -> tuple[Path, Path]:
    """Render Talent Market Brief highlights and save JSON/Markdown exports."""
    print("\n=== Talent Market Brief ===")
    print(f"Summary: {report.market_summary}")
    print(f"Unique postings analyzed: {report.job_count}")

    if report.outlook is not None:
        print(f"Hiring Outlook: {report.outlook.rating} — {report.outlook.reason}")

    if report.recommendations is not None:
        rec = report.recommendations
        print("\nRecommendations:")
        print(f"- Suggested Job Title: {rec.suggested_job_title}")
        print(f"- Suggested Salary Band: {rec.salary_band}")
        if rec.top_skills_to_lead_with:
            print(f"- Top Skills for JD: {', '.join(rec.top_skills_to_lead_with)}")

    sal = report.salary_statistics
    if sal.status == "available" and sal.min_salary is not None:
        curr = sal.currency or "Unspecified Currency"
        period = sal.salary_period or "unspecified"
        p25_str = f"{sal.p25_salary:,.0f}" if sal.p25_salary is not None else "N/A"
        p75_str = f"{sal.p75_salary:,.0f}" if sal.p75_salary is not None else "N/A"
        print(
            f"\nSalary ({curr}, {period}, n={sal.sample_size}, "
            f"disclosure={report.salary_analysis.pay_disclosure_rate_pct:.1f}%): "
            f"median={sal.median_salary:,.0f}, middle 50%={p25_str}–{p75_str}, "
            f"range={sal.min_salary:,.0f}–{sal.max_salary:,.0f}"
        )
    else:
        print(f"\nSalary (n={sal.sample_size}): {report.salary_analysis.summary_note}")

    print("\nTop Mentioned Skills:")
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

    print("\nHiring Demand & Recency:")
    print(f"- {report.hiring_demand.demand_outlook}")
    if report.hiring_demand.recency is not None:
        print(f"- {report.hiring_demand.recency.recency_summary}")

    print("\nConfidence-Tagged Insights:")
    for insight in report.market_insights:
        print(
            f"- [{insight.confidence} | n={insight.posting_count}] "
            f"{insight.title}: {insight.insight}"
        )

    if report.run_notes is not None:
        rn = report.run_notes
        print(
            f"\nRun Notes: fetched={rn.postings_fetched}, deduped={rn.postings_deduplicated}, "
            f"analyzed={rn.postings_analyzed}, tool_calls={rn.tool_calls_count}, "
            f"retries={rn.search_retries}, batches={rn.batches_processed}"
        )

    print("\nDataset Limitations:")
    for lim in report.limitations or report.data_limitations:
        print(f"- {lim}")

    json_path, md_path = save_report_files(report, output_dir=output_dir, prefix=prefix)
    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")
    return json_path, md_path


def _run_demo_fixture(settings: Settings) -> int:
    """Run a clearly labelled offline fixture demonstration when live keys are absent."""
    print("\n[DEMO FIXTURE MODE — NOT LIVE ADZUNA OR GEMINI API RESULTS]")
    _postings, _metadata, report = build_demo_fixture_report(settings=settings)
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
    """Run the interactive HITL, tool-calling Adzuna retrieval, and market brief workflow."""
    try:
        settings = get_settings()
        use_demo, save_sample, cli_query = _parse_cli_args(sys.argv[1:])

        if use_demo:
            return _run_demo_fixture(settings)

        query = _prompt_initial_query(user_query, cli_query, input_fn)

        print("=== Talent Market Scout Agent ===")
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
                "(or pass --demo-fixture to preview report export)."
            )

        thread_id, result = start_workflow(user_query=query)
        print(f"Session thread_id: {thread_id}")

        while is_interrupted(result):
            payload = extract_interrupt_payload(result) or {}
            questions = payload.get("questions") or [
                payload.get("question") or "Please provide the missing details."
            ]
            attempt = payload.get("attempt", 1)
            max_attempts = payload.get("max_attempts", settings.max_clarification_attempts)

            print(f"\nAgent (clarification {attempt}/{max_attempts}):")
            for idx, q in enumerate(questions, start=1):
                print(f"  {idx}. {q}")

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
            print("\nAgent: Request validated, job postings retrieved, and market brief generated.")
            _display_results_summary(result)
            raw_report = result.get("final_report")
            if raw_report:
                report = TalentMarketReport.model_validate(raw_report)
                _display_market_report(
                    report,
                    output_dir=output_dir or settings.reports_output_dir,
                )
                if save_sample:
                    sample_dir = _save_sample_bundle(
                        report,
                        sample_name=save_sample,
                        user_query=query,
                        clarification_history=list(result.get("clarification_history") or []),
                    )
                    print(f"Saved sample bundle to: {sample_dir}")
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
