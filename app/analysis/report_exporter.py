"""JSON and Markdown exporters for validated TalentMarketReport objects."""

from datetime import datetime, timezone
from pathlib import Path
import re
import uuid

from app.schemas.report import BreakdownCount, SalaryStatistics, TalentMarketReport


def export_report_json(report: TalentMarketReport) -> str:
    """Serialize a validated TalentMarketReport to formatted JSON."""
    return report.model_dump_json(indent=2)


def _format_salary_cohort_line(cohort: SalaryStatistics) -> str:
    curr = cohort.currency or "Unspecified Currency"
    period = cohort.salary_period or "unspecified"
    pred = (
        "Predicted"
        if cohort.is_predicted is True
        else ("Explicit" if cohort.is_predicted is False else "Unspecified")
    )
    if cohort.status != "available" or cohort.min_salary is None:
        return (
            f"| {curr} | {period} | {pred} | {cohort.sample_size} | "
            "Unavailable | Unavailable | Unavailable | Unavailable |"
        )
    return (
        f"| {curr} | {period} | {pred} | {cohort.sample_size} | "
        f"{cohort.min_salary:,.2f} | {cohort.max_salary:,.2f} | "
        f"{cohort.median_salary:,.2f} | {cohort.mean_salary:,.2f} |"
    )


def _format_breakdown_section(title: str, items: list[BreakdownCount], total: int) -> list[str]:
    if not items:
        return [f"### {title}", "", "_No explicit data available in retrieved postings._", ""]
    lines = [
        f"### {title}",
        "",
        f"_Denominator: {total} unique retrieved postings_",
        "",
        "| Label | Count | Share (%) |",
        "| :--- | ---: | ---: |",
    ]
    for item in items:
        lines.append(f"| {item.label} | {item.count} | {item.share_percentage:.1f}% |")
    lines.append("")
    return lines


def export_report_markdown(report: TalentMarketReport) -> str:
    """Render a structured, human-readable Markdown report without fabricated metrics."""
    role_title = report.role or "Unspecified Role"
    loc_title = report.location or "Unspecified Location"
    dq = report.data_quality

    lines: list[str] = [
        f"# Talent Market Intelligence Report: {role_title} ({loc_title})",
        "",
    ]
    if "demo_fixture" in report.provider.lower():
        lines.extend(
            [
                "> **Notice:** This report was generated from offline demo fixture data "
                "and does not represent live Adzuna or Gemini API results.",
                "",
            ]
        )
    lines.extend(
        [
            f"- **Generated At:** {report.report_generated_at or 'N/A'}",
            f"- **Provider:** {report.provider}",
            f"- **Unique Postings Analyzed:** {report.job_count}",
        ]
    )
    if dq.partial_results:
        lines.append("- **Retrieval Status:** Partial results (pagination interrupted)")
    lines.append("")

    # 1. Executive Summary
    lines.extend(["## 1. Executive Summary", "", report.market_summary, ""])

    # 2. Search Scope and Methodology
    lines.extend(
        [
            "## 2. Search Scope and Methodology",
            "",
            f"- **Role:** {role_title}",
            f"- **Location:** {loc_title}",
            f"- **Search Parameters:** `{report.search_parameters}`",
            f"- **Retrieval Metadata:** `{report.retrieval_metadata}`",
            "",
        ]
    )

    # 3. Dataset Coverage and Quality
    lines.extend(
        [
            "## 3. Dataset Coverage and Quality",
            "",
            "| Metric | Count |",
            "| :--- | ---: |",
            f"| Total Retrieved Postings | {dq.total_retrieved_postings} |",
            f"| Unique Deduplicated Postings | {dq.unique_postings} |",
            f"| Postings with Salary Data | {dq.postings_with_salary} |",
            f"| Postings with Descriptions | {dq.postings_with_descriptions} |",
            f"| Postings with Named Employers | {dq.postings_with_employer} |",
            f"| Excluded from Salary Analysis | {dq.salary_excluded_count} |",
            f"| Excluded from Skills Analysis | {dq.skills_excluded_count} |",
            f"| Excluded from Employer Rankings | {dq.employer_excluded_count} |",
            "",
        ]
    )

    # 4. Salary Analysis
    lines.extend(
        [
            "## 4. Salary Analysis",
            "",
            report.salary_analysis.summary_note,
            "",
        ]
    )
    if report.salary_analysis.cohorts:
        lines.extend(
            [
                "| Currency | Period | Prediction | Sample Size | Min | Max | Median | Mean |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cohort in report.salary_analysis.cohorts:
            lines.append(_format_salary_cohort_line(cohort))
        lines.append("")
    else:
        lines.extend(["_Salary statistics are unavailable (0 comparable salary observations)._", ""])

    # 5. Skills Demand
    sd = report.skill_demand
    lines.extend(["## 5. Skills Demand", "", sd.methodology_note, ""])
    if sd.top_skills:
        lines.extend(
            [
                f"_Sample denominator: {sd.analyzed_postings} postings_",
                "",
                "| Skill | Category | Mentions | Share (%) |",
                "| :--- | :--- | ---: | ---: |",
            ]
        )
        for skill in sd.top_skills:
            pct = f"{skill.share_percentage:.1f}%" if skill.share_percentage is not None else "N/A"
            lines.append(f"| {skill.skill} | {skill.category} | {skill.mention_count} | {pct} |")
        lines.append("")
    else:
        lines.extend(["_No skill mentions detected in available posting text._", ""])

    # 6. Employer Activity
    ed = report.employer_demand
    lines.extend(["## 6. Employer Activity", "", ed.methodology_note, ""])
    if ed.top_employers:
        lines.extend(
            [
                f"_Unique employers: {ed.unique_employers} | Denominator: {ed.total_unique_postings} unique postings_",
                "",
                "| Employer | Open Roles (Retrieved) | Share (%) |",
                "| :--- | ---: | ---: |",
            ]
        )
        for emp in ed.top_employers:
            pct = f"{emp.share_percentage:.1f}%" if emp.share_percentage is not None else "N/A"
            lines.append(f"| {emp.employer_name} | {emp.open_roles} | {pct} |")
        lines.append("")
    else:
        lines.extend(["_No named employers available in retrieved postings._", ""])

    # 7. Hiring Demand Indicators
    hd = report.hiring_demand
    lines.extend(["## 7. Hiring Demand Indicators", "", hd.demand_outlook, ""])
    lines.extend(
        _format_breakdown_section("By Employment Type", hd.by_employment_type, hd.unique_retrieved_postings)
    )
    lines.extend(_format_breakdown_section("By Category", hd.by_category, hd.unique_retrieved_postings))
    lines.extend(_format_breakdown_section("By Location", hd.by_location, hd.unique_retrieved_postings))
    lines.extend(
        _format_breakdown_section(
            "By Explicit Title Seniority", hd.by_experience_level, hd.unique_retrieved_postings
        )
    )

    # 8. Market Insights
    lines.extend(["## 8. Market Insights", ""])
    if report.market_insights:
        for item in report.market_insights:
            evidence = "; ".join(item.supporting_evidence) if item.supporting_evidence else "N/A"
            lines.append(f"- **{item.title}** ({item.source}): {item.insight} _(Evidence: {evidence})_")
    else:
        lines.append("_No insights available._")
    lines.append("")

    # 9. Limitations
    lines.extend(["## 9. Limitations", ""])
    lim_items = report.limitations or report.data_limitations
    if lim_items:
        for lim in lim_items:
            lines.append(f"- {lim}")
    else:
        lines.append("- None recorded.")
    lines.append("")

    return "\n".join(lines)


def save_report_files(
    report: TalentMarketReport,
    output_dir: str | Path = "outputs",
    prefix: str = "talent_market_report",
) -> tuple[Path, Path]:
    """Persist JSON and Markdown reports with unique timestamped filenames."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", prefix).strip("_") or "talent_market_report"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    unique_suffix = uuid.uuid4().hex[:6]
    stem = f"{safe_prefix}_{stamp}_{unique_suffix}"

    json_path = out_path / f"{stem}.json"
    md_path = out_path / f"{stem}.md"

    json_path.write_text(export_report_json(report), encoding="utf-8")
    md_path.write_text(export_report_markdown(report), encoding="utf-8")

    return json_path, md_path
