"""JSON and Markdown exporters for validated TalentMarketReport briefs."""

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
            "Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |"
        )
    p25 = f"{cohort.p25_salary:,.0f}" if cohort.p25_salary is not None else "N/A"
    p75 = f"{cohort.p75_salary:,.0f}" if cohort.p75_salary is not None else "N/A"
    return (
        f"| {curr} | {period} | {pred} | {cohort.sample_size} | "
        f"{cohort.min_salary:,.0f} | {p25} | {cohort.median_salary:,.0f} | "
        f"{p75} | {cohort.mean_salary:,.0f} | {cohort.max_salary:,.0f} |"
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
    """Render a client-ready Markdown brief containing all five assessment sections."""
    role_title = report.role or "Unspecified Role"
    loc_title = report.location or "Unspecified Location"
    dq = report.data_quality

    lines: list[str] = [
        f"# Talent Market Brief: {role_title} ({loc_title})",
        "",
    ]
    if "demo_fixture" in report.provider.lower():
        lines.extend(
            [
                "> **Notice:** This brief was generated from offline demo fixture data "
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
    if report.outlook is not None:
        lines.append(f"- **Hiring Outlook:** **{report.outlook.rating}**")
    if dq.partial_results:
        lines.append("- **Retrieval Status:** Partial results (pagination interrupted)")
    lines.append("")

    # 1. Executive Summary
    lines.extend(["## 1. Executive Summary", "", report.market_summary, ""])

    # 2. Hiring Outlook & Recommendations
    lines.extend(["## 2. Hiring Outlook & Recommendations", ""])
    if report.outlook is not None:
        lines.append(f"**Hiring Outlook:** `{report.outlook.rating}` — {report.outlook.reason}")
    else:
        lines.append(f"**Hiring Outlook:** {report.hiring_outlook}")
    lines.append("")

    if report.recommendations is not None:
        rec = report.recommendations
        top_skills_txt = ", ".join(rec.top_skills_to_lead_with) if rec.top_skills_to_lead_with else "N/A"
        lines.extend(
            [
                f"- **Suggested Job Title:** {rec.suggested_job_title}",
                f"- **Recommended Salary Band:** {rec.salary_band}",
                f"- **Top Skills to Lead JD With:** {top_skills_txt}",
                f"- **Rationale:** {rec.rationale}",
                "",
            ]
        )

    # 3. Evidence-Backed Insights (Confidence Tags + Posting Counts)
    lines.extend(["## 3. Market Insights (Confidence-Tagged)", ""])
    if report.market_insights:
        for item in report.market_insights:
            meta_parts: list[str] = []
            if item.supporting_evidence:
                meta_parts.append(f"Evidence: {'; '.join(item.supporting_evidence)}")
            if item.confidence_reason:
                meta_parts.append(item.confidence_reason)
            suffix = f" _({'; '.join(meta_parts)})_" if meta_parts else ""
            lines.append(
                f"- **[{item.confidence} Confidence | n={item.posting_count}] {item.title}** "
                f"({item.source}): {item.insight}{suffix}"
            )
    else:
        lines.append("_No insights available._")
    lines.append("")

    # 4. Salary Analysis (Median, Middle 50%, Explicit Pay Disclosure %)
    sa = report.salary_analysis
    explicit_cnt = (
        sa.explicit_salary_postings
        if (sa.explicit_salary_postings or sa.predicted_salary_postings)
        else sa.postings_with_salary
    )
    pred_note = (
        f"; {sa.predicted_salary_postings} provider-estimated"
        if sa.predicted_salary_postings > 0
        else ""
    )
    lines.extend(
        [
            "## 4. Salary Analysis",
            "",
            f"- **Pay Disclosure Rate (Explicit):** {sa.pay_disclosure_rate_pct:.1f}% ({explicit_cnt} of {sa.total_postings} postings{pred_note})",
            f"- **Summary:** {sa.summary_note}",
            "",
        ]
    )
    if sa.cohorts:
        lines.extend(
            [
                "| Currency | Period | Prediction | n | Min | P25 (Middle 50% Low) | Median | P75 (Middle 50% High) | Mean | Max |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cohort in sa.cohorts:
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
                f"_Sample denominator: {sd.analyzed_postings} postings | Method: {sd.extraction_method}_",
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

    # 7. Hiring Demand & Posting Recency
    hd = report.hiring_demand
    rec = hd.recency
    lines.extend(
        [
            "## 7. Hiring Demand Indicators & Recency",
            "",
            hd.demand_outlook,
            "",
            f"- **Posting Recency:** {rec.recency_summary}",
            "",
        ]
    )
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

    # 8. Dataset Coverage & Quality
    lines.extend(
        [
            "## 8. Dataset Coverage and Quality",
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

    # 9. Run Notes, Q&A & Limitations
    rn = report.run_notes
    irrel_note = (
        f" ({rn.postings_filtered_irrelevant} irrelevant filtered out)"
        if rn.postings_filtered_irrelevant > 0
        else ""
    )
    lines.extend(
        [
            "## 9. Run Notes & Limitations",
            "",
            f"- **Postings Fetched / Deduplicated / Relevant Analyzed:** {rn.postings_fetched} / {rn.postings_deduplicated} / {rn.postings_analyzed}{irrel_note}",
            f"- **Tool Calls / Search Retries / Batches Processed:** {rn.tool_calls_count} / {rn.search_retries} / {rn.batches_processed}",
        ]
    )
    if rn.recalled_preferences:
        lines.append(f"- **Recalled User Preferences (LangGraph Store):** `{rn.recalled_preferences}`")
    if rn.broadening_applied:
        lines.append("- **Search Broadening Applied:**")
        for b in rn.broadening_applied:
            lines.append(f"  - {b}")
    if rn.questions_and_answers:
        lines.append("- **Clarification Q&A:**")
        for qa in rn.questions_and_answers:
            q_txt = " | ".join(qa.questions)
            lines.append(f"  - Attempt {qa.attempt}: Q: {q_txt} -> A: {qa.answer}")
    if rn.assumptions:
        lines.append("- **Methodology Assumptions:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")
    lines.append("- **Confidence Thresholds:**")
    for level, desc in rn.confidence_thresholds.items():
        lines.append(f"  - **{level}:** {desc}")
    lines.append("")

    lim_items = report.limitations or report.data_limitations
    lines.extend(["### Limitations", ""])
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
