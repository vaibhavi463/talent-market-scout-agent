"""Streamlit web application for the Talent Market Scout Agent."""

from pathlib import Path
import sys
from typing import Any

# Ensure project root is importable when invoked via `streamlit run app/ui/streamlit_app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st
from langgraph.graph.state import CompiledStateGraph

from app.agent.graph import graph as default_graph
from app.agent.session import extract_interrupt_payload
from app.core.config import get_settings
from app.schemas.report import TalentMarketReport
from app.ui.ui_service import (
    EXAMPLE_REQUESTS,
    build_jobs_table_rows,
    derive_workflow_status,
    init_ui_session_state,
    load_demo_workflow,
    prepare_report_downloads,
    reset_ui_session_state,
    submit_clarification_answer,
    submit_new_request,
    validate_report_state,
)


@st.cache_resource
def get_shared_graph() -> CompiledStateGraph:
    """Return the singleton compiled LangGraph + MemorySaver + InMemoryStore across reruns."""
    return default_graph


def _render_sidebar() -> None:
    """Render environment status, memory user profile, examples, demo mode, and session controls."""
    settings = get_settings()

    with st.sidebar:
        st.header("Configuration Status")
        st.write(
            f"**Gemini API:** {'Configured' if settings.has_google_api_key() else 'Missing'}"
        )
        st.write(f"**Primary Model:** `{settings.gemini_model}`")
        st.write(
            f"**Adzuna API:** {'Configured' if settings.has_adzuna_credentials() else 'Missing'}"
        )
        st.write(f"**Fallback Country:** `{settings.adzuna_country}` (auto-resolved from location)")
        st.write(f"**Max Clarifications:** `{settings.max_clarification_attempts}`")
        st.write(f"**Min Postings / Retries:** `{settings.min_postings_threshold}` / `{settings.max_search_retries}`")

        if not settings.has_google_api_key() or not settings.has_adzuna_credentials():
            st.info(
                "Add `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` to `.env` "
                "for live searches, or preview Sample Demo Mode below."
            )

        st.divider()
        st.subheader("Preference Memory (LangGraph Store)")
        st.text_input(
            "User Profile ID",
            key="user_id",
            help="Preferences like currency and work mode are remembered per User Profile ID across sessions.",
        )

        st.divider()
        st.subheader("Example Requests")
        selected_example = st.selectbox(
            "Choose an example prompt",
            options=EXAMPLE_REQUESTS,
            key="example_selector",
        )
        if st.button("Use Example Prompt"):
            st.session_state["query_input"] = selected_example

        st.divider()
        st.subheader("Demo & Session")
        if st.button("Load Sample Demo Report"):
            load_demo_workflow(st.session_state, settings=settings)

        if st.button("Reset Session"):
            reset_ui_session_state(st.session_state)

        st.caption(
            "In-memory checkpointing (`MemorySaver`) and cross-session memory (`InMemoryStore`) "
            "preserve state during this server process and do not persist across restarts."
        )


def _render_workflow_status(result: dict[str, Any] | None) -> None:
    """Display honest workflow status and state-derived step checklist."""
    status_info = derive_workflow_status(
        result,
        phase=st.session_state.get("workflow_phase", "idle"),
        is_demo=bool(st.session_state.get("is_demo_mode", False)),
    )
    st.subheader("Workflow Status")
    st.write(f"**Status:** {status_info['label']}")

    active_tid = st.session_state.get("active_thread_id")
    if active_tid:
        st.caption(f"Session Thread ID: `{active_tid}`")

    steps = status_info.get("steps") or []
    if steps:
        icon_map = {
            "done": "[Done]",
            "active": "[Waiting]",
            "failed": "[Failed]",
            "skipped": "[Skipped]",
            "pending": "[Pending]",
        }
        for step_label, step_state in steps:
            st.write(f"- {icon_map.get(step_state, '[ ]')} {step_label}")


def _render_clarification_panel(
    result: dict[str, Any],
    shared_graph: CompiledStateGraph,
) -> None:
    """Display HITL clarification questions (or optional plan approval) and resume thread."""
    payload = extract_interrupt_payload(result) or {}
    interrupt_type = payload.get("interrupt_type", "clarification")

    if interrupt_type == "plan_approval":
        st.warning("Search Plan Approval Required")
        st.write(payload.get("question") or "Review the drafted search plan before fetching jobs.")
        if payload.get("search_plan"):
            st.json(payload["search_plan"])

        with st.form("plan_approval_form", clear_on_submit=True):
            decision = st.text_input(
                "Reply 'approve' to continue",
                value="approve",
                key="plan_approval_widget_input",
            )
            approved = st.form_submit_button("Approve & Run Search", type="primary")

        if approved:
            submit_clarification_answer(
                st.session_state,
                decision or "approve",
                target_graph=shared_graph,
                settings=get_settings(),
            )
            st.rerun()
        return

    questions = payload.get("questions") or []
    question = payload.get("question") or "Please clarify the missing job role or location."
    if not questions:
        questions = [question]
    missing_fields = payload.get("missing_fields") or []
    attempt = payload.get("attempt", 1)
    max_attempts = payload.get("max_attempts", 3)

    st.warning(f"Clarification Needed (Attempt {attempt} of {max_attempts})")
    if len(questions) == 1:
        st.write(f"**Agent Question:** {questions[0]}")
    else:
        st.write("**Agent Questions:**")
        for idx, q in enumerate(questions, start=1):
            st.markdown(f"{idx}. {q}")

    meta_parts: list[str] = []
    if payload.get("current_role"):
        meta_parts.append(f"Current role: `{payload['current_role']}`")
    if payload.get("current_location"):
        meta_parts.append(f"Current location: `{payload['current_location']}`")
    if missing_fields:
        meta_parts.append(f"Needs clarification: `{', '.join(missing_fields)}`")
    if meta_parts:
        st.caption(" | ".join(meta_parts))

    with st.form("clarification_form", clear_on_submit=True):
        answer = st.text_input(
            "Your clarification answer",
            key="clarification_widget_input",
            placeholder="e.g., Software Engineer in Austin, Texas, USD",
        )
        resumed = st.form_submit_button("Submit Clarification", type="primary")

    if resumed:
        submit_clarification_answer(
            st.session_state,
            answer,
            target_graph=shared_graph,
            settings=get_settings(),
        )
        st.rerun()


def _render_results_dashboard(
    report: TalentMarketReport,
    result: dict[str, Any],
    *,
    is_demo: bool,
) -> None:
    """Render all structured market brief sections, confidence tags, Run Notes, and downloads."""
    if is_demo:
        st.warning(
            "Sample Demo Fixture Mode: Displayed postings and metrics come from "
            "offline fixture data, not a live Adzuna search or Gemini analysis."
        )

    st.divider()
    st.header("Talent Market Brief")

    # 1. Executive Summary + Hiring Outlook + Recommendations
    st.subheader("1. Executive Summary & Hiring Outlook")
    st.write(report.market_summary)

    out_col, rec_col = st.columns([1, 2])
    with out_col:
        if report.outlook is not None:
            rating = report.outlook.rating
            badge = (
                "🟢 Favourable"
                if rating == "Favourable"
                else ("🟡 Competitive" if rating == "Competitive" else "🔴 Hard to fill")
            )
            st.metric("Hiring Outlook", badge)
            st.caption(report.outlook.reason)
        else:
            st.write(f"**Hiring Outlook:** {report.hiring_outlook}")

    with rec_col:
        if report.recommendations is not None:
            rec = report.recommendations
            st.markdown("**Actionable Recommendations**")
            st.markdown(f"- **Suggested Job Title:** {rec.suggested_job_title}")
            st.markdown(f"- **Suggested Salary Band:** {rec.salary_band}")
            if rec.top_skills_to_lead_with:
                st.markdown(
                    f"- **Top Skills for JD:** {', '.join(rec.top_skills_to_lead_with)}"
                )
            if rec.rationale:
                st.caption(rec.rationale)

    # 2. Search Overview & Data Quality
    st.subheader("2. Search Overview & Data Quality")
    dq = report.data_quality
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Role", report.role or "Unspecified")
    col2.metric("Location", report.location or "Unspecified")
    col3.metric("Unique Postings", report.job_count)
    col4.metric("Pay Disclosure Rate", f"{report.salary_analysis.pay_disclosure_rate_pct:.1f}%")

    st.caption(
        f"Search parameters: `{report.search_parameters}` | "
        f"Total retrieved: {dq.total_retrieved_postings} | "
        f"With salary: {dq.postings_with_salary} | "
        f"With descriptions: {dq.postings_with_descriptions} | "
        f"With employer names: {dq.postings_with_employer}"
    )
    if dq.partial_results:
        st.warning(
            "Partial retrieval: an upstream API page failed after earlier pages succeeded."
        )

    # 3. Salary Analysis (Median + Middle 50% P25-P75 + Disclosure Rate)
    st.subheader("3. Salary Analysis")
    sal = report.salary_statistics
    st.write(report.salary_analysis.summary_note)
    if sal.status == "available" and sal.min_salary is not None:
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        sc1.metric("Sample Size (n)", sal.sample_size)
        sc2.metric("P25", f"{sal.p25_salary:,.0f}" if sal.p25_salary is not None else "N/A")
        sc3.metric("Median", f"{sal.median_salary:,.0f}" if sal.median_salary is not None else "N/A")
        sc4.metric("P75", f"{sal.p75_salary:,.0f}" if sal.p75_salary is not None else "N/A")
        sc5.metric("Min – Max", f"{sal.min_salary:,.0f} – {sal.max_salary:,.0f}")
        st.caption(
            f"Currency: `{sal.currency or 'Unspecified'}` | "
            f"Pay period: `{sal.salary_period or 'unspecified'}` | "
            f"Mean: `{f'{sal.mean_salary:,.0f}' if sal.mean_salary is not None else 'N/A'}` | "
            f"Predicted flag: `{sal.is_predicted}`"
        )
    else:
        st.info(
            "Comparable salary statistics are unavailable due to missing or insufficient salary disclosures."
        )

    if report.salary_analysis.conversion_assumptions:
        with st.expander("Salary Normalization & Conversion Assumptions"):
            for note in report.salary_analysis.conversion_assumptions:
                st.markdown(f"- {note}")

    if report.salary_analysis.cohorts:
        cohort_rows = [
            {
                "Currency": c.currency or "Unspecified",
                "Period": c.salary_period or "unspecified",
                "Predicted": str(c.is_predicted) if c.is_predicted is not None else "Unspecified",
                "Sample Size": c.sample_size,
                "Status": c.status,
                "P25": c.p25_salary,
                "Median": c.median_salary,
                "P75": c.p75_salary,
                "Min": c.min_salary,
                "Max": c.max_salary,
            }
            for c in report.salary_analysis.cohorts
        ]
        st.dataframe(pd.DataFrame(cohort_rows), hide_index=True)

    # 4. Skills & 5. Employers
    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("4. Skills Mentioned")
        st.caption(report.skill_demand.methodology_note)
        if report.top_skills:
            skills_df = pd.DataFrame(
                [
                    {
                        "Skill": s.skill,
                        "Category": s.category,
                        "Mentions": s.mention_count,
                        "Share (%)": s.share_percentage,
                    }
                    for s in report.top_skills
                ]
            )
            st.bar_chart(skills_df.set_index("Skill")["Mentions"])
            st.dataframe(skills_df, hide_index=True)
        else:
            st.info("No skill mentions detected in available posting titles or descriptions.")

    with right_col:
        st.subheader("5. Employer Activity")
        st.caption(report.employer_demand.methodology_note)
        if report.top_employers:
            emp_df = pd.DataFrame(
                [
                    {
                        "Employer": e.employer_name,
                        "Open Roles": e.open_roles,
                        "Share (%)": e.share_percentage,
                    }
                    for e in report.top_employers
                ]
            )
            st.bar_chart(emp_df.set_index("Employer")["Open Roles"])
            st.dataframe(emp_df, hide_index=True)
        else:
            st.info("No named employers available in retrieved postings.")

    # 6. Hiring Demand & Posting Recency
    st.subheader("6. Hiring Demand & Posting Recency")
    hd = report.hiring_demand
    st.write(hd.demand_outlook)
    dc1, dc2, dc3, dc4 = st.columns(4)
    dc1.metric("Unique Retrieved", hd.unique_retrieved_postings)
    dc2.metric(
        "Provider Total",
        hd.reported_total_available if hd.reported_total_available is not None else "Not reported",
    )
    if hd.recency is not None:
        dc3.metric("Posted Last 7d", hd.recency.posted_last_7_days)
        dc4.metric(
            "Median Age (days)",
            f"{hd.recency.median_posting_age_days:.1f}"
            if hd.recency.median_posting_age_days is not None
            else "N/A",
        )
        st.caption(hd.recency.recency_summary)
    else:
        dc3.metric("Posted Last 7d", "N/A")
        dc4.metric("Median Age (days)", "N/A")

    # 7. Confidence-Tagged Market Insights & Limitations
    st.subheader("7. Confidence-Tagged Insights & Limitations")
    for insight in report.market_insights:
        conf_tag = f"[{insight.confidence} confidence | n={insight.posting_count}]"
        evidence = "; ".join(insight.supporting_evidence) if insight.supporting_evidence else "N/A"
        st.markdown(
            f"- **{insight.title}** `{conf_tag}` (`{insight.source}`): {insight.insight} "
            f"*(Evidence: {evidence})*"
        )

    st.markdown("**Caveats & Limitations**")
    for lim in report.limitations or report.data_limitations:
        st.markdown(f"- {lim}")

    # 8. Run Notes (Q&A, Retries, Tool Calls, Batches, Assumptions, Store Memory)
    if report.run_notes is not None:
        rn = report.run_notes
        with st.expander("8. Run Notes, Clarification Q&A & Telemetry", expanded=False):
            st.write(
                f"**Postings:** {rn.postings_fetched} fetched → {rn.postings_deduplicated} deduplicated → "
                f"{rn.postings_analyzed} analyzed | **Tool calls:** {rn.tool_calls_count} | "
                f"**Search retries:** {rn.search_retries} | **Parallel batches:** {rn.batches_processed}"
            )
            st.caption(f"Confidence thresholds: {rn.confidence_thresholds}")
            if rn.recalled_preferences:
                st.write(f"**Recalled Store Preferences:** `{rn.recalled_preferences}`")
            if rn.questions_and_answers:
                st.markdown("**Clarification Q&A History**")
                for qa in rn.questions_and_answers:
                    st.markdown(
                        f"- Attempt {qa.attempt}: Q: `{' | '.join(qa.questions)}` → A: `{qa.answer}`"
                    )
            if rn.broadening_applied:
                st.markdown("**Search Broadening Log**")
                for item in rn.broadening_applied:
                    st.markdown(f"- {item}")
            if rn.assumptions:
                st.markdown("**Assumptions & Notes**")
                for note in rn.assumptions:
                    st.markdown(f"- {note}")

    # 9. Retrieved Job Postings
    st.subheader("9. Retrieved Job Postings")
    job_rows = build_jobs_table_rows(result.get("job_postings"))
    if job_rows:
        st.dataframe(
            pd.DataFrame(job_rows),
            hide_index=True,
            column_config={"Source": st.column_config.LinkColumn("Source URL")},
        )
    else:
        st.info("Zero job postings were retrieved for this query.")

    # 10. Report Downloads
    st.subheader("10. Download Brief")
    downloads = prepare_report_downloads(report, is_demo=is_demo)
    dl_col1, dl_col2 = st.columns(2)
    dl_col1.download_button(
        label="Download JSON Report",
        data=downloads["json_data"],
        file_name=downloads["json_filename"],
        mime="application/json",
    )
    dl_col2.download_button(
        label="Download Markdown Report",
        data=downloads["markdown_data"],
        file_name=downloads["markdown_filename"],
        mime="text/markdown",
    )


def main() -> None:
    """Render the Talent Market Scout Agent Streamlit application."""
    st.set_page_config(page_title="Talent Market Scout Agent", layout="wide")
    init_ui_session_state(st.session_state)

    shared_graph = get_shared_graph()
    settings = get_settings()

    _render_sidebar()

    st.title("Talent Market Scout Agent")
    st.write(
        "Generate grounded hiring market briefs with live Adzuna postings, HITL clarification, "
        "search broadening, parallel batched Gemini analysis, and structured JSON/Markdown exports."
    )

    with st.form("request_form"):
        user_query = st.text_area(
            "Natural-language hiring market request",
            key="query_input",
            height=90,
            placeholder=(
                "e.g., Data Analyst, Bangalore  |  or  |  Engineer, Texas"
            ),
        )
        submitted = st.form_submit_button("Analyze Market", type="primary")

    if submitted:
        submit_new_request(
            st.session_state,
            user_query,
            target_graph=shared_graph,
            settings=settings,
        )

    result = st.session_state.get("workflow_result")
    _render_workflow_status(result)

    if st.session_state.get("last_error"):
        st.error(st.session_state["last_error"])

    if (
        st.session_state.get("workflow_phase")
        in {"waiting_for_clarification", "waiting_for_plan_approval"}
        and isinstance(result, dict)
    ):
        _render_clarification_panel(result, shared_graph)

    report, report_error = validate_report_state(result)
    if report_error:
        st.error(report_error)
    elif report is not None and isinstance(result, dict):
        _render_results_dashboard(
            report,
            result,
            is_demo=bool(st.session_state.get("is_demo_mode", False)),
        )


if __name__ == "__main__":
    main()
