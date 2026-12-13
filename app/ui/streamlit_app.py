"""Editorial light-mode Streamlit application for the Talent Market Scout Agent."""

from html import escape
import os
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
from app.ui.theme import (
    EDITORIAL_LIGHT_CSS,
    build_horizontal_bar_chart,
    confidence_pill_class,
    render_compensation_band_html,
    render_idle_guide_html,
    render_recommendations_html,
    render_stepper_html,
    render_summary_panel_html,
)
from app.ui.ui_service import (
    EXAMPLE_REQUESTS,
    build_jobs_table_rows,
    derive_workflow_status,
    get_saved_user_preferences,
    init_ui_session_state,
    load_demo_workflow,
    prepare_report_downloads,
    reset_ui_session_state,
    submit_clarification_answer,
    submit_new_request,
    validate_report_state,
)


def _sync_streamlit_secrets_to_env() -> None:
    """Copy top-level Streamlit Cloud secrets into os.environ when not already set."""
    try:
        secrets_obj = st.secrets
        keys = list(secrets_obj.keys())
    except Exception:  # noqa: BLE001
        return

    updated = False
    for key in keys:
        if not isinstance(key, str) or key in os.environ:
            continue
        try:
            value = secrets_obj[key]
        except Exception:  # noqa: BLE001
            continue
        if isinstance(value, (str, int, float, bool)):
            os.environ[key] = str(value)
            updated = True
    if updated:
        get_settings.cache_clear()


@st.cache_resource
def get_shared_graph() -> CompiledStateGraph:
    """Return the singleton compiled LangGraph + MemorySaver + InMemoryStore across reruns."""
    return default_graph


def _render_sidebar(shared_graph: CompiledStateGraph) -> None:
    """Render quiet left rail with workspace status, preference profile, examples, and controls."""
    settings = get_settings()
    gemini_ok = settings.has_google_api_key()
    adzuna_ok = settings.has_adzuna_credentials()
    if st.session_state.get("enable_plan_approval_pause") is None:
        st.session_state["enable_plan_approval_pause"] = settings.enable_plan_approval_pause

    with st.sidebar:
        st.markdown(
            '<div class="ed-rail-brand">'
            '<div class="ed-rail-brand-title">Talent Market Scout</div>'
            '<div class="ed-rail-brand-sub">Hiring Intelligence Workbench</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        st.header("System Status")
        st.markdown(
            f'<div class="ed-status-list">'
            f'<div class="ed-status-row"><span>Gemini LLM</span>'
            f'<span class="ed-status-val"><span class="ed-dot {"ed-dot-ok" if gemini_ok else "ed-dot-warn"}"></span>'
            f'{"Connected" if gemini_ok else "Missing key"}</span></div>'
            f'<div class="ed-status-row"><span>Adzuna Jobs API</span>'
            f'<span class="ed-status-val"><span class="ed-dot {"ed-dot-ok" if adzuna_ok else "ed-dot-warn"}"></span>'
            f'{"Connected" if adzuna_ok else "Missing keys"}</span></div>'
            f'<div class="ed-status-row"><span>Model</span>'
            f'<span class="ed-status-val">{escape(settings.gemini_model)}</span></div>'
            f'<div class="ed-status-row"><span>Fallback Market</span>'
            f'<span class="ed-status-val">{escape(settings.adzuna_country.upper())} (auto)</span></div>'
            f'<div class="ed-status-row"><span>Broadening Cap</span>'
            f'<span class="ed-status-val">{settings.min_postings_threshold} min / {settings.max_search_retries} retries</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        if not gemini_ok or not adzuna_ok:
            st.info(
                "Add `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` to `.env` "
                "for live searches, or load the offline demo fixture below."
            )

        st.divider()
        st.subheader("Saved Preferences")
        active_uid = st.text_input(
            "User Profile ID",
            key="user_id",
            help="Currency and work-mode preferences are remembered across runs via LangGraph Store.",
        )
        saved_prefs = get_saved_user_preferences(shared_graph, active_uid)
        if saved_prefs:
            pref_parts = [f"{k}: {v}" for k, v in saved_prefs.items()]
            st.caption("Remembered: " + " · ".join(pref_parts))
        else:
            st.caption("No saved preferences for this profile yet.")

        st.divider()
        st.subheader("Sample Prompts")
        selected_example = st.selectbox(
            "Select a sample brief request",
            options=EXAMPLE_REQUESTS,
            key="example_selector",
            label_visibility="collapsed",
        )
        if st.button("Use Example Prompt", use_container_width=True):
            st.session_state["query_input"] = selected_example

        st.divider()
        st.subheader("Workspace Controls")
        st.checkbox(
            "Pause to review/edit search plan",
            key="enable_plan_approval_pause",
            help="Enable the optional 2nd HITL pause to review or edit title variants, lookback days, and currency before querying Adzuna.",
        )
        if st.button("Load Sample Demo Report", use_container_width=True):
            load_demo_workflow(st.session_state, settings=settings)

        if st.button("Reset Session", use_container_width=True):
            reset_ui_session_state(st.session_state)

        st.caption(
            "Checkpoints (`MemorySaver`) and preference memory (`InMemoryStore`) remain active "
            "for this server process."
        )


def _render_workflow_status(result: dict[str, Any] | None) -> None:
    """Display quiet horizontal workflow progress stepper derived strictly from graph state."""
    phase = st.session_state.get("workflow_phase", "idle")
    is_demo = bool(st.session_state.get("is_demo_mode", False))
    if not isinstance(result, dict) or phase == "idle":
        return

    status_info = derive_workflow_status(result, phase=phase, is_demo=is_demo)
    active_tid = st.session_state.get("active_thread_id")
    st.markdown(
        render_stepper_html(
            label=status_info["label"],
            steps=status_info.get("steps") or [],
            thread_id=active_tid,
        ),
        unsafe_allow_html=True,
    )


def _render_clarification_panel(
    result: dict[str, Any],
    shared_graph: CompiledStateGraph,
) -> None:
    """Display HITL clarification questions (or optional plan approval) and resume thread."""
    payload = extract_interrupt_payload(result) or {}
    interrupt_type = payload.get("interrupt_type", "clarification")

    if interrupt_type == "plan_approval":
        st.warning("Search Plan Approval Required")
        st.write(
            payload.get("question")
            or "Review or adjust the drafted search plan before querying Adzuna."
        )
        plan = dict(payload.get("search_plan") or {})
        if plan:
            st.json(plan)

        default_variants = ", ".join(plan.get("title_variants") or [])
        default_days = int(plan.get("max_days_old") or 30)
        default_currency = str(plan.get("target_currency") or "USD")

        with st.form("plan_approval_form", clear_on_submit=True):
            col_a, col_b, col_c = st.columns([3, 1, 1])
            with col_a:
                variants_text = st.text_input(
                    "Title variants (comma-separated, up to 4)",
                    value=default_variants,
                    key="plan_approval_variants_input",
                )
            with col_b:
                days_val = st.number_input(
                    "Lookback (days)",
                    min_value=1,
                    max_value=365,
                    value=default_days,
                    step=5,
                    key="plan_approval_days_input",
                )
            with col_c:
                currency_val = st.text_input(
                    "Currency (ISO)",
                    value=default_currency,
                    max_chars=3,
                    key="plan_approval_currency_input",
                )
            approved = st.form_submit_button("Approve & Run Search", type="primary")

        if approved:
            edited_variants = [v.strip() for v in variants_text.split(",") if v.strip()][:4]
            plan_resume: dict[str, Any] = {
                "title_variants": edited_variants or (plan.get("title_variants") or []),
                "max_days_old": int(days_val),
                "target_currency": (currency_val.strip().upper() or default_currency),
            }
            with st.spinner("Fetching live postings, running parallel batch analysis, and writing brief..."):
                submit_clarification_answer(
                    st.session_state,
                    plan_resume,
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
        st.markdown(f"**Question:** {questions[0]}")
    else:
        st.markdown("**Please clarify before searching:**")
        for idx, q in enumerate(questions, start=1):
            st.markdown(f"{idx}. {q}")

    meta_parts: list[str] = []
    if payload.get("current_role"):
        meta_parts.append(f"Current role: `{payload['current_role']}`")
    if payload.get("current_location"):
        meta_parts.append(f"Current location: `{payload['current_location']}`")
    if missing_fields:
        meta_parts.append(f"Pending: `{', '.join(missing_fields)}`")
    if meta_parts:
        st.caption("  ·  ".join(meta_parts))

    with st.form("clarification_form", clear_on_submit=True):
        answer = st.text_input(
            "Your response",
            key="clarification_widget_input",
            placeholder="e.g., Software Engineer in Austin, Texas, USD",
        )
        resumed = st.form_submit_button("Submit Clarification", type="primary")

    if resumed:
        with st.spinner("Resuming workflow, fetching live postings, and analyzing market..."):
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
    """Render the editorial Talent Market Brief dashboard and export controls."""
    if is_demo:
        st.warning(
            "Sample Demo Fixture Mode: Displayed postings and metrics come from "
            "offline fixture data, not a live Adzuna search or Gemini analysis."
        )

    st.header("Talent Market Brief")

    # Brief metadata strip
    role_disp = report.role or "Unspecified Role"
    loc_disp = report.location or "Unspecified Location"
    gen_at = (report.report_generated_at or "N/A").replace("T", " ").replace("Z", " UTC")
    st.markdown(
        f'<div class="ed-brief-meta">'
        f'<span>Role: <strong>{escape(role_disp)}</strong></span>'
        f'<span>Market: <strong>{escape(loc_disp)}</strong></span>'
        f'<span>Source: <strong>{escape(report.provider.upper())}</strong></span>'
        f'<span>Snapshot: <strong>{escape(gen_at)}</strong></span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Top North-Star KPI Row (4 flat hairline metrics with tabular numerals)
    dq = report.data_quality
    sa = report.salary_analysis
    sal = report.salary_statistics
    hd = report.hiring_demand
    rec = hd.recency

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Unique Postings", f"{report.job_count:,}")
    if sal.status == "available" and sal.median_salary is not None:
        curr = sal.currency or ""
        k2.metric("Median Annual Pay", f"{curr} {sal.median_salary:,.0f}".strip())
    else:
        k2.metric("Median Annual Pay", "Insufficient")
    k3.metric("Explicit Pay Disclosure", f"{sa.pay_disclosure_rate_pct:.1f}%")
    if rec is not None and rec.median_posting_age_days is not None:
        k4.metric("Median Posting Age", f"{rec.median_posting_age_days:.1f} d")
    else:
        k4.metric("Named Employers", f"{report.employer_demand.unique_employers:,}")

    if dq.partial_results:
        st.warning(
            "Partial retrieval: an upstream API page failed after earlier pages succeeded."
        )

    # Section 1: Executive Summary & Actionable Recommendations (Editorial 2-column split)
    st.subheader("Executive Brief & Recommendations")
    sum_col, rec_col = st.columns([1.25, 1.0], gap="medium")
    with sum_col:
        st.markdown(
            render_summary_panel_html(
                summary=report.market_summary,
                outlook=report.outlook,
                fallback_outlook=report.hiring_outlook,
            ),
            unsafe_allow_html=True,
        )
    with rec_col:
        if report.recommendations is not None:
            st.markdown(
                render_recommendations_html(report.recommendations),
                unsafe_allow_html=True,
            )

    # Section 2: Compensation Intelligence (Levels.fyi-style Range Bar + Cohort Table)
    st.subheader("Compensation Distribution")
    explicit_cnt = (
        sa.explicit_salary_postings
        if (sa.explicit_salary_postings or sa.predicted_salary_postings)
        else sa.postings_with_salary
    )
    if sal.status == "available" and sal.min_salary is not None:
        st.markdown(
            render_compensation_band_html(
                sal=sal,
                disclosure_pct=sa.pay_disclosure_rate_pct,
                explicit_count=explicit_cnt,
                total_postings=sa.total_postings,
                predicted_count=sa.predicted_salary_postings,
            ),
            unsafe_allow_html=True,
        )
    else:
        st.info(
            "Comparable salary statistics are unavailable due to missing or insufficient salary disclosures."
        )

    if sa.cohorts:
        cohort_rows = [
            {
                "Currency": c.currency or "Unspecified",
                "Period": c.salary_period or "unspecified",
                "Type": (
                    "Provider Estimate"
                    if c.is_predicted is True
                    else ("Explicit Pay" if c.is_predicted is False else "Unspecified")
                ),
                "Sample (n)": c.sample_size,
                "Status": c.status,
                "Min": f"{c.min_salary:,.0f}" if c.min_salary is not None else "—",
                "P25": f"{c.p25_salary:,.0f}" if c.p25_salary is not None else "—",
                "Median": f"{c.median_salary:,.0f}" if c.median_salary is not None else "—",
                "P75": f"{c.p75_salary:,.0f}" if c.p75_salary is not None else "—",
                "Max": f"{c.max_salary:,.0f}" if c.max_salary is not None else "—",
            }
            for c in sa.cohorts
        ]
        st.dataframe(pd.DataFrame(cohort_rows), hide_index=True, use_container_width=True)

    if sa.conversion_assumptions:
        with st.expander("Compensation Methodology & Normalization Notes"):
            for note in sa.conversion_assumptions:
                st.markdown(f"- {note}")

    # Section 3: Skills & Hiring Employers (Clean Editorial Altair Bars)
    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        st.subheader("Most Requested Skills")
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
            st.altair_chart(
                build_horizontal_bar_chart(
                    skills_df,
                    label_col="Skill",
                    value_col="Mentions",
                    share_col="Share (%)",
                    bar_color="#1B4332",
                ),
                use_container_width=True,
                theme=None,
            )
            with st.expander("View Full Skills Table"):
                st.dataframe(skills_df, hide_index=True, use_container_width=True)
        else:
            st.info("No skill mentions detected in available posting titles or descriptions.")

    with right_col:
        st.subheader("Leading Hiring Employers")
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
            st.altair_chart(
                build_horizontal_bar_chart(
                    emp_df,
                    label_col="Employer",
                    value_col="Open Roles",
                    share_col="Share (%)",
                    bar_color="#3A5A50",
                ),
                use_container_width=True,
                theme=None,
            )
            with st.expander("View Full Employers Table"):
                st.dataframe(emp_df, hide_index=True, use_container_width=True)
        else:
            st.info("No named employers available in retrieved postings.")

    # Section 4: Demand Freshness & Seniority Mix
    st.subheader("Hiring Demand & Posting Freshness")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Unique Retrieved", f"{hd.unique_retrieved_postings:,}")
    d2.metric(
        "Provider Total",
        f"{hd.reported_total_available:,}"
        if hd.reported_total_available is not None
        else "Not reported",
    )
    d3.metric("Posted Last 7d", f"{rec.posted_last_7_days:,}" if rec is not None else "N/A")
    d4.metric("Posted Last 14d", f"{rec.posted_last_14_days:,}" if rec is not None else "N/A")
    if rec is not None:
        st.caption(f"{rec.recency_summary}  ·  {hd.demand_outlook}")

    # Section 5: Confidence-Tagged Insights Ledger
    st.subheader("Evidence-Backed Market Insights")
    for insight in report.market_insights:
        pill_cls = confidence_pill_class(insight.confidence)
        conf_badge = f"{insight.confidence} confidence · n={insight.posting_count}"
        ev_parts: list[str] = []
        if insight.supporting_evidence:
            ev_parts.append(f"Evidence: {'; '.join(insight.supporting_evidence)}")
        if insight.confidence_reason:
            ev_parts.append(insight.confidence_reason)
        ev_line = "  |  ".join(ev_parts)
        ev_html = f'<div class="ed-insight-ev">{escape(ev_line)}</div>' if ev_line else ""
        st.markdown(
            f'<div class="ed-insight-item">'
            f'<div class="ed-insight-head">'
            f'<span class="ed-insight-title">{escape(insight.title)}</span>'
            f'<span>'
            f'<span class="ed-pill {pill_cls}">{escape(conf_badge)}</span> '
            f'<span class="ed-pill ed-pill-neutral">{escape(insight.source)}</span>'
            f"</span>"
            f"</div>"
            f'<div class="ed-insight-body">{escape(insight.insight)}</div>'
            f"{ev_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Section 6: Run Notes, Caveats & Source Postings (Structured Tabs / Expanders)
    st.subheader("Run Notes, Audit Trail & Source Postings")
    tab_notes, tab_jobs = st.tabs(["Run Notes & Limitations", f"Source Postings ({report.job_count})"])

    with tab_notes:
        if report.run_notes is not None:
            rn = report.run_notes
            irrel_part = (
                f" ({rn.postings_filtered_irrelevant} irrelevant filtered)"
                if rn.postings_filtered_irrelevant > 0
                else ""
            )
            st.markdown(
                f"**Pipeline Telemetry:** `{rn.postings_fetched}` fetched → "
                f"`{rn.postings_deduplicated}` deduplicated → "
                f"`{rn.postings_analyzed}` relevant analyzed{irrel_part}  ·  "
                f"**Tool calls:** `{rn.tool_calls_count}`  ·  "
                f"**Broadening retries:** `{rn.search_retries}`  ·  "
                f"**Parallel batches:** `{rn.batches_processed}`"
            )
            if rn.recalled_preferences:
                st.markdown(f"**Recalled Store Preferences:** `{rn.recalled_preferences}`")
            if rn.questions_and_answers:
                st.markdown("**Clarification Q&A Transcript**")
                for qa in rn.questions_and_answers:
                    st.markdown(
                        f"- Round {qa.attempt}: Q: `{' | '.join(qa.questions)}` → A: `{qa.answer}`"
                    )
            if rn.broadening_applied:
                st.markdown("**Search Broadening Log**")
                for item in rn.broadening_applied:
                    st.markdown(f"- {item}")
            if rn.assumptions:
                st.markdown("**Methodology Assumptions**")
                for note in rn.assumptions:
                    st.markdown(f"- {note}")
            st.markdown("**Confidence Thresholds**")
            for level, desc in rn.confidence_thresholds.items():
                st.markdown(f"- **{level}:** {desc}")

        st.markdown("**Limitations**")
        for lim in report.limitations or report.data_limitations:
            st.markdown(f"- {lim}")

    with tab_jobs:
        job_rows = build_jobs_table_rows(result.get("job_postings"))
        if job_rows:
            st.dataframe(
                pd.DataFrame(job_rows),
                hide_index=True,
                use_container_width=True,
                column_config={"Source": st.column_config.LinkColumn("Source URL")},
            )
        else:
            st.info("Zero job postings were retrieved for this query.")

    # Section 7: Brief Downloads
    st.subheader("Export Brief")
    downloads = prepare_report_downloads(report, is_demo=is_demo)
    dl_col1, dl_col2, _spacer = st.columns([1, 1, 2])
    dl_col1.download_button(
        label="Download JSON Report",
        data=downloads["json_data"],
        file_name=downloads["json_filename"],
        mime="application/json",
        use_container_width=True,
    )
    dl_col2.download_button(
        label="Download Markdown Report",
        data=downloads["markdown_data"],
        file_name=downloads["markdown_filename"],
        mime="text/markdown",
        use_container_width=True,
    )


def main() -> None:
    """Render the editorial light-mode Talent Market Scout Agent Streamlit application."""
    st.set_page_config(
        page_title="Talent Market Scout Agent",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _sync_streamlit_secrets_to_env()
    st.markdown(EDITORIAL_LIGHT_CSS, unsafe_allow_html=True)
    init_ui_session_state(st.session_state)

    shared_graph = get_shared_graph()
    settings = get_settings()

    _render_sidebar(shared_graph)

    # Editorial Masthead
    st.markdown('<div class="ed-eyebrow">Talent Market Intelligence</div>', unsafe_allow_html=True)
    st.title("Talent Market Scout Agent")
    st.markdown(
        '<div class="ed-subtitle">'
        "Turn a hiring request into an evidence-backed market brief: active volume, "
        "annualized compensation bands, requested skills, employer competition, and hiring outlook."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.form("request_form"):
        user_query = st.text_area(
            "Hiring request (role, location, and optional seniority, work mode, or currency)",
            key="query_input",
            height=88,
            placeholder="e.g., Data Analyst, Bangalore   |   or   |   Engineer, Texas",
        )
        submitted = st.form_submit_button("Analyze Market", type="primary")

    if submitted:
        with st.spinner("Analyzing hiring request and scouting live job market..."):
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
    elif st.session_state.get("workflow_phase", "idle") == "idle" and not st.session_state.get("last_error"):
        st.markdown(render_idle_guide_html(), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
