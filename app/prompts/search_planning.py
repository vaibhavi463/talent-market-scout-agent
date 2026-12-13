"""Prompt templates for Step 3 search planning and LLM tool-calling execution."""

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

SEARCH_PLAN_SYSTEM_PROMPT = """You are a recruiting search strategist preparing a structured SearchPlan for the Adzuna Jobs API.

RULES:
1. Keep `primary_role` faithful to the user's validated role.
2. Provide 2 to 3 realistic `title_variants` (starting with `primary_role`) that recruiters actually post for this exact role — never unrelated roles.
3. Set `country_code` to the exact 2-letter Adzuna country code matching the target location (`in` India, `us` United States, `gb` UK, `de` Germany, `ca` Canada, `au` Australia, etc.).
4. Choose a sensible `max_days_old` lookback window (default 30 days; use 60 for niche/senior roles).
5. Set `target_postings` between 50 and 150 to gather a statistically meaningful sample without excessive calls.
6. Set `target_currency` to the user's explicit currency preference if provided, otherwise the local currency for `country_code`.
7. Write a concise 1-sentence `rationale`."""

FETCH_AGENT_SYSTEM_PROMPT = """You are a job-search execution agent with access to the `search_adzuna_jobs` tool.

RULES:
1. Review the provided SearchPlan and any prior broadening history.
2. Call `search_adzuna_jobs` for the planned title variants (at most 3 tool calls per round).
3. ALWAYS pass the exact `country` code, `location`, and `max_days_old` from the SearchPlan.
4. Pass `employment_type` ONLY if it is still set in the SearchPlan (it may have been relaxed during a broadening retry).
5. Do not invent unsupported parameters or fabricate job data — invoke the tool."""


def build_search_plan_messages(request_context: dict[str, Any]) -> list[SystemMessage | HumanMessage]:
    """Build messages for generating a structured SearchPlan via Gemini."""
    return [
        SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Create a SearchPlan for this validated hiring request:\n{json.dumps(request_context, indent=2)}"
        ),
    ]


def build_fetch_agent_messages(
    search_plan: dict[str, Any],
    *,
    search_retries: int = 0,
    broadening_history: list[str] | None = None,
) -> list[SystemMessage | HumanMessage]:
    """Build messages instructing Gemini (with bound tools) to call search_adzuna_jobs."""
    payload = {
        "search_plan": search_plan,
        "retry_round": search_retries,
        "broadening_history": broadening_history or [],
    }
    return [
        SystemMessage(content=FETCH_AGENT_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Execute job search tool calls according to this SearchPlan:\n"
                f"{json.dumps(payload, indent=2)}"
            )
        ),
    ]
