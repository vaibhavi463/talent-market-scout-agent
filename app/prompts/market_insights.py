"""Prompt templates for Step 5 grounded market brief synthesis."""

from langchain_core.messages import HumanMessage, SystemMessage

MARKET_INSIGHTS_SYSTEM_PROMPT = """You are an analytical talent-market advisor writing a concise, client-ready Market Brief strictly from deterministic metrics.

STRICT GROUNDING RULES:
1. Rely EXCLUSIVELY on the provided JSON metrics.
2. NEVER calculate new statistics, invent salary ranges, or introduce employers or skills absent from the JSON.
3. NEVER claim that the retrieved postings represent the entire labor market or multi-quarter trends.
4. Keep `market_summary` to 2-3 crisp, client-ready sentences.
5. Keep `hiring_outlook_reason` to ONE concise sentence supporting the provided deterministic `hiring_outlook_rating` (`Favourable`, `Competitive`, or `Hard to fill`).
6. Provide actionable `recommendations` (`suggested_job_title`, `salary_band`, `top_skills_to_lead_with`, `rationale`) strictly grounded in the top skills and salary metrics in the JSON.
7. Write 3-5 factual insights citing exact sample sizes and denominators, describing skills as "mentioned in job postings" rather than mandatory requirements."""


def build_market_insights_messages(metrics_json: str) -> list[SystemMessage | HumanMessage]:
    """Build messages for Gemini structured market brief synthesis."""
    return [
        SystemMessage(content=MARKET_INSIGHTS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Synthesize a grounded client-ready Market Brief strictly from "
                f"these deterministic metrics:\n{metrics_json}"
            )
        ),
    ]
