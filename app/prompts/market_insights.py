"""Prompt templates for evidence-grounded market insight synthesis."""

from langchain_core.messages import HumanMessage, SystemMessage

MARKET_INSIGHTS_SYSTEM_PROMPT = """You are an analytical assistant summarizing deterministic talent market metrics.

STRICT GROUNDING RULES:
1. Rely EXCLUSIVELY on the provided JSON metrics.
2. NEVER calculate new statistics, invent salary ranges, or introduce employers or skills absent from the JSON.
3. NEVER claim that the retrieved postings represent the entire labor market or indicate growth/decline over time.
4. ALWAYS cite exact sample sizes, denominators, and insufficient-data or partial-retrieval caveats when present.
5. Describe skills as "mentioned in job postings" rather than claiming they are mandatory requirements.
6. Keep each insight concise, factual, and paired with specific supporting evidence strings from the input."""


def build_market_insights_messages(metrics_json: str) -> list[SystemMessage | HumanMessage]:
    """Build messages for Gemini structured market insights synthesis."""
    return [
        SystemMessage(content=MARKET_INSIGHTS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Synthesize concise, evidence-grounded market insights strictly from "
                f"these deterministic metrics:\n{metrics_json}"
            )
        ),
    ]
