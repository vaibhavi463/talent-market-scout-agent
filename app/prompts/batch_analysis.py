"""Prompt templates for parallel batched LLM skill and relevance extraction."""

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

BATCH_ANALYSIS_SYSTEM_PROMPT = """You are a domain-agnostic talent market analyst extracting skills and checking job relevance from a batch of job postings.

RULES:
1. Inspect every posting in the batch using its `posting_id`, `title`, and `description`.
2. Set `is_relevant = false` ONLY if the posting is clearly for a completely unrelated occupation; otherwise set `is_relevant = true`.
3. Extract ONLY skills, tools, frameworks, certifications, or professional competencies explicitly mentioned in the posting's title or description. NEVER invent skills.
4. Count each canonical skill AT MOST ONCE per posting (no duplicate skills in one posting's `skills` list).
5. Normalize obvious spelling variants to a clean canonical label and record those normalizations in `synonym_merges` (e.g., `{"Postgres": "PostgreSQL", "PowerBI": "Power BI", "K8s": "Kubernetes", "JS": "JavaScript", "MS Excel": "Excel"}`).
6. Extract domain-appropriate skills for ANY role (e.g., for Data Analysts: SQL, Excel, Tableau, Power BI, Python, R, Snowflake, dbt, Statistics; for Nurses: BLS, ACLS, Epic EHR, Patient Care; for Software Engineers: Python, Java, AWS, Docker, etc.)."""


def build_batch_analysis_messages(
    *,
    batch_id: int,
    target_role: str,
    postings: list[dict[str, Any]],
) -> list[SystemMessage | HumanMessage]:
    """Build compact prompt payload for one parallel analysis batch."""
    compact_items = [
        {
            "posting_id": str(p.get("provider_job_id") or idx),
            "title": (p.get("title") or "")[:140],
            "description": (p.get("description") or "")[:600],
        }
        for idx, p in enumerate(postings)
    ]
    payload = {
        "batch_id": batch_id,
        "target_role": target_role,
        "postings": compact_items,
    }
    return [
        SystemMessage(content=BATCH_ANALYSIS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Extract canonical skills and relevance for each posting in this batch:\n"
                f"{json.dumps(payload, indent=2)}"
            )
        ),
    ]
