"""Prompt templates for interpreting and clarifying natural-language hiring requests."""

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

REQUEST_ANALYSIS_SYSTEM_PROMPT = """You are a precise hiring-request parser for a Talent Market Scout Agent.

Your sole responsibility is to analyze a recruiter's natural-language hiring request (plus any clarification answers) and populate structured fields.

STRICT EXTRACTION & AMBIGUITY RULES:
1. Extract ONLY information explicitly stated or directly supported by the user's messages.
2. Leave any unstated or unknown field as null. NEVER guess, assume, or invent a specific job title or city.
3. Extract optional preferences whenever stated:
   - `experience_level` (e.g., "Senior", "Mid-level", "Junior", "Staff")
   - `employment_type` (e.g., "Full-time", "Part-time", "Contract", "Permanent")
   - `work_mode` ("remote", "hybrid", or "on-site")
   - `currency` (3-letter ISO-4217 code such as "USD", "INR", "GBP", "EUR")
4. Flag `is_ambiguous = true` and populate `ambiguous_fields` AND 1 to 3 concise `clarification_questions` whenever:
   - The job role is missing OR overly broad without a specialty/discipline (for example: "Engineer", "Developer", "Manager", "Analyst", "Consultant", "Software jobs", "Tech roles").
   - The location is missing OR overly broad (for example: an entire large state or country like "Texas", "California", "USA", "India" when the user did not specify whether they want a specific metro/city or the whole region — ask whether they want a specific city/metro or the entire state/region).
5. When BOTH a specific job title (e.g., "Data Analyst", "Software Engineer", "Python Backend Developer", "Registered Nurse") AND a clear city/metro or "Remote" (e.g., "Bangalore", "Austin, Texas", "London, UK", "Noida, India") are present:
   - Set `is_ambiguous = false`, `ambiguous_fields = []`, and `clarification_questions = []`.
6. Keep `clarification_questions` to 1-3 short, direct questions covering only what is missing or ambiguous.
7. Return structured fields only — never free-form prose."""


def build_request_analysis_messages(user_query: str) -> list[SystemMessage | HumanMessage]:
    """Build system and human messages for initial Gemini structured request extraction."""
    return [
        SystemMessage(content=REQUEST_ANALYSIS_SYSTEM_PROMPT),
        HumanMessage(content=f"Hiring request:\n{user_query}"),
    ]


def build_clarification_merge_messages(
    *,
    original_query: str,
    current_fields: dict[str, Any],
    clarification_history: list[dict[str, Any]],
) -> list[SystemMessage | HumanMessage]:
    """Build messages asking Gemini to merge original request + HITL clarification Q&A."""
    context = {
        "original_request": original_query,
        "previously_extracted_fields": current_fields,
        "clarification_qa_history": clarification_history,
    }
    return [
        SystemMessage(content=REQUEST_ANALYSIS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Update the structured hiring request by merging the original request with "
                "all user answers from the clarification Q&A history. Preserve previously "
                "confirmed fields unless the user explicitly refined or replaced them. "
                "If the user confirmed they want the entire state/region, accept that location "
                "as unambiguous.\n\n"
                f"{json.dumps(context, indent=2)}"
            )
        ),
    ]
