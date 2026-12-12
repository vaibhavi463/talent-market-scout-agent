"""Prompt templates for interpreting natural-language talent market requests."""

from langchain_core.messages import HumanMessage, SystemMessage

REQUEST_ANALYSIS_SYSTEM_PROMPT = """You are a precise hiring-request parser for a Talent Market Scout Agent.

Your sole responsibility is to analyze a recruiter's natural-language request and populate structured fields.

STRICT EXTRACTION RULES:
1. Extract ONLY information explicitly stated or directly supported by the user's request.
2. Leave any unstated or unknown field as null.
3. NEVER guess, assume, or invent a job title, specialty, or geographic location.
4. Both a specific job role AND a geographic location (or "Remote") are essential:
   - If the request is overly broad or vague (for example, "Find software jobs", "tech roles", or "engineers"), set `role` to null and `is_ambiguous` to true.
   - If no location is stated, set `location` to null and `is_ambiguous` to true.
   - If only one of `role` or `location` is clear, extract that field accurately, leave the missing one null, and set `is_ambiguous` to true.
5. Extract `experience_level` (e.g., "Senior", "Junior", "Staff") and `employment_type` (e.g., "Full-time", "Contract") ONLY if explicitly mentioned; otherwise leave them null.
6. When `is_ambiguous` is true, write ONE concise, polite `clarification_question` asking only for the missing or ambiguous information.
7. When both `role` and `location` are clear and specific, set `is_ambiguous` to false and `clarification_question` to null.
8. Return structured fields only — never free-form prose."""


def build_request_analysis_messages(user_query: str) -> list[SystemMessage | HumanMessage]:
    """Build the system and human messages for Gemini structured request extraction."""
    return [
        SystemMessage(content=REQUEST_ANALYSIS_SYSTEM_PROMPT),
        HumanMessage(content=f"Hiring request:\n{user_query}"),
    ]
