"""Transparent taxonomy-based skill extraction from job titles and descriptions."""

import re
from typing import Any, Sequence, Union

from app.schemas.job import JobPosting
from app.schemas.report import SkillDemand, SkillsAnalysis

# (canonical_label, category, regex_patterns)
SKILL_TAXONOMY: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    # Programming languages
    ("Python", "technical", (r"(?<![A-Za-z0-9_])python(?![A-Za-z0-9_])",)),
    ("Java", "technical", (r"(?<![A-Za-z0-9_])java(?![A-Za-z0-9_]|script)",)),
    (
        "JavaScript",
        "technical",
        (r"(?<![A-Za-z0-9_])(?:javascript|js)(?![A-Za-z0-9_])",),
    ),
    (
        "TypeScript",
        "technical",
        (r"(?<![A-Za-z0-9_])(?:typescript|ts)(?![A-Za-z0-9_])",),
    ),
    (
        "Go",
        "technical",
        (
            r"(?<![A-Za-z0-9_])golang(?![A-Za-z0-9_])",
            r"(?<![A-Za-z0-9_])Go(?=\s+(?:developer|engineer|programming|language|backend|services|microservices)\b)",
        ),
    ),
    ("Rust", "technical", (r"(?<![A-Za-z0-9_])rust(?![A-Za-z0-9_])",)),
    ("C++", "technical", (r"(?<![A-Za-z0-9_])c\+\+(?![A-Za-z0-9_])",)),
    ("C#", "technical", (r"(?<![A-Za-z0-9_])c#(?![A-Za-z0-9_])",)),
    # Data & databases
    ("SQL", "technical", (r"(?<![A-Za-z0-9_])sql(?![A-Za-z0-9_])",)),
    (
        "PostgreSQL",
        "technical",
        (r"(?<![A-Za-z0-9_])(?:postgresql|postgres)(?![A-Za-z0-9_])",),
    ),
    ("MySQL", "technical", (r"(?<![A-Za-z0-9_])mysql(?![A-Za-z0-9_])",)),
    ("MongoDB", "technical", (r"(?<![A-Za-z0-9_])mongodb(?![A-Za-z0-9_])",)),
    ("Redis", "technical", (r"(?<![A-Za-z0-9_])redis(?![A-Za-z0-9_])",)),
    ("NoSQL", "technical", (r"(?<![A-Za-z0-9_])nosql(?![A-Za-z0-9_])",)),
    ("Apache Spark", "technical", (r"(?<![A-Za-z0-9_])(?:apache\s+spark|pyspark|spark)(?![A-Za-z0-9_])",)),
    ("Kafka", "technical", (r"(?<![A-Za-z0-9_])kafka(?![A-Za-z0-9_])",)),
    # Cloud & DevOps
    (
        "AWS",
        "technical",
        (r"(?<![A-Za-z0-9_])(?:aws|amazon\s+web\s+services)(?![A-Za-z0-9_])",),
    ),
    ("Azure", "technical", (r"(?<![A-Za-z0-9_])(?:microsoft\s+azure|azure)(?![A-Za-z0-9_])",)),
    (
        "GCP",
        "technical",
        (r"(?<![A-Za-z0-9_])(?:gcp|google\s+cloud(?:\s+platform)?)(?![A-Za-z0-9_])",),
    ),
    ("Docker", "technical", (r"(?<![A-Za-z0-9_])docker(?![A-Za-z0-9_])",)),
    (
        "Kubernetes",
        "technical",
        (r"(?<![A-Za-z0-9_])(?:kubernetes|k8s)(?![A-Za-z0-9_])",),
    ),
    ("Terraform", "technical", (r"(?<![A-Za-z0-9_])terraform(?![A-Za-z0-9_])",)),
    ("CI/CD", "technical", (r"(?<![A-Za-z0-9_])ci\s*/?\s*cd(?![A-Za-z0-9_])",)),
    ("Git", "technical", (r"(?<![A-Za-z0-9_])git(?![A-Za-z0-9_]|hub|lab)",)),
    ("Linux", "technical", (r"(?<![A-Za-z0-9_])linux(?![A-Za-z0-9_])",)),
    # Frameworks & AI
    ("FastAPI", "technical", (r"(?<![A-Za-z0-9_])fastapi(?![A-Za-z0-9_])",)),
    ("Django", "technical", (r"(?<![A-Za-z0-9_])django(?![A-Za-z0-9_])",)),
    ("Flask", "technical", (r"(?<![A-Za-z0-9_])flask(?![A-Za-z0-9_])",)),
    ("React", "technical", (r"(?<![A-Za-z0-9_])react(?:\.?js)?(?![A-Za-z0-9_])",)),
    ("Node.js", "technical", (r"(?<![A-Za-z0-9_])node\.?js(?![A-Za-z0-9_])",)),
    ("REST API", "technical", (r"(?<![A-Za-z0-9_])rest(?:ful)?\s+apis?(?![A-Za-z0-9_])",)),
    ("GraphQL", "technical", (r"(?<![A-Za-z0-9_])graphql(?![A-Za-z0-9_])",)),
    (
        "Machine Learning",
        "technical",
        (r"(?<![A-Za-z0-9_])(?:machine\s+learning|ml)(?![A-Za-z0-9_])",),
    ),
    ("PyTorch", "technical", (r"(?<![A-Za-z0-9_])pytorch(?![A-Za-z0-9_])",)),
    ("TensorFlow", "technical", (r"(?<![A-Za-z0-9_])tensorflow(?![A-Za-z0-9_])",)),
    ("LangChain", "technical", (r"(?<![A-Za-z0-9_])langchain(?![A-Za-z0-9_])",)),
    ("LangGraph", "technical", (r"(?<![A-Za-z0-9_])langgraph(?![A-Za-z0-9_])",)),
    (
        "LLM / GenAI",
        "technical",
        (r"(?<![A-Za-z0-9_])(?:llms?|large\s+language\s+models?|genai|generative\s+ai)(?![A-Za-z0-9_])",),
    ),
    # Soft / Professional skills
    ("Communication", "soft", (r"(?<![A-Za-z0-9_])communicat(?:ion|ing)(?![A-Za-z0-9_])",)),
    ("Leadership", "soft", (r"(?<![A-Za-z0-9_])leadership(?![A-Za-z0-9_])",)),
    (
        "Collaboration",
        "soft",
        (r"(?<![A-Za-z0-9_])(?:collaborat(?:ion|ive)|teamwork)(?![A-Za-z0-9_])",),
    ),
    ("Problem Solving", "soft", (r"(?<![A-Za-z0-9_])problem[\s-]+solving(?![A-Za-z0-9_])",)),
    ("Agile / Scrum", "soft", (r"(?<![A-Za-z0-9_])(?:agile|scrum)(?![A-Za-z0-9_])",)),
    ("Mentoring", "soft", (r"(?<![A-Za-z0-9_])mentor(?:ing|ship)?(?![A-Za-z0-9_])",)),
    (
        "Stakeholder Management",
        "soft",
        (r"(?<![A-Za-z0-9_])stakeholder\s+management(?![A-Za-z0-9_])",),
    ),
)

_COMPILED_TAXONOMY: tuple[tuple[str, str, tuple[re.Pattern[str], ...]], ...] = tuple(
    (
        label,
        category,
        tuple(
            re.compile(pat) if label == "Go" and "Go(?" in pat else re.compile(pat, re.IGNORECASE)
            for pat in patterns
        ),
    )
    for label, category, patterns in SKILL_TAXONOMY
)


def _get_text(record: Union[JobPosting, dict[str, Any]], key: str) -> str:
    value = getattr(record, key, None) if isinstance(record, JobPosting) else record.get(key)
    return value.strip() if isinstance(value, str) else ""


def extract_skills_from_text(text: str) -> list[tuple[str, str]]:
    """Return unique (canonical_skill, category) pairs matched in text."""
    found: list[tuple[str, str]] = []
    for label, category, patterns in _COMPILED_TAXONOMY:
        if any(pattern.search(text) for pattern in patterns):
            found.append((label, category))
    return found


def analyze_skills(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    top_n: int = 15,
) -> SkillsAnalysis:
    """Count skill mentions at most once per posting across available titles and descriptions."""
    counts: dict[tuple[str, str], int] = {}
    analyzed_postings = 0
    postings_with_descriptions = 0
    excluded_count = 0

    for record in postings:
        title = _get_text(record, "title")
        description = _get_text(record, "description")
        if description:
            postings_with_descriptions += 1

        combined_text = " ".join(part for part in (title, description) if part).strip()
        if not combined_text:
            excluded_count += 1
            continue

        analyzed_postings += 1
        for skill_key in extract_skills_from_text(combined_text):
            counts[skill_key] = counts.get(skill_key, 0) + 1

    if analyzed_postings == 0:
        return SkillsAnalysis(
            analyzed_postings=0,
            postings_with_descriptions=postings_with_descriptions,
            excluded_count=excluded_count,
        )

    all_items = [
        SkillDemand(
            skill=label,
            mention_count=count,
            share_percentage=round((count / analyzed_postings) * 100.0, 1),
            category=category,
            denominator=analyzed_postings,
        )
        for (label, category), count in counts.items()
    ]
    all_items.sort(key=lambda item: (-item.mention_count, item.skill.lower()))

    technical_skills = [item for item in all_items if item.category == "technical"]
    soft_skills = [item for item in all_items if item.category == "soft"]

    return SkillsAnalysis(
        technical_skills=technical_skills,
        soft_skills=soft_skills,
        top_skills=all_items[:top_n],
        analyzed_postings=analyzed_postings,
        postings_with_descriptions=postings_with_descriptions,
        excluded_count=excluded_count,
        methodology_note=(
            f"Skills are extracted from available titles and descriptions across "
            f"{analyzed_postings} postings ({postings_with_descriptions} with descriptions). "
            "Each skill is counted at most once per posting; mentions do not imply mandatory requirements."
        ),
    )
