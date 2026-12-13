"""Skill extraction combining parallel batched LLM outputs with expanded taxonomy fallback."""

import re
from typing import Any, Sequence, Union

from app.schemas.job import JobPosting
from app.schemas.report import BatchExtractionOutput, SkillDemand, SkillsAnalysis

# Expanded domain-covering fallback taxonomy: (canonical_label, category, regex_patterns)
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
    (
        "R",
        "technical",
        (
            r"(?<![A-Za-z0-9_])rstudio(?![A-Za-z0-9_])",
            r"(?<![A-Za-z0-9_])R(?=\s*(?:,|/|and\s+Python|programming|language|statistical)\b)",
        ),
    ),
    # Data, Analytics & BI
    ("SQL", "technical", (r"(?<![A-Za-z0-9_])sql(?![A-Za-z0-9_])",)),
    ("Excel", "technical", (r"(?<![A-Za-z0-9_])(?:ms\s+excel|microsoft\s+excel|excel)(?![A-Za-z0-9_])",)),
    ("Power BI", "technical", (r"(?<![A-Za-z0-9_])power\s*bi(?![A-Za-z0-9_])",)),
    ("Tableau", "technical", (r"(?<![A-Za-z0-9_])tableau(?![A-Za-z0-9_])",)),
    ("Looker", "technical", (r"(?<![A-Za-z0-9_])looker(?![A-Za-z0-9_])",)),
    ("Snowflake", "technical", (r"(?<![A-Za-z0-9_])snowflake(?![A-Za-z0-9_])",)),
    ("BigQuery", "technical", (r"(?<![A-Za-z0-9_])bigquery(?![A-Za-z0-9_])",)),
    ("dbt", "technical", (r"(?<![A-Za-z0-9_])dbt(?![A-Za-z0-9_])",)),
    ("Airflow", "technical", (r"(?<![A-Za-z0-9_])(?:apache\s+)?airflow(?![A-Za-z0-9_])",)),
    ("Pandas", "technical", (r"(?<![A-Za-z0-9_])pandas(?![A-Za-z0-9_])",)),
    ("ETL", "technical", (r"(?<![A-Za-z0-9_])etl(?![A-Za-z0-9_])",)),
    ("Statistics", "technical", (r"(?<![A-Za-z0-9_])statist(?:ics|ical)(?![A-Za-z0-9_])",)),
    ("Data Visualization", "technical", (r"(?<![A-Za-z0-9_])data\s+visuali[sz]ation(?![A-Za-z0-9_])",)),
    ("Data Modeling", "technical", (r"(?<![A-Za-z0-9_])data\s+model(?:ing|ling)(?![A-Za-z0-9_])",)),
    ("A/B Testing", "technical", (r"(?<![A-Za-z0-9_])a/b\s+testing(?![A-Za-z0-9_])",)),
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
    ("AWS", "technical", (r"(?<![A-Za-z0-9_])(?:aws|amazon\s+web\s+services)(?![A-Za-z0-9_])",)),
    ("Azure", "technical", (r"(?<![A-Za-z0-9_])(?:microsoft\s+azure|azure)(?![A-Za-z0-9_])",)),
    ("GCP", "technical", (r"(?<![A-Za-z0-9_])(?:gcp|google\s+cloud(?:\s+platform)?)(?![A-Za-z0-9_])",)),
    ("Docker", "technical", (r"(?<![A-Za-z0-9_])docker(?![A-Za-z0-9_])",)),
    ("Kubernetes", "technical", (r"(?<![A-Za-z0-9_])(?:kubernetes|k8s)(?![A-Za-z0-9_])",)),
    ("Terraform", "technical", (r"(?<![A-Za-z0-9_])terraform(?![A-Za-z0-9_])",)),
    ("CI/CD", "technical", (r"(?<![A-Za-z0-9_])ci\s*/?\s*cd(?![A-Za-z0-9_])",)),
    ("Git", "technical", (r"(?<![A-Za-z0-9_])git(?![A-Za-z0-9_]|hub|lab)",)),
    ("Linux", "technical", (r"(?<![A-Za-z0-9_])linux(?![A-Za-z0-9_])",)),
    # Web, Frameworks & AI
    ("FastAPI", "technical", (r"(?<![A-Za-z0-9_])fastapi(?![A-Za-z0-9_])",)),
    ("Django", "technical", (r"(?<![A-Za-z0-9_])django(?![A-Za-z0-9_])",)),
    ("Flask", "technical", (r"(?<![A-Za-z0-9_])flask(?![A-Za-z0-9_])",)),
    ("React", "technical", (r"(?<![A-Za-z0-9_])react(?:\.?js)?(?![A-Za-z0-9_])",)),
    ("Node.js", "technical", (r"(?<![A-Za-z0-9_])node\.?js(?![A-Za-z0-9_])",)),
    ("REST API", "technical", (r"(?<![A-Za-z0-9_])rest(?:ful)?\s+apis?(?![A-Za-z0-9_])",)),
    ("GraphQL", "technical", (r"(?<![A-Za-z0-9_])graphql(?![A-Za-z0-9_])",)),
    ("Machine Learning", "technical", (r"(?<![A-Za-z0-9_])(?:machine\s+learning|ml)(?![A-Za-z0-9_])",)),
    ("PyTorch", "technical", (r"(?<![A-Za-z0-9_])pytorch(?![A-Za-z0-9_])",)),
    ("TensorFlow", "technical", (r"(?<![A-Za-z0-9_])tensorflow(?![A-Za-z0-9_])",)),
    ("LangChain", "technical", (r"(?<![A-Za-z0-9_])langchain(?![A-Za-z0-9_])",)),
    ("LangGraph", "technical", (r"(?<![A-Za-z0-9_])langgraph(?![A-Za-z0-9_])",)),
    ("LLM / GenAI", "technical", (r"(?<![A-Za-z0-9_])(?:llms?|large\s+language\s+models?|genai|generative\s+ai)(?![A-Za-z0-9_])",)),
    # Business, Product & General Domain
    ("Project Management", "domain", (r"(?<![A-Za-z0-9_])project\s+management(?![A-Za-z0-9_])",)),
    ("Product Management", "domain", (r"(?<![A-Za-z0-9_])product\s+management(?![A-Za-z0-9_])",)),
    ("Financial Modeling", "domain", (r"(?<![A-Za-z0-9_])financial\s+model(?:ing|ling)(?![A-Za-z0-9_])",)),
    ("Salesforce", "domain", (r"(?<![A-Za-z0-9_])salesforce(?![A-Za-z0-9_])",)),
    ("SAP", "domain", (r"(?<![A-Za-z0-9_])sap(?![A-Za-z0-9_])",)),
    ("CAD / AutoCAD", "domain", (r"(?<![A-Za-z0-9_])(?:autocad|solidworks|cad)(?![A-Za-z0-9_])",)),
    # Soft / Professional skills
    ("Communication", "soft", (r"(?<![A-Za-z0-9_])communicat(?:ion|ing)(?![A-Za-z0-9_])",)),
    ("Leadership", "soft", (r"(?<![A-Za-z0-9_])leadership(?![A-Za-z0-9_])",)),
    ("Collaboration", "soft", (r"(?<![A-Za-z0-9_])(?:collaborat(?:ion|ive)|teamwork)(?![A-Za-z0-9_])",)),
    ("Problem Solving", "soft", (r"(?<![A-Za-z0-9_])problem[\s-]+solving(?![A-Za-z0-9_])",)),
    ("Agile / Scrum", "soft", (r"(?<![A-Za-z0-9_])(?:agile|scrum)(?![A-Za-z0-9_])",)),
    ("Mentoring", "soft", (r"(?<![A-Za-z0-9_])mentor(?:ing|ship)?(?![A-Za-z0-9_])",)),
    ("Stakeholder Management", "soft", (r"(?<![A-Za-z0-9_])stakeholder\s+management(?![A-Za-z0-9_])",)),
)

_BUILTIN_SYNONYMS: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "amazon web services": "AWS",
    "aws": "AWS",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "gcp": "GCP",
    "microsoft azure": "Azure",
    "azure": "Azure",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "genai": "LLM / GenAI",
    "generative ai": "LLM / GenAI",
    "llm": "LLM / GenAI",
    "llms": "LLM / GenAI",
    "teamwork": "Collaboration",
    "agile": "Agile / Scrum",
    "scrum": "Agile / Scrum",
    "pyspark": "Apache Spark",
    "spark": "Apache Spark",
}

_SOFT_SKILL_NAMES = {
    "communication",
    "leadership",
    "collaboration",
    "problem solving",
    "agile / scrum",
    "mentoring",
    "stakeholder management",
    "presentation",
    "critical thinking",
    "time management",
    "negotiation",
}

_COMPILED_TAXONOMY: tuple[tuple[str, str, tuple[re.Pattern[str], ...]], ...] = tuple(
    (
        label,
        category,
        tuple(
            re.compile(pat)
            if (label == "Go" and "Go(?" in pat) or (label == "R" and "R(?" in pat)
            else re.compile(pat, re.IGNORECASE)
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


_LOWERCASE_PRESERVED_SKILLS = frozenset(
    {"dbt", "scikit-learn", "numpy", "pandas", "pytest", "matplotlib", "seaborn", "asyncio"}
)


def canonicalize_skill_label(raw_skill: str, synonym_map: dict[str, str]) -> str:
    """Normalize a skill label using combined built-in and LLM-provided synonym maps."""
    cleaned = " ".join(raw_skill.split()).strip()
    lowered = cleaned.lower()
    if lowered in synonym_map:
        return synonym_map[lowered]
    if lowered in _BUILTIN_SYNONYMS:
        return _BUILTIN_SYNONYMS[lowered]
    if cleaned and cleaned == lowered and lowered not in _LOWERCASE_PRESERVED_SKILLS:
        return cleaned.title()
    return cleaned


def analyze_skills(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    *,
    top_n: int = 15,
) -> SkillsAnalysis:
    """Count skill mentions at most once per posting using the fallback regex taxonomy."""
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
            extraction_method="taxonomy_regex",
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

    technical_skills = [item for item in all_items if item.category != "soft"]
    soft_skills = [item for item in all_items if item.category == "soft"]

    return SkillsAnalysis(
        technical_skills=technical_skills,
        soft_skills=soft_skills,
        top_skills=all_items[:top_n],
        analyzed_postings=analyzed_postings,
        postings_with_descriptions=postings_with_descriptions,
        excluded_count=excluded_count,
        extraction_method="taxonomy_regex",
        methodology_note=(
            f"Skills extracted via fallback taxonomy from available titles and descriptions "
            f"across {analyzed_postings} postings ({postings_with_descriptions} with descriptions). "
            "Each skill is counted at most once per posting; mentions do not imply mandatory requirements."
        ),
    )


def merge_batched_skill_extractions(
    postings: Sequence[Union[JobPosting, dict[str, Any]]],
    batch_extractions: Sequence[Union[BatchExtractionOutput, dict[str, Any]]],
    *,
    top_n: int = 15,
) -> tuple[SkillsAnalysis, list[Union[JobPosting, dict[str, Any]]]]:
    """Merge parallel LLM batch skill extractions deterministically with synonym normalization.

    Returns:
        `(skills_analysis, relevant_postings)` where irrelevant postings flagged by LLM
        batches are filtered out (falling back to all postings if none were marked relevant).
    """
    if not batch_extractions:
        return analyze_skills(postings, top_n=top_n), list(postings)

    synonym_map: dict[str, str] = dict(_BUILTIN_SYNONYMS)
    recorded_merges: dict[str, str] = {}
    per_posting_skills: dict[str, set[str]] = {}
    relevance_map: dict[str, bool] = {}

    for raw_batch in batch_extractions:
        batch = (
            raw_batch
            if isinstance(raw_batch, BatchExtractionOutput)
            else BatchExtractionOutput.model_validate(raw_batch)
        )
        for src, dst in batch.synonym_merges.items():
            if isinstance(src, str) and isinstance(dst, str) and src.strip() and dst.strip():
                canon_dst = _BUILTIN_SYNONYMS.get(dst.strip().lower(), dst.strip())
                synonym_map[src.strip().lower()] = canon_dst
                recorded_merges[src.strip()] = canon_dst

        for ext in batch.extractions:
            pid = ext.posting_id.strip()
            relevance_map[pid] = ext.is_relevant
            if not ext.is_relevant:
                continue
            bucket = per_posting_skills.setdefault(pid, set())
            for skill in ext.skills:
                if isinstance(skill, str) and skill.strip():
                    bucket.add(canonicalize_skill_label(skill, synonym_map))

    relevant_postings: list[Union[JobPosting, dict[str, Any]]] = []
    for idx, record in enumerate(postings):
        pid = str(
            getattr(record, "provider_job_id", None)
            if isinstance(record, JobPosting)
            else (record.get("provider_job_id") or idx)
        ).strip()
        if relevance_map.get(pid, True):
            relevant_postings.append(record)

    if not relevant_postings:
        relevant_postings = list(postings)

    analyzed_postings = 0
    postings_with_descriptions = 0
    excluded_count = 0
    canonical_display: dict[str, str] = {}
    counts: dict[str, int] = {}

    for idx, record in enumerate(relevant_postings):
        title = _get_text(record, "title")
        description = _get_text(record, "description")
        if description:
            postings_with_descriptions += 1
        if not title and not description:
            excluded_count += 1
            continue

        analyzed_postings += 1
        pid = str(
            getattr(record, "provider_job_id", None)
            if isinstance(record, JobPosting)
            else (record.get("provider_job_id") or idx)
        ).strip()
        skills_for_posting = per_posting_skills.get(pid)
        if skills_for_posting is None:
            # Backstop if a posting ID wasn't echoed in batch output.
            combined = " ".join(p for p in (title, description) if p)
            skills_for_posting = {label for label, _cat in extract_skills_from_text(combined)}

        seen_norm: set[str] = set()
        for raw_label in skills_for_posting:
            canon = canonicalize_skill_label(raw_label, synonym_map)
            norm = canon.casefold()
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
            canonical_display.setdefault(norm, canon)
            counts[norm] = counts.get(norm, 0) + 1

    if analyzed_postings == 0:
        return (
            SkillsAnalysis(
                analyzed_postings=0,
                postings_with_descriptions=postings_with_descriptions,
                excluded_count=excluded_count,
                extraction_method="llm_batched",
                synonym_merges=recorded_merges,
            ),
            relevant_postings,
        )

    all_items: list[SkillDemand] = []
    for norm, count in counts.items():
        label = canonical_display[norm]
        category = "soft" if norm in _SOFT_SKILL_NAMES else "technical"
        all_items.append(
            SkillDemand(
                skill=label,
                mention_count=count,
                share_percentage=round((count / analyzed_postings) * 100.0, 1),
                category=category,
                denominator=analyzed_postings,
            )
        )

    all_items.sort(key=lambda item: (-item.mention_count, item.skill.lower()))
    technical_skills = [item for item in all_items if item.category != "soft"]
    soft_skills = [item for item in all_items if item.category == "soft"]

    return (
        SkillsAnalysis(
            technical_skills=technical_skills,
            soft_skills=soft_skills,
            top_skills=all_items[:top_n],
            analyzed_postings=analyzed_postings,
            postings_with_descriptions=postings_with_descriptions,
            excluded_count=excluded_count,
            extraction_method="llm_batched",
            synonym_merges=recorded_merges,
            methodology_note=(
                f"Skills extracted via parallel batched LLM analysis across {analyzed_postings} "
                f"relevant postings ({postings_with_descriptions} with descriptions), normalized "
                "for spelling variants and counted at most once per posting; mentions do not imply mandatory requirements."
            ),
        ),
        relevant_postings,
    )
