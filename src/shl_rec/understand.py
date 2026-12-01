"""LLM query understanding: free-text hiring need -> structured search intent.

Why: the evaluation showed stage 1 is the bottleneck on long job descriptions.
Their real needs are implicit ("keep our office IT running" means Desktop Support,
Windows Server, networking) and buried in filler text. Reranking everything recovered
more relevant tests there, which proves the gap is in candidate generation.

v1 also had an LLM rewrite, but it asked only for "technical skills" and *replaced*
the query, which dropped soft skills, seniority and constraints. Here, instead:
- the output is a typed schema (skills, soft skills, level, duration, test types);
- the rewrite *expands* the original query for stage 1, and doesn't replace it, so a
  bad rewrite can only add noise, not delete intent;
- the reranker still sees the user's original words.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .data import TEST_TYPE_NAMES
from .llm import GeminiClient


class QueryUnderstanding(BaseModel):
    search_keywords: str = Field(
        description="Space-separated keywords for searching an assessment catalog: the job role, "
        "every technical skill/tool/knowledge area, and every behavioural trait or soft skill "
        "the need implies. Include implied skills, e.g. 'office IT support' -> desktop support, "
        "windows server, networking. 5-25 words."
    )
    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    job_level: str | None = Field(
        None,
        description="e.g. Entry-Level, Graduate, Mid-Professional, Manager, Director, Executive",
    )
    max_duration_minutes: int | None = Field(
        None, description="Only if the text states a time limit for the assessment; otherwise null"
    )
    test_types: list[str] = Field(
        default_factory=list, description="Relevant SHL test type codes from the provided list"
    )


SYSTEM = (
    "You analyse hiring requests for an SHL assessment recommender. Extract what should be "
    "assessed. Be faithful to the request: do not invent constraints it doesn't state. "
    "SHL test type codes: "
    + "; ".join(f"{code} = {name}" for code, name in TEST_TYPE_NAMES.items())
)


def understand_query(llm: GeminiClient, query: str) -> QueryUnderstanding | None:
    qu = llm.generate_json(f"Hiring request:\n{query}", QueryUnderstanding, SYSTEM)
    if qu is None:
        return None
    # Guard against schema-valid nonsense: keep only known test-type codes.
    qu.test_types = [t for t in qu.test_types if t in TEST_TYPE_NAMES]
    if qu.max_duration_minutes is not None and not 1 <= qu.max_duration_minutes <= 480:
        qu.max_duration_minutes = None
    return qu
