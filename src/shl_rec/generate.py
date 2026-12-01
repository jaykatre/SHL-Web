"""Grounded generation: explain why each recommended assessment fits, with citations.

Grounding by construction, not by prompting alone:
1. The LLM sees only the final top-k assessments, each tagged with its catalog ID.
2. It must answer one line per assessment, "[<id>] <reason>", plus "SUMMARY: ...".
3. Every line is parsed and its ID checked against the k given. A line citing an
   unknown ID is dropped and counted, so a made-up assessment can't reach the user.
4. Names, URLs, durations and flags in the UI come from the catalog, never from LLM
   text. The LLM supplies only the *reasoning*, so it can't corrupt the facts.
5. A cheap automatic faithfulness check flags reasons whose stated duration
   contradicts the catalog.

The line format also makes streaming easy: each complete line is a self-contained,
already-validated event, so the UI can fill in cards one by one as they arrive.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from .data import Assessment
from .llm import GeminiClient, StreamInterrupted

SYSTEM = """You are an SHL assessment advisor helping a recruiter.
You get a hiring request and a numbered list of candidate assessments from the catalog.
Rules:
- Use ONLY facts given in the assessment list. Never invent durations, features or tests.
- For EACH listed assessment, write exactly one line in the form:
  [ID] reason
  where ID is the assessment's id, and reason is at most 2 sentences on how it serves this
  hiring request. If it only partly fits, or a requested constraint can't be confirmed
  (e.g. duration not listed), say so briefly.
- Then write one final line: SUMMARY: <one or two sentences on how to combine these
  assessments into a battery for this role>
- No other text, no markdown."""

_LINE_RE = re.compile(r"^\s*\[(\w+)\]\s*(.+?)\s*$")
_SUMMARY_RE = re.compile(r"^\s*SUMMARY:\s*(.+?)\s*$", re.IGNORECASE)
_MINUTES_RE = re.compile(r"(\d+)\s*(?:-|\s)?(?:min|mins|minutes)\b", re.IGNORECASE)


def build_context(assessments: list[Assessment]) -> str:
    blocks = []
    for a in assessments:
        mins = f"{a.duration_minutes} minutes" if a.duration_minutes is not None else "not listed"
        levels = ", ".join(a.job_levels) or "not listed"
        blocks.append(
            f"[{a.id}] {a.name}\n"
            f"  Test types: {', '.join(a.test_type_names)}\n"
            f"  Duration: {mins} | Remote testing: {'yes' if a.remote_testing else 'no'}"
            f" | Adaptive: {'yes' if a.adaptive_irt else 'no'}\n"
            f"  Job levels: {levels}\n"
            f"  Description: {a.description[:500]}"
        )
    return "\n".join(blocks)


def build_prompt(query: str, assessments: list[Assessment]) -> str:
    return f"Hiring request:\n{query}\n\nAssessments:\n{build_context(assessments)}"


@dataclass(frozen=True, slots=True)
class Explanation:
    assessment_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class Summary:
    text: str


@dataclass(slots=True)
class GroundingReport:
    explained: int = 0
    rejected_ids: list[str] = field(default_factory=list)  # cited IDs that weren't provided
    duration_contradictions: list[str] = field(default_factory=list)
    interrupted: bool = False  # the stream died midway; partial output was discarded


def check_duration_claim(reason: str, a: Assessment, query_limit: int | None = None) -> bool:
    """False if the reason states a duration that contradicts the catalog.

    Allowed numbers: the test's real duration, and the limit the user asked for
    ("fits your 40-minute limit" is not a claim about the test).
    """
    allowed = {a.duration_minutes, query_limit} - {None}
    return all(int(m) in allowed for m in _MINUTES_RE.findall(reason))


def stream_explanations(
    llm: GeminiClient,
    query: str,
    assessments: list[Assessment],
    report: GroundingReport | None = None,
    query_limit: int | None = None,
) -> Iterator[Explanation | Summary]:
    """Yield validated explanations line by line as the LLM streams them."""
    allowed = {a.id: a for a in assessments}
    report = report if report is not None else GroundingReport()
    seen: set[str] = set()
    buffer = ""

    def handle(line: str):
        if m := _SUMMARY_RE.match(line):
            return Summary(m.group(1))
        if m := _LINE_RE.match(line):
            aid, reason = m.group(1), m.group(2)
            if aid not in allowed:
                report.rejected_ids.append(aid)  # hallucinated or mangled citation
                return None
            if aid in seen:
                return None
            seen.add(aid)
            report.explained += 1
            if not check_duration_claim(reason, allowed[aid], query_limit):
                report.duration_contradictions.append(aid)
            return Explanation(aid, reason)
        return None  # stray text: ignore rather than show unvalidated output

    try:
        for chunk in llm.stream_text(build_prompt(query, assessments), SYSTEM):
            buffer += chunk
            *lines, buffer = buffer.split("\n")
            for line in lines:
                if (event := handle(line)) is not None:
                    yield event
    except StreamInterrupted:
        # The buffer holds a half-written line from a dead stream: drop it. The
        # complete lines already yielded were each validated, so they stand.
        report.interrupted = True
        return
    if buffer.strip() and (event := handle(buffer)) is not None:
        yield event
