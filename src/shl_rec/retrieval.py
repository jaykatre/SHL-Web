"""Sparse retrieval (BM25), rank fusion (RRF) and metadata filters.

Why hybrid? The two retrievers fail in different ways:
- Dense (embeddings) understands meaning ("spreadsheet skills" ~ Excel) but blurs
  exact identifiers. To a small embedding model, "Java", "JavaScript" and
  "Java EE 7" all look alike.
- BM25 (keywords) nails exact terms like "SAP ABAP", "C#" or "Kubernetes" but
  knows nothing about synonyms.
Fusing them recovers what either alone misses.

Why Reciprocal Rank Fusion? BM25 scores (unbounded, roughly 0-30) and cosine
similarities (-1 to 1) are on incomparable scales, so a weighted sum needs fragile
normalisation. RRF uses only each retriever's *rank*: score(d) = sum 1/(k + rank).
k = 60 is the standard constant from Cormack et al. (2009); it damps the
difference between rank 1 and rank 2, so one retriever can't dominate.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .data import Assessment

# Normalise tech tokens that a naive tokenizer would destroy (c++ -> "c").
_REPLACEMENTS = [
    ("c++", " cpp "),
    ("c#", " csharp "),
    (".net", " dotnet "),
    ("node.js", " nodejs "),
    ("vb.net", " vbdotnet "),
]
_KEEP_SHORT = {"c", "r"}  # one-letter programming languages
_STOPWORDS = frozenset(
    """a an and are as at be but by can for from has have i in is it its of on or our
    that the their this to was we who will with you your new looking hiring hire need
    needs someone candidates candidate role assessment assessments test tests""".split()
)


def tokenize(text: str) -> list[str]:
    t = text.lower()
    for old, new in _REPLACEMENTS:
        t = t.replace(old, new)
    return [
        w for w in re.findall(r"[a-z0-9]+", t)
        if w not in _STOPWORDS and (len(w) > 1 or w in _KEEP_SHORT)
    ]


class BM25Index:
    """BM25 over the same document text the dense index uses. Builds in ms, so not persisted."""

    def __init__(self, catalog: list[Assessment]):
        from rank_bm25 import BM25Okapi

        self.ids = [a.id for a in catalog]
        self._bm25 = BM25Okapi([tokenize(a.to_document()) for a in catalog])

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass(frozen=True, slots=True)
class Filters:
    max_duration: int | None = None  # minutes
    remote_only: bool = False

    def allows(self, a: Assessment) -> bool:
        # Unknown durations pass: excluding them would hide 84 tests on missing data alone.
        too_long = (
            self.max_duration is not None
            and a.duration_minutes is not None
            and a.duration_minutes > self.max_duration
        )
        return not too_long and not (self.remote_only and not a.remote_testing)

    def is_empty(self) -> bool:
        return self.max_duration is None and not self.remote_only


_DURATION_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|minutes?|mins?)\b", re.IGNORECASE
)


def parse_constraints(query: str) -> Filters:
    """Rule-based extraction of hard constraints from free text.

    "completed in 40 minutes" / "max 60 mins" / "under 1 hour" -> max_duration.
    A stated duration is read as an upper bound, which is how hiring managers use it.
    """
    m = _DURATION_RE.search(query)
    max_duration = None
    if m:
        value, unit = float(m.group(1)), m.group(2).lower()
        max_duration = round(value * 60) if unit.startswith(("hour", "hr")) else round(value)
    remote = bool(re.search(r"\bremote(ly)?\b.*\b(test|assess|proctor)", query, re.IGNORECASE))
    return Filters(max_duration=max_duration, remote_only=remote)
