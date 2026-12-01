"""The recommendation pipeline.

Phase 0 runs dense retrieval only, on the raw query. v1's Gemini "extract technical
skills" rewrite was removed: it threw away soft skills and constraints such as
"40 minutes", and its model has been retired, so it silently fell back to the raw
query anyway. Structured query parsing returns in a later phase, measured against
this baseline.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from .data import Assessment, load_catalog
from .index import DenseIndex, Embedder, SentenceTransformerEmbedder

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Recommendation:
    assessment: Assessment
    score: float


@dataclass(slots=True)
class RecommendResult:
    query: str
    recommendations: list[Recommendation]
    timings_ms: dict[str, float] = field(default_factory=dict)


class Recommender:
    def __init__(self, catalog: list[Assessment], dense: DenseIndex, embedder: Embedder):
        self.catalog = catalog
        self.by_id = {a.id: a for a in catalog}
        self.dense = dense
        self.embedder = embedder

    @classmethod
    def from_paths(cls, catalog_path: Path, index_dir: Path, embedding_model: str) -> Recommender:
        catalog = load_catalog(catalog_path)
        embedder = SentenceTransformerEmbedder(embedding_model)
        dense = DenseIndex.load(index_dir, catalog, embedder)
        log.info("Loaded %d assessments, index=%s", len(catalog), dense.meta)
        return cls(catalog, dense, embedder)

    def recommend(self, query: str, top_k: int = 5) -> RecommendResult:
        t0 = time.perf_counter()
        qvec = self.embedder.encode([query])[0]
        t1 = time.perf_counter()
        hits = self.dense.search(qvec, top_k)
        t2 = time.perf_counter()
        return RecommendResult(
            query=query,
            recommendations=[Recommendation(self.by_id[i], s) for i, s in hits],
            timings_ms={"embed": (t1 - t0) * 1000, "dense_search": (t2 - t1) * 1000},
        )
