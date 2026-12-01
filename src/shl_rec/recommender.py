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
from .live import LiveData, LivePage

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Recommendation:
    assessment: Assessment
    score: float
    live_page: LivePage | None = None


@dataclass(slots=True)
class RecommendResult:
    query: str
    recommendations: list[Recommendation]
    timings_ms: dict[str, float] = field(default_factory=dict)


class Recommender:
    def __init__(
        self,
        catalog: list[Assessment],
        dense: DenseIndex,
        embedder: Embedder,
        live: LiveData | None = None,
    ):
        self.catalog = catalog
        self.by_id = {a.id: a for a in catalog}
        self.dense = dense
        self.embedder = embedder
        # Swapped wholesale by the background refresher. Assigning an attribute is
        # atomic in CPython, so readers see either the old or the new data, never a mix.
        self.live = live

    @classmethod
    def from_paths(
        cls,
        catalog_path: Path,
        index_dir: Path,
        embedding_model: str,
        live_data_path: Path | None = None,
    ) -> Recommender:
        catalog = load_catalog(catalog_path)
        embedder = SentenceTransformerEmbedder(embedding_model)
        dense = DenseIndex.load(index_dir, catalog, embedder)
        live = None
        if live_data_path and live_data_path.exists():
            live = LiveData.load(live_data_path)
        log.info(
            "Loaded %d assessments, index=%s, live data=%s",
            len(catalog), dense.meta, live.fetched_at if live else "none",
        )
        return cls(catalog, dense, embedder, live)

    def recommend(self, query: str, top_k: int = 5) -> RecommendResult:
        t0 = time.perf_counter()
        qvec = self.embedder.encode([query])[0]
        t1 = time.perf_counter()
        hits = self.dense.search(qvec, top_k)
        t2 = time.perf_counter()
        live = self.live  # read once so the whole response uses one consistent version
        recs = []
        for aid, score in hits:
            a = self.by_id[aid]
            recs.append(Recommendation(a, score, live.current_page_for(a) if live else None))
        return RecommendResult(
            query=query,
            recommendations=recs,
            timings_ms={"embed": (t1 - t0) * 1000, "dense_search": (t2 - t1) * 1000},
        )
