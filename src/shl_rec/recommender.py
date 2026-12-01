"""The recommendation pipeline.

    query ─┬─ dense (embeddings) top-N ─┐
           ├─ BM25 (keywords) top-N ────┴─ RRF fusion ─ filters ─ top k
           └─ constraint parser ─────────────────────────┘

`mode` selects dense / bm25 / hybrid, so each part can be evaluated on its own
(an ablation study). v1's Gemini "extract technical skills" rewrite was removed: it
threw away soft skills and constraints. LLM query understanding returns in the
generation phase, on top of the rule-based parser.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from .data import Assessment, load_catalog
from .index import DenseIndex, Embedder, SentenceTransformerEmbedder, index_path
from .live import LiveData, LivePage
from .retrieval import BM25Index, Filters, parse_constraints, reciprocal_rank_fusion

log = logging.getLogger(__name__)

Mode = Literal["dense", "bm25", "hybrid"]


@dataclass(frozen=True, slots=True)
class Recommendation:
    assessment: Assessment
    score: float
    live_page: LivePage | None = None
    signals: dict = field(default_factory=dict)  # per-retriever ranks, for debugging and UI


@dataclass(slots=True)
class RecommendResult:
    query: str
    recommendations: list[Recommendation]
    filters: Filters = field(default_factory=Filters)
    timings_ms: dict[str, float] = field(default_factory=dict)


class Recommender:
    def __init__(
        self,
        catalog: list[Assessment],
        dense: DenseIndex,
        embedder: Embedder,
        live: LiveData | None = None,
        mode: Mode = "hybrid",
        n_candidates: int = 50,
    ):
        self.catalog = catalog
        self.by_id = {a.id: a for a in catalog}
        self.dense = dense
        self.embedder = embedder
        self.bm25 = BM25Index(catalog)
        self.mode = mode
        self.n_candidates = n_candidates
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
        mode: Mode = "hybrid",
    ) -> Recommender:
        catalog = load_catalog(catalog_path)
        embedder = SentenceTransformerEmbedder(embedding_model)
        dense = DenseIndex.load(index_path(index_dir, embedding_model), catalog, embedder)
        live = None
        if live_data_path and live_data_path.exists():
            live = LiveData.load(live_data_path)
        log.info(
            "Loaded %d assessments, mode=%s, index=%s, live data=%s",
            len(catalog), mode, dense.meta, live.fetched_at if live else "none",
        )
        return cls(catalog, dense, embedder, live, mode)

    def retrieve(self, query: str, n: int) -> tuple[list[tuple[str, float]], dict, dict]:
        """Candidate generation. Returns (ranked (id, score) pairs, signals per id, timings)."""
        timings: dict[str, float] = {}
        dense_ids: list[str] = []
        bm25_ids: list[str] = []
        if self.mode in ("dense", "hybrid"):
            t = time.perf_counter()
            qvec = self.embedder.encode_query(query)
            dense_hits = self.dense.search(qvec, n)
            dense_ids = [i for i, _ in dense_hits]
            timings["dense"] = (time.perf_counter() - t) * 1000
        if self.mode in ("bm25", "hybrid"):
            t = time.perf_counter()
            bm25_hits = self.bm25.search(query, n)
            bm25_ids = [i for i, _ in bm25_hits]
            timings["bm25"] = (time.perf_counter() - t) * 1000

        if self.mode == "dense":
            ranked = dense_hits
        elif self.mode == "bm25":
            ranked = bm25_hits
        else:
            ranked = reciprocal_rank_fusion([dense_ids, bm25_ids])

        dense_rank = {i: r for r, i in enumerate(dense_ids, 1)}
        bm25_rank = {i: r for r, i in enumerate(bm25_ids, 1)}
        signals = {
            i: {"dense_rank": dense_rank.get(i), "bm25_rank": bm25_rank.get(i)}
            for i, _ in ranked
        }
        return ranked, signals, timings

    def recommend(
        self, query: str, top_k: int = 5, filters: Filters | None = None
    ) -> RecommendResult:
        t0 = time.perf_counter()
        # Explicit filters (API params) override whatever the parser read from the text.
        parsed = parse_constraints(query)
        if filters is not None:
            parsed = replace(
                parsed,
                max_duration=filters.max_duration if filters.max_duration is not None
                else parsed.max_duration,
                remote_only=filters.remote_only or parsed.remote_only,
            )

        ranked, signals, timings = self.retrieve(query, self.n_candidates)
        live = self.live  # read once so the whole response uses one consistent version
        recs = []
        for aid, score in ranked:
            a = self.by_id[aid]
            if not parsed.allows(a):
                continue
            page = live.current_page_for(a) if live else None
            recs.append(Recommendation(a, score, page, signals[aid]))
            if len(recs) == top_k:
                break
        timings["total"] = (time.perf_counter() - t0) * 1000
        return RecommendResult(query, recs, parsed, timings)
