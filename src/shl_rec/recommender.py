"""The recommendation pipeline (two-stage retrieval).

    query ─┬─ dense (embeddings) top-N ─┐
           ├─ BM25 (keywords) top-N ────┴─ RRF fusion ─ filters ─ top-30 ─ cross-encoder ─ top k
           └─ constraint parser ─────────────────────────┘            rerank (stage 2)

Filters run *before* reranking, so no expensive cross-encoder passes are spent
on candidates that would be thrown away anyway.

`mode` selects dense / bm25 / hybrid, so each part can be evaluated on its own
(an ablation study). v1's Gemini "extract technical skills" rewrite was removed: it
threw away soft skills and constraints. LLM query understanding returns in the
generation phase, on top of the rule-based parser.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from .data import Assessment, load_catalog
from .generate import Explanation, GroundingReport, Summary, stream_explanations
from .index import (
    DenseIndex,
    Embedder,
    SentenceTransformerEmbedder,
    StaleIndexError,
    index_path,
)
from .live import LiveData, LivePage
from .llm import GeminiClient
from .rerank import Reranker, load_reranker, to_display_score
from .retrieval import BM25Index, Filters, parse_constraints, reciprocal_rank_fusion
from .understand import QueryUnderstanding, understand_query

log = logging.getLogger(__name__)

Mode = Literal["dense", "bm25", "hybrid"]


@dataclass(frozen=True, slots=True)
class Recommendation:
    assessment: Assessment
    score: float
    live_page: LivePage | None = None
    signals: dict = field(default_factory=dict)  # per-retriever ranks, for debugging and UI


def make_embedder(model_name: str, model_runtime: str = "sentence-transformers") -> Embedder:
    if model_runtime == "onnxruntime":
        from .onnx_models import OnnxEmbedder

        return OnnxEmbedder(model_name)
    if model_runtime != "sentence-transformers":
        raise ValueError(f"Unknown model_runtime {model_runtime!r}")
    return SentenceTransformerEmbedder(model_name)


@dataclass(slots=True)
class RecommendResult:
    query: str
    recommendations: list[Recommendation]
    filters: Filters = field(default_factory=Filters)
    timings_ms: dict[str, float] = field(default_factory=dict)
    understanding: QueryUnderstanding | None = None  # None: LLM off, failed or too slow
    understanding_timed_out: bool = False  # Gemini missed the latency budget


class Recommender:
    def __init__(
        self,
        catalog: list[Assessment],
        dense: DenseIndex,
        embedder: Embedder,
        live: LiveData | None = None,
        mode: Mode = "hybrid",
        n_candidates: int = 50,
        reranker: Reranker | None = None,
        rerank_k: int = 30,
    ):
        self.catalog = catalog
        self.by_id = {a.id: a for a in catalog}
        self.dense = dense
        self.embedder = embedder
        self.bm25 = BM25Index(catalog)
        self.mode = mode
        self.reranker = reranker
        self.rerank_k = rerank_k
        # Stage 1 must surface at least as many candidates as stage 2 reranks.
        self.n_candidates = max(n_candidates, rerank_k if reranker else 0)
        # Optional LLM (set by the app when GEMINI_API_KEY exists). Everything works without it.
        self.llm: GeminiClient | None = None
        self.use_query_understanding = True
        # Max seconds to wait for query understanding before ranking without it. None waits
        # as long as the client allows (offline eval). Interactive apps set a short budget:
        # QU only refines the search, so a slow Gemini must not hold up the results.
        self.understand_budget_s: float | None = None
        self._llm_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="qu")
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
        reranker_model: str | None = None,
        rerank_k: int = 30,
        reranker_backend: str = "torch",
        reranker_onnx_file: str | None = None,
        build_index_if_missing: bool = False,
        model_runtime: str = "sentence-transformers",
    ) -> Recommender:
        """model_runtime="onnxruntime" runs both models without PyTorch (see onnx_models)."""
        catalog = load_catalog(catalog_path)
        embedder = make_embedder(embedding_model, model_runtime)
        path = index_path(index_dir, embedding_model)
        try:
            dense = DenseIndex.load(path, catalog, embedder)
        except (FileNotFoundError, StaleIndexError):
            # Hosts that deploy straight from git (e.g. Streamlit Cloud) don't have the
            # gitignored artifacts/ folder, so build the index once on first start (~1 min).
            if not build_index_if_missing:
                raise
            log.info("No valid index at %s; building it now", path)
            dense = DenseIndex.build(embedder, catalog)
            dense.save(path)
        live = None
        if live_data_path and live_data_path.exists():
            live = LiveData.load(live_data_path)
        reranker = None
        if reranker_model and model_runtime == "onnxruntime":
            from .onnx_models import OnnxCrossEncoder

            reranker = OnnxCrossEncoder(
                reranker_model, reranker_onnx_file or "onnx/model_quint8_avx2.onnx"
            )
        elif reranker_model:
            reranker = load_reranker(reranker_model, reranker_backend, reranker_onnx_file)
        log.info(
            "Loaded %d assessments, mode=%s, reranker=%s (k=%d), index=%s, live data=%s",
            len(catalog), mode, reranker.name if reranker else None, rerank_k, dense.meta,
            live.fetched_at if live else "none",
        )
        return cls(catalog, dense, embedder, live, mode, reranker=reranker, rerank_k=rerank_k)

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
        self, query: str, top_k: int = 5, filters: Filters | None = None, use_llm: bool = True
    ) -> RecommendResult:
        """use_llm=False skips Gemini for this call only (e.g. a visitor over their quota).

        It's per call, not a shared attribute, because one Recommender serves all users."""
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

        understanding, stage1_query, llm_ms, timed_out = None, query, None, False
        if self.llm is not None and self.use_query_understanding and use_llm:
            t = time.perf_counter()
            future = self._llm_pool.submit(understand_query, self.llm, query)
            try:
                understanding = future.result(timeout=self.understand_budget_s)
            except FutureTimeout:
                # Rank on the user's words alone. The call keeps running in the background
                # and its answer lands in the LLM cache, so a repeat of this query gets it.
                timed_out = True
                log.info("Query understanding exceeded %.1fs; ranking without it",
                         self.understand_budget_s)
            llm_ms = (time.perf_counter() - t) * 1000
            if understanding is not None:
                # Expand, don't replace: a weak rewrite adds noise but can't delete intent.
                stage1_query = query + "\n" + understanding.search_keywords
                # The deterministic parser and explicit params win; the LLM only fills gaps.
                if parsed.max_duration is None and understanding.max_duration_minutes:
                    parsed = replace(parsed, max_duration=understanding.max_duration_minutes)

        ranked, signals, timings = self.retrieve(stage1_query, self.n_candidates)
        if llm_ms is not None:
            timings["understand"] = llm_ms
        candidates = [(aid, s) for aid, s in ranked if parsed.allows(self.by_id[aid])]
        for stage1_rank, (aid, s) in enumerate(candidates, 1):
            signals[aid] = {**signals[aid], "stage1_rank": stage1_rank, "stage1_score": s}

        if self.reranker is not None:
            pool = candidates[: self.rerank_k]
            t = time.perf_counter()
            # The reranker scores the user's *original* words: a rewrite can't skew final order.
            docs = [self.by_id[aid].to_document() for aid, _ in pool]
            logits = self.reranker.score(query, docs)
            timings["rerank"] = (time.perf_counter() - t) * 1000
            # Stable sort: ties keep their stage-1 order.
            order = sorted(range(len(pool)), key=lambda i: -float(logits[i]))
            final = [(pool[i][0], to_display_score(float(logits[i]))) for i in order]
            for i in order:
                signals[pool[i][0]]["rerank_logit"] = float(logits[i])
            # Candidates past the rerank cutoff keep their stage-1 order after the reranked
            # ones. Their score is 0, since there's no rerank score on the same scale.
            final += [(aid, 0.0) for aid, _ in candidates[self.rerank_k :]]
        else:
            final = candidates

        live = self.live  # read once so the whole response uses one consistent version
        recs = [
            Recommendation(
                self.by_id[aid],
                score,
                live.current_page_for(self.by_id[aid]) if live else None,
                signals[aid],
            )
            for aid, score in final[:top_k]
        ]
        timings["total"] = (time.perf_counter() - t0) * 1000
        return RecommendResult(query, recs, parsed, timings, understanding, timed_out)

    def explain(
        self, result: RecommendResult, report: GroundingReport | None = None
    ) -> Iterator[Explanation | Summary]:
        """Stream grounded explanations for a result. Yields nothing if the LLM is off or fails."""
        if self.llm is None or not result.recommendations:
            return iter(())
        return stream_explanations(
            self.llm,
            result.query,
            [r.assessment for r in result.recommendations],
            report,
            query_limit=result.filters.max_duration,
        )
