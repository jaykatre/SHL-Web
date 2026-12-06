"""FastAPI service.

Run: uvicorn shl_rec.api:app --reload

Endpoints:
- POST /recommend          JSON; set "explain": true to include LLM explanations
- POST /recommend/stream   Server-Sent Events: results first (fast), then each
                           explanation as Gemini writes it, then "done"
- GET  /health

The response keeps v1's shape (the original SHL API spec). The changes are
additive: `name` and `score` are new fields, and `duration` is null when the
catalog doesn't list one, instead of a misleading 0.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .generate import Explanation, GroundingReport, Summary
from .llm import make_client
from .recommender import Recommender, RecommendResult
from .retrieval import Filters

log = logging.getLogger("shl_rec")
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=["Java developer, 40 minutes"])
    top_k: int = Field(5, ge=1, le=10)
    max_duration: int | None = Field(
        None, ge=1, le=480, description="Max minutes; overrides any duration found in the query"
    )
    remote_only: bool = False
    explain: bool = Field(False, description="Add an LLM explanation per assessment (slower)")


class AppliedFilters(BaseModel):
    max_duration: int | None
    remote_only: bool


class AssessmentOut(BaseModel):
    id: str
    name: str
    url: str = Field(description="Original catalog URL (2025 snapshot; SHL has since retired it)")
    archived_url: str = Field(
        description="The original page with the full description, via the Wayback Machine"
    )
    current_url: str | None = Field(
        None, description="SHL's current live page for this kind of assessment"
    )
    description: str
    duration: int | None = Field(description="Minutes; null if the catalog doesn't list it")
    remote_support: str  # "Yes" | "No" (v1 contract)
    adaptive_support: str
    test_type: list[str]
    score: float = Field(
        description="Relevance (higher is better). With reranking on: 0-1, the sigmoid of the "
        "cross-encoder logit, a relative signal rather than a calibrated probability. "
        "Otherwise: the stage-1 fusion score."
    )
    explanation: str | None = Field(
        None, description="Why it fits (LLM, grounded on this assessment's catalog data)"
    )


class RecommendResponse(BaseModel):
    recommended_assessments: list[AssessmentOut]
    applied_filters: AppliedFilters
    query_understanding: dict | None = Field(
        None, description="What the LLM extracted from the query (null if LLM off/failed)"
    )
    summary: str | None = None


def start_background_refresh(rec: Recommender, max_age_hours: float) -> None:
    """Stale-while-revalidate: keep serving the current data and swap in fresh data later.

    Runs in a daemon thread so startup isn't blocked by about 20 HTTP requests.
    Any failure is logged and the app keeps serving the last good copy.
    """
    if rec.live is not None and rec.live.age_hours() < max_age_hours:
        log.info("Live data is %.1fh old; no refresh needed", rec.live.age_hours())
        return

    def run() -> None:
        try:
            from .live import LiveFetcher

            rec.live = LiveFetcher().refresh(rec.catalog, rec.live, check_links=False)
            log.info("Live data refreshed: %d pages", len(rec.live.pages))
        except Exception:
            log.exception("Live data refresh failed; serving last good copy")

    threading.Thread(target=run, name="live-refresh", daemon=True).start()


def get_recommender(request: Request) -> Recommender:
    return request.app.state.recommender


RecommenderDep = Annotated[Recommender, Depends(get_recommender)]


def _yes_no(flag: bool) -> str:
    return "Yes" if flag else "No"


def to_response(result: RecommendResult) -> RecommendResponse:
    return RecommendResponse(
        recommended_assessments=[
            AssessmentOut(
                id=r.assessment.id,
                name=r.assessment.name,
                url=r.assessment.url,
                archived_url=r.assessment.archived_url,
                current_url=r.live_page.url if r.live_page else None,
                description=r.assessment.description,
                duration=r.assessment.duration_minutes,
                remote_support=_yes_no(r.assessment.remote_testing),
                adaptive_support=_yes_no(r.assessment.adaptive_irt),
                test_type=r.assessment.test_type_names,
                score=round(r.score, 4),
            )
            for r in result.recommendations
        ],
        applied_filters=AppliedFilters(
            max_duration=result.filters.max_duration, remote_only=result.filters.remote_only
        ),
        query_understanding=result.understanding.model_dump() if result.understanding else None,
    )


def _sse(event: str, data: dict) -> str:
    # SSE wire format: "event: <type>\ndata: <json>\n\n" (blank line ends the event).
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def build_recommender(settings, build_index_if_missing: bool = False) -> Recommender:
    """The production recommender, configured from settings (models, reranker, LLM)."""
    rec = Recommender.from_paths(
        settings.catalog_path,
        settings.index_dir,
        settings.embedding_model,
        settings.live_data_path,
        mode=settings.retrieval_mode,
        reranker_model=settings.reranker_model or None,
        rerank_k=settings.rerank_k,
        reranker_backend=settings.reranker_backend,
        reranker_onnx_file=settings.reranker_onnx_file,
        build_index_if_missing=build_index_if_missing,
        model_runtime=settings.model_runtime,
    )
    rec.llm = make_client(settings)
    rec.use_query_understanding = settings.query_understanding
    rec.understand_budget_s = settings.understand_budget_s
    return rec


class RateLimiter:
    """Sliding-window limit per client: at most `limit` requests in any `window_s` seconds.

    In memory, so per process; enough for a single-container demo. The hard cap on cost
    is the LLM client's daily budget; this keeps one client from hogging the CPU.
    """

    def __init__(self, limit: int, window_s: float = 60.0):
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Record a hit. Returns None if allowed, else seconds until the next slot frees."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return self.window_s - (now - hits[0])
            hits.append(now)
            if len(self._hits) > 10_000:  # drop idle clients so memory stays bounded
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return None


def client_key(request: Request) -> str:
    # Behind a proxy (Hugging Face, Render) the socket address is the proxy, so use the
    # first X-Forwarded-For entry. A client can spoof it to dodge the limit, which is
    # acceptable: the LLM daily budget, not this, is what caps spending.
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")


def create_app(
    recommender: Recommender | None = None, rate_limit_per_minute: int | None = None
) -> FastAPI:
    """App factory. Tests inject a lightweight recommender; production loads from settings.

    rate_limit_per_minute: per-client limit on /recommend*; None reads it from settings,
    0 disables it.
    """
    if rate_limit_per_minute is None:
        rate_limit_per_minute = get_settings().rate_limit_per_minute
    limiter = RateLimiter(rate_limit_per_minute) if rate_limit_per_minute > 0 else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        logging.basicConfig(
            level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        if recommender is not None:  # injected (tests, or a host that built it already)
            app.state.recommender = recommender
        else:
            app.state.recommender = build_recommender(settings)
            if settings.live_refresh_on_startup:
                start_background_refresh(app.state.recommender, settings.live_max_age_hours)
        yield

    app = FastAPI(title="SHL Assessment Recommendation API", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        """One log line per request with a request ID, so a slow or failed call can be traced.

        The ID is taken from the client's X-Request-ID header if present (e.g. set by a
        proxy) or generated, then echoed back in the response header.
        """
        request_id = request.headers.get("x-request-id", "")
        if not _REQUEST_ID_RE.fullmatch(request_id):  # untrusted: no newlines into the log
            request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()
        if limiter and request.url.path.startswith("/recommend"):
            retry_after = limiter.check(client_key(request))
            if retry_after is not None:
                log.info("rid=%s rate limited", request_id)
                return JSONResponse(
                    {"detail": "Too many requests; please slow down."},
                    status_code=429,
                    headers={"Retry-After": str(int(retry_after) + 1), "X-Request-ID": request_id},
                )
        try:
            response = await call_next(request)
        except Exception:
            log.exception("rid=%s %s %s failed", request_id, request.method, request.url.path)
            raise
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        # For /recommend/stream this is time to first byte: the body streams afterwards.
        log.info(
            "rid=%s %s %s %d %.0fms",
            request_id, request.method, request.url.path, response.status_code, elapsed_ms,
        )
        return response

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        # Hosts like Hugging Face Spaces open "/": show the interactive docs, not a 404.
        return RedirectResponse("/docs")

    @app.get("/health")
    def health(rec: RecommenderDep) -> dict:
        live = rec.live
        return {
            "status": "healthy",
            "version": __version__,
            "assessments": len(rec.catalog),
            "llm": {"enabled": rec.llm is not None, "model": rec.llm.model if rec.llm else None},
            "live_data": {
                "fetched_at": live.fetched_at,
                "pages": len(live.pages),
                "links_checked_at": live.links_checked_at,
            }
            if live
            else None,
        }

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(body: RecommendRequest, rec: RecommenderDep) -> RecommendResponse:
        # Sync def on purpose: FastAPI runs it in a threadpool, so CPU-bound model
        # inference doesn't block the event loop.
        filters = Filters(max_duration=body.max_duration, remote_only=body.remote_only)
        result = rec.recommend(body.query, body.top_k, filters)
        log.info(
            "query=%r top_k=%d filters=%s timings_ms=%s",
            body.query[:80], body.top_k, result.filters, result.timings_ms,
        )
        response = to_response(result)
        if body.explain:
            by_id = {a.id: a for a in response.recommended_assessments}
            for event in rec.explain(result):
                if isinstance(event, Explanation):
                    by_id[event.assessment_id].explanation = event.reason
                elif isinstance(event, Summary):
                    response.summary = event.text
        return response

    @app.post("/recommend/stream")
    def recommend_stream(body: RecommendRequest, rec: RecommenderDep) -> StreamingResponse:
        """Retrieval results arrive at once; explanations stream in as Gemini writes them.

        The user sees ranked results in about 1 s instead of waiting for the whole LLM
        answer. Event types: results, explanation, summary, done.
        """
        filters = Filters(max_duration=body.max_duration, remote_only=body.remote_only)
        result = rec.recommend(body.query, body.top_k, filters)

        def events() -> Iterator[str]:
            yield _sse("results", to_response(result).model_dump())
            report = GroundingReport()
            for event in rec.explain(result, report):
                if isinstance(event, Explanation):
                    yield _sse("explanation", {"id": event.assessment_id, "text": event.reason})
                else:
                    yield _sse("summary", {"text": event.text})
            yield _sse(
                "done",
                {
                    "llm_enabled": rec.llm is not None,
                    "explained": report.explained,
                    "rejected_citations": len(report.rejected_ids),
                },
            )

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()
