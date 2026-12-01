"""FastAPI service.

Run: uvicorn shl_rec.api:app --reload

The response keeps v1's shape (the original SHL API spec). The changes are
additive: `name` and `score` are new fields, and `duration` is null when the
catalog doesn't list one, instead of a misleading 0.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .recommender import Recommender, RecommendResult
from .retrieval import Filters

log = logging.getLogger("shl_rec")


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=["Java developer, 40 minutes"])
    top_k: int = Field(5, ge=1, le=10)
    max_duration: int | None = Field(
        None, ge=1, le=480, description="Max minutes; overrides any duration found in the query"
    )
    remote_only: bool = False


class AppliedFilters(BaseModel):
    max_duration: int | None
    remote_only: bool


class AssessmentOut(BaseModel):
    name: str
    url: str = Field(description="Original catalog URL (2025 snapshot; SHL has since retired it)")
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


class RecommendResponse(BaseModel):
    recommended_assessments: list[AssessmentOut]
    applied_filters: AppliedFilters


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
                name=r.assessment.name,
                url=r.assessment.url,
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
    )


def create_app(recommender: Recommender | None = None) -> FastAPI:
    """App factory. Tests inject a lightweight recommender; production loads from settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        logging.basicConfig(
            level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        if recommender is not None:  # injected (tests): no disk or network
            app.state.recommender = recommender
        else:
            app.state.recommender = Recommender.from_paths(
                settings.catalog_path,
                settings.index_dir,
                settings.embedding_model,
                settings.live_data_path,
                mode=settings.retrieval_mode,
                reranker_model=settings.reranker_model or None,
                rerank_k=settings.rerank_k,
                reranker_backend=settings.reranker_backend,
                reranker_onnx_file=settings.reranker_onnx_file,
            )
            if settings.live_refresh_on_startup:
                start_background_refresh(app.state.recommender, settings.live_max_age_hours)
        yield

    app = FastAPI(title="SHL Assessment Recommendation API", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health(rec: RecommenderDep) -> dict:
        live = rec.live
        return {
            "status": "healthy",
            "version": __version__,
            "assessments": len(rec.catalog),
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
        return to_response(result)

    return app


app = create_app()
