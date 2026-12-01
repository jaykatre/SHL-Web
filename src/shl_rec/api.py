"""FastAPI service.

Run: uvicorn shl_rec.api:app --reload

The response keeps v1's shape (the original SHL API spec). The changes are
additive: `name` and `score` are new fields, and `duration` is null when the
catalog doesn't list one, instead of a misleading 0.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .recommender import Recommender, RecommendResult

log = logging.getLogger("shl_rec")


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=["Java developer, 40 minutes"])
    top_k: int = Field(5, ge=1, le=10)


class AssessmentOut(BaseModel):
    name: str
    url: str
    description: str
    duration: int | None = Field(description="Minutes; null if the catalog doesn't list it")
    remote_support: str  # "Yes" | "No" (v1 contract)
    adaptive_support: str
    test_type: list[str]
    score: float = Field(description="Retrieval relevance score (higher is better)")


class RecommendResponse(BaseModel):
    recommended_assessments: list[AssessmentOut]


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
                description=r.assessment.description,
                duration=r.assessment.duration_minutes,
                remote_support=_yes_no(r.assessment.remote_testing),
                adaptive_support=_yes_no(r.assessment.adaptive_irt),
                test_type=r.assessment.test_type_names,
                score=round(r.score, 4),
            )
            for r in result.recommendations
        ]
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
        app.state.recommender = recommender or Recommender.from_paths(
            settings.catalog_path, settings.index_dir, settings.embedding_model
        )
        yield

    app = FastAPI(title="SHL Assessment Recommendation API", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health(rec: RecommenderDep) -> dict:
        return {"status": "healthy", "version": __version__, "assessments": len(rec.catalog)}

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(body: RecommendRequest, rec: RecommenderDep) -> RecommendResponse:
        # Sync def on purpose: FastAPI runs it in a threadpool, so CPU-bound model
        # inference doesn't block the event loop.
        result = rec.recommend(body.query, body.top_k)
        log.info("query=%r top_k=%d timings_ms=%s", body.query[:80], body.top_k, result.timings_ms)
        return to_response(result)

    return app


app = create_app()
