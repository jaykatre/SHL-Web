"""Reranking-stage tests, using a fake reranker so no model is downloaded."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from shl_rec.api import create_app
from shl_rec.recommender import Recommender
from shl_rec.rerank import to_display_score


class KeywordReranker:
    """Scores a document by whether it contains a target word. Deterministic and instant."""

    name = "fake-keyword-reranker"

    def __init__(self, target: str):
        self.target = target.lower()
        self.calls: list[int] = []

    def score(self, query, documents):
        self.calls.append(len(documents))
        return np.array([5.0 if self.target in d.lower() else -5.0 for d in documents])


@pytest.fixture
def make_rec(catalog, embedder, recommender):
    def _make(reranker, rerank_k=30):
        return Recommender(
            catalog, recommender.dense, embedder, reranker=reranker, rerank_k=rerank_k
        )

    return _make


def test_length_bucketing_restores_input_order():
    """Scores must line up with the input documents even though pairs are scored length-sorted."""
    from shl_rec.rerank import CrossEncoderReranker

    class FakeModel:
        def __init__(self):
            self.seen = []

        def predict(self, pairs, batch_size, show_progress_bar):
            self.seen = [d for _, d in pairs]
            return np.array([float(len(d)) for _, d in pairs])  # score = doc length

    rr = object.__new__(CrossEncoderReranker)  # skip __init__: no model download
    rr.batch_size, rr._model = 2, FakeModel()
    docs = ["ccc", "a", "bbbbb", "dd"]
    assert rr.score("q", docs).tolist() == [3.0, 1.0, 5.0, 2.0]  # matches input order
    assert rr._model.seen == ["a", "dd", "ccc", "bbbbb"]  # the model saw them length-sorted


def test_sigmoid_display_score():
    assert to_display_score(0.0) == pytest.approx(0.5)
    assert 0 < to_display_score(-10) < to_display_score(10) < 1


class ReverseReranker:
    """Gives the last stage-1 candidate the highest score, so stage 2 fully inverts the order."""

    name = "fake-reverse-reranker"

    def score(self, query, documents):
        return np.linspace(-3, 3, num=len(documents))


def test_reranker_reorders_stage1(make_rec):
    out = make_rec(ReverseReranker(), rerank_k=10).recommend("java programming", 5)
    stage1_ranks = [r.signals["stage1_rank"] for r in out.recommendations]
    assert stage1_ranks == [10, 9, 8, 7, 6]  # the final order comes from the reranker
    scores = [r.score for r in out.recommendations]
    assert all(0.0 <= s <= 1.0 for s in scores)  # display score is a sigmoid
    assert scores == sorted(scores, reverse=True)
    assert "rerank_logit" in out.recommendations[0].signals


def test_only_top_k_candidates_are_reranked(make_rec):
    rr = KeywordReranker("x")
    make_rec(rr, rerank_k=12).recommend("java", 5)
    assert rr.calls == [12]


def test_results_beyond_rerank_cutoff_are_kept(make_rec):
    # Regression test: asking for more results than rerank_k used to truncate at rerank_k.
    out = make_rec(ReverseReranker(), rerank_k=3).recommend("java programming", 6)
    assert len(out.recommendations) == 6
    assert [r.signals["stage1_rank"] for r in out.recommendations] == [3, 2, 1, 4, 5, 6]


def test_filters_applied_before_reranking(make_rec):
    rr = KeywordReranker("java")
    out = make_rec(rr).recommend("java developer under 10 minutes", 10)
    assert all(
        r.assessment.duration_minutes is None or r.assessment.duration_minutes <= 10
        for r in out.recommendations
    )
    assert "rerank" in out.timings_ms


def test_api_scores_with_reranker(make_rec):
    with TestClient(create_app(make_rec(KeywordReranker("java")))) as client:
        recs = client.post("/recommend", json={"query": "java", "top_k": 5}).json()
        scores = [r["score"] for r in recs["recommended_assessments"]]
        assert all(0 <= s <= 1 for s in scores)
        assert scores == sorted(scores, reverse=True)
