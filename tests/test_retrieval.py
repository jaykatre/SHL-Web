import pytest
from fastapi.testclient import TestClient

from shl_rec.api import create_app
from shl_rec.retrieval import (
    BM25Index,
    Filters,
    parse_constraints,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_keeps_tech_tokens():
    assert tokenize("C++ and C# on .NET with Node.js") == ["cpp", "csharp", "dotnet", "nodejs"]
    assert "r" in tokenize("R programming")  # one-letter languages survive
    assert tokenize("We are hiring a new candidate") == []  # stopwords removed


def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] == pytest.approx(fused["b"])  # ranks (1,2) and (2,1) tie
    assert fused["a"] > fused["c"] > 0  # in both lists beats in one
    assert fused["c"] == pytest.approx(fused["d"])


def test_rrf_order():
    fused = reciprocal_rank_fusion([["x", "y"], ["y"]])
    assert [d for d, _ in fused] == ["y", "x"]


@pytest.mark.parametrize(
    ("query", "minutes"),
    [
        ("Java developer, assessment completed in 40 minutes", 40),
        ("max duration of 60 mins", 60),
        ("must finish under 1 hour", 60),
        ("1.5 hours total", 90),
        ("Python developer with 5 years experience", None),  # years are not a duration
        ("no time limit mentioned", None),
    ],
)
def test_parse_duration_constraint(query, minutes):
    assert parse_constraints(query).max_duration == minutes


def test_filters(catalog):
    long_test = next(a for a in catalog if (a.duration_minutes or 0) > 40)
    unknown = next(a for a in catalog if a.duration_minutes is None)
    f = Filters(max_duration=40)
    assert not f.allows(long_test)
    assert f.allows(unknown)  # unknown duration is not grounds for exclusion
    not_remote = next((a for a in catalog if not a.remote_testing), None)
    if not_remote:
        assert not Filters(remote_only=True).allows(not_remote)


def test_bm25_exact_identifier(catalog):
    hits = BM25Index(catalog).search("Kubernetes", 3)
    names = {a.id: a.name for a in catalog}
    assert names[hits[0][0]] == "Kubernetes (New)"


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_modes_return_results(catalog, embedder, recommender, mode):
    from shl_rec.recommender import Recommender

    rec = Recommender(catalog, recommender.dense, embedder, mode=mode)
    result = rec.recommend("Java developer", 5)
    assert len(result.recommendations) == 5


def test_duration_filter_applied_end_to_end(recommender):
    with TestClient(create_app(recommender)) as client:
        body = client.post("/recommend", json={"query": "Java developer under 15 minutes"}).json()
        assert body["applied_filters"]["max_duration"] == 15
        assert all(r["duration"] is None or r["duration"] <= 15
                   for r in body["recommended_assessments"])
        # explicit parameter overrides the text
        body = client.post(
            "/recommend", json={"query": "Java under 15 minutes", "max_duration": 30}
        ).json()
        assert body["applied_filters"]["max_duration"] == 30
