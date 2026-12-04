import pytest
from fastapi.testclient import TestClient

from shl_rec.api import create_app


@pytest.fixture(scope="module")
def client(recommender):
    with TestClient(create_app(recommender, rate_limit_per_minute=0)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["assessments"] == 377


def test_recommend_shape(client):
    r = client.post("/recommend", json={"query": "Java developer", "top_k": 3})
    assert r.status_code == 200
    recs = r.json()["recommended_assessments"]
    assert len(recs) == 3
    for rec in recs:
        assert rec["remote_support"] in {"Yes", "No"}
        assert rec["adaptive_support"] in {"Yes", "No"}
        assert rec["duration"] is None or isinstance(rec["duration"], int)
        assert isinstance(rec["test_type"], list)


def test_default_top_k_is_5(client):
    r = client.post("/recommend", json={"query": "sales manager"})
    assert len(r.json()["recommended_assessments"]) == 5


def test_flags_are_not_always_no(client):
    # Regression test for the v1 bug: a large result set must contain some "Yes" values.
    r = client.post("/recommend", json={"query": "programming knowledge test", "top_k": 10})
    assert any(x["remote_support"] == "Yes" for x in r.json()["recommended_assessments"])


def test_no_crash_on_missing_duration(client, catalog):
    # Querying with the exact name of an assessment that has no length must return 200, not 500.
    no_len = next(a for a in catalog if a.duration_minutes is None)
    r = client.post("/recommend", json={"query": no_len.name, "top_k": 10})
    assert r.status_code == 200
    assert any(x["duration"] is None for x in r.json()["recommended_assessments"])


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 11},
        {"query": "x", "top_k": "five"},
    ],
)
def test_invalid_requests_return_422(client, body):
    # v1 returned 500 (KeyError / TypeError) for these.
    assert client.post("/recommend", json=body).status_code == 422


def test_request_id_is_generated_and_echoed(client):
    r = client.get("/health")
    assert len(r.headers["x-request-id"]) == 12
    r = client.get("/health", headers={"X-Request-ID": "trace-abc"})
    assert r.headers["x-request-id"] == "trace-abc"


def test_malformed_request_id_is_replaced(client):
    r = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert r.headers["x-request-id"] != "bad id\twith spaces"
    assert len(r.headers["x-request-id"]) == 12


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs"


def test_rate_limit_is_per_client_and_only_on_recommend(recommender):
    with TestClient(create_app(recommender, rate_limit_per_minute=2)) as c:
        a = {"X-Forwarded-For": "1.1.1.1"}
        body = {"query": "java", "top_k": 1}
        assert c.post("/recommend", json=body, headers=a).status_code == 200
        assert c.post("/recommend", json=body, headers=a).status_code == 200
        r = c.post("/recommend", json=body, headers=a)
        assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
        # another client still gets through, and /health is never limited
        b = {"X-Forwarded-For": "2.2.2.2"}
        assert c.post("/recommend", json=body, headers=b).status_code == 200
        assert c.get("/health", headers=a).status_code == 200


def test_rate_limiter_window_slides():
    from shl_rec.api import RateLimiter

    rl = RateLimiter(limit=1, window_s=0.05)
    assert rl.check("x") is None
    assert rl.check("x") is not None
    import time

    time.sleep(0.06)
    assert rl.check("x") is None
