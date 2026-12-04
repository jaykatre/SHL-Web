"""LLM layer tests: resilience, grounding, and API integration. All offline, using fakes."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from shl_rec.api import create_app
from shl_rec.generate import GroundingReport, Summary, check_duration_claim, stream_explanations
from shl_rec.llm import CircuitBreaker, GeminiClient, ResponseCache, StreamInterrupted
from shl_rec.understand import QueryUnderstanding

# ---------- fakes ----------


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


class FakeModels:
    """Stands in for genai.Client().models. `script` maps model -> result or exception."""

    def __init__(self, script):
        self.script, self.calls = script, []

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        out = self.script[model]
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(text=out)

    def generate_content_stream(self, model, contents, config):
        self.calls.append(model)
        for piece in self.script[model]:
            if isinstance(piece, Exception):
                raise piece
            yield SimpleNamespace(text=piece)


def make_client(script, models=("primary", "fallback"), breaker=None):
    from google.genai import types

    c = object.__new__(GeminiClient)  # skip __init__: no real API client
    c._types, c.models, c.retries, c.backoff_s = types, list(models), 0, 0
    c.cache, c.breaker = ResponseCache(None), breaker or CircuitBreaker()
    c.min_interval_s, c._dead, c._last_call = 0.0, set(), 0.0
    c.daily_budget, c._budget_day, c._calls_today = None, "", 0
    c._rate_lock = __import__("threading").Lock()
    c._client = SimpleNamespace(models=FakeModels(script))
    return c


class FakeLLM:
    """Recommender-level fake: canned understanding and a canned explanation stream."""

    model = "fake"

    def __init__(self, understanding=None, stream_lines=()):
        self.understanding, self.stream_lines = understanding, stream_lines

    def generate_json(self, prompt, schema, system):
        return self.understanding

    def stream_text(self, prompt, system, temperature=0.2):
        yield from self.stream_lines


QU = QueryUnderstanding(search_keywords="desktop support windows server networking")

# ---------- resilience ----------


def test_falls_back_to_next_model_on_503():
    c = make_client({"primary": ApiError(503), "fallback": QU.model_dump_json()})
    assert c.generate_json("q", QueryUnderstanding, "sys") == QU
    assert c._client.models.calls == ["primary", "fallback"]


def test_non_retryable_error_does_not_fall_back():
    c = make_client({"primary": ApiError(400), "fallback": QU.model_dump_json()})
    assert c.generate_json("q", QueryUnderstanding, "sys") is None
    assert c._client.models.calls == ["primary"]  # a bad request won't succeed elsewhere


def test_invalid_json_returns_none_and_is_not_cached():
    c = make_client({"primary": "{not json", "fallback": "x"})
    assert c.generate_json("q", QueryUnderstanding, "sys") is None
    assert c.cache._data == {}


def test_cache_hit_makes_no_api_call():
    c = make_client({"primary": QU.model_dump_json(), "fallback": "x"})
    c.generate_json("q", QueryUnderstanding, "sys")
    c.generate_json("q", QueryUnderstanding, "sys")
    assert c._client.models.calls == ["primary"]


def test_circuit_breaker_opens_and_recovers():
    now = [0.0]
    b = CircuitBreaker(threshold=3, cooldown_s=60, clock=lambda: now[0])
    for _ in range(3):
        b.record(ok=False)
    assert not b.allow()  # open: fail fast
    now[0] = 61.0
    assert b.allow()  # half-open: one probe allowed
    b.record(ok=True)
    assert b.allow() and b._failures == 0


def test_open_circuit_skips_the_api_entirely():
    b = CircuitBreaker(threshold=1, cooldown_s=60)
    b.record(ok=False)
    c = make_client({"primary": QU.model_dump_json(), "fallback": "x"}, breaker=b)
    assert c.generate_json("q", QueryUnderstanding, "sys") is None
    assert c._client.models.calls == []


def test_stream_fails_over_only_before_first_chunk():
    c = make_client({"primary": [ApiError(503)], "fallback": ["a", "b"]})
    assert list(c.stream_text("p", "s")) == ["a", "b"]
    c = make_client({"primary": ["a", ApiError(504)], "fallback": ["x"]})
    with pytest.raises(StreamInterrupted):
        list(c.stream_text("p", "s"))  # midway failure: no splicing with another model


# ---------- grounding ----------


@pytest.fixture
def three(catalog):
    return [a for a in catalog if a.duration_minutes is not None][:3]


def test_hallucinated_ids_and_stray_text_are_dropped(three):
    a, b, _ = three
    lines = [f"[{a.id}] Good fit.\n", "Sure! Here you go:\n", "[99999] Made-up test.\n",
             f"[{b.id}] Also fits.\n", "SUMMARY: Use both.\n"]
    report = GroundingReport()
    events = list(stream_explanations(FakeLLM(stream_lines=lines), "q", three, report))
    assert [getattr(e, "assessment_id", None) for e in events] == [a.id, b.id, None]
    assert isinstance(events[-1], Summary)
    assert report.rejected_ids == ["99999"] and report.explained == 2


def test_interrupted_stream_discards_partial_line(three):
    a, b, _ = three

    class Dying(FakeLLM):
        def stream_text(self, prompt, system, temperature=0.2):
            yield f"[{a.id}] Complete reason.\n[{b.id}] It evaluates techn"
            raise StreamInterrupted("x")

    report = GroundingReport()
    events = list(stream_explanations(Dying(), "q", three, report))
    assert [e.assessment_id for e in events] == [a.id]  # the half line never surfaces
    assert report.interrupted


def test_streamed_chunks_split_mid_line(three):
    a = three[0]
    text = f"[{a.id}] Split across chunks.\nSUMMARY: ok"
    cuts = [3, 9, 30, len(text)]  # cut inside the id, the reason and the SUMMARY tag
    chunks = [text[i:j] for i, j in zip([0, *cuts[:-1]], cuts, strict=True)]
    events = list(stream_explanations(FakeLLM(stream_lines=chunks), "q", three))
    assert events[0].reason == "Split across chunks." and events[1].text == "ok"


def test_duration_faithfulness_check(three):
    a = three[0]
    m = a.duration_minutes
    assert check_duration_claim(f"Takes {m} minutes.", a)
    assert not check_duration_claim(f"Takes {m + 7} minutes.", a)
    assert check_duration_claim("Fits your 40-minute limit.", a, query_limit=40)
    assert check_duration_claim("No numbers here.", a)


# ---------- recommender + API integration ----------


def test_understanding_expands_query_and_fills_duration(recommender):
    qu = QueryUnderstanding(search_keywords="kubernetes docker", max_duration_minutes=12)
    recommender.llm = FakeLLM(understanding=qu)
    try:
        r = recommender.recommend("keep our containers healthy", 5)
        assert r.understanding == qu and r.filters.max_duration == 12
        assert "understand" in r.timings_ms
        # an explicit duration in the text beats the LLM's
        assert recommender.recommend("containers, under 30 minutes", 5).filters.max_duration == 30
    finally:
        recommender.llm = None


def test_slow_understanding_is_skipped_after_the_budget(recommender):
    import time

    class SlowLLM(FakeLLM):
        def generate_json(self, prompt, schema, system):
            time.sleep(1.0)
            return QU

    recommender.llm, recommender.understand_budget_s = SlowLLM(), 0.1
    try:
        t = time.perf_counter()
        r = recommender.recommend("keep our servers running", 5)
        assert time.perf_counter() - t < 0.8  # didn't wait for the 1 s LLM call
        assert r.understanding is None and r.understanding_timed_out
        assert len(r.recommendations) == 5  # still ranked, on the raw query
    finally:
        recommender.llm, recommender.understand_budget_s = None, None


def test_no_llm_means_no_explanations(recommender):
    r = recommender.recommend("java", 3)
    assert r.understanding is None and list(recommender.explain(r)) == []


def test_api_explain_and_stream(recommender):
    first = recommender.recommend("java", 2).recommendations
    lines = [f"[{x.assessment.id}] Reason {i}.\n" for i, x in enumerate(first)] + ["SUMMARY: s"]
    recommender.llm = FakeLLM(stream_lines=lines)
    recommender.use_query_understanding = False
    try:
        with TestClient(create_app(recommender)) as client:
            body = client.post("/recommend", json={"query": "java", "top_k": 2, "explain": True})
            recs = body.json()["recommended_assessments"]
            assert [r["explanation"] for r in recs] == ["Reason 0.", "Reason 1."]
            assert body.json()["summary"] == "s"

            req = {"query": "java", "top_k": 2}
            with client.stream("POST", "/recommend/stream", json=req) as s:
                text = "".join(s.iter_text())
            kinds = [ln.split(": ", 1)[1] for ln in text.splitlines() if ln.startswith("event:")]
            assert kinds == ["results", "explanation", "explanation", "summary", "done"]
            done = json.loads(text.strip().splitlines()[-1].split("data: ", 1)[1])
            assert done == {"llm_enabled": True, "explained": 2, "rejected_citations": 0}
    finally:
        recommender.llm, recommender.use_query_understanding = None, True


def test_404_model_is_marked_dead_and_skipped_next_time():
    c = make_client({"primary": ApiError(404), "fallback": QU.model_dump_json()})
    assert c.generate_json("q1", QueryUnderstanding, "sys") == QU
    c.generate_json("q2", QueryUnderstanding, "sys")
    assert c._client.models.calls == ["primary", "fallback", "fallback"]  # primary never retried


def test_daily_budget_caps_api_calls_but_not_cache_hits():
    c = make_client({"primary": QU.model_dump_json(), "fallback": "x"})
    c.daily_budget = 2
    assert c.generate_json("a", QueryUnderstanding, "s") == QU
    assert c.generate_json("b", QueryUnderstanding, "s") == QU
    assert c.generate_json("c", QueryUnderstanding, "s") is None  # over budget
    assert c.budget_exhausted
    assert c.generate_json("a", QueryUnderstanding, "s") == QU  # cache hit: still free
    assert c._client.models.calls == ["primary", "primary"]
