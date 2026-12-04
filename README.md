# SHL Assessment Recommendation Engine

[![CI](https://github.com/jaykatre/SHL-Web/actions/workflows/ci.yml/badge.svg)](https://github.com/jaykatre/SHL-Web/actions/workflows/ci.yml)

Recommends SHL assessments for a job description or role, using retrieval over SHL's product catalog.

**▶ Live demo:** https://shl-web-ixdpdgabbsrz6abm3ua3hq.streamlit.app/ (free hosting: if the app has been idle, it takes about a minute to wake up)

## Results so far

| | Recall@10 | MRR@10 | nDCG@10 | nDCG@10 on job descriptions |
|---|---|---|---|---|
| v1 (dense MiniLM) | 0.773 | 0.876 | 0.750 | 0.463 |
| v2: hybrid + cross-encoder rerank | 0.802 | 0.916 | 0.790 | 0.612 |
| **v2 + Gemini query understanding** | **0.812** | 0.907 | **0.792** | **0.645 (+39%)** |

60 labelled queries; full methodology, ablations and caveats are in [eval/README.md](eval/README.md). Reranking latency was cut from 2.0 s to 0.95 s on CPU by length bucketing plus int8 ONNX. Gemini explanations: 300/300 delivered, 0 hallucinated citations, 0 contradicted durations.

> **Status: v2 upgrade in progress.** Hybrid retrieval, cross-encoder reranking, grounded Gemini generation, an evaluation suite with retrieval metrics, and a live deployment are being added phase by phase. See [Roadmap](#roadmap).

Author: **Jay Katre** · Repository: [github.com/jaykatre/SHL-Web](https://github.com/jaykatre/SHL-Web)

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -e ".[ui,dev]"
cp .env.example .env              # add GEMINI_API_KEY (not needed yet)
python scripts/build_index.py     # embed the catalog into artifacts/index/
uvicorn shl_rec.api:app --reload  # API at http://127.0.0.1:8000/docs
streamlit run ui/streamlit_app.py # UI
pytest                            # tests (no model download or API key needed)
```

### API

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query": "Java developer who collaborates with business teams", "top_k": 5}'
```

Add `"explain": true` to include a Gemini explanation per assessment. For a live UI, use
`POST /recommend/stream` (Server-Sent Events): ranked results arrive first (~1 s), then each
explanation as it's written, then a `done` event with grounding stats.

`GET /health` returns service status, live-data freshness and LLM status. Interactive docs are at `/docs`.
Without `GEMINI_API_KEY` everything still works in retrieval-only mode.

## Project layout

```
src/shl_rec/
  config.py        env-based settings (.env); no secrets in code
  data.py          catalog loading and cleaning into typed records
  index.py         FAISS dense index with ID mapping and a staleness check
  live.py          live SHL site scraper, link mapping, drift report
  retrieval.py     BM25, reciprocal rank fusion, filters, constraint parser
  rerank.py        cross-encoder reranker (ONNX int8, length-bucketed batches)
  llm.py           Gemini client: fallback chain, circuit breaker, rate limit, cache
  understand.py    LLM query understanding (structured output)
  generate.py      grounded "[id] reason" explanations, validated while streaming
  recommender.py   pipeline: (LLM expand) -> dense + BM25 -> RRF -> filters -> rerank top 30
  metrics.py       Recall@k, MRR, nDCG
  api.py           FastAPI service
scripts/build_index.py    offline index build
scripts/refresh_live_data.py  refresh the live SHL data layer
.github/workflows/        weekly live-site check
ui/streamlit_app.py       web UI
tests/                    pytest suite
data/                     catalog snapshot (see data/README.md)
notebooks/                original scraping and RAG experiments (v1)
```

## Roadmap

- [x] **Phase 0:** security cleanup, restructure, bug fixes, tests
- [x] **Phase 1:** live SHL data layer and scheduled refresh (see [data/README.md](data/README.md))
- [x] **Phase 2:** evaluation set and baseline metrics (Recall@k, MRR, nDCG). See [eval/README.md](eval/README.md); labels are under review
- [x] **Phase 3:** hybrid retrieval (BM25 + dense, RRF) and metadata filters. Ablation in [eval/README.md](eval/README.md)
- [x] **Phase 4:** two-stage retrieval with cross-encoder reranking, before/after metrics. See [eval/README.md](eval/README.md)
- [x] **Phase 5:** Gemini query understanding plus grounded, streamed explanations with citations, and a resilient LLM client
- [ ] **Phase 6:** Docker, CI, logging
- [ ] **Phase 7:** UI redesign
- [ ] **Phase 8:** live deployment with rate limiting
