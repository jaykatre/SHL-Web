# SHL Assessment Recommendation Engine

[![CI](https://github.com/jaykatre/SHL-Web/actions/workflows/ci.yml/badge.svg)](https://github.com/jaykatre/SHL-Web/actions/workflows/ci.yml)

Recommends SHL assessments for a job description or role: hybrid retrieval and cross-encoder
reranking over SHL's 377-item catalog, with Gemini for query understanding and grounded
"why it fits" explanations.

**▶ Live demo:** https://shl-web-ixdpdgabbsrz6abm3ua3hq.streamlit.app/ (free hosting: if the app has been idle, it takes about a minute to wake up)

**▶ Public API:** https://shl-recommender-api-l02e.onrender.com/docs (Render free instance: about 5-8 s per search on its 0.1 CPU, about a minute to wake after 15 idle minutes; 30 requests per minute per client)

<p align="center"><img src="docs/screenshot.png" alt="The app: an example query, filters, and ranked assessments with a grounded explanation" width="620"></p>

## How it works

```
query ──► Gemini query understanding (≤ 3 s budget; skipped if slower)
      ──► dense (MiniLM + FAISS) ∥ BM25 ──► reciprocal rank fusion ──► duration/remote filters
      ──► cross-encoder rerank of the top 30 (int8 ONNX, CPU)      ──► results in ~0.3-0.5 s
      (both models run on ONNX Runtime: no PyTorch, ~360 MB of memory)
      ──► Gemini explanations, streamed; any citation outside the results is dropped
```

The LLM is an enhancement, never a dependency: without a key, over quota, or when Gemini is
slow or down, ranking still works and the UI says what was skipped.

## Results

| | Recall@10 | MRR@10 | nDCG@10 | nDCG@10 on job descriptions |
|---|---|---|---|---|
| v1 (dense MiniLM) | 0.773 | 0.876 | 0.750 | 0.463 |
| v2: hybrid + cross-encoder rerank | 0.802 | 0.916 | 0.790 | 0.612 |
| **v2 + Gemini query understanding** | **0.812** | 0.907 | **0.792** | **0.645 (+39%)** |

60 labelled queries; full methodology, ablations and caveats are in [eval/README.md](eval/README.md). Reranking latency was cut from 2.0 s to 0.95 s on CPU by length bucketing plus int8 ONNX. Gemini explanations: 300/300 delivered, 0 hallucinated citations, 0 contradicted durations.

## Engineering notes

Problems found and fixed along the way, with the reasoning, in case they are useful to others:

- **Latency budget for the LLM.** On a day Gemini was overloaded (8-12 s replies, 503s), the
  page sat blank. Query understanding now runs in a worker thread with a 3 s deadline; past it,
  ranking uses the raw query and the late answer still lands in the cache for repeats.
- **Grounded generation.** Explanations must cite result IDs; the stream is validated as it
  arrives, and any line citing an assessment outside the results is dropped (0 of 300 in eval).
- **CI caught what a dev machine hid.** A fresh install exposed an undeclared dependency
  (`google-genai`); a site-packages install broke path resolution; the ONNX reranker silently
  fell back to PyTorch when the Hugging Face Hub was unreachable; pip's resolver gave up on the
  Docker build (fixed with uv). Each now has a fix and, where possible, a check in CI.
- **Dropping PyTorch to fit a free host.** PyTorch alone exceeds a 512 MB instance, and the
  app only needs two forward passes. ONNX Runtime plus `tokenizers` (`onnx_models.py`, ~120
  lines) gives identical embeddings and the same ranking quality (nDCG@10 0.789 vs 0.790),
  with installed packages down from 1.45 GB to 0.42 GB. Details in eval/README.md.
- **Deploying from git.** Streamlit Cloud reinstalls the package only when `requirements.txt`
  changes, so the UI imports `shl_rec` from the checkout to keep code and UI in step.

Author: **Jay Katre** · License: [MIT](LICENSE) · Repository: [github.com/jaykatre/SHL-Web](https://github.com/jaykatre/SHL-Web)

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -e ".[ui,dev]"         # add ,torch for the PyTorch runtime and other models
cp .env.example .env              # optional: add GEMINI_API_KEY for the LLM features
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

Each result has `url` (the original catalog link, which SHL has retired), `archived_url` (that
page's Wayback Machine copy, with the full description; the UI links this) and `current_url`
(SHL's current page for that kind of test).

`GET /health` returns service status, live-data freshness and LLM status. Interactive docs are at `/docs`.
Without `GEMINI_API_KEY` everything still works in retrieval-only mode.

## Deployment

- **Streamlit Community Cloud** (the live demo): main file `ui/streamlit_app.py`, dependencies
  from `requirements.txt` (no PyTorch), `GEMINI_API_KEY` in the app's Secrets. The index
  is built on first start. A shared daily Gemini budget and a per-session limit protect the
  free-tier quota.
- **Docker**, one image in two modes: `docker build -t shl-rec .`, then
  `docker run -p 7860:7860 shl-rec` for the UI, or add `-e APP=api` for the API (`/docs`).
  Add `-e GEMINI_API_KEY=...` for the LLM features. Models and the index are baked into the
  image, so it starts without downloads; CI builds it and tests both modes.
- **Render** (the public API, free instance): [`render.yaml`](render.yaml) is a blueprint. In
  Render choose New → Blueprint, pick this repo and enter `GEMINI_API_KEY`. Models and the
  index are prepared at build time; it reranks 20 candidates instead of 30 because the free
  CPU is small. The API allows 30 requests per minute per client, and `/` opens `/docs`.

## Project layout

```
src/shl_rec/
  config.py        env-based settings (.env); no secrets in code
  data.py          catalog loading and cleaning into typed records
  index.py         FAISS dense index with ID mapping and a staleness check
  live.py          live SHL site scraper, link mapping, drift report
  retrieval.py     BM25, reciprocal rank fusion, filters, constraint parser
  onnx_models.py   both models on ONNX Runtime, without PyTorch
  rerank.py        cross-encoder reranker (ONNX int8, length-bucketed batches)
  llm.py           Gemini client: fallback chain, circuit breaker, rate limit, cache
  understand.py    LLM query understanding (structured output)
  generate.py      grounded "[id] reason" explanations, validated while streaming
  recommender.py   pipeline: (LLM expand) -> dense + BM25 -> RRF -> filters -> rerank top 30
  metrics.py       Recall@k, MRR, nDCG
  api.py           FastAPI service
scripts/build_index.py    offline index build
scripts/refresh_live_data.py  refresh the live SHL data layer
.github/workflows/        CI (lint, tests, Docker build + smoke test) and weekly live-site check
ui/streamlit_app.py       web UI (the live demo)
render.yaml               Render blueprint for the public API
Dockerfile                container image with models and index baked in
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
- [x] **Phase 6:** Docker image, CI (lint, tests on 3.11/3.12, Docker build + offline smoke test), request-ID access logging
- [x] **Phase 7:** UI redesign (examples, filters, streamed explanations) and a latency budget for the LLM
- [x] **Phase 8:** live deployment on Streamlit Community Cloud with quota protection
- [x] **Public API:** PyTorch-free ONNX runtime (same metrics, ~3.5x smaller install), rate limiting, Render blueprint

Possible next steps: finish the label review (`eval/REVIEW.md`) and re-run the metrics; a
fine-tuned bi-encoder on job-description queries, the weakest category.
