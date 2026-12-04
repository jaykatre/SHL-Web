# Evaluation

Every retrieval change in this project is measured against the same labelled query set, so each claim ("hybrid search improved recall") comes with a number.

## Query set: `queries.jsonl`

60 hiring queries, each labelled with the catalog assessments that should be recommended.

| Category | n | What it tests |
|---|---|---|
| `role` | 23 | A job title ("Oracle database administrator") |
| `paraphrase` | 15 | The need without the product's name ("spreadsheet skills" → Excel) |
| `multi` | 10 | Several skills in one query ("Python, SQL and JavaScript") |
| `jd` | 10 | Realistic job-description paragraphs where the tests are only implied. **The hardest and most realistic category.** |
| `constraint`, `keyword` | 2 | A duration limit; exact product names |

**Labelling guideline:** an assessment is relevant if an SHL consultant would reasonably put it in a test battery for the query. If a query states a duration limit, a test with a known duration above the limit is not relevant.

**How the labels were made:**
1. The labels were drafted with an LLM reading the full catalog listing, not the system's output, so they don't favour the retriever being tested.
2. Each label is then checked by hand. `scripts/eval_review_sheet.py` builds `REVIEW.md`, which lists every query's labels plus the system's unlabelled top-10 results. Those are candidate missed labels; this is the pooling method used in TREC evaluations.
3. Queries are marked `"verified": true` once checked.

**Limitations (say these before you're asked):**
- 60 queries and one annotator, so the results are noisy. `evaluate.py` reports 95% bootstrap confidence intervals.
- Relevance is binary, not graded.
- The set is fixed, so tuning against it repeatedly risks overfitting to it.

## Metrics

- **Recall@k:** the share of relevant tests that appear in the top k.
- **MRR@10:** 1 / the rank of the first relevant hit.
- **nDCG@10:** rewards hits more the higher they rank; the metric most sensitive to reranking.
- **p50 / p95 latency:** end-to-end time per query, excluding the LLM.

## Run

```bash
python scripts/evaluate.py --name <run_name>   # writes eval/results/<run_name>.json
python scripts/eval_review_sheet.py            # regenerates REVIEW.md
```

## Results

Preliminary: the labels are still being reviewed. Every run uses the same 60 queries; `p95` is retrieval latency on a laptop CPU, with no LLM.

### Phase 3: stage-1 retrieval ablation

| Run | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | **Recall@30** | p95 ms |
|---|---|---|---|---|---|---|
| `bm25`: keywords only | 0.567 | 0.713 | 0.805 | 0.695 | 0.803 | 2 |
| `dense_minilm`: MiniLM-L6 (v1 baseline + filters) | 0.623 | 0.773 | 0.876 | 0.750 | 0.896 | 19 |
| `hybrid_minilm`: BM25 + MiniLM, RRF | 0.654 | 0.787 | 0.891 | 0.773 | **0.920** | 19 |
| `dense_bge_small`: bge-small-en-v1.5 | **0.672** | **0.800** | **0.946** | **0.805** | 0.900 | 48 |
| `hybrid_bge_small`: BM25 + bge-small, RRF | 0.654 | 0.796 | 0.887 | 0.773 | 0.909 | 44 |

On job-description queries only (Recall@10 / nDCG@10 / Recall@30): dense MiniLM 0.495 / 0.463 / 0.698 · hybrid MiniLM 0.468 / 0.510 / 0.712 · dense bge-small 0.583 / 0.590 / 0.706.

**What this shows:**
1. **BM25 alone is the weakest**, but it is fast (2 ms) and catches exact product names that embeddings blur.
2. **Hybrid gives the most complete candidate pool** (best Recall@30 with both embedders), which is stage 1's job in a two-stage system: the reranker can only reorder what it's given.
3. **Hybrid does not always improve the top 10.** With the stronger bge-small embedder, equal-weight RRF lets the weaker BM25 pull good dense results down (nDCG@10 0.805 → 0.773). Fixing the top-10 order is the reranker's job (Phase 4), so fusion weights were not tuned on this small set, which would overfit it.
4. **The confidence intervals overlap** among the four dense and hybrid runs, so the differences are consistent but not proven. See `results/*.json` for the intervals.

Stage-1 decision: **hybrid**, top 30 candidates go to the reranker. The embedding model is chosen in Phase 4 from end-to-end results after reranking.

### Phase 4: two-stage retrieval with cross-encoder reranking

Pipeline: hybrid stage 1 → filters → **top 30** → cross-encoder → top k. All runs use the same 60 queries.

#### Before vs after

| System | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | JD Recall@10 | JD nDCG@10 | p50 latency |
|---|---|---|---|---|---|---|---|
| v1: dense MiniLM | 0.623 | 0.773 | 0.876 | 0.750 | 0.495 | 0.463 | 12 ms |
| Phase 3: hybrid (BM25 + MiniLM, RRF) | 0.654 | 0.787 | 0.891 | 0.773 | 0.468 | 0.510 | 15 ms |
| **Phase 4: hybrid → ms-marco-MiniLM-L6 rerank (int8)** | **0.675** | **0.802** | **0.916** | **0.790** | **0.594** | **0.612** | 973 ms |

**On realistic job-description queries, reranking lifts nDCG@10 by 20% over hybrid and 32% over v1** (0.463 → 0.612). Overall, MRR@10 rises 0.876 → 0.916 and nDCG@10 rises 0.750 → 0.790 (+5%).

The overall confidence intervals still overlap (v1 nDCG@10 [0.690, 0.807] vs final [0.737, 0.839]). The large gain is on the job-description slice, which has only 10 queries. Claim the JD improvement as the headline, with that caveat.

#### Which reranker? (stage 1 = hybrid, top 30)

| Reranker | Params | nDCG@10 | MRR@10 | JD nDCG@10 | p50 latency (CPU) |
|---|---|---|---|---|---|
| none | – | 0.773 | 0.891 | 0.510 | 15 ms |
| **cross-encoder/ms-marco-MiniLM-L-6-v2** | 22M | **0.790** | **0.917** | **0.619** | 2.4 s → **0.95 s** after optimisation |
| BAAI/bge-reranker-base | 278M | 0.683 | 0.779 | 0.578 | 18.7 s |

**bge-reranker-base was worse and 8× slower.** It was checked for a loading bug (it ranks obvious pairs correctly), so the result is real: a bigger reranker isn't automatically better on a specific domain. Our documents are short product descriptions full of skill names, not the web passages it was tuned on. Using bge-small instead of MiniLM in stage 1 made no difference after reranking (nDCG 0.790 either way), so the smaller and faster MiniLM stays.

Not benchmarked, by design:
- **Hosted rerank APIs (Cohere, Jina):** strong quality, but they add a second paid key, free-tier rate limits, a network hop and an outside dependency to a public demo.
- **LLM reranking (Gemini):** costs quota on every query, which is the very thing the deployment has to protect, and its scores aren't deterministic.

A local cross-encoder is free, deterministic and works offline.

#### Making it fast on a CPU (`scripts/bench_rerank.py`, the same 30-candidate pools)

| Setup | p50 ms | p95 ms | nDCG@10 |
|---|---|---|---|
| PyTorch fp32, one batch of 30 | 2,045 | 2,775 | 0.790 |
| PyTorch fp32, 8 threads | 2,166 | 3,011 | 0.790 |
| ONNX fp32 | 2,901 | 6,610 | 0.790 |
| ONNX int8, one batch | 1,901 | 2,635 | 0.783 |
| PyTorch fp32, **length-bucketed** batches of 8 | 1,168 | 2,253 | 0.790 |
| **ONNX int8 + length-bucketed** (shipped) | **950** | **1,573** | **0.790** |

- **The bottleneck was padding, not arithmetic.** Each batch is padded to its longest pair (up to 345 tokens) while the median pair is 75 tokens, so most of the compute went to padding. Sorting pairs by length into small batches gave a 1.75× speedup with identical output, since padding is masked out.
- **Quantisation only paid off after bucketing.** Dynamic int8 quantisation computes activation scales per batch, so padding-heavy batches distorted it (nDCG 0.783). With bucketing, int8 matched fp32 quality and brought the total to 2.15×.
- **More threads barely helped**, so the cost wasn't parallelism.

#### How many candidates to rerank? (int8 reranker)

| Rerank depth k | Recall@10 | nDCG@10 | JD nDCG@10 | p50 latency |
|---|---|---|---|---|
| 10 | 0.787 | 0.777 | 0.530 | 309 ms |
| 20 | **0.805** | 0.786 | 0.597 | 600 ms |
| **30** (shipped) | 0.802 | **0.790** | 0.612 | 973 ms |
| 50 | 0.796 | 0.782 | 0.598 | 1,451 ms |
| all 377 | 0.797 | 0.781 | **0.637** | 7,972 ms |

- Latency grows linearly with k, because it's one cross-encoder pass per pair.
- Quality peaks around k = 20–30. Deeper pools add near-miss distractors the reranker sometimes promotes, so k = 50 and "all" are worse overall **and** much slower. That's why stage 2 reranks only the top k.
- The one exception: on job descriptions, reranking everything finds more (JD nDCG 0.637), because stage 1 misses some relevant tests for long, implicit queries. That points at **stage-1 query understanding** as the next lever, addressed with Gemini in Phase 5.

#### Running without PyTorch (`MODEL_RUNTIME=onnxruntime`, the default since the Render deploy)

Free hosts give 512 MB of RAM, and PyTorch alone uses more than that. `src/shl_rec/onnx_models.py` runs the same two models with ONNX Runtime and `tokenizers`: the official ONNX exports, mean pooling and normalisation written in NumPy, and the same length bucketing. The index is rebuilt with ONNX embeddings, as it would be in deployment.

| Runtime | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Recall@30 |
|---|---|---|---|---|---|
| sentence-transformers (PyTorch) | 0.675 | 0.802 | 0.916 | 0.790 | 0.920 |
| **onnxruntime, no PyTorch** | 0.672 | 0.806 | 0.903 | 0.789 | 0.920 |

- **Embeddings are identical**: cosine similarity 1.000000 between the two runtimes, on every document checked.
- **Reranker logits differ slightly** (correlation 0.996 with fp32 PyTorch, the same level as sentence-transformers' own int8 path at 0.995). That noise is dynamic int8 quantisation, and it swaps a few near-ties: nDCG@10 moves by 0.001.
- **Footprint:** installed packages 422 MB instead of 1,455 MB, and about 360 MB of resident memory with both models loaded and queries served.
- **On one CPU core** (emulated with one ONNX thread) a query takes about 1.3 s at k = 30 and 0.95 s at k = 20. Render's free instance has a fraction of a core, so it uses k = 20, which costs 0.004 nDCG@10 (table above).

Reproduce: `python scripts/evaluate.py --name parity_onnxruntime --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 --runtime onnxruntime` (and `--runtime sentence-transformers` after `pip install -e .[torch]`).

#### Score shown in the UI

The relevance bar shows `sigmoid(logit)` from the cross-encoder. Sigmoid preserves order, so the ranking is unchanged. It's a relative score for comparing results within one query, **not** a calibrated probability.

### Phase 5: Gemini query understanding and grounded explanations

Model: `gemini-3.5-flash-lite`, falling back to `gemini-3.1-flash-lite`. Every response is cached in `eval/llm_cache.json` (committed), so these numbers can be reproduced **without an API key**: rerunning `evaluate.py --llm --explain` replays the cache.

#### Does LLM query understanding help retrieval?

| | Recall@10 | MRR@10 | nDCG@10 | Recall@30 | JD Recall@10 | JD nDCG@10 | **JD Recall@30** |
|---|---|---|---|---|---|---|---|
| Hybrid + rerank (Phase 4) | 0.802 | **0.916** | 0.790 | 0.920 | 0.594 | 0.612 | 0.712 |
| **+ Gemini query understanding** | **0.812** | 0.907 | **0.792** | **0.933** | **0.641** | **0.645** | **0.802** |

- **It works where Phase 4 predicted.** Reranking the whole catalog had shown stage 1 missing relevant tests for long job descriptions. Query understanding lifts job-description candidate recall from 0.712 to 0.802, and that carries through to the final ranking (JD nDCG@10 +5%, +39% vs v1).
- **Overall it's neutral** (MRR dips 0.009, within noise), so the gain is specific to long, implicit queries, which are the realistic ones.
- **Cost:** one Gemini call (~1.2–1.5 s measured) per *new* query; repeated queries hit the cache. (The eval's 6.8 s p50 includes a deliberate 6 s throttle.)
- **How it's used:** the LLM's keywords **expand** the stage-1 query; they don't replace it. The reranker still scores the user's original words. A bad rewrite can add noise but can't delete intent. v1's rewrite *replaced* the query with "technical skills only" and lost soft skills and constraints.

Example (q58). *"Need someone to keep our office IT running: fixing laptops, managing user accounts on Windows servers and troubleshooting the network."* →
`search_keywords: "it support desktop support windows server networking hardware troubleshooting user management office IT"`, test types `K, A`, level `Mid-Professional`.

#### Are the explanations grounded? (top 5 × 60 queries = 300 explanations)

| Check | Result |
|---|---|
| Explanations delivered | **300 / 300** |
| Citations of an ID not in the provided list (hallucinated test) | **0** (validated per line; such lines would be dropped) |
| Stated durations contradicting the catalog | **0** |

Grounding is **enforced in code**, not just requested in the prompt. The LLM sees only the final 5 assessments with their IDs and must answer `[id] reason` per line. Every line's ID is checked, names, URLs and durations shown to the user come from the catalog, and the LLM supplies only the reasoning.

The explanations also turned out to be an honest quality signal. For q58 the model wrote that *Adobe Experience Manager* is *"unrelated to the requested office IT duties"*, flagging a weak result the reranker had let through.

#### Failures found during development (and the fix for each)

| What happened | Fix |
|---|---|
| 503 "model experiencing high demand"; retries plus a 15 s timeout made a user wait **22 s** | Interactive latency budget: 8 s timeout, no backoff sleeps; patient settings only for offline eval |
| Stream died with 504 midway; a **half-written sentence** reached the UI | `StreamInterrupted`: partial lines are discarded, complete validated lines are kept |
| 429 per-minute quota hit during a burst of 120 calls | Client-side rate limiter (min interval between calls; cache hits are free) |
| Fallback `gemini-2.5-flash-lite` is listed by the API but returns **404 "no longer available"** | A 404 marks the model dead for the process; the fallback is now a model verified to work |
| Outage → every request pays the timeout | Circuit breaker: 3 consecutive failures → skip the LLM for 60 s |
| An 8 s interactive timeout was **rejected by the API** (400: "minimum deadline is 10s"), silently disabling every live LLM call; the offline eval used 60 s, so it never showed there | Timeout clamped to the API minimum; caught by an end-to-end smoke test of the real app |

In every failure mode the user still gets ranked results. The LLM only ever adds information on top.
