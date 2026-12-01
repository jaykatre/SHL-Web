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
