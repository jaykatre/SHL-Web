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

Preliminary: the labels are still being reviewed.

| Run | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p95 ms |
|---|---|---|---|---|---|
| `baseline_dense`: MiniLM-L6 + FAISS | 0.620 | 0.773 | 0.876 | 0.748 | 91 |

Baseline by category (Recall@10 / nDCG@10): role 0.812 / 0.802 · paraphrase 0.816 / 0.766 · multi 0.869 / 0.859 · **jd 0.495 / 0.463**.

The baseline does well when a query names a skill and falls apart on realistic job descriptions. That gap is what the hybrid retrieval and reranking phases target.
