"""Evaluate the retrieval pipeline on the labelled query set.

Usage: python scripts/evaluate.py --name baseline_dense

Writes eval/results/<name>.json (per-query details) and prints a markdown summary.
Each later phase reruns this, so every improvement comes with a before/after number.
"""

import argparse
import json
import logging
import random
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from shl_rec.config import PROJECT_ROOT, get_settings
from shl_rec.generate import GroundingReport
from shl_rec.llm import make_client
from shl_rec.metrics import evaluate_ranking
from shl_rec.recommender import Recommender

EVAL_DIR = PROJECT_ROOT / "eval"


def load_queries(path: Path = EVAL_DIR / "queries.jsonl") -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


def bootstrap_ci(values: list[float], n_resamples: int = 2000, seed: int = 0) -> tuple:
    """95% confidence interval for the mean, by resampling queries with replacement.

    With only 60 queries a single number hides a lot of noise. If two systems'
    intervals overlap heavily, the difference may just be chance.
    """
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    return means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1]


def run(rec: Recommender, queries: list[dict], k: int = 30, explain: bool = False) -> dict:
    rec.recommend("warm-up query", k)  # exclude one-off lazy initialisation from latency
    per_query, latencies = [], []
    understood, grounding = 0, GroundingReport()
    explain_expected = 0
    for q in queries:
        t0 = time.perf_counter()
        result = rec.recommend(q["query"], k)
        latencies.append((time.perf_counter() - t0) * 1000)
        understood += result.understanding is not None
        if explain:
            top5 = replace(result, recommendations=result.recommendations[:5])
            explain_expected += len(top5.recommendations)
            for _ in rec.explain(top5, grounding):
                pass
        ranked = [r.assessment.id for r in result.recommendations]
        relevant = {r["id"] for r in q["relevant"]}
        per_query.append(
            {"qid": q["qid"], "category": q["category"], "ranked": ranked,
             **evaluate_ranking(ranked, relevant)}
        )

    metric_names = ["recall@5", "recall@10", "mrr@10", "ndcg@10", "recall@30"]
    summary = {m: statistics.mean(r[m] for r in per_query) for m in metric_names}
    summary["ci95"] = {m: bootstrap_ci([r[m] for r in per_query]) for m in metric_names}
    summary["latency_p50_ms"] = percentile(latencies, 50)
    summary["latency_p95_ms"] = percentile(latencies, 95)
    if rec.llm is not None:
        summary["llm"] = {"model_chain": rec.llm.models, "understood": understood}
    if explain:
        summary["grounding"] = {
            "explanations_expected": explain_expected,
            "explanations_delivered": grounding.explained,
            "rejected_citations": len(grounding.rejected_ids),
            "duration_contradictions": len(grounding.duration_contradictions),
            "contradiction_ids": grounding.duration_contradictions,
        }
    by_cat = defaultdict(list)
    for r in per_query:
        by_cat[r["category"]].append(r)
    categories = {
        c: {"n": len(rs), **{m: statistics.mean(r[m] for r in rs) for m in metric_names}}
        for c, rs in sorted(by_cat.items())
    }
    return {"summary": summary, "by_category": categories, "per_query": per_query}


def to_markdown(name: str, res: dict, n: int) -> str:
    s = res["summary"]
    lines = [
        f"### {name} ({n} queries)",
        "",
        "| Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Recall@30 | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
        f"| {s['recall@5']:.3f} | {s['recall@10']:.3f} | {s['mrr@10']:.3f} | {s['ndcg@10']:.3f}"
        f" | {s['recall@30']:.3f}"
        f" | {s['latency_p50_ms']:.0f} | {s['latency_p95_ms']:.0f} |",
        "",
        "95% bootstrap CI: "
        + ", ".join(f"{m} [{lo:.3f}, {hi:.3f}]" for m, (lo, hi) in s["ci95"].items()),
        "",
        "| Category | n | Recall@10 | MRR@10 | nDCG@10 | Recall@30 |",
        "|---|---|---|---|---|---|",
    ]
    for c, v in res["by_category"].items():
        lines.append(
            f"| {c} | {v['n']} | {v['recall@10']:.3f} | {v['mrr@10']:.3f} | {v['ndcg@10']:.3f}"
            f" | {v['recall@30']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label for this run, e.g. baseline_dense")
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    ap.add_argument("--model", help="embedding model (default: EMBEDDING_MODEL setting)")
    ap.add_argument("--reranker", default="", help="cross-encoder model; empty = no reranking")
    ap.add_argument("--rerank-k", type=int, default=30, help="candidates to rerank (377 = all)")
    ap.add_argument("--reranker-backend", choices=["torch", "onnx"], default=None)
    ap.add_argument("--runtime", choices=["sentence-transformers", "onnxruntime"], default=None,
                    help="model runtime (default: MODEL_RUNTIME setting)")
    ap.add_argument("--llm", action="store_true", help="enable Gemini query understanding")
    ap.add_argument("--explain", action="store_true", help="also generate + check explanations")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    s = get_settings()
    model = args.model or s.embedding_model
    rec = Recommender.from_paths(
        s.catalog_path, s.index_dir, model, mode=args.mode,
        reranker_model=args.reranker or None, rerank_k=args.rerank_k,
        reranker_backend=args.reranker_backend or s.reranker_backend,
        reranker_onnx_file=s.reranker_onnx_file,
        model_runtime=args.runtime or s.model_runtime,
        build_index_if_missing=True,
    )
    if args.llm or args.explain:
        # Patient client (eval isn't latency-sensitive) and a committed cache, so the
        # numbers can be reproduced without an API key or quota.
        rec.llm = make_client(s, interactive=False, cache_path=EVAL_DIR / "llm_cache.json")
        if rec.llm is None:
            raise SystemExit("--llm/--explain need GEMINI_API_KEY in .env")
        rec.use_query_understanding = args.llm
    queries = load_queries()
    res = run(rec, queries, explain=args.explain)
    res["config"] = {
        "name": args.name, "mode": args.mode, "embedding_model": model,
        "reranker": rec.reranker.name if rec.reranker else None,
        "rerank_k": args.rerank_k if args.reranker else None,
        "query_understanding": args.llm,
        "runtime": args.runtime or s.model_runtime,
    }

    out = EVAL_DIR / "results" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(to_markdown(args.name, res, len(queries)))
    for key in ("llm", "grounding"):
        if key in res["summary"]:
            print(f"{key}: {res['summary'][key]}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
