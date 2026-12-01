"""Benchmark reranker setups for latency AND quality on the eval set's real candidate pools.

Usage: python scripts/bench_rerank.py [--pool eval/results/hybrid_minilm.json]

It reranks the stored stage-1 top-30 for each of the 60 queries, so every setup sees
identical inputs, and stage-1 time is excluded. That isolates the reranker's cost.
"""

import argparse
import json
import statistics
import time

import torch

from shl_rec.config import PROJECT_ROOT, get_settings
from shl_rec.data import load_catalog
from shl_rec.metrics import evaluate_ranking
from shl_rec.rerank import CrossEncoderReranker

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SETUPS = [
    # (label, CrossEncoderReranker kwargs, torch threads). score() sorts pairs by length.
    ("torch fp32, batch 32 (one padded batch)", dict(backend="torch", batch_size=32), 4),
    ("torch fp32, length-bucketed batch 8", dict(backend="torch", batch_size=8), 4),
    ("torch fp32, length-bucketed batch 4", dict(backend="torch", batch_size=4), 4),
    (
        "onnx int8, length-bucketed batch 8",
        dict(backend="onnx", onnx_file="onnx/model_quint8_avx2.onnx", batch_size=8),
        None,
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(PROJECT_ROOT / "eval/results/hybrid_minilm.json"))
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--only", default="", help="run only setups whose label contains this")
    args = ap.parse_args()

    by_id = {a.id: a for a in load_catalog(get_settings().catalog_path)}
    lines = (PROJECT_ROOT / "eval/queries.jsonl").read_text("utf-8").splitlines()
    queries = {q["qid"]: q for q in map(json.loads, lines)}
    with open(args.pool, encoding="utf-8") as f:
        pools = {r["qid"]: r["ranked"][: args.k] for r in json.load(f)["per_query"]}

    print("| Setup | p50 ms | p95 ms | nDCG@10 | MRR@10 | Recall@10 |\n|---|---|---|---|---|---|")
    for label, kwargs, threads in SETUPS:
        if args.only not in label:
            continue
        if threads:
            torch.set_num_threads(threads)
        rr = CrossEncoderReranker(MODEL, **kwargs)
        rr.score("warm up", ["warm up document"] * 4)
        times, metrics = [], []
        for qid, pool in pools.items():
            docs = [by_id[i].to_document() for i in pool]
            t = time.perf_counter()
            logits = rr.score(queries[qid]["query"], docs)
            times.append((time.perf_counter() - t) * 1000)
            ranked = [pool[i] for i in sorted(range(len(pool)), key=lambda i: -float(logits[i]))]
            metrics.append(evaluate_ranking(ranked, {r["id"] for r in queries[qid]["relevant"]}))
        times.sort()
        names = ("ndcg@10", "mrr@10", "recall@10")
        mean = {m: statistics.mean(x[m] for x in metrics) for m in names}
        p95 = times[int(0.95 * (len(times) - 1))]
        print(
            f"| {label} | {statistics.median(times):.0f} | {p95:.0f}"
            f" | {mean['ndcg@10']:.3f} | {mean['mrr@10']:.3f} | {mean['recall@10']:.3f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
