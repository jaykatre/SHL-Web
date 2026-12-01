"""Ranking metrics for retrieval evaluation (binary relevance).

- Recall@k: share of the relevant items that appear in the top k. "Did we find them?"
  The main metric for a recommender that shows a short list.
- MRR@k: 1 / rank of the first relevant item (0 if none in the top k).
  "How soon does the first good answer show up?"
- nDCG@k: rewards relevant items more the higher they rank (log2 discount),
  normalised by the best possible ordering. The only one of the three that
  cares about the order of *all* hits, so it's the metric reranking should move.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    for i, item in enumerate(ranked[:k]):
        if item in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def evaluate_ranking(ranked: Sequence[str], relevant: set[str]) -> dict[str, float]:
    return {
        "recall@5": recall_at_k(ranked, relevant, 5),
        "recall@10": recall_at_k(ranked, relevant, 10),
        "mrr@10": mrr_at_k(ranked, relevant, 10),
        "ndcg@10": ndcg_at_k(ranked, relevant, 10),
        # Candidate recall: share of relevant tests in the pool handed to the reranker.
        # A reranker can only reorder; it can't recover what stage 1 missed.
        "recall@30": recall_at_k(ranked, relevant, 30),
    }
