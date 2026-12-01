import json
import math

import pytest

from shl_rec.config import PROJECT_ROOT
from shl_rec.metrics import mrr_at_k, ndcg_at_k, recall_at_k

RANKED = ["a", "x", "b", "y", "z"]
REL = {"a", "b", "c"}


def test_recall():
    assert recall_at_k(RANKED, REL, 1) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, REL, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, set(), 5) == 0.0


def test_mrr():
    assert mrr_at_k(RANKED, REL, 5) == 1.0
    assert mrr_at_k(["x", "y", "b"], REL, 5) == pytest.approx(1 / 3)
    assert mrr_at_k(["x", "y", "b"], REL, 2) == 0.0  # first hit is past the cutoff


def test_ndcg_hand_computed():
    # hits at ranks 1 and 3; ideal has 3 hits at ranks 1, 2, 3
    dcg = 1 + 1 / math.log2(4)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, REL, 5) == pytest.approx(dcg / idcg)


def test_ndcg_perfect_and_order_sensitive():
    assert ndcg_at_k(["a", "b", "c"], REL, 3) == pytest.approx(1.0)
    # same hits, worse order -> lower nDCG but identical recall
    assert ndcg_at_k(["x", "a", "b"], REL, 3) < ndcg_at_k(["a", "b", "x"], REL, 3)


def test_eval_set_is_valid(catalog):
    by_id = {a.id: a for a in catalog}
    lines = (PROJECT_ROOT / "eval" / "queries.jsonl").read_text("utf-8").splitlines()
    rows = [json.loads(x) for x in lines]
    assert len({r["qid"] for r in rows}) == len(rows) >= 40
    for r in rows:
        assert r["query"].strip() and r["relevant"]
        for item in r["relevant"]:
            a = by_id[item["id"]]  # KeyError if the label points at a missing assessment
            assert a.name == item["name"]
            if r["max_duration"] is not None and a.duration_minutes is not None:
                assert a.duration_minutes <= r["max_duration"], (r["qid"], a.name)
