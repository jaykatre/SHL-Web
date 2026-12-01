"""Generate eval/REVIEW.md, a checklist for hand-verifying the eval labels.

Usage: python scripts/eval_review_sheet.py [--results eval/results/hybrid_minilm.json]

For each query it lists the labelled assessments, then the system's top 10 that are
NOT labelled. Those are candidate false negatives: relevant tests the labeller
missed. This is "pooling", the TREC method for checking labels with system output.
To edit labels, change eval/queries.jsonl and set "verified": true on each query
you've checked.
"""

import argparse
import json
from pathlib import Path

from shl_rec.config import PROJECT_ROOT, get_settings
from shl_rec.data import load_catalog


def main() -> None:
    ap = argparse.ArgumentParser()
    default_results = PROJECT_ROOT / "eval" / "results" / "hybrid_minilm.json"
    ap.add_argument("--results", type=Path, default=default_results)
    args = ap.parse_args()

    by_id = {a.id: a for a in load_catalog(get_settings().catalog_path)}
    queries = [
        json.loads(x)
        for x in (PROJECT_ROOT / "eval/queries.jsonl").read_text("utf-8").splitlines()
    ]
    ranked = {r["qid"]: r["ranked"] for r in json.loads(args.results.read_text())["per_query"]}

    def fmt(aid: str) -> str:
        a = by_id[aid]
        mins = f"{a.duration_minutes} min" if a.duration_minutes is not None else "? min"
        return f"{a.name} · `{''.join(a.test_types)}` · {mins} · id {aid}"

    out = [
        "# Eval label review",
        "",
        "For each query: tick the labels that are right, strike any that are wrong, and check",
        "the *unlabelled system results* for relevant tests that were missed. Apply edits in",
        "`eval/queries.jsonl` and set `\"verified\": true`.",
        "",
    ]
    for q in queries:
        rel = [r["id"] for r in q["relevant"]]
        extra = [i for i in ranked.get(q["qid"], [])[:10] if i not in rel]
        limit = f" · max {q['max_duration']} min" if q["max_duration"] else ""
        out += [f"## {q['qid']} ({q['category']}{limit})", "", f"> {q['query']}", ""]
        out += ["**Labelled relevant:**", ""] + [f"- [ ] {fmt(i)}" for i in rel] + [""]
        out += ["**System found, not labelled (missed?):**", ""]
        out += [f"- [ ] {fmt(i)}" for i in extra] + [""]
    path = PROJECT_ROOT / "eval/REVIEW.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
