#!/usr/bin/env python
"""R1: the registered, seeded, category-stratified subsample of questions for the cross-encoder arms.

    python3 scripts/r1_subsample.py --seed 20261107 --quota beam_1m=300,beam_100k=150,locomo_refined=100,longmemeval_s=60

Questions with evidence labels only. Within a dataset the quota is split over categories in proportion to their size
(largest remainder, at least one per category), and each category's questions are drawn with random.Random of
"<seed>:<dataset>:<category>" (a string seed, so the draw does not depend on PYTHONHASHSEED). Writes
runs/r1/subsample.json (question ids only).
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def draw(dataset: str, n: int, seed: int) -> list:
    qs = [json.loads(l) for l in open(ROOT / "data" / "prepared" / dataset / "questions.jsonl", encoding="utf-8")]
    qs = [q for q in qs if q["evidence"]]
    cats = defaultdict(list)
    for q in qs:
        cats[str(q["category"])].append(q["qa_id"])
    if n >= len(qs):
        return sorted(q["qa_id"] for q in qs)
    total = len(qs)
    raw = {c: n * len(v) / total for c, v in cats.items()}
    alloc = {c: max(1, int(r)) for c, r in raw.items()}
    rest = n - sum(alloc.values())
    for c in sorted(raw, key=lambda c: (-(raw[c] - int(raw[c])), c)):
        if rest <= 0:
            break
        alloc[c] += 1
        rest -= 1
    while rest < 0:                       # the at-least-one rule overshot: take from the largest categories
        c = max(alloc, key=lambda c: (alloc[c], c))
        alloc[c] -= 1
        rest += 1
    out = []
    for c, ids in sorted(cats.items()):
        rng = random.Random("%d:%s:%s" % (seed, dataset, c))
        out += rng.sample(sorted(ids), min(alloc[c], len(ids)))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--quota", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs" / "r1" / "subsample.json"))
    a = ap.parse_args()
    quota = {k: int(v) for k, v in (x.split("=") for x in a.quota.split(","))}
    res = {"seed": a.seed, "quota": quota, "datasets": {d: draw(d, n, a.seed) for d, n in quota.items()}}
    res["sizes"] = {d: len(v) for d, v in res["datasets"].items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))
    print(res["sizes"])


if __name__ == "__main__":
    main()
