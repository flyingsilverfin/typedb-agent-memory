#!/usr/bin/env python
"""R1 exploratory diagnostic (added after the freeze, descriptive only): inside the top-100 vector candidates, does the
cross-encoder put the labelled evidence earlier than the vector order does, and which messages does it prefer?

    .venv/bin/python scripts/r1_diag.py --dataset beam_1m

Per question: evidence messages among the 100 candidates (the ceiling for C), their recall within the first k
candidates (k = 5, 10, 25, 50) in vector order and in cross-encoder order, the share of user turns among the first 10,
and the mean tokens of the first 10. Means over the registered questions with paired bootstrap intervals for recall@k.
Writes runs/r1/diag_<dataset>.json. Metrics only.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.r1.arms import CERerank  # noqa: E402
from tam.r1.ctx import R1_RUNS, R1Context  # noqa: E402
from tam.r1.grids import is_ce  # noqa: E402,F401
from tam.tier0 import base_id  # noqa: E402
from tam.tier0v2 import paired_diff  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("r1_run", Path(__file__).resolve().parent / "r1_run.py")
r1_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1_run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    ctx = R1Context(a.dataset, max_uncached=0, log=lambda *x: None)
    ce = r1_run.load_ce(a.dataset, ctx)
    sub = set(json.load(open(R1_RUNS / "subsample.json"))["datasets"][a.dataset])
    rer = CERerank(ce)
    rows = {"vec": [], "ce": []}
    ceiling, n_ev, per_role = [], [], {"vec": [], "ce": []}
    for q in ctx.questions:
        if q["qa_id"] not in sub:
            continue
        ev = {base_id(e) for e in q["evidence"]}
        V = ctx.ix.fused(q["user_id"], q["query"], 0.0, 100)
        C = rer(q["user_id"], q["query"], V)[:100]
        V = V[:100]
        ceiling.append(len({m.base for m, _ in V} & ev) / len(ev))
        for nm, lst in (("vec", V), ("ce", C)):
            r = {"qa_id": q["qa_id"], "user_id": q["user_id"], "category": q["category"]}
            for k in (5, 10, 25, 50):
                r["recall@%d" % k] = len({m.base for m, _ in lst[:k]} & ev) / len(ev)
            r["user_share_top10"] = sum(1 for m, _ in lst[:10] if m.role == "user") / 10
            r["tokens_top10"] = statistics.fmean(ctx.tok(m.content) for m, _ in lst[:10])
            rows[nm].append(r)
    out = {"dataset": a.dataset, "n": len(rows["vec"]), "ceiling_evidence_in_top100": round(100 * statistics.fmean(ceiling), 2)}
    for nm in rows:
        out[nm] = {k: round(statistics.fmean(r[k] for r in rows[nm]) * (1 if k in ("tokens_top10",) else 100), 2)
                   for k in ("recall@5", "recall@10", "recall@25", "recall@50", "user_share_top10", "tokens_top10")}
    out["paired_ce_minus_vec"] = {k: paired_diff(rows["ce"], rows["vec"], k) for k in ("recall@5", "recall@10", "recall@25", "recall@50")}
    cats = {}
    for c in sorted({r["category"] for r in rows["vec"]}, key=str):
        v = [r for r in rows["vec"] if r["category"] == c]
        e = [r for r in rows["ce"] if r["category"] == c]
        cats[str(c)] = {"n": len(v), "recall@25_vec": round(100 * statistics.fmean(r["recall@25"] for r in v), 1),
                        "recall@25_ce": round(100 * statistics.fmean(r["recall@25"] for r in e), 1)}
    out["recall@25_by_category"] = cats
    (R1_RUNS / ("diag_%s.json" % a.dataset)).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
