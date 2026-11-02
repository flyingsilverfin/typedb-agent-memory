#!/usr/bin/env python
"""N3 diagnostic: where is the evidence A2 fitw0 misses inside the reader's budget, and could the memory graph reach
it? (No TypeDB, cached embeddings only.)

    .venv/bin/python scripts/graph_diag.py --source p2      # -> runs/graph/diag_<source>_<ds>.json
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from tam import config  # noqa: E402
from tam.graph.runner import Context  # noqa: E402
from tam.tier0 import base_id  # noqa: E402
from tam.tier0v2 import FRAMING_TOKENS  # noqa: E402


def prefix_ids(items, budget, tok):
    cum = 0
    got = set()
    for it in items:
        t = tok(it.content) + FRAMING_TOKENS
        if cum + t > budget:
            break
        cum += t
        got |= it.message_ids
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beam_100k")
    ap.add_argument("--source", default="p2")
    ap.add_argument("--variant", default="pseudo")
    args = ap.parse_args()
    ctx = Context(args.dataset, args.source, args.variant)
    tok = ctx.tok
    out = {"dataset": args.dataset, "source": args.source, "budgets": {}}
    per_cat = defaultdict(lambda: Counter())
    for B in (8192, 32768):
        c = Counter()
        mem_rank_missed = []
        mem_rank_all = []
        for q in ctx.questions:
            uid = q["user_id"]
            g = ctx.graph(uid)
            ev = {base_id(e) for e in q["evidence"]}
            items = ctx.a2.search(uid, q["query"], None, 100, budget=B)
            inside = prefix_ids(items, B, tok)
            missed = ev - inside
            c["evidence"] += len(ev)
            c["missed"] += len(missed)
            c["covered_all"] += sum(1 for e in ev if e in g.msg_mems)
            c["covered_missed"] += sum(1 for e in missed if e in g.msg_mems)
            qv = ctx.qvec(q["query"])
            if g.n:
                sims = g.X @ qv.astype(np.float64)
                order = np.argsort(-sims, kind="stable")
                rank = np.empty(len(order), dtype=int)
                rank[order] = np.arange(len(order))
                for e in ev:
                    if e in g.msg_mems:
                        r = min(rank[i] for i in g.msg_mems[e])
                        mem_rank_all.append(int(r))
                        if e in missed:
                            mem_rank_missed.append(int(r))
                            per_cat[(B, q["category"])]["missed"] += 1
                            per_cat[(B, q["category"])]["covered"] += 1
                            if r < 10:
                                per_cat[(B, q["category"])]["mem_top10"] += 1
                    elif e in missed:
                        per_cat[(B, q["category"])]["missed"] += 1
                # 1-hop neighbours from the memories of the top 10 prefix messages
                top_msgs = [m for it in items[:10] for m in it.message_ids]
                seeds = {i for m in top_msgs for i in g.msg_mems.get(m, [])}
                nb = set()
                for i in seeds:
                    nb |= {j for j, _ in g.neighbours(i, 3, 0.55)}
                reach = {m for j in nb | seeds for m in g.mems[j].evidence}
                c["missed_reached_1hop_top10"] += len(missed & reach)
                subj = Counter(s for i in seeds for s in g.mems[i].subjects)
                if subj:
                    s0 = subj.most_common(1)[0][0]
                    sreach = {m for j in g.subj_mems[s0] for m in g.mems[j].evidence}
                    c["missed_reached_top_subject"] += len(missed & sreach)
                    c["top_subject_evidence_msgs"] += len(sreach)
        qs = np.array(mem_rank_missed)
        out["budgets"][B] = dict(c)
        out["budgets"][B]["missed_mem_rank_quantiles"] = ([int(np.quantile(qs, p)) for p in (0.1, 0.25, 0.5, 0.75)]
                                                         if len(qs) else None)
        out["budgets"][B]["missed_mem_rank_lt"] = {k: int((qs < k).sum()) for k in (5, 10, 20, 40)}
        print(B, json.dumps(out["budgets"][B]))
    ra = np.array(mem_rank_all)
    out["all_evidence_mem_rank_lt"] = {k: int((ra < k).sum()) for k in (5, 10, 20, 40)}
    out["all_evidence_covered"] = len(ra)
    out["per_category"] = {"%d/%s" % k: dict(v) for k, v in sorted(per_cat.items())}
    for k, v in sorted(per_cat.items()):
        print(k, dict(v))
    p = config.RUNS_DIR / "graph" / ("diag_%s_%s.json" % (args.source, args.dataset))
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
