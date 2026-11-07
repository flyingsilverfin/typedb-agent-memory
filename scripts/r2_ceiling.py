#!/usr/bin/env python
"""R2 descriptive: the candidate-pool ceiling curve. For each dataset, the share of labelled evidence (evidence ids,
per-question mean, all questions with evidence) inside the dense top n for n in 50..1000, inside each hybrid (H)
configuration's fused top n for n in 100..500, and inside the union of the dense top 200 and the BM25 top 200 (the
service's fusion at weight 1.0). Next to it `T0`'s recall (rows from runs/r2/rows when present). Metrics only.

    .venv/bin/python scripts/r2_ceiling.py [--datasets beam_1m,beam_100k,...]   # -> runs/r2/candidate_ceiling.json
"""
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.r2 import choose, grids  # noqa: E402
from tam.r2.arms import hybrid_fuse  # noqa: E402
from tam.r2.ctx import R2_RUNS, R2Context  # noqa: E402
from tam.tier0 import base_id  # noqa: E402

DENSE_N = (50, 100, 200, 300, 400, 500, 1000)
HYB_N = (100, 200, 300, 500)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def main():
    names = grids.DATASETS
    if "--datasets" in sys.argv:
        names = sys.argv[sys.argv.index("--datasets") + 1].split(",")
    path = R2_RUNS / "candidate_ceiling.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for ds in names:
        ctx = R2Context(ds, bm25_depth=grids.BM25_DEPTH, log=log)
        dense = defaultdict(list)
        hyb = defaultdict(lambda: defaultdict(list))
        union, union_size = [], []
        by_cat = defaultdict(lambda: defaultdict(list))
        for q in ctx.questions:
            uid = q["user_id"]
            ev = {base_id(e) for e in q["evidence"]}
            vec = ctx.ix.vector_ranked(uid, q["query"], 100, n=max(DENSE_N))
            by_mid = ctx.ix.users[uid][2]
            bm = [by_mid[mid] for mid, _ in ctx.bm25.get((uid, q["query"]), [])]
            for n in DENSE_N:
                dense[n].append(len({m.base for m, _ in vec[:n]} & ev) / len(ev))
            for sc in grids.H_SCOPES:
                for wb in grids.H_WB:
                    for n in HYB_N:
                        V = hybrid_fuse([m for m, _ in vec[:n]], bm[:n], wb, n, sc)
                        hyb[grids.h_label(wb, sc)][n].append(len({m.base for m, _ in V} & ev) / len(ev))
            u = {m.base for m, _ in vec[:200]} | {m.base for m in bm[:200]}
            union.append(len(u & ev) / len(ev))
            union_size.append(len({m.mid for m, _ in vec[:200]} | {m.mid for m in bm[:200]}))
            by_cat[q["category"]][200].append(len({m.base for m, _ in vec[:200]} & ev) / len(ev))
            by_cat[q["category"]][100].append(len({m.base for m, _ in vec[:100]} & ev) / len(ev))
        e = {"n_questions": len(ctx.questions),
             "dense": {str(n): round(100 * statistics.fmean(v), 2) for n, v in dense.items()},
             "hybrid": {lab: {str(n): round(100 * statistics.fmean(v), 2) for n, v in d.items()} for lab, d in hyb.items()},
             "union_dense200_bm25_200": round(100 * statistics.fmean(union), 2),
             "union_size_median": statistics.median(union_size),
             "dense_by_category": {str(c): {"top100": round(100 * statistics.fmean(d[100]), 2),
                                            "top200": round(100 * statistics.fmean(d[200]), 2), "n": len(d[200])}
                                   for c, d in sorted(by_cat.items(), key=lambda x: str(x[0]))}}
        if (R2_RUNS / "rows" / ds / "_meta.json").exists():
            meta, rows = choose.load(ds)
            qids = sorted(meta)
            if "t0" in rows and all(q in rows["t0"] for q in qids):
                e["t0_recall"] = {str(B): round(100 * statistics.fmean(rows["t0"][q]["budget%d" % B] for q in qids), 2)
                                  for B in (8192, 32768)}
        out[ds] = e
        path.write_text(json.dumps(out, indent=1))
        log("  %s done" % ds)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
