#!/usr/bin/env python
"""N3 in TypeDB: load the memory graph, check the TypeQL traversals against the Python reference, time them.

    export TAM_VAR_DIR=$PWD/var/graph TAM_TYPEDB_HTTP=http://127.0.0.1:39529 TAM_TYPEDB_GRPC=127.0.0.1:32529
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/graph_typedb.py load   --dataset beam_100k --source p2      # database graph_beam_100k_p2
    .venv/bin/python scripts/graph_typedb.py parity --dataset beam_100k --source p2 --configs <labels or 'chosen'>
    .venv/bin/python -m server.ctl stop

Parity: for each configuration and question, the expansion list TypeDB's rows give (message ids in order) against
tam/graph/expand.py, and the final items after the same merge and assembly at 8k / 32k / 117,760. Latency: wall
time of each TypeQL request (HTTP, one transaction per query), and of the whole Search (vector + traversal + merge).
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
import random  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from tam import config  # noqa: E402
from tam.graph.db import TIMELINE, VECTOR_TOP, GraphDB, TypeDBExpander  # noqa: E402
from tam.graph.expand import Expander, Params  # noqa: E402
from tam.graph.runner import Context  # noqa: E402
from tam.tier0v2 import BUDGETS  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

OUT = config.RUNS_DIR / "graph" / "typedb"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def qtl(xs, p):
    return round(1000 * float(np.quantile(np.array(xs), p)), 1) if xs else None


def lat(xs) -> dict:
    return {"n": len(xs), "median_ms": qtl(xs, 0.5), "p90_ms": qtl(xs, 0.9), "p99_ms": qtl(xs, 0.99),
            "max_ms": round(1000 * max(xs), 1) if xs else None}


DEFAULT_CONFIGS = [
    Params("memhop", k_mem=10, w=1.0, cap=10),
    Params("memhop", k_mem=20, w=1.0, cap=10),
    Params("nbrhop", seeds="msg", n_seeds=10, hops=1, edges="h", w=1.0, cap=10),
    Params("nbrhop", seeds="msg", n_seeds=10, hops=1, edges="hst", w=1.0, cap=10),
    Params("nbrhop", seeds="mem", k_mem=10, hops=2, edges="hst", w=1.0, cap=10),
    Params("subject", seeds="msg", n_seeds=10, n_subj=1, w=1.0, cap=10),
    Params("subject", seeds="mem", k_mem=20, n_subj=2, as_block=True, cap=20, cap_frac=0.25),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["load", "parity", "taglinks"])
    ap.add_argument("--dataset", default="beam_100k")
    ap.add_argument("--source", default="p2")
    ap.add_argument("--variant", default="pseudo")
    ap.add_argument("--db", default=None)
    ap.add_argument("--configs", default="default", help="'default', or a JSON file of Params dicts")
    ap.add_argument("--limit", type=int, default=0, help="questions (seeded sample); 0 = all")
    ap.add_argument("--name", default=None, help="output file stem (default parity_<db>[_taglinks])")
    ap.add_argument("--tag-links", action="store_true",
                    help="parity: read tag edges (t, IDF >= 3) from materialised tag_link relations")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.db or "graph_%s_%s" % (args.dataset, args.source)
    client = TypeDB()
    gdb = GraphDB(client, name)
    ctx = Context(args.dataset, args.source, args.variant)
    if args.step == "load":
        counts = gdb.load(ctx)
        log("loaded", json.dumps(counts))
        (OUT / ("load_%s.json" % name)).write_text(json.dumps(counts, indent=1))
        return
    if args.step == "taglinks":
        counts = gdb.load_tag_links(ctx, 3.0)
        log("tag links", json.dumps(counts))
        (OUT / ("taglinks_%s.json" % name)).write_text(json.dumps(counts, indent=1))
        return
    ex = Expander(ctx)
    tx = TypeDBExpander(gdb, ex, tag_links=args.tag_links)
    if args.configs == "default":
        configs = DEFAULT_CONFIGS
    else:
        configs = [Params(**d) for d in json.loads(Path(args.configs).read_text())]
    qs = list(ctx.questions)
    if args.limit:
        qs = random.Random(0).sample(qs, min(args.limit, len(qs)))
    report = {"database": name, "questions": len(qs), "configs": {}}
    vec_t = []
    vec_same = 0
    # the vector stage itself (top 200 units), against numpy's order
    for q in qs:
        rows, t = gdb.q(VECTOR_TOP.replace("{n}", "200"), [{"u": q["user_id"], "q": ctx.qvec(q["query"])}])
        vec_t.append(t)
        got = [r["xid"] for r in sorted(rows, key=lambda r: -float(r["sc"]))]
        ref = [m.mid for m, _ in ctx.ix.fused(q["user_id"], q["query"], 0.0, 100)]
        vec_same += int(got == ref)
    report["vector_top200"] = {"identical_order": vec_same, "latency": lat(vec_t)}
    log("vector top 200: %d/%d identical, median %.1f ms" % (vec_same, len(qs), 1000 * statistics.median(vec_t)))
    tl_t = []
    for q in qs:
        rows, t = gdb.q(TIMELINE.replace("{n}", "10"), [{"u": q["user_id"], "q": ctx.qvec(q["query"])}])
        tl_t.append(t)
    report["timeline_one_pipeline"] = {"latency": lat(tl_t)}
    for p in configs:
        L = p.label()
        tx.timings.clear()
        same_x = same_items = same_set = 0
        diffs = []
        search_t = []
        for q in qs:
            uid, query = q["user_id"], q["query"]
            qv = ctx.qvec(query)
            V = ex.ix.fused(uid, query, 0.0, 100)
            ref = ex.expansion(uid, query, V, p)
            t0 = time.perf_counter()
            got = tx.expansion(uid, qv, p)
            search_t.append(time.perf_counter() - t0)
            rx = [[m.mid for m, _ in x] for x in ref]
            gx = [[m.mid for m, _ in x] for x in got]
            if rx == gx:
                same_x += 1
            elif [sorted(x) for x in rx] == [sorted(x) for x in gx]:
                same_set += 1
                diffs.append({"qa_id": q["qa_id"], "kind": "order", "first_diff": next(
                    i for i, (a, b) in enumerate(zip(rx[0], gx[0])) if a != b) if rx[0] != gx[0] else None})
            else:
                diffs.append({"qa_id": q["qa_id"], "ref": rx[0][:12], "typedb": gx[0][:12]})
            ok = True
            for b in BUDGETS:
                a = ex.search(uid, query, p, 100, budget=b)
                g_items = ex.assemble_with(uid, query, p, b, got)   # the same merge and assembly on TypeDB's lists
                ok &= [i.content for i in a] == [i.content for i in g_items]
            same_items += int(ok)
        report["configs"][L] = {"params": p.__dict__, "expansion_identical": same_x,
                                "expansion_same_set_other_order": same_set, "items_identical": same_items,
                                "n": len(qs), "diffs": diffs[:10],
                                "latency_traversal_total": lat(search_t),
                                "latency_by_query": {k: lat(v) for k, v in tx.timings.items()}}
        log("%s: expansion %d/%d identical (+%d same set, other order), items %d/%d, traversal median %.1f ms"
            % (L, same_x, len(qs), same_set, same_items, len(qs), 1000 * statistics.median(search_t)))
    path = OUT / ("%s.json" % (args.name or "parity_%s%s" % (name, "_taglinks" if args.tag_links else "")))
    path.write_text(json.dumps(report, indent=1))
    log("wrote", path)


if __name__ == "__main__":
    main()
