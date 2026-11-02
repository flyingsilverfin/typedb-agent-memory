#!/usr/bin/env python
"""N3: examples of evidence a graph strategy puts inside the reader's budget that A2 fitw0 leaves out (and the
reverse: evidence the displacement pushed out), with the memories that led there.

    .venv/bin/python scripts/graph_examples.py --family memhop --budget 8192 [--n 8]
    -> runs/graph/examples_<family>_<B>.md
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
import re  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from tam import config  # noqa: E402
from tam.graph.expand import Expander, Params  # noqa: E402
from tam.graph.runner import Context  # noqa: E402
from tam.tier0 import base_id  # noqa: E402


def fold_of(uid: str) -> int:
    return int(re.findall(r"(\d+)$", uid)[0]) % 2


def short(s: str, n: int = 220) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + " ..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beam_100k")
    ap.add_argument("--source", default="p2")
    ap.add_argument("--family", required=True)
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    ev_dir = config.RUNS_DIR / "graph" / "eval"
    cf = json.loads((ev_dir / ("crossfit_%s_%s.json" % (args.dataset, args.source))).read_text())
    grid = json.loads((ev_dir / ("grid_%s_%s.json" % (args.dataset, args.source))).read_text())
    ch = cf["report"][args.family][str(args.budget)]["chosen"]
    by_fold = {1: Params(**grid[ch["even"]["label"]]["params"]), 0: Params(**grid[ch["odd"]["label"]]["params"])}
    ctx = Context(args.dataset, args.source)
    ex = Expander(ctx)
    B = args.budget
    gains, losses = [], []
    reasons = Counter()
    for q in ctx.questions:
        uid = q["user_id"]
        p = by_fold[fold_of(uid)]
        ev = {base_id(e) for e in q["evidence"]}
        base = ex.search(uid, q["query"], Params("base"), 100, budget=B)
        got = ex.search(uid, q["query"], p, 100, budget=B)
        bp, gp = ex.prefix_set(base, B), ex.prefix_set(got, B)
        g = ctx.graph(uid)
        V = ctx.ix.fused(uid, q["query"], 0.0, 100)
        vrank = {m.base: r for r, (m, _) in reversed(list(enumerate(V)))}
        sims = ex.mem_sims(uid, q["query"])
        mrank = {int(i): r for r, i in enumerate(np.argsort(-sims, kind="stable"))} if g.n else {}
        msgs = {m.base: m for m in ctx.ix.users[uid][0]}
        for e in sorted((ev & gp) - bp):
            mems = [g.mems[i] for i in g.msg_mems.get(e, [])]
            reasons["cited by a memory" if mems else "not cited (window/neighbour)"] += 1
            gains.append({"q": q, "e": e, "msg": msgs[e], "vrank": vrank.get(e), "p": p.label(),
                          "mems": [(mm.text, mm.subjects, mrank.get(mm.idx), float(sims[mm.idx])) for mm in mems]})
        for e in sorted((ev & bp) - gp):
            losses.append({"q": q, "e": e, "msg": msgs[e], "vrank": vrank.get(e), "p": p.label()})
    L = ["# N3 examples: %s at %s tokens (%s, %s extraction)\n" % (args.family, format(B, ","), args.dataset,
                                                                  args.source),
         "Evidence messages inside the reader's prefix with the graph strategy but not with A2 fitw0: **%d** "
         "(%s); pushed out by the displacement: **%d**. Configurations are cross-fitted (odd users: `%s`; even "
         "users: `%s`).\n" % (len(gains), dict(reasons), len(losses), by_fold[1].label(), by_fold[0].label())]
    by_cat = Counter(x["q"]["category"] for x in gains)
    by_cat_l = Counter(x["q"]["category"] for x in losses)
    L.append("| ability | evidence gained | evidence lost |\n|---|---:|---:|")
    for c in sorted(set(by_cat) | set(by_cat_l)):
        L.append("| %s | %d | %d |" % (c, by_cat[c], by_cat_l[c]))
    L.append("\n## Gained (first %d, one per question)\n" % args.n)
    seen = set()
    k = 0
    for x in gains:
        if x["q"]["qa_id"] in seen:
            continue
        seen.add(x["q"]["qa_id"])
        k += 1
        if k > args.n:
            break
        L.append("**%s** (%s): \"%s\"\n" % (x["q"]["qa_id"], x["q"]["category"], short(x["q"]["query"], 300)))
        L.append("* evidence `%s` (vector rank %s): %s" % (x["e"], x["vrank"], short(x["msg"].content)))
        for t, s, r, sc in x["mems"][:3]:
            L.append("* via memory (cosine rank %s, %.3f; subjects %s): \"%s\"" % (r, sc, s or "-", short(t, 200)))
        L.append("")
    L.append("\n## Lost (first %d)\n" % args.n)
    for x in losses[:args.n]:
        L.append("* **%s** (%s): evidence `%s` (vector rank %s) pushed out: %s" % (
            x["q"]["qa_id"], x["q"]["category"], x["e"], x["vrank"], short(x["msg"].content, 160)))
    out = config.RUNS_DIR / "graph" / ("examples_%s_%s_%s_%d.md" % (args.dataset, args.source, args.family, B))
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))
    print("wrote", out)
    ctx.close()


if __name__ == "__main__":
    main()
