#!/usr/bin/env python
"""N3 ceiling: what would a PERFECT graph traversal add? The expansion list is the question's own evidence messages
that some memory cites (labels used: an oracle, not a method), merged exactly like the strategies (RRF weight 2,
displacement cap c). Also the same oracle over every evidence message (cited or not), which bounds any expansion.

    .venv/bin/python scripts/graph_ceiling.py --source p2   -> runs/graph/ceiling_<ds>_<src>.json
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
import statistics  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.graph.expand import Expander, Params  # noqa: E402
from tam.graph.runner import Context  # noqa: E402
from tam.tier0 import base_id  # noqa: E402
from tam.tier0v2 import BUDGETS, FRAMING_TOKENS, score_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beam_100k")
    ap.add_argument("--source", default="p2")
    args = ap.parse_args()
    ctx = Context(args.dataset, args.source)
    ex = Expander(ctx)
    out = {}
    for kind in ("cited", "all"):
        for cap in (3, 10, 20):
            p = Params("memhop", w=2.0, cap=cap)
            rows = []
            cat = defaultdict(list)
            for q in ctx.questions:
                uid = q["user_id"]
                g = ctx.graph(uid)
                P = ex.parts(uid)
                ev = [base_id(e) for e in q["evidence"]]
                X = [(m, 1.0) for b in ev if (kind == "all" or b in g.msg_mems) for m in P.get(b, [])]
                per = {b: ex.assemble_with(uid, q["query"], p, b, [X]) for b in BUDGETS}
                r = score_items(q, per[BUDGETS[-1]], budgets=BUDGETS, framing=FRAMING_TOKENS, tok=ctx.tok,
                                budget_items=per)
                rows.append(r)
                cat[q["category"]].append(r)
            key = "%s_cap%d" % (kind, cap)
            out[key] = {"all": {b: round(100 * statistics.fmean(r["budget%d" % b] for r in rows), 1) for b in BUDGETS},
                        "by_category": {c: round(100 * statistics.fmean(r["budget8192"] for r in rs), 1)
                                        for c, rs in sorted(cat.items())}}
            print(key, out[key]["all"], flush=True)
    base = [score_items(q, ex.search(q["user_id"], q["query"], Params("base"), 100), budgets=BUDGETS,
                        framing=FRAMING_TOKENS, tok=ctx.tok,
                        budget_items={b: ex.search(q["user_id"], q["query"], Params("base"), 100, budget=b)
                                      for b in BUDGETS}) for q in ctx.questions]
    out["base"] = {b: round(100 * statistics.fmean(r["budget%d" % b] for r in base), 1) for b in BUDGETS}
    print("base", out["base"])
    path = config.RUNS_DIR / "graph" / ("ceiling_%s_%s.json" % (args.dataset, args.source))
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)
    ctx.close()


if __name__ == "__main__":
    main()
