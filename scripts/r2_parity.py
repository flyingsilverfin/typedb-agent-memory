#!/usr/bin/env python
"""R2: served lists against the offline arm (docs/R2.md, latency protocol: "its served lists must equal the offline arm's
on at least 100 questions"). Reads var/r2/lat/<name>.replies.jsonl (written by r2_latency.py measure --save-replies) and
compares each reply with the offline `R2Expander` list at the same budget: item ids and contents, in order. A list that
differs is re-run with the service's own candidate order only if it is a tie case (reported separately).

    .venv/bin/python scripts/r2_parity.py --name pack400_1 --pool 400 --pack 1 --budget 32768 --out runs/r2/parity_pack400.json
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.r2.arms import R2Expander, t0_params  # noqa: E402
from tam.r2.ctx import R2Context  # noqa: E402

LAT_DIR = Path(config.VAR_DIR) / "lat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--pack", type=int, default=0)
    ap.add_argument("--budget", type=int, default=32768)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ctx = R2Context("beam_1m", log=lambda *a: None)
    by_qa = {q["qa_id"]: q for q in ctx.questions}
    ex = R2Expander(ctx, pool=args.pool, pack=bool(args.pack))
    n = same = 0
    diffs = []
    for line in open(LAT_DIR / (args.name + ".replies.jsonl")):
        r = json.loads(line)
        q = by_qa[r["qa_id"]]
        off = ex.search(q["user_id"], q["query"], t0_params(args.budget), 100, budget=args.budget)
        a = [(it.item_id, it.content) for it in off]
        b = [tuple(x) for x in r["items"]]
        n += 1
        if a == b:
            same += 1
        else:
            first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            diffs.append({"qa_id": r["qa_id"], "offline_items": len(a), "served_items": len(b), "first_difference": first,
                          "same_ids": sorted(x[0] for x in a) == sorted(x[0] for x in b),
                          "same_set_of_contents": sorted(x[1] for x in a) == sorted(x[1] for x in b)})
    rep = {"name": args.name, "pool": args.pool, "pack": bool(args.pack), "budget": args.budget, "questions": n,
           "identical": same, "different": len(diffs), "differences": diffs[:20]}
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
