#!/usr/bin/env python
"""N3: write a graph strategy's items for Tier 1 (the format of compare_arms.py --dump-items), every question of the
dataset (abstention included), cross-fitted: a user's items come from the configuration chosen on the OTHER half
of the users (runs/graph/eval/crossfit_<ds>_<src>.json), so the Tier 1 check stays out of sample.

    .venv/bin/python scripts/graph_items.py --dataset beam_100k --source p2 --family memhop --budgets 8192
    -> runs/graph/items/<arm>@<B>_<dataset>.jsonl   (arm = N3<family>)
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
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.graph.expand import Expander, Params  # noqa: E402
from tam.graph.runner import Context  # noqa: E402
from tam.tier0v2 import assert_isolated  # noqa: E402


def fold_of(uid: str) -> int:
    return int(re.findall(r"(\d+)$", uid)[0]) % 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beam_100k")
    ap.add_argument("--source", default="p2")
    ap.add_argument("--family", required=True)
    ap.add_argument("--budgets", default="8192")
    ap.add_argument("--crossfit", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=config.RUNS_DIR / "graph" / "items")
    args = ap.parse_args()
    cf_path = args.crossfit or config.RUNS_DIR / "graph" / "eval" / ("crossfit_%s_%s.json" % (args.dataset, args.source))
    cf = json.loads(cf_path.read_text())
    grid = json.loads((cf_path.parent / ("grid_%s_%s.json" % (args.dataset, args.source))).read_text())
    ctx = Context(args.dataset, args.source, all_questions=True)
    ex = Expander(ctx)
    args.out.mkdir(parents=True, exist_ok=True)
    arm = "N3" + args.family
    chosen_all = {}
    for b in [int(x) for x in args.budgets.split(",")]:
        ch = cf["report"][args.family][str(b)]["chosen"]
        # odd users get the configuration chosen on the even users, and the reverse
        by_fold = {1: Params(**grid[ch["even"]["label"]]["params"]), 0: Params(**grid[ch["odd"]["label"]]["params"])}
        chosen_all[b] = {"odd_users": by_fold[1].label(), "even_users": by_fold[0].label()}
        path = args.out / ("%s@%d_%s.jsonl" % (arm, b, args.dataset))
        with open(path, "w") as f:
            for q in ctx.questions:
                p = by_fold[fold_of(q["user_id"])]
                items = ex.search(q["user_id"], q["query"], p, 100, budget=b)
                assert_isolated(items, q["user_id"], ctx.data.owner)
                f.write(json.dumps({"qa_id": q["qa_id"], "items": [
                    {"content": it.content, "message_ids": sorted(it.message_ids), "score": it.score}
                    for it in items]}, ensure_ascii=False) + "\n")
        print("wrote", path, chosen_all[b])
    (args.out / ("%s_%s.chosen.json" % (arm, args.dataset))).write_text(json.dumps(chosen_all, indent=1))
    ctx.close()


if __name__ == "__main__":
    main()
