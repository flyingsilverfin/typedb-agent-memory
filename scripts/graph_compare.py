#!/usr/bin/env python
"""N3: paired out-of-sample comparisons between strategy families (not only against A2 fitw0), from
runs/graph/eval/oos_<ds>_<src>.json (written by graph_eval.py report).

    .venv/bin/python scripts/graph_compare.py --tag beam_100k_p2 --pairs ut_memhop:userturn,memhop:userturn
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.tier0v2 import paired_diff  # noqa: E402


def cluster_ci(A: list, B: list, key: str, user_of: dict, n_boot: int = 10_000, seed: int = 0) -> tuple:
    """Paired difference with a user-cluster bootstrap: resample users (with replacement), mean of the per-question
    differences over the resampled users' questions. Questions of one user correlate; this interval is honest
    about the 20 BEAM users where the question bootstrap is optimistic."""
    import numpy as np
    bb = {r["qa_id"]: r[key] for r in B}
    by: dict = defaultdict(list)
    for r in A:
        by[user_of[r["qa_id"]]].append(r[key] - bb[r["qa_id"]])
    users = sorted(by)
    sums = np.array([sum(by[u]) for u in users])
    cnts = np.array([len(by[u]) for u in users])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(users), size=(n_boot, len(users)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return round(100 * float(sums.sum() / cnts.sum()), 2), round(100 * float(lo), 2), round(100 * float(hi), 2)


def rows(block: dict, keys: list) -> list:
    return [dict(zip(keys, v), qa_id=q) for q, v in sorted(block.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="beam_100k_p2")
    ap.add_argument("--pairs", required=True, help="a:b,... (family names; 'base' is A2 fitw0)")
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()
    d = json.loads((config.RUNS_DIR / "graph" / "eval" / ("oos_%s.json" % args.tag)).read_text())
    keys = d["keys"]
    ds = args.dataset or args.tag.rsplit("_", 1)[0]
    qs = {json.loads(l)["qa_id"]: json.loads(l) for l in open(config.DATA_DIR / "prepared" / ds / "questions.jsonl")}
    out = {}
    for pair in args.pairs.split(","):
        a, b = pair.split(":")
        res = {}
        for bud in ("8192", "32768", "117760"):
            ra = d["base"] if a == "base" else d["oos"][a][bud]
            rb = d["base"] if b == "base" else d["oos"][b][bud]
            A, Bv = rows(ra, keys), rows(rb, keys)
            k = "budget" + bud
            res[bud] = {"all": paired_diff(A, Bv, k)}
            user_of = {q: qs[q]["user_id"] for q in qs}
            res[bud]["all_user_cluster"] = cluster_ci(A, Bv, k, user_of)
            cats = defaultdict(list)
            for r in A:
                cats[qs[r["qa_id"]]["category"]].append(r["qa_id"])
            bya = {r["qa_id"]: r for r in A}
            byb = {r["qa_id"]: r for r in Bv}
            res[bud]["by"] = {c: paired_diff([bya[i] for i in ids], [byb[i] for i in ids], k)
                              for c, ids in sorted(cats.items())}
            x = res[bud]["all"]
            c = res[bud]["all_user_cluster"]
            print("%s vs %s @%s: %+.1f [%+.1f, %+.1f] (%.1f vs %.1f); user-cluster CI [%+.1f, %+.1f]"
                  % (a, b, bud, x["diff"], x["lo"], x["hi"], x["a"], x["b"], c[1], c[2]))
        out[pair] = res
    p = config.RUNS_DIR / "graph" / "eval" / ("pairs_%s.json" % args.tag)
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(out)
    p.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
