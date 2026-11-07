#!/usr/bin/env python
"""R1: the baseline's own Search compute in the offline harness, one request at a time (for the latency gate's
comparison): vector stage alone, and the whole `fitw0+userturn` Search at 32,768 tokens, on the registered BEAM 1M
questions with cold caches. Not the service (no TypeDB, no HTTP): see docs/SERVICE.md for that.

    .venv/bin/python scripts/r1_latency_base.py --n 60
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.r1.arms import BASELINE, ArmExpander  # noqa: E402
from tam.r1.ctx import R1_RUNS, R1Context  # noqa: E402


def pct(xs, p):
    xs = sorted(xs)
    return xs[max(0, min(len(xs) - 1, int(-(-p / 100 * len(xs) // 1)) - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beam_1m")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    ctx = R1Context(a.dataset, max_uncached=0, log=lambda *x: None)
    qs = ctx.questions[::max(1, len(ctx.questions) // a.n)][:a.n]
    vec, full = [], []
    for q in qs:
        t = time.perf_counter()
        ctx.ix.vector_ranked(q["user_id"], q["query"], 100)
        vec.append(time.perf_counter() - t)
        ctx.ix._fused.clear()
        ex = ArmExpander(ctx)
        t = time.perf_counter()
        ex.search(q["user_id"], q["query"], BASELINE, 100, budget=32_768)
        full.append(time.perf_counter() - t)
    st = lambda xs: {"n": len(xs), "p50_s": round(pct(xs, 50), 4), "p99_s": round(pct(xs, 99), 4), "max_s": round(max(xs), 4)}  # noqa: E731
    res = {"dataset": a.dataset, "vector_stage": st(vec), "whole_search_32k": st(full),
           "note": "offline harness, one thread, cold caches, no TypeDB/HTTP"}
    (R1_RUNS / "latency_baseline.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
