#!/usr/bin/env python
"""R1: dump the top-100 vector candidates of every question for the cross-encoder (local file, never sent anywhere).

    .venv/bin/python scripts/r1_candidates.py --dataset beam_1m          # writes var/r1/cand/<dataset>.jsonl

The candidates are the first 100 entries of the `fitw0` vector ranking (exact cosine over the user's messages) in
rank order: the same list arm C reranks. One line per question: qa_id, user_id, query, message ids, message texts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.r1.ctx import R1_VAR, R1Context  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    ctx = R1Context(args.dataset, max_uncached=0, log=lambda *a: print(*a, file=sys.stderr, flush=True))
    out = R1_VAR / "cand" / ("%s.jsonl" % args.dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with open(out, "w") as f:
        for q in ctx.questions:
            V = ctx.ix.fused(q["user_id"], q["query"], 0.0, 100)[:100]
            f.write(json.dumps({"qa_id": q["qa_id"], "user_id": q["user_id"], "query": q["query"],
                                "mids": [m.mid for m, _ in V], "texts": [m.content for m, _ in V]}) + "\n")
    print("wrote %s: %d questions, %.0f s" % (out, len(ctx.questions), time.time() - t), file=sys.stderr)


if __name__ == "__main__":
    main()
