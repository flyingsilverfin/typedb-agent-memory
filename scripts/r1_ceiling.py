#!/usr/bin/env python
"""R1 exploratory (added after the freeze): the share of labelled evidence inside the vector top-100 and top-200
candidates, all questions with evidence. Writes runs/r1/candidate_ceiling.json. Metrics only.

    .venv/bin/python scripts/r1_ceiling.py
"""
import json
import os
import statistics
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.r1.ctx import R1_RUNS, R1Context  # noqa: E402
from tam.tier0 import base_id  # noqa: E402

out = {}
for ds in ("beam_1m", "beam_100k"):
    ctx = R1Context(ds, max_uncached=0, log=lambda *a: None)
    r100, r200 = [], []
    for q in ctx.questions:
        ev = {base_id(e) for e in q["evidence"]}
        V = ctx.ix.fused(q["user_id"], q["query"], 0.0, 100)
        r100.append(len({m.base for m, _ in V[:100]} & ev) / len(ev))
        r200.append(len({m.base for m, _ in V[:200]} & ev) / len(ev))
    out[ds] = {"n": len(r100), "evidence_in_vector_top100": round(100 * statistics.fmean(r100), 2),
               "evidence_in_vector_top200": round(100 * statistics.fmean(r200), 2)}
(R1_RUNS / "candidate_ceiling.json").write_text(json.dumps(out, indent=1))
print(out)
