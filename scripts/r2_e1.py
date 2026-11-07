#!/usr/bin/env python
"""R2 diagnostic (BEAM 100K only, no verdict): E1's extracted memories (runs/e1/v5_final_all) as extra keys that point to
their evidence messages, fused with the candidate list and the user-turn list by RRF (docs/R2.md). Runs only if every
memory text is in the embedding cache (nothing is embedded); otherwise it records the number of missing texts and stops.

    .venv/bin/python scripts/r2_e1.py [--limit N]      # rows -> runs/r2/rows/beam_100k/e1_km*_we*.json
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
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tam import config  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.r2 import grids  # noqa: E402
from tam.r2.arms import MemKeys, Shared  # noqa: E402
from tam.r2.ctx import R2_RUNS, R2Context  # noqa: E402

DS = "beam_100k"
STORES = config.RUNS_DIR / "e1" / "v5_final_all"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N questions only; nothing is saved")
    args = ap.parse_args()
    import r2_run   # the runner's run_config and row keys
    ctx = R2Context(DS, bm25_depth=0, log=log)
    from tam.models import Embedder
    emb = GuardedEmbedder(Embedder(), 0)
    stores = {}
    for uid in ctx.data.by_user:
        p = STORES / (uid.replace(":", "_")) / "store.json"
        if not p.exists():
            raise SystemExit("no E1 store for %s" % uid)
        d = json.loads(p.read_text())
        stores[uid] = ([m["text"] for m in d["memories"]], [list(dict.fromkeys(m["evidence"])) for m in d["memories"]])
    texts = [t for ts, _ in stores.values() for t in ts]
    miss = emb.missing(texts)
    log("E1 memories: %d texts, %d not in the cache" % (len(texts), miss))
    if miss:
        if not args.limit:
            (R2_RUNS / "e1_diagnostic_skipped.json").write_text(json.dumps(
                {"memory_texts": len(texts), "not_in_cache": miss,
                 "note": "the diagnostic needs the memory texts' cached vectors; nothing is embedded"}, indent=1))
        return
    mem = {}
    for uid, (ts, ev) in stores.items():
        X = emb.embed(ts) if ts else np.zeros((0, 1), dtype=np.float32)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12) if len(X) else X
        mem[uid] = (X.astype(np.float32), ev)
    shared = Shared(ctx, memkeys={km: MemKeys(ctx, mem, km) for km in grids.E1_KM})
    out_dir = R2_RUNS / "rows" / DS
    if args.limit:
        ctx.questions = ctx.questions[:args.limit]
    for spec in grids.configs("e1"):
        path = out_dir / ("%s.json" % spec["label"])
        if path.exists() and not args.limit:
            log("  reuse", path.name)
            continue
        t = time.time()
        rows = r2_run.run_config(shared, spec, ctx.questions)
        if args.limit:
            log("   [smoke test, nothing saved, no metric printed] %s: %d questions ran" % (spec["label"], len(rows)))
            continue
        path.write_text(json.dumps({"label": spec["label"], "dataset": DS, "rows": rows}))
        log("  %s: %d rows, %.0f s" % (spec["label"], len(rows), time.time() - t))


if __name__ == "__main__":
    main()
