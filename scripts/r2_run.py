#!/usr/bin/env python
"""R2: score `T0` and the R2 arms (Tier 0 v2, budgets 8,192 and 32,768) and write per-question rows.

    .venv/bin/python scripts/r2_run.py --dataset beam_1m --stage 1 --workers 3      # T0, t0w1, P, P-pack, descriptive pools, H
    .venv/bin/python scripts/r2_run.py --dataset beam_1m --stage 2 --workers 3      # P+H (family chosen from stage 1 rows)
    .venv/bin/python scripts/r2_run.py --dataset beam_1m --stage 3 --workers 3      # A2-confirm (post hoc) on the best arm

Every configuration writes runs/r2/rows/<dataset>/<label>.json (finished files are reused). Rows hold metrics only.
Cross-fitting, intervals and verdicts are in scripts/r2_report.py. Nothing here embeds anything (R1Context refuses to) and
no chat model is called.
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
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.r2 import choose, grids  # noqa: E402
from tam.r2.arms import Shared  # noqa: E402
from tam.r2.ctx import R2_RUNS, R2Context  # noqa: E402
from tam.tier0v2 import FRAMING_TOKENS, assert_isolated, score_items  # noqa: E402

BUDGETS = (8_192, 32_768)
ROW_KEYS = ("budget8192", "budget32768", "budget8192_all", "budget32768_all", "read8192", "read32768",
            "nitems8192", "nitems32768")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def run_config(shared: Shared, spec: dict, qs: list[dict]) -> dict:
    ctx = shared.ctx
    ex = shared.expander(spec)
    rows = {}
    for q in qs:
        uid = q["user_id"]
        per = {b: ex.search(uid, q["query"], shared.params(spec, b), 100, budget=b) for b in BUDGETS}
        for lst in per.values():
            assert_isolated(lst, uid, ctx.data.owner)
            assert len(lst) <= 100
        r = score_items(q, per[BUDGETS[-1]], budgets=BUDGETS, framing=FRAMING_TOKENS, tok=ctx.tok, budget_items=per)
        rows[q["qa_id"]] = [r[k] for k in ROW_KEYS]
    return rows


_G: dict = {}


def _work(spec):
    t = time.time()
    rows = run_config(_G["shared"], spec, _G["ctx"].questions)
    return spec["label"], rows, time.time() - t


def stage_specs(stage: int, ds: str, args) -> list[dict]:
    if stage == 1:
        return (grids.configs("t0") + grids.configs("t0w1") + grids.configs("p") + grids.configs("pk")
                + grids.configs("desc") + grids.configs("h"))
    if stage == 2:
        fam = args.family or choose.family(Path(args.out))
        log("  P+H family: %s (%s)" % (fam, grids.FAMILIES[fam]))
        if not args.limit:
            gp, gk = choose.family_gains(Path(args.out))
            R2_RUNS.mkdir(parents=True, exist_ok=True)
            (R2_RUNS / "stage2_choice.json").write_text(json.dumps(
                {"family": fam, "P_gain_beam_1m_32k": gp, "P-pack_gain_beam_1m_32k": gk}, indent=1))
        return grids.configs("ph", fam)
    if stage == 3:
        fam = args.family or choose.family(Path(args.out))
        arm = args.arm if args.arm else choose.best_arm(fam, Path(args.out))
        if args.arm == "T0":
            arm = None
        specs = []
        choice = {"family": fam, "arm": arm or "T0", "pipelines": {}}
        for fold in (0, 1):
            pipe = choose.pipeline(arm, fam, ds, fold, Path(args.out))
            choice["pipelines"][str(fold)] = pipe["label"]
            specs += grids.a2_specs(fold, pipe)
        log("  A2-confirm on %s (family %s): pipelines %s" % (arm or "T0", fam, choice["pipelines"]))
        if not args.limit:
            p = R2_RUNS / ("stage3_choice_%s.json" % ds)
            p.write_text(json.dumps(choice, indent=1))
        return specs
    raise SystemExit("stage must be 1, 2 or 3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--family", default="", help="stage 2/3: p or k, instead of the registered choice")
    ap.add_argument("--arm", default="", help="stage 3: P, P-pack, H, P+H or T0, instead of the registered choice")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N questions only; rows are not saved")
    ap.add_argument("--out", default=str(R2_RUNS / "rows"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ds = args.dataset
    out_dir = Path(args.out) / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = stage_specs(args.stage, ds, args)
    todo = []
    for spec in specs:
        path = out_dir / ("%s.json" % spec["label"])
        if path.exists() and not args.force and not args.limit:
            log("  reuse", path.name)
            continue
        todo.append(spec)
    if not todo and not args.limit:
        return
    need_bm25 = any(s.get("wb", 0) > 0 for s in todo)
    ctx = R2Context(ds, bm25_depth=grids.BM25_DEPTH if need_bm25 else 0, log=log)
    if args.limit:
        ctx.questions = ctx.questions[:args.limit]
    elif args.stage == 1:
        meta = {q["qa_id"]: {"user_id": q["user_id"], "category": q["category"], "n_evidence": len(q["evidence"])}
                for q in ctx.questions}
        (out_dir / "_meta.json").write_text(json.dumps({"dataset": ds, "row_keys": list(ROW_KEYS), "questions": meta,
                                                        "uncached_embeddings": ctx.uncached}))
    shared = Shared(ctx)
    _G["ctx"], _G["shared"] = ctx, shared
    if any(s["arm"] == "a2c" for s in todo):
        t = time.time()
        for uid, ss in ctx.data.sessions.items():
            for sid in ss:
                shared.seg.depth(uid, sid)
        log("  segment depth scores: %.0f s" % (time.time() - t))
    log("%s: stage %d, %d configurations on %d workers" % (ds, args.stage, len(todo), args.workers))
    t0 = time.time()
    if args.workers > 1 and len(todo) > 1:
        with mp.get_context("fork").Pool(min(args.workers, len(todo))) as pool:
            for label, rows, dt in pool.imap_unordered(_work, todo):
                _save(out_dir, label, rows, ds, args)
                log("  %s: %d rows, %.0f s (elapsed %.0f s)" % (label, len(rows), dt, time.time() - t0))
    else:
        for spec in todo:
            label, rows, dt = _work(spec)
            _save(out_dir, label, rows, ds, args)
            log("  %s: %d rows, %.0f s" % (label, len(rows), dt))


def _save(out_dir: Path, label: str, rows: dict, ds: str, args) -> None:
    if args.limit:
        log("   [smoke test, rows not saved, no metric printed] %s: %d questions ran" % (label, len(rows)))
        return
    (out_dir / ("%s.json" % label)).write_text(json.dumps({"label": label, "dataset": ds, "rows": rows}))


if __name__ == "__main__":
    main()
