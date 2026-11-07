#!/usr/bin/env python
"""R1: score the baseline and the R1 arms (Tier 0 v2, budgets 8,192 and 32,768) and write per-question rows.

    .venv/bin/python scripts/r1_run.py --dataset beam_1m --arms base,ut,a1,a2,a3 --workers 4
    .venv/bin/python scripts/r1_run.py --dataset beam_1m --arms c,cs --subset            # needs the cross-encoder scores
    .venv/bin/python scripts/r1_run.py --dataset beam_1m --arms combo:a1                  # C + the passing A arm

Every configuration of every arm writes runs/r1/rows/<dataset>/<label>.json (finished files are reused). Rows hold
metrics only (budget recall, all-evidence, tokens read, items read per question). Cross-fitting, bootstrap intervals and
verdicts are in scripts/r1_report.py. Nothing here embeds anything: the context refuses to (R1Context, max_uncached 0).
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

from tam.r1.arms import (BASELINE, FITW0, ArmExpander, CERerank, CEScores, CESession, ClusterFusion,  # noqa: E402
                         ClusterTree, Compose, SegArm, Segmenter, SessionLayout, SessionPrior)
from tam.r1.ctx import R1_RUNS, R1Context  # noqa: E402
from tam.r1.grids import configs, is_ce  # noqa: E402
from tam.tier0v2 import FRAMING_TOKENS, assert_isolated, score_items  # noqa: E402

BUDGETS = (8_192, 32_768)
ROW_KEYS = ("budget8192", "budget32768", "budget8192_all", "budget32768_all", "read8192", "read32768",
            "nitems8192", "nitems32768")

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Shared:
    """Objects shared (by fork) between configurations."""

    def __init__(self, ctx, ce: CEScores | None):
        self.ctx, self.ce = ctx, ce
        self.layout = SessionLayout(ctx)
        self.seg = Segmenter(ctx)
        self.tree = ClusterTree(ctx)
        self.srank: dict = {}

    def expander(self, spec: dict) -> tuple[ArmExpander, object]:
        a = spec["arm"]
        ctx = self.ctx
        if a == "combo":
            inner = spec["inner"]
            ex, params = self._build(inner, with_ce=True)
            return ex, params
        return self._build(spec, with_ce=False)

    def _build(self, spec: dict, with_ce: bool):
        ctx, a = self.ctx, spec["arm"]
        steps = []
        if with_ce:
            steps.append(CERerank(self.ce))
        a2 = None
        params = BASELINE
        if a == "base":
            params = FITW0
        elif a == "ut":
            pass
        elif a == "a1":
            steps.append(SessionPrior(ctx, self.layout, spec["lam"], self.srank))
        elif a == "a2":
            a2 = SegArm(ctx.ix, self.seg, spec["tau"], spec["rmax"], tok=ctx.tok)
        elif a == "a3":
            steps.append(ClusterFusion(self.tree, spec["size"], spec["ntop"], spec["w"]))
        elif a == "c":
            steps = [CERerank(self.ce)]
        elif a == "c0":
            steps = [CERerank(self.ce)]
            params = FITW0
        elif a == "cs":
            steps = [CESession(self.ce, spec["lam"])]
        else:
            raise ValueError(a)
        tr = None if not steps else (steps[0] if len(steps) == 1 else Compose(*steps))
        return ArmExpander(ctx, tr, a2), params


def run_config(shared: Shared, spec: dict, qs: list[dict]) -> dict:
    ctx = shared.ctx
    ex, params = shared.expander(spec)
    rows = {}
    for q in qs:
        uid = q["user_id"]
        per = {b: ex.search(uid, q["query"], params, 100, budget=b) for b in BUDGETS}
        for lst in per.values():
            assert_isolated(lst, uid, ctx.data.owner)
            assert len(lst) <= 100
        r = score_items(q, per[BUDGETS[-1]], budgets=BUDGETS, framing=FRAMING_TOKENS, tok=ctx.tok, budget_items=per)
        rows[q["qa_id"]] = [r[k] for k in ROW_KEYS]
    return rows


_G: dict = {}


def _work(item):
    spec, qids = item
    qs = [q for q in _G["ctx"].questions if qids is None or q["qa_id"] in qids]
    t = time.time()
    rows = run_config(_G["shared"], spec, qs)
    return spec["label"], rows, time.time() - t


def load_ce(dataset: str, ctx) -> CEScores:
    by_qa = {q["qa_id"]: q for q in ctx.questions}
    table = {}
    files = sorted((R1_RUNS / "ce").glob("%s.scores*.jsonl" % dataset))
    if not files:
        raise SystemExit("no cross-encoder scores for %s in %s" % (dataset, R1_RUNS / "ce"))
    for path in files:
        for line in open(path):
            d = json.loads(line)
            q = by_qa[d["qa_id"]]
            table[(q["user_id"], q["query"])] = dict(zip(d["mids"], d["scores"]))
    return CEScores(table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--arms", required=True, help="comma list of base,ut,a1,a2,a3,c,c0,cs,combo:<a>")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subset", action="store_true", help="cross-encoder arms: only the registered subsample")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N questions only; rows are not saved")
    ap.add_argument("--out", default=str(R1_RUNS / "rows"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ds = args.dataset
    ctx = R1Context(ds, max_uncached=0, log=log)
    arms = args.arms.split(",")
    need_ce = any(is_ce(a) for a in arms)
    ce = load_ce(ds, ctx) if need_ce else None
    if need_ce:
        sub = json.load(open(R1_RUNS / "subsample.json"))["datasets"][ds]
        qids_ce = set(sub)
        have = {k for k in ce.table}
        missing = [q["qa_id"] for q in ctx.questions if q["qa_id"] in qids_ce and (q["user_id"], q["query"]) not in have]
        if missing:
            raise SystemExit("cross-encoder scores missing for %d registered questions (first %s)" % (len(missing),
                                                                                                      missing[:3]))
    shared = Shared(ctx, ce)
    _G["ctx"], _G["shared"] = ctx, shared
    out_dir = Path(args.out) / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.limit:
        meta = {q["qa_id"]: {"user_id": q["user_id"], "category": q["category"], "n_evidence": len(q["evidence"])}
                for q in ctx.questions}
        (out_dir / "_meta.json").write_text(json.dumps({"dataset": ds, "row_keys": list(ROW_KEYS), "questions": meta,
                                                        "uncached_embeddings": ctx.uncached}))
    todo = []
    for arm in arms:
        ce_arm = is_ce(arm)
        qids = set(json.load(open(R1_RUNS / "subsample.json"))["datasets"][ds]) if (ce_arm and args.subset) else None
        if ce_arm and not args.subset:
            raise SystemExit("cross-encoder arms are scored on the registered subsample only: pass --subset")
        for spec in configs(arm):
            path = out_dir / ("%s.json" % spec["label"])
            if path.exists() and not args.force and not args.limit:
                log("  reuse", path.name)
                continue
            todo.append((spec, qids))
    if args.limit:
        ctx.questions = ctx.questions[:args.limit]
    if not todo:
        return
    # precompute the query-independent structures once, before forking
    if any(s["arm"] == "a3" or (s["arm"] == "combo" and s["inner"]["arm"] == "a3") for s, _ in todo):
        t = time.time()
        for uid in ctx.data.by_user:
            shared.tree.dendrogram(uid)
        log("  dendrograms for %d users: %.0f s" % (len(ctx.data.by_user), time.time() - t))
    if any(s["arm"] == "a2" or (s["arm"] == "combo" and s["inner"]["arm"] == "a2") for s, _ in todo):
        t = time.time()
        for uid, ss in ctx.data.sessions.items():
            for sid in ss:
                shared.seg.depth(uid, sid)
        log("  segment depth scores: %.0f s" % (time.time() - t))
    log("%s: %d configurations on %d workers" % (ds, len(todo), args.workers))
    t0 = time.time()
    if args.workers > 1 and len(todo) > 1:
        with mp.get_context("fork").Pool(min(args.workers, len(todo))) as pool:
            results = pool.imap_unordered(_work, todo)
            for label, rows, dt in results:
                _save(out_dir, label, rows, ds, args)
                log("  %s: %d rows, %.0f s (elapsed %.0f s)" % (label, len(rows), dt, time.time() - t0))
    else:
        for item in todo:
            label, rows, dt = _work(item)
            _save(out_dir, label, rows, ds, args)
            log("  %s: %d rows, %.0f s" % (label, len(rows), dt))


def _save(out_dir: Path, label: str, rows: dict, ds: str, args) -> None:
    if args.limit:
        log("   [smoke test, rows not saved, no metric printed] %s: %d questions ran" % (label, len(rows)))
        return
    (out_dir / ("%s.json" % label)).write_text(json.dumps({"label": label, "dataset": ds, "rows": rows}))


if __name__ == "__main__":
    main()
