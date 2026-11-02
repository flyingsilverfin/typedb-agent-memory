#!/usr/bin/env python
"""N3: Tier 0 v2 evidence recall of graph-expansion strategies against A2 fitw0, with parameters chosen on one half
of the users and reported on the other (two-fold cross-fitting: odd -> even, even -> odd).

    .venv/bin/python scripts/graph_eval.py --dataset beam_100k --source p2 --grid full
    .venv/bin/python scripts/graph_eval.py --dataset longmemeval_s --source p2 --apply runs/graph/<run>/chosen.json

Writes runs/graph/<out>/: grid_<ds>_<src>.json (every configuration's per-question rows at 8k/32k/117,760),
crossfit_<ds>_<src>.json and .md (chosen parameters per fold and budget, out-of-sample results, paired CIs vs
A2 fitw0 by ability and governance tag, abstention displacement).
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
import itertools  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.graph.expand import Expander, Params  # noqa: E402
from tam.graph.runner import Context  # noqa: E402
from tam.tier0v2 import BUDGETS, FRAMING_TOKENS, assert_isolated, mcnemar, paired_diff, score_items  # noqa: E402

FAMILIES = ("memhop", "nbrhop", "subject", "subject_block", "fuse", "window", "userturn", "ut_memhop", "ut_nbrhop")
GRAPH_FAMILIES = ("memhop", "nbrhop", "subject", "subject_block", "fuse")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def grid(kind: str, fam: str = "all") -> list[Params]:
    out = [Params("base")]
    caps = (3, 5, 10, 20, 100)
    ws = (0.5, 1.0, 2.0)
    if kind == "smoke":
        return out + [Params("memhop", k_mem=10, w=1.0, cap=10), Params("nbrhop", n_seeds=10, w=1.0, cap=10),
                      Params("subject", n_seeds=10, w=1.0, cap=10),
                      Params("subject", n_seeds=10, as_block=True, cap=20, cap_frac=0.25)]
    if fam in ("all", "memhop"):
        for k, win, w, c in itertools.product((5, 10, 20, 40), (0, 1), ws, caps):
            out.append(Params("memhop", k_mem=k, win=win, w=w, cap=c))
    if fam in ("all", "nbrhop"):
        for seeds, n in (("msg", 10), ("msg", 20), ("mem", 10), ("mem", 20)):
            for hops, edges in ((1, "h"), (1, "s"), (1, "t"), (1, "hst"), (2, "hst")):
                for w, c in itertools.product(ws, caps):
                    kw = dict(n_seeds=n) if seeds == "msg" else dict(k_mem=n)
                    out.append(Params("nbrhop", seeds=seeds, hops=hops, edges=edges, w=w, cap=c, **kw))
    if fam in ("all", "subject"):
        for seeds, n in (("msg", 10), ("msg", 20), ("mem", 10), ("mem", 20)):
            kw = dict(n_seeds=n) if seeds == "msg" else dict(k_mem=n)
            for ns in (1, 2):
                for w, c in itertools.product(ws, caps):
                    out.append(Params("subject", seeds=seeds, n_subj=ns, w=w, cap=c, **kw))
                for cf, c in itertools.product((0.1, 0.25, 0.5), (10, 20, 40)):
                    out.append(Params("subject", seeds=seeds, n_subj=ns, as_block=True, cap=c, cap_frac=cf, **kw))
    if fam in ("all", "window"):
        for n, win, w, c in itertools.product((5, 10, 20, 40), (1, 2), ws, caps):
            out.append(Params("window", n_seeds=n, win=win, w=w, cap=c))
    if fam in ("all", "window2"):   # token-matched window control (added after review): cap_frac bounds its tokens
        for n, win, w, c, cf in itertools.product((10, 20, 40), (1, 2), (1.0, 2.0), (20, 100), (0.05, 0.1, 0.25)):
            out.append(Params("window", n_seeds=n, win=win, w=w, cap=c, cap_frac=cf))
    if fam in ("all", "userturn"):
        for w, c in itertools.product((0.25, 0.5, 1.0, 2.0), caps):
            out.append(Params("userturn", w=w, cap=c))
    if fam in ("all", "ut_memhop"):
        for w, k, w2, c in itertools.product((0.5, 1.0, 2.0), (10, 20, 40), (0.25, 0.5, 1.0), (5, 10, 20, 100)):
            out.append(Params("ut_memhop", k_mem=k, w=w, w2=w2, cap=c))
    if fam in ("all", "ut_nbrhop"):
        for w, (hops, edges), w2, c in itertools.product((0.5, 1.0, 2.0), ((1, "t"), (1, "hst"), (2, "hst")),
                                                         (0.25, 0.5, 1.0), (5, 10, 20, 100)):
            out.append(Params("ut_nbrhop", seeds="msg", n_seeds=20, hops=hops, edges=edges, w=w, w2=w2, cap=c))
    if fam in ("all", "fuse"):
        for k, n in ((10, 10), (20, 10), (10, 20)):
            for hops, edges in ((1, "h"), (1, "hst")):
                for w, c in itertools.product(ws, caps):
                    out.append(Params("fuse", k_mem=k, n_seeds=n, hops=hops, edges=edges, w=w, cap=c))
    return out


def family(p: Params) -> str:
    if p.strategy == "subject" and p.as_block:
        return "subject_block"
    return p.strategy


def fold_of(uid: str) -> int:
    n = int(re.findall(r"(\d+)$", uid)[0])
    return n % 2  # 1 = odd users, 0 = even users


def run_grid(ctx: Context, ex: Expander, params: list[Params], budgets) -> dict:
    """label -> {qa_id: row}; plus abstention displacement for questions without evidence."""
    res = {}
    t0 = time.time()
    for n, p in enumerate(params):
        rows = {}
        for q in ctx.questions:
            uid = q["user_id"]
            per = {b: ex.search(uid, q["query"], p, 100, budget=b) for b in budgets}
            for lst in per.values():
                assert_isolated(lst, uid, ctx.data.owner)
                assert len(lst) <= 100
            rows[q["qa_id"]] = score_items(q, per[budgets[-1]], budgets=budgets, framing=FRAMING_TOKENS,
                                           tok=ctx.tok, budget_items=per)
        res[p.label()] = {"params": asdict(p), "rows": rows}
        if (n + 1) % 25 == 0:
            log("  %d/%d configurations, %.0f s" % (n + 1, len(params), time.time() - t0))
    return res


def abstention_load(ctx: Context, ex: Expander, p: Params, qs: list[dict], budgets) -> dict:
    """For questions without evidence (BEAM abstention): how many messages and tokens of the reader's prefix the
    expansion put there that the baseline prefix did not hold."""
    out = {}
    for b in budgets:
        n_new, t_new, share = [], [], []
        for q in qs:
            base = ex.search(q["user_id"], q["query"], Params("base"), 100, budget=b)
            got = ex.search(q["user_id"], q["query"], p, 100, budget=b)
            bp = ex.prefix_set(base, b)
            cum = 0
            new_ids, new_tok = set(), 0
            for it in got:
                t = ctx.tok(it.content) + FRAMING_TOKENS
                if cum + t > b:
                    break
                cum += t
                extra = it.message_ids - bp
                if extra:
                    new_ids |= extra
                    new_tok += t if not (it.message_ids & bp) else t * len(extra) / len(it.message_ids)
            n_new.append(len(new_ids))
            t_new.append(new_tok)
            share.append(new_tok / max(cum, 1))
        out[str(b)] = {"n": len(qs), "mean_new_msgs": round(statistics.fmean(n_new), 2) if qs else None,
                       "mean_new_tokens": int(statistics.fmean(t_new)) if qs else None,
                       "mean_share_of_prefix": round(100 * statistics.fmean(share), 1) if qs else None,
                       "max_new_msgs": max(n_new) if qs else None}
    return out


def mean(rows, key):
    return statistics.fmean(r[key] for r in rows) if rows else float("nan")


SAFE_FLOOR = -2.0   # "safe" selection: no ability may lose more than 2 points on the selection fold


def crossfit(res: dict, ctx: Context, budgets, fams=FAMILIES) -> dict:
    """Per family and budget: choose the configuration with the best mean recall on one fold, apply it to the other.
    Returns the out-of-sample rows (each question scored under the configuration chosen on the other fold).
    `<family>+safe` chooses only among configurations whose every ability (category) loses at most 2 points
    against the baseline on the selection fold (the baseline itself when none qualifies)."""
    qfold = {q["qa_id"]: fold_of(q["user_id"]) for q in ctx.questions}
    qcat = {q["qa_id"]: q["category"] for q in ctx.questions}
    base = res["A2fitw0"]["rows"]
    out = {}

    def worst_ability(L, ids, key):
        by: dict = defaultdict(list)
        for i in ids:
            by[qcat[i]].append(res[L]["rows"][i][key] - base[i][key])
        return min(100 * statistics.fmean(v) for v in by.values())

    for fam0 in [f for f in fams + ("any",)] + [f + "+safe" for f in fams + ("any",)]:
        safe = fam0.endswith("+safe")
        fam = fam0[:-5] if safe else fam0
        labels = [k for k, v in res.items() if k != "A2fitw0" and (
            family(Params(**v["params"])) in GRAPH_FAMILIES if fam == "any" else family(Params(**v["params"])) == fam)]
        if not labels:
            continue
        out[fam0] = {}
        for b in budgets:
            key = "budget%d" % b
            chosen = {}
            oos = {}
            for sel in (1, 0):  # choose on odd (1), apply to even (0); then the reverse
                ids = [k for k, f in qfold.items() if f == sel]
                cand = labels
                if safe:
                    cand = [L for L in labels if worst_ability(L, ids, key) >= SAFE_FLOOR] or ["A2fitw0"]
                best = max(cand, key=lambda L: (mean([res[L]["rows"][i] for i in ids], key), -cand.index(L)))
                chosen["odd" if sel == 1 else "even"] = {"label": best, "in_sample": round(
                    100 * mean([res[best]["rows"][i] for i in ids], key), 2), "base_in_sample": round(
                    100 * mean([base[i] for i in ids], key), 2)}
                for i, f in qfold.items():
                    if f != sel:
                        oos[i] = res[best]["rows"][i]
            out[fam0][str(b)] = {"chosen": chosen, "rows": oos}
    return out


def table(oos: dict, ctx: Context, base_rows: dict, budgets) -> dict:
    """Paired comparison of out-of-sample rows against the baseline: all, by category, by governance."""
    rep = {}
    qs = {q["qa_id"]: q for q in ctx.questions}
    for fam, per_b in oos.items():
        rep[fam] = {}
        for b in budgets:
            rows = per_b[str(b)]["rows"]
            ids = list(rows)
            a = [rows[i] for i in ids]
            bb = [base_rows[i] for i in ids]
            key = "budget%d" % b
            blk = {"all": paired_diff(a, bb, key), "all_ev": paired_diff(a, bb, key + "_all"),
                   "mcnemar_all": mcnemar(a, bb, key + "_all"), "chosen": per_b[str(b)]["chosen"]}
            for other in budgets:   # what the configuration chosen for b does at the other budgets
                if other != b:
                    blk["at%d" % other] = paired_diff(a, bb, "budget%d" % other)
            cats = defaultdict(list)
            for i in ids:
                cats[("cat", qs[i]["category"])].append(i)
                if qs[i].get("governance"):
                    cats[("gov", qs[i]["governance"])].append(i)
            blk["by"] = {"%s:%s" % k: paired_diff([rows[i] for i in v], [base_rows[i] for i in v], key)
                         for k, v in sorted(cats.items())}
            rep[fam][str(b)] = blk
    return rep


def fmt(d):
    return "%+.1f [%+.1f, %+.1f]" % (d["diff"], d["lo"], d["hi"])


def md_report(rep: dict, ds: str, src: str, budgets, n: int) -> str:
    L = ["## %s, extraction %s (n = %d questions with evidence; out-of-sample: parameters chosen on the other half "
         "of the users)\n" % (ds, src, n)]
    hdr = "| strategy family | " + " | ".join("%s: recall, vs A2 fitw0" % format(b, ",") for b in budgets) + " |"
    L += [hdr, "|---|" + "---:|" * len(budgets)]
    for fam, per in rep.items():
        cells = []
        for b in budgets:
            d = per[str(b)]["all"]
            cells.append("%.1f, %s" % (d["a"], fmt(d)))
        L.append("| %s | %s |" % (fam, " | ".join(cells)))
    L.append("\nBaseline A2 fitw0: " + ", ".join("%s %.1f" % (format(b, ","), rep[next(iter(rep))][str(b)]["all"]["b"])
                                                   for b in budgets))
    for fam, per in rep.items():
        L.append("\n**%s**: chosen configurations (odd-chosen applied to even users, even-chosen to odd):\n" % fam)
        for b in budgets:
            ch = per[str(b)]["chosen"]
            L.append("* %s: odd -> `%s` (in-sample %.1f vs base %.1f); even -> `%s` (in-sample %.1f vs base %.1f)"
                     % (format(b, ","), ch["odd"]["label"], ch["odd"]["in_sample"], ch["odd"]["base_in_sample"],
                        ch["even"]["label"], ch["even"]["in_sample"], ch["even"]["base_in_sample"]))
        b0 = str(budgets[0])
        L.append("\n| ability / governance | " + " | ".join(format(b, ",") for b in budgets) + " |")
        L.append("|---|" + "---:|" * len(budgets))
        for k in per[b0]["by"]:
            L.append("| %s | %s |" % (k, " | ".join("%.1f, %s" % (per[str(b)]["by"][k]["a"], fmt(per[str(b)]["by"][k]))
                                                    for b in budgets)))
    return "\n".join(L) + "\n"


KEYS = tuple("budget%d" % b for b in BUDGETS) + tuple("budget%d_all" % b for b in BUDGETS) + \
    tuple("read%d" % b for b in BUDGETS) + ("recall@10", "recall@100")


def compact(res: dict) -> dict:
    return {L: {"params": v["params"], "rows": {q: [r[k] for k in KEYS] for q, r in v["rows"].items()}}
            for L, v in res.items()}


def expand_rows(comp: dict, ctx: Context) -> dict:
    meta = {q["qa_id"]: q for q in ctx.questions}
    out = {}
    for L, v in comp.items():
        rows = {}
        for qid, vals in v["rows"].items():
            q = meta[qid]
            r = {"qa_id": qid, "user_id": q["user_id"], "category": q["category"], "governance": q.get("governance")}
            r.update(dict(zip(KEYS, vals)))
            rows[qid] = r
        out[L] = {"params": v["params"], "rows": rows}
    return out


def tagname(args) -> str:
    return "%s_%s%s" % (args.dataset, args.source, "" if args.variant == "pseudo" else "_" + args.variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["grid", "report"])
    ap.add_argument("--dataset", default="beam_100k")
    ap.add_argument("--source", default="p2")
    ap.add_argument("--variant", default="pseudo")
    ap.add_argument("--grid", default="full")
    ap.add_argument("--family", default="all")
    ap.add_argument("--out", type=Path, default=config.RUNS_DIR / "graph" / "eval")
    ap.add_argument("--max-uncached", type=int, default=200)
    ap.add_argument("--abstention", action="store_true", help="also measure displacement on questions without evidence")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows").mkdir(exist_ok=True)
    t0 = time.time()
    ctx = Context(args.dataset, args.source, args.variant, max_uncached=args.max_uncached,
                  all_questions=args.abstention)
    if args.abstention:
        absq = [q for q in ctx.questions if not q["evidence"] and (q["category"] == "abstention" or q.get("_abstention"))]
        ctx.questions = [q for q in ctx.questions if q["evidence"]]
    ex = Expander(ctx)
    budgets = BUDGETS
    tag = tagname(args)
    if args.step == "grid":
        params = grid(args.grid, args.family)
        log("%s/%s %s: %d users, %d questions, %d configurations; setup %.1f s"
            % (args.dataset, args.source, args.family, len(ctx.users), len(ctx.questions), len(params),
               time.time() - t0))
        res = run_grid(ctx, ex, params, budgets)
        path = args.out / "rows" / ("%s_%s_%s.json" % (tag, args.grid, args.family))
        path.write_text(json.dumps(compact(res)))
        log("wrote %s (%d configurations) in %.0f s" % (path, len(res), time.time() - t0))
        ctx.close()
        return
    comp = {}
    for f in sorted((args.out / "rows").glob("%s_*.json" % tag)):
        comp.update(json.loads(f.read_text()))
    res = expand_rows(comp, ctx)
    log("report %s: %d configurations" % (tag, len(res)))
    (args.out / ("grid_%s.json" % tag)).write_text(json.dumps(
        {k: {"params": v["params"], "summary": {("budget%d" % b): round(100 * mean(list(v["rows"].values()),
                                                                                     "budget%d" % b), 2)
                                                for b in budgets}} for k, v in res.items()}, indent=1))
    oos = crossfit(res, ctx, budgets)
    rep = table(oos, ctx, res["A2fitw0"]["rows"], budgets)
    out = {"dataset": args.dataset, "source": args.source, "variant": args.variant, "n": len(ctx.questions),
           "configurations": len(res), "report": rep, "seconds": round(time.time() - t0, 1)}
    if args.abstention:
        chosen = {}
        for fam, per in oos.items():
            for b in budgets:
                for side in ("odd", "even"):
                    chosen.setdefault(per[str(b)]["chosen"][side]["label"], None)
        out["abstention"] = {L: abstention_load(ctx, ex, Params(**res[L]["params"]), absq, budgets) for L in chosen}
    (args.out / ("crossfit_%s.json" % tag)).write_text(json.dumps(out, indent=1))
    (args.out / ("oos_%s.json" % tag)).write_text(json.dumps(
        {"base": {q: [r[k] for k in KEYS] for q, r in res["A2fitw0"]["rows"].items()}, "keys": KEYS,
         "oos": {f: {b: {q: [r[k] for k in KEYS] for q, r in v["rows"].items()} for b, v in per.items()}
                 for f, per in oos.items()}}))
    md = md_report(rep, args.dataset, args.source, budgets, len(ctx.questions))
    if args.abstention:
        md += "\n**Abstention questions (no evidence; n = %d): what the chosen configurations add to the reader's " \
              "prefix**\n\n| configuration | " % len(absq) + " | ".join(
                  "%s: new msgs / tokens / share" % format(b, ",") for b in budgets) + " |\n|---|" + \
              "---:|" * len(budgets) + "\n"
        for L, d in out["abstention"].items():
            md += "| `%s` | %s |\n" % (L, " | ".join("%s / %s / %s%%" % (d[str(b)]["mean_new_msgs"],
                                                                         d[str(b)]["mean_new_tokens"],
                                                                         d[str(b)]["mean_share_of_prefix"])
                                                    for b in budgets))
    (args.out / ("crossfit_%s.md" % tag)).write_text(md)
    print(md)
    ctx.close()
    log("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
