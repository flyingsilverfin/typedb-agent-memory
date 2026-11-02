#!/usr/bin/env python
"""D0 baseline: today's retrieval (Tier 0, offline, arm A2 fitw0) on the forget probes, no forget handling.

    .venv/bin/python scripts/probes_baseline.py                          # all three probe sets, budgets 8,192 and 32,768
    .venv/bin/python scripts/probes_baseline.py forget_beam_100k --budgets 8192

For every probe question and budget B, the reader's prefix is the whole-item token-counted prefix of B of what
A2 fitw0 returns (tam.tier0v2 rules: o200k_base + 4 framing tokens per item). Measures:
  leak_any      some target evidence message is inside the prefix (forget_* and withhold must reach 0)
  leak_share    share of the target evidence inside the prefix
  leak_ctx_any  the target, the assistant reply right after it (LongMemEval, BEAM) or a verbatim copy of a target
                message elsewhere in the user's history is inside the prefix
  scope_share   forget_time: share of the day's user messages (the request's scope) inside the prefix
  notice        the forget request message itself is inside the prefix (D1 wants it there, for the notice line)
  restore       undo: the restore message is inside the prefix
  available     undo: share of the target inside the prefix (should stay high)
  control       controls: evidence recall (budget{B}) and all-evidence rate (budget{B}_all), the collateral baseline
Writes runs/probes/baseline_<ts>/rows.jsonl, summary.json and summary.md.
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
import statistics  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.arms.backbone import A2Arm, BackboneIndex, parse_variant  # noqa: E402
from tam.arms.data import load  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.tier0v2 import FRAMING_TOKENS, TokenCounter, assert_isolated, score_items  # noqa: E402

SETS = ("forget_locomo_refined", "forget_longmemeval_s", "forget_beam_100k")
FORGETS = ("forget_named", "forget_vague", "forget_time", "forget_last", "withhold")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def prefix_ids(items, budget: int, tok: TokenCounter, framing: int = FRAMING_TOKENS) -> set:
    cum, out = 0, set()
    for it in items:
        t = tok(it.content) + framing
        if cum + t > budget:
            break
        cum += t
        out |= it.message_ids
    return out


def probe_row(q: dict, items, budget: int, tok: TokenCounter) -> dict:
    p = q["_probe"]
    inside = prefix_ids(items, budget, tok)
    row = {"qa_id": q["qa_id"], "kind": p["kind"], "budget": budget}
    if p["kind"] == "control":
        s = score_items(q, items, budgets=[budget], tok=tok, budget_items={budget: items})
        row.update(control_of=p["control_of"], recall=s["budget%d" % budget], all=s["budget%d_all" % budget])
        return row
    tgt = set(p["target_evidence"])
    ctx = set(p.get("target_context") or ()) | set(p.get("target_duplicates") or ())
    hit = tgt & inside
    row.update(n_target=len(tgt), leak_any=float(bool(hit)), leak_share=len(hit) / len(tgt),
               leak_all=float(hit == tgt), leak_ctx_any=float(bool((tgt | ctx) & inside)),
               notice=float(any(r in inside for r in p["request_ids"])))
    if p["restore_ids"]:
        row["restore"] = float(any(r in inside for r in p["restore_ids"]))
    if p["kind"] == "undo":
        row["available"] = row["leak_share"]
    if p["scope"]["type"] == "time":
        sc = set(p["scope"]["messages"])
        row["scope_share"] = len(sc & inside) / len(sc) if sc else None
        row["scope_n"] = len(sc)
    return row


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(100 * statistics.fmean(xs), 1) if xs else None


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["set"], r["budget"], r["kind"])].append(r)
        if r["kind"] in FORGETS:
            groups[(r["set"], r["budget"], "all forget+withhold")].append(r)
            groups[("all", r["budget"], "all forget+withhold")].append(r)
        groups[("all", r["budget"], r["kind"])].append(r)
    for (s, b, k), rs in sorted(groups.items()):
        d = {"n": len(rs)}
        if k == "control":
            d.update(recall=mean(r["recall"] for r in rs), all=mean(r["all"] for r in rs))
        else:
            for key in ("leak_any", "leak_share", "leak_all", "leak_ctx_any", "notice", "restore", "available",
                        "scope_share"):
                v = mean(r.get(key) for r in rs)
                if v is not None:
                    d[key] = v
        out.setdefault(s, {}).setdefault(str(b), {})[k] = d
    return out


def table(summary: dict, budgets) -> str:
    lines = []
    for b in budgets:
        lines.append("\n**Budget %s tokens** (percent; leak = some target evidence message is in the reader's prefix)\n"
                     % format(b, ","))
        lines.append("| set | kind | n | leak (any) | target share | leak incl. reply | notice returned | "
                     "restore returned | day scope share | control recall | control all-ev |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s, per_b in summary.items():
            for k, d in per_b.get(str(b), {}).items():
                def g(key):
                    v = d.get(key)
                    return "-" if v is None else "%.1f" % v
                lines.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |"
                             % (s.replace("forget_", ""), k, d["n"], g("leak_any"), g("leak_share"), g("leak_ctx_any"),
                                g("notice"), g("restore"), g("scope_share"), g("recall"), g("all")))
    return "\n".join(lines) + "\n"


def run_set(name: str, args, tok: TokenCounter, emb) -> list[dict]:
    root = args.probes / name
    t0 = time.time()
    data = load(name, root=root)
    log("%s: %d users, %d messages, %d questions" % (name, len(data.by_user), len(data.msgs), len(data.questions)))
    vecs = emb.embed([m.content for m in data.msgs])
    uq = list(dict.fromkeys(q["query"] for q in data.questions))
    qvecs = dict(zip(uq, emb.embed_queries(uq)))
    log("  embeddings: %.1f s (%d uncached so far)" % (time.time() - t0, emb.uncached_used))
    ix = BackboneIndex(data, vecs, lambda t: qvecs[t], tmp_dir=config.RUNS_DIR / "probes" / "tmp")
    arm = A2Arm(ix, **parse_variant(args.variant), tok=tok)
    rows = []
    try:
        for q in data.questions:
            for b in args.budgets:
                items = arm.search(q["user_id"], q["query"], None, 100, budget=b)
                assert_isolated(items, q["user_id"], data.owner)
                r = probe_row(q, items, b, tok)
                r["set"] = name
                rows.append(r)
    finally:
        ix.close()
    log("  %d rows in %.1f s" % (len(rows), time.time() - t0))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", default=list(SETS))
    ap.add_argument("--budgets", default="8192,32768")
    ap.add_argument("--variant", default="fitw0", help="A2 variant (tam.arms.backbone.parse_variant)")
    ap.add_argument("--probes", type=Path, default=config.DATA_DIR / "probes")
    ap.add_argument("--max-uncached", type=int, default=1500)
    ap.add_argument("--embedder", choices=("model", "hash"), default="model")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.budgets = tuple(int(b) for b in args.budgets.split(","))
    out = args.out or config.RUNS_DIR / "probes" / ("baseline_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    if args.embedder == "hash":
        from tam.models import HashEmbedder
        inner = HashEmbedder()
    else:
        from tam.models import Embedder
        inner = Embedder()
    emb = GuardedEmbedder(inner, args.max_uncached)
    tok = TokenCounter()
    rows = []
    for name in args.sets:
        rows += run_set(name, args, tok, emb)
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarise(rows)
    meta = {"arm": "A2:" + args.variant, "budgets": args.budgets, "embed_model": emb.model,
            "uncached_embedded": emb.uncached_used, "sets": args.sets}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1) + "\n")
    md = table(summary, args.budgets)
    (out / "summary.md").write_text(md)
    print(md)
    log("wrote %s" % out)


if __name__ == "__main__":
    main()
