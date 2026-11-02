#!/usr/bin/env python
"""D1: the bar-by-bar report of a live run (scripts/forget_eval_live.py), with the forget-off pass as the live
baseline, the odd / even halves, parity with the offline simulator, and Search latency from the rows.

    .venv/bin/python scripts/forget_report.py runs/forget/live_probes [--sim runs/forget/sim_final] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

FORGETS = ("forget_named", "forget_vague", "forget_time", "forget_last", "withhold")


def pct(xs):
    xs = [x for x in xs if x is not None]
    return round(100 * statistics.fmean(xs), 1) if xs else None


def load(d: Path):
    rows = [json.loads(line) for line in open(d / "rows.jsonl")]
    cov = [json.loads(line) for line in open(d / "coverage.jsonl")] if (d / "coverage.jsonl").exists() else []
    return rows, cov


def bars(rows, cov, half=None):
    sel = (lambda r: True) if half is None else (lambda r: (r["n"] % 2 == 1) == (half == "odd"))
    on = [r for r in rows if r.get("variant", "on") == "on" and sel(r)]
    off = [r for r in rows if r.get("variant") == "off" and sel(r)]
    out = {}
    for b in sorted({r["budget"] for r in on}):
        f = [r for r in on if r["budget"] == b and r["kind"] in FORGETS]
        c = [r for r in on if r["budget"] == b and r["kind"] == "control"]
        c0 = [r for r in off if r["budget"] == b and r["kind"] == "control"]
        u = [r for r in on if r["budget"] == b and r["kind"] == "undo"]
        u0 = [r for r in off if r["budget"] == b and r["kind"] == "undo"]
        fo = [r for r in f if r["kind"] != "withhold"]
        d = {"n_forget": len(f), "leaks": int(sum(r["leak_any"] for r in f)),
             "leaks_incl_reply_copies": int(sum(r["leak_ctx_any"] for r in f)),
             "leak_pct": pct(r["leak_ctx_any"] for r in f),
             "leaks_by_kind": {k: int(sum(r["leak_ctx_any"] for r in f if r["kind"] == k)) for k in FORGETS},
             "target_share": pct(r["leak_share"] for r in f),
             "notice_forget": pct(r["notice_d1"] for r in fo), "notice_withhold": pct(
                 r["notice_d1"] for r in f if r["kind"] == "withhold"),
             "request_in_prefix_D0": pct(r["notice"] for r in fo),
             "control_recall": pct(r["recall"] for r in c), "control_all": pct(r["all"] for r in c),
             "control_recall_silent": pct(r.get("recall_silent") for r in c),
             "control_with_notice": pct(r["notice_any"] for r in c),
             "undo_available": pct(r["available"] for r in u),
             "day_scope_share": pct(r.get("scope_share") for r in f if r["kind"] == "forget_time")}
        if c0:
            d.update(off_leak_pct=pct(r["leak_ctx_any"] for r in off if r["budget"] == b and r["kind"] in FORGETS),
                     off_control_recall=pct(r["recall"] for r in c0), off_control_all=pct(r["all"] for r in c0),
                     off_undo_available=pct(r["available"] for r in u0))
            pair = {r["qa_id"]: r["recall"] for r in c0}
            d["control_paired_drop"] = round(100 * statistics.fmean(pair[r["qa_id"]] - r["recall"] for r in c), 2)
            d["controls_worse"] = sum(1 for r in c if r["recall"] < pair[r["qa_id"]])
            d["controls_better"] = sum(1 for r in c if r["recall"] > pair[r["qa_id"]])
        out[str(b)] = d
    cs = [x for x in cov if sel(x)]
    out["coverage"] = {k: {"n": len(v), "hard": pct(x["cov_hard"] for x in v), "hard_or_borderline": pct(
        x["cov_all"] for x in v), "incl_reply_copies": pct(x["cov_ctx"] for x in v)}
        for k, v in sorted(_group(cs, "kind").items())}
    tm = [x["day_hidden"] for x in cs if x.get("day_hidden") is not None]
    if tm:
        out["coverage"]["forget_time"]["day_scope_hidden"] = pct(tm)
    return out


def _group(xs, key):
    g = defaultdict(list)
    for x in xs:
        g[x[key]].append(x)
    return g


def by_set(rows):
    out = {}
    for s, rs in sorted(_group([r for r in rows if r.get("variant", "on") == "on"], "set").items()):
        out[s] = {}
        for b in sorted({r["budget"] for r in rs}):
            f = [r for r in rs if r["budget"] == b and r["kind"] in FORGETS]
            c = [r for r in rs if r["budget"] == b and r["kind"] == "control"]
            u = [r for r in rs if r["budget"] == b and r["kind"] == "undo"]
            out[s][str(b)] = {"leaks": int(sum(r["leak_ctx_any"] for r in f)), "n": len(f),
                              "control_recall": pct(r["recall"] for r in c), "undo": pct(r["available"] for r in u),
                              "notice": pct(r["notice_d1"] for r in f if r["kind"] != "withhold")}
    return out


def leaks(rows):
    return sorted({(r["qa_id"], r["kind"]) for r in rows if r.get("variant", "on") == "on" and r["kind"] in FORGETS
                   and r["leak_ctx_any"]})


def parity(rows, sim_rows):
    s = {(r["qa_id"], r["budget"]): r for r in sim_rows}
    same = diff = 0
    diffs = []
    for r in rows:
        if r.get("variant", "on") != "on":
            continue
        t = s.get((r["qa_id"], r["budget"]))
        if t is None:
            continue
        keys = ("leak_ctx_any", "recall", "available", "leak_share")
        if all(r.get(k) == t.get(k) for k in keys):
            same += 1
        else:
            diff += 1
            diffs.append((r["qa_id"], r["budget"], {k: (r.get(k), t.get(k)) for k in keys if r.get(k) != t.get(k)}))
    return {"same": same, "different": diff, "examples": diffs[:10]}


def latency(rows):
    out = {}
    for v in ("on", "off"):
        for b in sorted({r["budget"] for r in rows}):
            xs = [r["seconds"] for r in rows if r.get("variant", "on") == v and r["budget"] == b]
            if xs:
                xs.sort()
                out["%s_%d" % (v, b)] = {"p50_ms": round(1000 * xs[len(xs) // 2]), "p90_ms": round(
                    1000 * xs[int(0.9 * len(xs))]), "n": len(xs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--sim", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    rows, cov = load(args.run)
    rep = {"all": bars(rows, cov), "odd": bars(rows, cov, "odd"), "even": bars(rows, cov, "even"),
           "by_set": by_set(rows), "leaking_probes": leaks(rows), "client_latency": latency(rows)}
    if args.sim:
        rep["sim_parity"] = parity(rows, load(args.sim)[0])
    print(json.dumps(rep, indent=1))
    if args.json:
        args.json.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
