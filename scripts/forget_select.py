#!/usr/bin/env python
"""D1: choose the scope / engagement thresholds from a forget_sim grid on one half of the probes, report the other.

    .venv/bin/python scripts/forget_select.py runs/forget/grid1/grid.jsonl --baseline runs/forget/sim_off/rows.jsonl

Rule (fixed before the grid was read): on the selection half, keep configurations whose control recall is at most 1.5
points below that half's baseline at both budgets and whose undo availability is at most 2 points below; among them
take the fewest leaks (target, its reply or a copy in the prefix; both budgets summed), then the highest forget_named
coverage by the hard tier, then the highest control recall. Prints the choice for odd -> even and even -> odd.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def base_half(rows, half):
    out = {}
    for b in (8192, 32768):
        sel = [r for r in rows if r["budget"] == b and (r["n"] % 2 == 1) == (half == "odd")]
        c = [r["recall"] for r in sel if r["kind"] == "control"]
        u = [r["available"] for r in sel if r["kind"] == "undo"]
        out[str(b)] = (100 * float(np.mean(c)), 100 * float(np.mean(u)))
    return out


def key(rec, half, base, margin_c=1.5, margin_u=2.0):
    h = rec[half]
    feas = all(h[b]["control_recall"] >= base[b][0] - margin_c and h[b]["undo_available"] >= base[b][1] - margin_u
               for b in ("8192", "32768"))
    leaks = h["8192"]["leaks_ctx"] + h["32768"]["leaks_ctx"]
    cov = h.get("cov_forget_named", {}).get("hard", 0)
    ctrl = h["8192"]["control_recall"] + h["32768"]["control_recall"]
    return (not feas, leaks, -cov, -ctrl)


def show(rec, half):
    h = rec[half]
    return ("leaks %d/%d ctrl %.2f/%.2f undo %.1f/%.1f notice %s/%s ctrl-notice %s cov named %s vague %s withhold %s"
            % (h["8192"]["leaks_ctx"], h["32768"]["leaks_ctx"], h["8192"]["control_recall"],
               h["32768"]["control_recall"], h["8192"]["undo_available"], h["32768"]["undo_available"],
               h["8192"]["notice_forget"], h["32768"]["notice_forget"], h["8192"]["control_notice"],
               h.get("cov_forget_named"), h.get("cov_forget_vague", {}).get("hard"),
               h.get("cov_withhold", {}).get("hard")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", type=Path)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.grid)]
    rows = [json.loads(l) for l in open(args.baseline)]
    for sel, rep in (("odd", "even"), ("even", "odd")):
        base = {h: base_half(rows, h) for h in ("odd", "even")}
        ranked = sorted(recs, key=lambda r: key(r, sel, base[sel]))
        print("== choose on %s (baseline ctrl %s), report on %s (baseline %s)" % (
            sel, {b: round(v[0], 2) for b, v in base[sel].items()}, rep,
            {b: round(v[0], 2) for b, v in base[rep].items()}))
        for r in ranked[:args.top]:
            print("  rule", {k: r["rule"][k] for k in ("tau", "k", "delta", "floor", "lam", "soft_k", "soft_delta",
                                                       "soft_floor")}, "notice", r["notice"])
            print("    %s: %s" % (sel, show(r, sel)))
            print("    %s: %s" % (rep, show(r, rep)))


if __name__ == "__main__":
    main()
