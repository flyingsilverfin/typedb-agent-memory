#!/usr/bin/env python
"""N3: the compact tables of docs/NIGHT_GRAPH.md from runs/graph/eval/crossfit_<tag>.json.

    .venv/bin/python scripts/graph_tables.py --tag beam_100k_p2 --families memhop,nbrhop,userturn,ut_memhop
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402

BUD = ("8192", "32768", "117760")


def r1(x: float) -> str:
    """One decimal, half away from zero (the inputs are already rounded to 2 decimals: 98.25 -> 98.3, as Stage 2)."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def fmt(d):
    return "%s%s [%s%s, %s%s]" % ("+" if d["diff"] >= 0 else "", r1(d["diff"]), "+" if d["lo"] >= 0 else "",
                                  r1(d["lo"]), "+" if d["hi"] >= 0 else "", r1(d["hi"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="beam_100k_p2")
    ap.add_argument("--families", default=None)
    ap.add_argument("--budgets", default="8192,32768")
    ap.add_argument("--abilities", action="store_true")
    args = ap.parse_args()
    cf = json.loads((config.RUNS_DIR / "graph" / "eval" / ("crossfit_%s.json" % args.tag)).read_text())
    rep = cf["report"]
    fams = args.families.split(",") if args.families else list(rep)
    fams = [f for f in fams if f in rep]
    buds = args.budgets.split(",")
    base = {b: rep[fams[0]][b]["all"]["b"] for b in BUD}
    print("| strategy (out of sample) | " + " | ".join("%s tokens" % format(int(b), ",") for b in BUD) +
          " | all-evidence 8k, McNemar +/- |")
    print("|---|" + "---:|" * (len(BUD) + 1))
    print("| A2 fitw0 (baseline) | " + " | ".join(r1(base[b]) for b in BUD) + " | |")
    for f in fams:
        cells = ["%s, %s" % (r1(rep[f][b]["all"]["a"]), fmt(rep[f][b]["all"])) for b in BUD]
        m = rep[f]["8192"]["mcnemar_all"]
        cells.append("%s, %d/%d (p %.2g)" % (fmt(rep[f]["8192"]["all_ev"]), m["a_only"], m["b_only"], m["p"]))
        print("| `%s` | %s |" % (f, " | ".join(cells)))
    if args.abilities:
        for b in buds:
            print("\n**By ability and governance tag at %s tokens** (recall, difference vs A2 fitw0 [95%% CI]):\n"
                  % format(int(b), ","))
            keys = list(rep[fams[0]][b]["by"])
            print("| | A2 fitw0 | " + " | ".join("`%s`" % f for f in fams) + " |")
            print("|---|---:|" + "---:|" * len(fams))
            for k in keys:
                bv = rep[fams[0]][b]["by"][k]["b"]
                print("| %s | %s | %s |" % (k.split(":", 1)[1] + (" (gov)" if k.startswith("gov") else ""), r1(bv),
                                            " | ".join("%s" % fmt(rep[f][b]["by"][k]) for f in fams)))
    if "abstention" in cf:
        print("\n**Abstention questions (no evidence, n = %d): new messages / tokens / share of the 8k prefix "
              "that the chosen configurations put there**\n" % next(iter(cf["abstention"].values()))["8192"]["n"])
        print("| strategy | 8k: configurations (odd users; even users) | new msgs | new tokens | share |")
        print("|---|---|---:|---:|---:|")
        for f in fams:
            ch = rep[f]["8192"]["chosen"]
            labs = [ch["even"]["label"], ch["odd"]["label"]]   # odd users get the even-chosen one
            vals = [cf["abstention"][L]["8192"] for L in labs if L in cf["abstention"]]
            if not vals:
                continue
            nm = sum(v["mean_new_msgs"] for v in vals) / len(vals)
            nt = sum(v["mean_new_tokens"] for v in vals) / len(vals)
            sh = sum(v["mean_share_of_prefix"] for v in vals) / len(vals)
            print("| `%s` | `%s`; `%s` | %.1f | %d | %.1f%% |" % (f, labs[0], labs[1], nm, nt, sh))


if __name__ == "__main__":
    main()
