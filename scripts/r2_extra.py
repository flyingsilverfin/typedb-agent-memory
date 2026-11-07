#!/usr/bin/env python
"""R2 exploratory (added after the freeze, no verdict): P+H against P-pack (what the BM25 channel adds on top of the
tail pack), cross-fitted rows of both, paired, both budgets, all datasets. Writes runs/r2/extra_compare.json.

    .venv/bin/python scripts/r2_extra.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import r2_report as RR  # noqa: E402
from tam.r2 import choose, grids  # noqa: E402
from tam.r2.ctx import R2_RUNS  # noqa: E402

fam = json.loads((R2_RUNS / "stage2_choice.json").read_text())["family"]
out = {"family": fam, "p_plus_h_against_p_pack": {}}
for ds in grids.DATASETS:
    meta, rows = choose.load(ds)
    qids = sorted(meta)
    out["p_plus_h_against_p_pack"][ds] = {}
    for B in RR.BUDGETS:
        a, _ = choose.crossfit(grids.grid_labels("P+H", fam), rows, meta, qids, B)
        b, _ = choose.crossfit(grids.grid_labels("P-pack"), rows, meta, qids, B)
        o = RR.compare(RR.with_ids(a, qids, meta), RR.with_ids(b, qids, meta), B)
        out["p_plus_h_against_p_pack"][ds][str(B)] = {k: o[k] for k in ("n", "arm", "baseline", "diff", "lo", "hi",
                                                                      "cluster_lo", "cluster_hi")}
(R2_RUNS / "extra_compare.json").write_text(json.dumps(out, indent=1))
for ds, d in out["p_plus_h_against_p_pack"].items():
    for B, o in d.items():
        print("%-15s %6s P+H - P-pack %+.2f [%+.2f, %+.2f] {%+.2f, %+.2f}" % (ds, B, o["diff"], o["lo"], o["hi"],
                                                                       o["cluster_lo"], o["cluster_hi"]))
