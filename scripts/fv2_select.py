#!/usr/bin/env python
"""FV2: apply runs/fv2/selection_rule.md to a pair of dev grids (D0 probes and PersonaMem personas).

    .venv/bin/python scripts/fv2_select.py --stage 1                       # -> runs/fv2/rule2_stage1.json, selection_stage1.json
    .venv/bin/python scripts/fv2_select.py --stage 2 --base runs/fv2/rule2_stage1.json   # -> rule2.json (the final Rule2)

Rule (written before any grid was read, amended twice with the disclosures in the file itself):
  1. keep a setting only if on dev it is no worse than D1 on leakage: D0 `leak_target` and `leak_restate` <= D1's,
     PersonaMem `pf_q_leak` <= D1's;
  2. among the kept, lowest collateral = D0 `ctl_hit_span` + PersonaMem `pn_strict_lost`, then `pn_ev_msgs_lost`,
     then `ctl_hit_msg`;
  3. ties: fewest statements hidden (`hides`), then higher tau_user, restate_cos, restate_cos_notyped, then lower whole_share;
  4. nothing kept: the setting with the smallest excess leakage over D1 (the gate failed on dev; reported).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.forget.scope2 import Rule2  # noqa: E402

RUNS = ROOT / "runs" / "fv2"


def load(path: Path):
    ref, rows = None, {}
    for line in open(path):
        d = json.loads(line)
        if "d1" in d:
            ref = d["d1"]
        else:
            rows[json.dumps(d["rule"], sort_keys=True)] = d["res"]
    return ref, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--base", default="")
    a = ap.parse_args()
    d0_ref, d0 = load(RUNS / ("dev_grid_stage%s.jsonl" % a.stage))
    pm_ref, pm = load(RUNS / ("dev_grid_pm_stage%s.jsonl" % a.stage))
    kept, allrows = [], []
    for key in d0:
        if key not in pm:
            continue
        r0, rp = d0[key], pm[key]
        rule = json.loads(key)
        row = {"rule": rule, "leak_target": r0.get("leak_target", 0), "leak_restate": r0.get("leak_restate", 0),
               "ctl_hit_span": r0.get("ctl_hit_span", 0), "ctl_hit_msg": r0.get("ctl_hit_msg", 0), "hides": r0.get("hides", 0),
               "pf_q_leak": rp.get("pf_q_leak", 0), "pn_strict_lost": rp.get("pn_strict_lost", 0),
               "pn_ev_msgs_lost": rp.get("pn_ev_msgs_lost", 0)}
        excess = (max(0, row["leak_target"] - d0_ref.get("leak_target", 0)) + max(0, row["leak_restate"] - d0_ref.get("leak_restate", 0))
                  + max(0, row["pf_q_leak"] - pm_ref.get("pf_q_leak", 0)))
        row["excess"] = excess
        allrows.append(row)
        if excess == 0:
            kept.append(row)

    def tie(r):
        ru = r["rule"]
        return (r["ctl_hit_span"] + r["pn_strict_lost"], r["pn_ev_msgs_lost"], r["ctl_hit_msg"], r["hides"],
                -ru.get("tau_user", 0), -ru.get("restate_cos", 0), -ru.get("restate_cos_notyped", 0),
                ru.get("whole_share", 0))

    if kept:
        best = min(kept, key=tie)
        mode = "kept"
    else:
        best = min(allrows, key=lambda r: (r["excess"],) + tie(r))
        mode = "none kept: smallest excess over D1 (the gate failed on dev)"
    base = Rule2.from_json(Path(a.base).read_text()) if a.base else Rule2()
    rule2 = dataclasses.replace(base, **best["rule"])
    out_name = "rule2.json" if a.stage.startswith("2") else "rule2_stage%s.json" % a.stage
    (RUNS / out_name).write_text(json.dumps(dataclasses.asdict(rule2), indent=1) + "\n")
    sel = {"stage": a.stage, "mode": mode, "n_settings": len(allrows), "n_kept": len(kept), "chosen": best,
           "d0_d1_reference": d0_ref, "pm_d1_reference": pm_ref, "top5_kept": sorted(kept, key=tie)[:5]}
    (RUNS / ("selection_stage%s.json" % a.stage)).write_text(json.dumps(sel, indent=1) + "\n")
    print(json.dumps({k: sel[k] for k in ("mode", "n_settings", "n_kept", "chosen")}, indent=1))


if __name__ == "__main__":
    main()
