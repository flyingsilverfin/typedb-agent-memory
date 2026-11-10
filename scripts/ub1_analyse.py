"""UB1 analysis (docs/UB1.md): recomputes every headline number from the row files.

    .venv/bin/python scripts/ub1_analyse.py            # writes runs/ub1/metrics.json and runs/ub1/scores.csv
    .venv/bin/python scripts/ub1_analyse.py --check    # recompute and compare with the stored metrics.json

Rows: var/ub1/answers/<rung>.jsonl (R1..R5, XS, XL) and var/dr1/work/answers/<dataset>_S0.jsonl (R0). Score x100.
Bootstrap: users resampled with replacement, 10,000 times, seed 20261107 (scripts/dr1_analyse.py boot_ci).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dr1_analyse import boot_ci  # noqa: E402
from tam.ub1 import common as C  # noqa: E402

RUNGS = ["R0", "R1", "R2", "R3", "R4", "R5", "XS", "XL"]
CONTRASTS = [("R1", "R0"), ("R2", "R1"), ("R3", "R2"), ("R4", "R3"), ("R5", "R1"), ("XS", "R0"), ("XL", "XS"),
             ("XS", "R3"), ("XL", "R0"), ("XL", "R3")]


def load_scores(qs):
    sc, flags = {r: {} for r in RUNGS}, {r: {"judge_parse_zero": 0, "error_rows": 0} for r in RUNGS}
    for q in qs:
        sc["R0"][q["qa_id"]] = float(q["_s0"]["score"])
        if (q["_s0"].get("error") or "").startswith("judge-parse"):
            flags["R0"]["judge_parse_zero"] += 1
    for r in RUNGS[1:]:
        p = C.UB / "answers" / f"{r}.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            x = json.loads(line)
            sc[r][x["qa_id"]] = float(x["score"])
            e = x.get("error") or ""
            flags[r]["judge_parse_zero"] += e.startswith("judge-parse")
            flags[r]["error_rows"] += bool(e) and not e.startswith("judge-parse")
    return sc, flags


def strata(qs, subset):
    s = {"overall": [q["qa_id"] for q in qs]}
    for ds in C.DS:
        s["dataset:" + ds] = [q["qa_id"] for q in qs if q["_dataset"] == ds]
    for g in sorted({q["_group"] for q in qs}):
        s["group:" + g] = [q["qa_id"] for q in qs if q["_group"] == g]
    s["duration"] = [q["qa_id"] for q in qs if q["_duration"] and not q["_abst"]]
    s["abstention"] = [q["qa_id"] for q in qs if q["_abst"]]
    s["extraction_subset"] = list(subset)
    return s


def main() -> dict:
    qs = C.load_questions()
    subset = json.loads((C.RUNS / "subset.json").read_text())
    sc, flags = load_scores(qs)
    user = {q["qa_id"]: q["user_id"] for q in qs}
    st = strata(qs, subset)
    means = {}
    for r in RUNGS:
        for name, ids in st.items():
            v = [sc[r][i] for i in ids if i in sc[r]]
            if v:
                means.setdefault(name, {})[r] = {"n": len(v), "mean": round(100 * float(np.mean(v)), 2)}
    con = {}
    for a, b in CONTRASTS:
        for name, ids in st.items():
            ids = [i for i in ids if i in sc[a] and i in sc[b]]
            if not ids:
                continue
            d = np.array([sc[a][i] - sc[b][i] for i in ids])
            con.setdefault(f"{a}-{b}", {})[name] = boot_ci(d, np.array([user[i] for i in ids]))
    rules = {}
    c = con.get("R4-R3", {}).get("duration")
    if c:
        rules["1_R4_minus_R3_duration"] = dict(c, rule="timeline enough if mean < 3 or lo <= 0",
                                               timeline_enough=bool(c["mean"] < 3 or c["lo"] <= 0))
    grp = {}
    for name, c in con.get("R5-R1", {}).items():
        if name.startswith("group:") and c["n"] >= 5:
            grp[name] = dict(c, reader_limited=bool(c["mean"] > 20))
    if grp:
        rules["2_R5_minus_R1_by_group"] = grp
    cs, cl = con.get("XS-R0", {}).get("extraction_subset"), con.get("XL-XS", {}).get("extraction_subset")
    if cs and cl:
        rules["3_extraction"] = {"XS-R0": cs, "XL-XS": cl, "worth_building": bool(cs["mean"] >= 8 and cs["lo"] > 0 and cl["mean"] >= -5)}
    out = {"seed": 20261107, "n_boot": 10000, "n_questions": len(qs), "n_users": len({q["user_id"] for q in qs}),
           "rows_per_rung": {r: len(sc[r]) for r in RUNGS}, "flags": flags, "means": means, "contrasts": con, "rules": rules}
    return out


if __name__ == "__main__":
    out = main()
    p = C.RUNS / "metrics.json"
    if "--check" in sys.argv:
        old = json.loads(p.read_text())
        print("MATCH" if old == json.loads(json.dumps(out)) else "MISMATCH")
    else:
        p.write_text(json.dumps(out, indent=1))
        qs = C.load_questions()
        sc, _ = load_scores(qs)
        subset = set(json.loads((C.RUNS / "subset.json").read_text()))
        with open(C.RUNS / "scores.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["qa_id", "dataset", "category", "group", "user", "duration", "extraction_subset"] + RUNGS)
            for q in qs:
                i = q["qa_id"]
                w.writerow([i, q["_dataset"], q["category"], q["_group"], q["user_id"], int(q["_duration"] and not q["_abst"]),
                            int(i in subset)] + [sc[r].get(i, "") for r in RUNGS])
        print("wrote", p)
