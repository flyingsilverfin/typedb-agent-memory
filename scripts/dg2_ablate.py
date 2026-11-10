#!/usr/bin/env python
"""DG2 exploratory ablations on oracle duration (not pre-registered): msg-only candidates, sentences-only, and a ceiling (any valid pair right)."""
import sys, json, pickle
sys.path.insert(0, "/home/user/typedb-agent-memory")
import numpy as np
from tam.dg2.core import *
from tam.dg2.data import load
from tam.dg1.events import gold_numbers, unit_of
R = "/home/user/typedb-agent-memory/"
T, Q, S0, MSG, LAST = load(); TQ = {r["qa_id"]: r for r in T}
P = pickle.load(open(R + "var/dg2/cands.pkl", "rb")); VEC = P["vec"]
res = {}
for variant in ("all", "msg_only", "sent_only"):
    n = ok = right = ceil = 0
    for it in P["items"]:
        r = TQ[it["qa_id"]]
        if it["arm"] != "oracle" or r["cls"] != "duration": continue
        n += 1
        cands = [c for c in it["cands"] if variant == "all" or (variant == "msg_only") == (c["kind"] == "msg")]
        if it["kind"] == "none" or not cands: continue
        unit = unit_of(r["query"], str(r["answer"])); g = gold_numbers(r["answer"])
        M = np.stack([VEC[c["text"]] for c in cands]); ph = it["phrases"]
        sA = M @ VEC[ph[0]]; sB = M @ VEC[ph[1]] if len(ph) > 1 else None
        if sB is None: continue
        s = solve_pair(cands, sA, sB, it["kind"], unit, r["query"], question_period(r["query"], cands[0]["day"]), None)
        if s["status"] != "ok": continue
        ok += 1; right += any(abs(s["val"] - x) <= 1 for x in g)
        if variant == "all":      # ceiling: does any pair of candidates give a right value?
            ords = [c["day"].toordinal() for c in cands]; hit = False
            for a in range(len(cands)):
                for b in range(len(cands)):
                    if a != b and any(abs(compute(abs(ords[a] - ords[b]), unit) - x) <= 1 for x in g): hit = True; break
                if hit: break
            ceil += hit
    res[variant] = dict(n=n, computed=ok, right=right, ceiling_any_pair=ceil if variant == "all" else None)
json.dump(res, open(R + "runs/dg2/ablation.json", "w"), indent=1); print(res)
