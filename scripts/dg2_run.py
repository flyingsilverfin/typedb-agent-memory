#!/usr/bin/env python
"""DG2 step B: score, constrain, gate, evaluate. Reads var/dg2/cands.pkl. Rows -> var/dg2/rows.json; metrics -> runs/dg2/results.json."""
import sys, json, pickle, collections
from datetime import date
sys.path.insert(0, "/home/user/typedb-agent-memory")
import numpy as np
from tam.dg2.core import *
from tam.dg2.data import load
from tam.dg1.events import gold_numbers, unit_of, toks
R = "/home/user/typedb-agent-memory/"
T, Q, S0, MSG, LAST = load(); TQ = {r["qa_id"]: r for r in T}
P = pickle.load(open(R + "var/dg2/cands.pkl", "rb")); VEC = P["vec"]
users = sorted({Q[r["qa_id"]]["user_id"] for r in T}); uidx = {u: i for i, u in enumerate(users)}
G4 = [l.split(",")[0] for l in open("/home/user/research/aml-typedb-memory/deck/failures.csv") if ",G4_TCALC," in l]
rows = []
for it in P["items"]:
    r = TQ[it["qa_id"]]; q = Q[it["qa_id"]]; u = q["user_id"]; cands = it["cands"]; kind = it["kind"]; ph = it["phrases"]
    unit = unit_of(r["query"], str(r["answer"]))
    row = dict(qa_id=it["qa_id"], arm=it["arm"], ds=r["ds"], cls=r["cls"], dev=uidx[u] % 2 == 1, unit=unit, kind=kind, ncand=len(cands),
               s0=S0[it["qa_id"]]["score"] if it["qa_id"] in S0 else None, ok=False, margin=-9.0, right=False)
    rows.append(row)
    if kind == "none" or not cands: row["status"] = "unparsed" if kind == "none" else "nocand"; continue
    if r["cls"] == "ordering" and kind != "or": row["status"] = "ordering_not_two_way"; continue
    M = np.stack([VEC[c["text"]] for c in cands])
    sA = M @ VEC[ph[0]]; sB = M @ VEC[ph[1]] if len(ph) > 1 else None
    if len(ph) == 1 and kind not in ("since", "ago"): row["status"] = "single_no_anchor_kind"; continue
    anchor = MSG_ANCH = None
    # question anchor: latest user message of the user (DG1 proxy)
    anchor = LAST.get(u)
    first_day = min(c["day"] for c in cands)
    period = question_period(r["query"], anchor or first_day)
    s = solve_pair(cands, sA, sB, kind, unit, r["query"], period, anchor)
    row["status"] = s["status"]
    if s["status"] != "ok": continue
    row["ok"] = True; row["margin"] = s["margin"]; row["period"] = bool(period)
    row["pick_src"] = [cands[s["i"]]["kind"], cands[s["j"]]["kind"] if s["j"] is not None else None]
    if r["cls"] == "duration":
        g = gold_numbers(r["answer"]); row["val"] = s["val"]; row["gold"] = g
        row["exact"] = s["val"] in g if g else False; row["right"] = any(abs(s["val"] - x) <= 1 for x in g) if g else False
    else:
        d0, d1 = cands[s["i"]]["day"], cands[s["j"]]["day"]
        ql = r["query"].lower()
        later = any(w in ql for w in ("last", "later", "latest", "more recently", "most recently", "after")) and not any(w in ql for w in ("first", "earlier", "earliest"))
        pick = 1 if ((d1 > d0) == later) else 0
        gold_t = set(toks(" ".join(r["answer"]) if isinstance(r["answer"], list) else str(r["answer"])))
        sc = [len(set(toks(p)) & gold_t) / (len(set(toks(p))) or 1) for p in ph[:2]]
        row["right"] = sc[pick] > sc[1 - pick]; row["exact"] = row["right"]
json.dump(rows, open(R + "var/dg2/rows.json", "w"))

def plain(sub):
    n = len(sub); ok = [x for x in sub if x["ok"]]
    return dict(n=n, computed=len(ok), right=sum(x["right"] for x in ok), exact=sum(x["exact"] for x in ok), rate=round(sum(x["right"] for x in ok) / max(1, n), 3))
out = {"G4_ids": len(G4), "tau": {}}
TAU = {}
for arm in ("oracle", "real"):
    for cls in ("duration", "ordering"):
        sub = [x for x in rows if x["arm"] == arm and x["cls"] == cls]
        TAU[(arm, cls)] = pick_tau([x for x in sub if x["dev"]]); out["tau"][f"{arm}/{cls}"] = TAU[(arm, cls)]
for arm in ("oracle", "real"):
    for cls in ("duration", "ordering"):
        sub = [x for x in rows if x["arm"] == arm and x["cls"] == cls]; tau = TAU[(arm, cls)]
        o = {"ungated": {"all": plain(sub)}, "gated": {}}
        for ds in sorted({x["ds"] for x in sub}): o["ungated"][ds] = plain([x for x in sub if x["ds"] == ds])
        for name, f in (("dev", lambda x: x["dev"]), ("even_heldout", lambda x: not x["dev"]), ("full", lambda x: True)):
            o["gated"][name] = gate_stats([x for x in sub if f(x)], tau)
        for ds in sorted({x["ds"] for x in sub}): o["gated"]["full/" + ds] = gate_stats([x for x in sub if x["ds"] == ds], tau)
        o["margin_curve_full"] = {str(t): gate_stats(sub, t) for t in GRID}
        out[f"{arm}/{cls}"] = o
        if arm == "real":
            ok0 = [x for x in sub if x["s0"] == 1.0]
            em = [x for x in ok0 if x["ok"] and x["margin"] >= tau]
            out[f"B4/{cls}"] = dict(s0_correct=len(ok0), gated_emitted=len(em), agree=sum(x["right"] for x in em), silent=len(ok0) - len(em),
                                    silent_or_agree=(len(ok0) - len(em) + sum(x["right"] for x in em)) / max(1, len(ok0)),
                                    ungated_computed=sum(x["ok"] for x in ok0), ungated_right=sum(x["right"] for x in ok0 if x["ok"]))
            out["real_s0_on_sample"] = dict(n=len(sub), s0_correct=len(ok0))
for arm in ("oracle", "real"):
    g = [x for x in rows if x["arm"] == arm and x["qa_id"] in G4]
    out[f"G4/{arm}"] = dict(rows=len(g), computed=sum(x["ok"] for x in g), right=sum(x["right"] for x in g if x["ok"]),
                            gated_emitted=sum(x["ok"] and x["margin"] >= TAU[(arm, x["cls"])] for x in g),
                            gated_right=sum(x["right"] for x in g if x["ok"] and x["margin"] >= TAU[(arm, x["cls"])]), ids_right=[x["qa_id"] for x in g if x["right"]])
out["status_counts"] = {f"{a}/{c}": dict(collections.Counter(x["status"] for x in rows if x["arm"] == a and x["cls"] == c)) for a in ("oracle", "real") for c in ("duration", "ordering")}
out["src_of_picks_oracle_duration_ok"] = dict(collections.Counter(tuple(x["pick_src"]) for x in rows if x["ok"] and x["arm"] == "oracle" and x["cls"] == "duration"))
out["src_of_picks_oracle_duration_ok"] = {str(k): v for k, v in out["src_of_picks_oracle_duration_ok"].items()}
json.dump(out, open(R + "runs/dg2/results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "status_counts" and not k.endswith("ordering") and not k.endswith("duration")}, indent=1)[:2500])
for a in ("oracle", "real"):
    c = out[f"{a}/duration"]; print(a, "dur ungated", c["ungated"]["all"], "gated", {k: c["gated"][k] for k in ("dev", "even_heldout", "full")})
    c = out[f"{a}/ordering"]; print(a, "ord ungated", c["ungated"]["all"], "gated full", c["gated"]["full"])
