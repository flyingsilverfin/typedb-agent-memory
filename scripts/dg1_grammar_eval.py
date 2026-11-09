#!/usr/bin/env python
"""DG1 step 3b: grammar and DT1 resolver vs blind annotator. Metrics -> runs/dg1/grammar_eval.json."""
import json, sys, collections
from datetime import date, timedelta
sys.path.insert(0, "/home/user/typedb-agent-memory")
from tam.dg1.grammar import parse
from tam.dt1.resolver import resolve
R = "/home/user/typedb-agent-memory/"
S = {}; A = {}
for l in open(R + "var/dg1/expr_sample.jsonl"): x = json.loads(l); S[x["id"]] = x
for l in open(R + "var/dg1/annot_output.jsonl"): x = json.loads(l); A[x["id"]] = x
def overlap(a0, a1, b0, b1): return a0 <= b1 and b0 <= a1
rows = []
for i, s in S.items():
    a = A[i]; anc = date.fromisoformat(s["anchor"]); sent = s["sentence"]
    pos = sent.lower().find(s["phrase"].lower()); res = {}
    for name, fn in (("grammar", lambda: [(m.phrase, m.first_day, m.last_day) for m in parse(sent, anc)]),
                     ("dt1", lambda: [(r.phrase, r.date_from, r.date_to) for r in resolve(sent, anc)])):
        hit = None
        for ph, d0, d1 in fn():
            p = sent.lower().find(ph.lower())
            # the mention that covers the sampled phrase
            if ph.lower() in s["phrase"].lower() or s["phrase"].lower() in ph.lower():
                hit = (d0, d1); break
        res[name] = hit
    rows.append(dict(id=i, ds=s["ds"], kind=s["kind"], resolvable=a["resolvable"], ann=(a["first_day"], a["last_day"]),
                     **{k: (None if v is None else (v[0].isoformat(), v[1].isoformat())) for k, v in res.items()}))
out = {"n_sampled": len(rows), "n_annotator_resolvable": sum(r["resolvable"] for r in rows)}
def score(sys_, subset, label):
    rs = [r for r in subset if r["resolvable"]]
    parsed = [r for r in rs if r[sys_]]
    ex = ov = 0
    for r in parsed:
        a0, a1 = map(date.fromisoformat, r["ann"]); b0, b1 = map(date.fromisoformat, r[sys_])
        ex += (a0, a1) == (b0, b1); ov += overlap(a0, a1, b0, b1)
    fp = [r for r in subset if not r["resolvable"] and r[sys_]]
    return dict(resolvable=len(rs), parsed=len(parsed), coverage=len(parsed) / max(1, len(rs)), exact=ex / max(1, len(parsed)), day_overlap=ov / max(1, len(parsed)),
                exact_of_resolvable=ex / max(1, len(rs)), parsed_but_annotator_unresolvable=len(fp))
for sysn in ("grammar", "dt1"):
    out[sysn] = {"all": score(sysn, rows, "all")}
    for ds in sorted({r["ds"] for r in rows}): out[sysn][ds] = score(sysn, [r for r in rows if r["ds"] == ds], ds)
    for k in ("rel", "exp"): out[sysn]["kind_" + k] = score(sysn, [r for r in rows if r["kind"] == k], k)
json.dump(out, open(R + "runs/dg1/grammar_eval.json", "w"), indent=1)
json.dump(rows, open(R + "var/dg1/grammar_eval_rows.json", "w"))
print(json.dumps({k: out[k] for k in ("n_sampled", "n_annotator_resolvable")}), json.dumps(out["grammar"]["all"]), json.dumps(out["dt1"]["all"]))
for ds in sorted({r["ds"] for r in rows}): print(ds, out["grammar"][ds]["day_overlap"], out["grammar"][ds]["coverage"])
# disagreement phrase list for inspection
bad = [r for r in rows if r["resolvable"] and r["grammar"] and r["grammar"] != tuple(r["ann"]) ]
for r in bad[:25]: print(r["id"], S[r["id"]]["phrase"], S[r["id"]]["anchor"], r["ann"], r["grammar"], r["dt1"])
miss = [r for r in rows if r["resolvable"] and not r["grammar"]]
print("MISS", [S[r["id"]]["phrase"] for r in miss])
