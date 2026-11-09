#!/usr/bin/env python
"""DG1 step 4: computed answers for duration/ordering questions. Oracle = gold evidence messages; real = S0 kept messages (DR1 sample).
Rows (with text-derived fields) -> var/dg1/compute_rows.json; metrics -> runs/dg1/computed.json."""
import json, sys, ast, collections, csv
from datetime import date, timedelta
sys.path.insert(0, "/home/user/typedb-agent-memory")
from tam.dg1.grammar import parse
from tam.dg1.events import *
from tam.dt1.resolver import anchor_date, date_only_shifted
R = "/home/user/typedb-agent-memory/"
T = [r for r in json.load(open(R + "var/dg1/temporal_questions.json")) if r["cls"] in ("duration", "ordering")]
Q = {}
for ds in ["locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"]:
    for l in open(f"{R}data/prepared/{ds}/questions.jsonl"):
        q = json.loads(l); Q[q["qa_id"]] = q
S0 = {}
for ds in ["locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"]:
    for l in open(f"{R}var/dr1/work/answers/{ds}_S0.jsonl"):
        a = json.loads(l); S0[a["qa_id"]] = a
need, users = set(), set()
for r in T:
    q = Q[r["qa_id"]]; need.update(q["evidence"]); users.add(q["user_id"])
    if r["qa_id"] in S0: need.update(S0[r["qa_id"]]["kept_message_ids"])
MSG, LAST = {}, {}
for ds in ["locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"]:
    for l in open(f"{R}data/prepared/{ds}/adds.jsonl"):
        a = json.loads(l); u = a["user_id"]
        ids = a.get("_message_ids") or []
        if isinstance(ids, str): ids = ast.literal_eval(ids)
        tss = [m["timestamp"] for m in a["messages"]]; sh = date_only_shifted(tss)
        for i, m in enumerate(a["messages"]):
            if m["role"] == "user" and u in users: LAST[u] = max(LAST.get(u, 0), m["timestamp"])
            if i < len(ids) and ids[i] in need:
                MSG[ids[i]] = dict(text=m["content"], day=anchor_date(m["timestamp"], shifted=sh), user=u)
print("messages", len(MSG), "need", len(need))

def event_day(text, msg_day, phrase, mode):
    if mode == "msgdate": return msg_day, "msgdate"
    scope = text
    if mode == "sentence":
        ss = sentences(text)
        if ss: scope = max(ss, key=lambda s: sent_score(phrase, s))
    for m in parse(scope, msg_day):
        if (m.end - m.start).days == 1: return m.first_day, "mention"
    return msg_day, "msgdate"

def solve(r, cand_ids, mode):
    q = r["query"]; gold = r["answer"]; kind, ph = split_events(q)
    cands = [(i, MSG[i]) for i in cand_ids if i in MSG]
    if not cands or kind == "none": return dict(status="unparsed", kind=kind)
    M = Matcher([c[1]["text"] for c in cands])
    u = Q[r["qa_id"]]["user_id"]
    days, picks = [], []
    prev = -1
    for p in ph[:2]:
        i, s = M.best(p, exclude=prev if len(ph) > 1 else -1)
        if i is None: return dict(status="nomatch", kind=kind)
        d, how = event_day(cands[i][1]["text"], cands[i][1]["day"], p, mode)
        days.append(d); picks.append((cands[i][0], how)); prev = i
    if kind in ("since", "ago") or len(days) == 1:
        if u not in LAST: return dict(status="noanchor", kind=kind)
        days.append(anchor_date(LAST[u]))
    return dict(status="ok", kind=kind, days=[d.isoformat() for d in days], picks=picks, phrases=ph)

rows = []
for r in T:
    q = Q[r["qa_id"]]
    row = dict(qa_id=r["qa_id"], ds=r["ds"], cls=r["cls"], gold_nums=gold_numbers(r["answer"]) if r["cls"] == "duration" else None)
    unit = unit_of(r["query"], str(r["answer"])); row["unit"] = unit
    for arm, ids in (("oracle", q["evidence"]), ("real", S0[r["qa_id"]]["kept_message_ids"] if r["qa_id"] in S0 else None)):
        if ids is None: continue
        for mode in ("message", "sentence", "msgdate"):
            s = solve(r, ids, mode); row[f"{arm}_{mode}"] = s
            if s["status"] != "ok": continue
            d0, d1 = date.fromisoformat(s["days"][0]), date.fromisoformat(s["days"][1])
            if r["cls"] == "duration":
                val = compute((d1 - d0).days, unit); s["value"] = val
                g = row["gold_nums"]
                s["exact"] = val in g if g else None
                s["pm1"] = any(abs(val - x) <= 1 for x in g) if g else None
            else:
                if len(s["days"]) != 2 or s["kind"] != "or": s["status"] = "ordering_not_two_way"; continue
                ql = r["query"].lower()
                later = any(w in ql for w in ("last", "later", "latest", "more recently", "most recently", "after")) and not any(w in ql for w in ("first", "earlier", "earliest"))
                pick = 1 if ((d1 > d0) == later) else 0
                if d0 == d1: pick = 0
                gold_t = set(toks(" ".join(r["answer"]) if isinstance(r["answer"], list) else str(r["answer"])))
                sc = [len(set(toks(p)) & gold_t) / (len(set(toks(p))) or 1) for p in s["phrases"][:2]]
                s["pm1"] = s["exact"] = sc[pick] > sc[1 - pick]
    if r["qa_id"] in S0: row["s0_score"] = S0[r["qa_id"]]["score"]
    rows.append(row)
json.dump(rows, open(R + "var/dg1/compute_rows.json", "w"))

G4 = [l.split(",")[0] for l in open("/home/user/research/aml-typedb-memory/deck/failures.csv") if ",G4_TCALC," in l]
def acc(sub, key):
    n = len(sub); ok = [x for x in sub if x.get(key, {}).get("status") == "ok"]
    return dict(n=n, computed=len(ok), exact=sum(bool(x[key].get("exact")) for x in ok), pm1=sum(bool(x[key].get("pm1")) for x in ok),
                pm1_rate=sum(bool(x[key].get("pm1")) for x in ok) / max(1, n), pm1_of_computed=sum(bool(x[key].get("pm1")) for x in ok) / max(1, len(ok)))
out = {"G4_ids": len(G4)}
for cls in ("duration", "ordering"):
    for mode in ("message", "sentence", "msgdate"):
        k = f"oracle_{mode}"; out[f"oracle/{cls}/{mode}"] = {"all": acc([x for x in rows if x["cls"] == cls], k)}
        for ds in sorted({x["ds"] for x in rows}): out[f"oracle/{cls}/{mode}"][ds] = acc([x for x in rows if x["cls"] == cls and x["ds"] == ds], k)
        sam = [x for x in rows if x["cls"] == cls and "real_message" in x]; k = f"real_{mode}"
        out[f"real/{cls}/{mode}"] = {"all": acc(sam, k)}
        for ds in sorted({x["ds"] for x in sam}): out[f"real/{cls}/{mode}"][ds] = acc([x for x in sam if x["ds"] == ds], k)
        out[f"s0_judged/{cls}"] = {"n": len(sam), "s0_correct": sum(x["s0_score"] == 1.0 for x in sam)}
        # no-harm: S0-correct
        ok0 = [x for x in sam if x["s0_score"] == 1.0]
        out[f"noharm/{cls}/{mode}"] = acc(ok0, k)
        out[f"G4/{mode}"] = {"real": acc([x for x in rows if x["qa_id"] in G4], f"real_{mode}"), "oracle": acc([x for x in rows if x["qa_id"] in G4], f"oracle_{mode}"),
                             "in_rows": sum(x["qa_id"] in {y["qa_id"] for y in rows} for x in rows if x["qa_id"] in G4), "not_duration_or_ordering": [g for g in G4 if g not in {y["qa_id"] for y in rows}]}
json.dump(out, open(R + "runs/dg1/computed.json", "w"), indent=1)
for k, v in out.items():
    if "message" in k or "sentence" in k or k.startswith("s0") or k.startswith("G4_"): print(k, json.dumps(v if not isinstance(v, dict) or "all" not in v else v["all"])[:300])
