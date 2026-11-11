"""EV2 items (no chat model): S1 lists from var/ev2/cap.jsonl; EV-S / EV-L = S1 with EV1's frozen Dated-events block (EV1's extracted events var/ev1/events_{S,L}.jsonl, top 15 by cosine,
tam/ev1/lib.py::render_block, unchanged) prepended -> var/ev2/{S1,EVS,EVL}.jsonl, runs/ev2/items_meta.json.  .venv/bin/python scripts/ev2_items.py"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import dr1_items as DI
from tam.ev1 import lib as E
from tam.night4 import common as C
V, RUNS = ROOT / "var/ev2", ROOT / "runs/ev2"
TOPK = 15
sample = json.load(open(RUNS / "sample.json"))["questions"]
qs = {}
for s in sample:
    for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
        if f'"{s["qa_id"]}"' in line[:200]:
            q = json.loads(line); q["_dataset"] = s["dataset"]; qs[q["qa_id"]] = q; break
caps = {json.loads(l)["key"]: json.loads(l) for l in open(V / "cap.jsonl")}
mps, s1 = {}, {}
for qid, r in caps.items():
    ds = qs[qid]["_dataset"]
    mps.setdefault(ds, DI.Mapper(ds, {q["user_id"] for q in qs.values() if q["_dataset"] == ds}))
    s1[qid] = [C.Item(**i) for i in DI.to_items(mps[ds], r)]
emb = C.embedder()
arms = {"S1": s1}; meta = {}
for name in ("S", "L"):
    tb = [json.loads(l) for l in open(ROOT / "var/ev1" / ("events_%s.jsonl" % name))]
    vec = emb.embed([r["event"] for r in tb])
    byu = {}
    for i, r in enumerate(tb): byu.setdefault(r["user"], []).append(i)
    arm, nev = {}, {}
    for q, d in qs.items():
        ix = byu.get(d["user_id"], [])
        if not ix:
            arm[q] = s1[q]; nev[q] = 0; continue
        qv = emb.embed_queries([d["query"]])[0]
        top = [ix[j] for j in np.argsort(-(vec[ix] @ qv))[:TOPK]]
        arm[q] = [E.render_block([tb[j] for j in top])] + list(s1[q]); nev[q] = len(top)
    arms["EV" + name] = arm
    meta[name] = {"questions_with_block": sum(1 for n in nev.values() if n), "mean_events": round(float(np.mean([n for n in nev.values() if n])), 1)}
for a, d in arms.items():
    with open(V / (a + ".jsonl"), "w") as f:
        for q, its in d.items(): f.write(json.dumps({"qa_id": q, "items": [i.as_dict() for i in its]}, ensure_ascii=True) + "\n")
(RUNS / "items_meta.json").write_text(json.dumps(meta, indent=1)); print(meta)
