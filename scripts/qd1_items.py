"""QD1 step 3: interleave sub-query captures into the QD arm. Captures: var/qd1/captures/s0_<B>.jsonl (keys <qid>#<k>).
    . var/night3/env.sh; .venv/bin/python scripts/qd1_items.py -> var/qd1/items/QD.jsonl, runs/qd1/items_meta.json"""
import json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import dr1_items as DI
from tam.qd1 import lib as L
samp = json.load(open(ROOT / "runs/qd1/sample.json"))
sub = {json.loads(l)["qa_id"]: json.loads(l) for l in open(ROOT / "var/qd1/subqueries.jsonl")}
BUD = {"locomo_refined": 24000, "longmemeval_s": 30000, "beam_100k": 30000, "beam_1m": 30000}
caps = {}
for B in (24000, 30000):
    p = ROOT / f"var/qd1/captures/s0_{B}.jsonl"
    if p.exists():
        for l in open(p):
            x = json.loads(l); caps[x["key"]] = x
by = defaultdict(list)
for q in samp["targeted"] + samp["controls"]:
    by[q["dataset"]].append(q["qa_id"])
(ROOT / "var/qd1/items").mkdir(exist_ok=True)
out = open(ROOT / "var/qd1/items/QD.jsonl", "w")
meta = {"n": 0, "mean_subqueries": 0, "missing": 0, "mean_items": 0}
for ds, qids in by.items():
    mp = DI.Mapper(ds, {sub[q]["user_id"] for q in qids})
    for qid in qids:
        lists = []
        for k in range(len(sub[qid]["subqueries"])):
            r = caps.get(f"{qid}#{k}")
            if r and r["ok"]:
                lists.append(r["response"]["data"])
        if not lists:
            meta["missing"] += 1; continue
        merged = L.interleave(lists)
        items = [{"content": d["content"], "message_ids": mp.bases(d["id"]), "score": d.get("score", 0.0)} for d in merged]
        out.write(json.dumps({"qa_id": qid, "items": items}, ensure_ascii=True) + "\n")
        meta["n"] += 1; meta["mean_subqueries"] += len(lists); meta["mean_items"] += len(items)
out.close()
for k in ("mean_subqueries", "mean_items"):
    meta[k] = round(meta[k] / max(1, meta["n"]), 2)
(ROOT / "runs/qd1/items_meta.json").write_text(json.dumps(meta)); print(meta)
