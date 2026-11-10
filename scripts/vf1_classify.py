"""VF1 step 1: classifier (covered / not covered) on the first 8,192 o200k tokens of each question's S0 folder, then the
'thing' phrase for 'not covered' questions. Stops (exit 3) if precision of 'not covered' over abstention + controls < 0.8.
    flock .../var/mac_chat.lock .venv/bin/python scripts/vf1_classify.py -> var/vf1/classify.jsonl, runs/vf1/classifier.json"""
import json, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam import config
from tam.night3 import common as N
from tam.tier1.backends import CachedChat, CallCache, make_backend
from tam.vf1 import lib as L, data as D
VAR, RUNS = ROOT / "var/vf1", ROOT / "runs/vf1"
samp = json.load(open(RUNS / "sample.json"))
pop = [dict(p, kind="abstention") for p in samp["abstention"]] + [dict(p, kind="control") for p in samp["controls"]]
chat = CachedChat(make_backend("ollama", N.READER, config.MODEL_URL), CallCache(VAR / "llm_calls.sqlite"), threading.Semaphore(1))
path = VAR / "classify.jsonl"
have = {json.loads(l)["qa_id"] for l in open(path)} if path.exists() else set()
cp = RUNS / "compute.json"
def add(s, t0):
    comp = json.loads(cp.read_text()) if cp.exists() else {}
    e = comp.setdefault("VF_classify", {"compute_s": 0.0, "wall_s": 0.0, "rows": 0, "error_rows": 0})
    e["compute_s"] = round(e["compute_s"] + s, 1); e["wall_s"] = round(e["wall_s"] + time.time() - t0, 1); e["rows"] += 1
    cp.write_text(json.dumps(comp, indent=1))
for p in pop:
    if p["qa_id"] in have: continue
    t0 = time.time()
    q = N.question(p["dataset"], p["qa_id"])
    its = D.s0_items(p["qa_id"], p["src"])
    c = chat.complete(L.cls_messages(q["query"], its), max_tokens=8, think=False, temperature=0.0)
    s = N.secs_of_call(c.call_record("cls", chat.model))
    v = L.parse_cls(c.text)
    thing, note = None, None
    if v == "not covered":
        c2 = chat.complete(L.thing_messages(q["query"]), max_tokens=40, think=False, temperature=0.0)
        s += N.secs_of_call(c2.call_record("thing", chat.model))
        thing = c2.text.strip().split("\n")[0][:120]; note = L.note(thing)
    open(path, "a").write(json.dumps({"qa_id": p["qa_id"], "kind": p["kind"], "raw": c.text[:40], "verdict": v, "thing": thing, "note": note, "compute_s": s}) + "\n")
    add(s, t0)
rows = [json.loads(l) for l in open(path)]
kind = {p["qa_id"]: p["kind"] for p in pop}
fl = [r for r in rows if r["verdict"] == "not covered"]
ab = [r for r in rows if r["kind"] == "abstention"]
tp = sum(r["kind"] == "abstention" for r in fl)
res = {"n": len(rows), "flagged": len(fl), "flagged_abstention": tp, "flagged_controls": len(fl) - tp, "abstention_n": len(ab),
       "precision_not_covered": round(tp / len(fl), 3) if fl else None, "recall_not_covered": round(tp / len(ab), 3) if ab else None,
       "unparsed": sum(r["verdict"] is None for r in rows)}
res["proceed"] = bool(fl) and res["precision_not_covered"] >= 0.8
(RUNS / "classifier.json").write_text(json.dumps(res, indent=1)); print(res)
sys.exit(0 if res["proceed"] else 3)
