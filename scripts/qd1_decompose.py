"""QD1 step 1: the local model rewrites each question into <=3 sub-queries (never answers). Under the Mac lock.
-> var/qd1/subqueries.jsonl, runs/qd1/compute.json['QD_decompose']"""
import json, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam import config
from tam.night3 import common as N
from tam.qd1 import lib as L
from tam.tier1.backends import CachedChat, CallCache, make_backend
from tam.ub1 import common as UC
VAR, RUNS = ROOT / "var/qd1", ROOT / "runs/qd1"
samp = json.load(open(RUNS / "sample.json"))
ids = [q["qa_id"] for q in samp["targeted"] + samp["controls"]]
qs = {q["qa_id"]: q for q in UC.load_questions()}
chat = CachedChat(make_backend("ollama", N.READER, config.MODEL_URL), CallCache(VAR / "llm_calls.sqlite"), threading.Semaphore(1))
path = VAR / "subqueries.jsonl"
have = {json.loads(l)["qa_id"] for l in open(path)} if path.exists() else set()
for qid in ids:
    if qid in have: continue
    q = qs[qid]; t0 = time.time()
    c = chat.complete(L.messages(q["query"]), max_tokens=250, json_mode=True, think=False, temperature=0.0)
    s = N.secs_of_call(c.call_record("decompose", chat.model))
    sq = L.parse(c.text, q["query"])
    open(path, "a").write(json.dumps({"qa_id": qid, "user_id": q["user_id"], "dataset": q["_dataset"], "raw": c.text[:400], "subqueries": sq, "options": q.get("options"), "compute_s": s}) + "\n")
    cp = RUNS / "compute.json"
    comp = json.loads(cp.read_text()) if cp.exists() else {}
    e = comp.setdefault("QD_decompose", {"compute_s": 0.0, "wall_s": 0.0, "rows": 0, "error_rows": 0})
    e["compute_s"] = round(e["compute_s"] + s, 1); e["wall_s"] = round(e["wall_s"] + time.time() - t0, 1); e["rows"] += 1
    cp.write_text(json.dumps(comp, indent=1))
print("done")
