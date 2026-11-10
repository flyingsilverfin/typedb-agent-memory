"""PR1 selection step: the local model sees the top 30 items per question and returns relevant ids (never an answer).
    flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/pr1_select.py
Rows -> var/pr1/selection.jsonl (resumable); compute -> runs/pr1/compute.json['SEL_select']."""
import json, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam import config
from tam.night3 import common as N
from tam.pr1 import lib as P
from tam.tier1.backends import CachedChat, CallCache, make_backend
from tam.ub1 import common as UC

VAR, RUNS = ROOT / "var/pr1", ROOT / "runs/pr1"
VAR.mkdir(parents=True, exist_ok=True)
qs = UC.load_questions(); items = P.s0_items()
chat = CachedChat(make_backend("ollama", N.READER, config.MODEL_URL), CallCache(VAR / "llm_calls.sqlite"), threading.Semaphore(1))
path = VAR / "selection.jsonl"
have = {json.loads(l)["qa_id"] for l in open(path)} if path.exists() else set()
comp_p = RUNS / "compute.json"
for q in qs:
    if q["qa_id"] in have:
        continue
    its = items[q["qa_id"]]
    t0 = time.time()
    c = chat.complete(P.sel_messages(q["query"], its), max_tokens=200, json_mode=True, think=False, temperature=0.0)
    ids = P.parse_ids(c.text, min(P.TOP_N, len(its)))
    rec = c.call_record("select", chat.model)
    s = N.secs_of_call(rec)
    with open(path, "a") as fh:
        fh.write(json.dumps({"qa_id": q["qa_id"], "raw": c.text[:300], "ids": ids, "n_shown": min(P.TOP_N, len(its)), "compute_s": s}) + "\n")
    comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
    e = comp.setdefault("SEL_select", {"compute_s": 0.0, "wall_s": 0.0, "rows": 0, "error_rows": 0})
    e["compute_s"] = round(e["compute_s"] + s, 1); e["wall_s"] = round(e["wall_s"] + time.time() - t0, 1); e["rows"] += 1
    comp_p.write_text(json.dumps(comp, indent=1))
N.log("selection done")
