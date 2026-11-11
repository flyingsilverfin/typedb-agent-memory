"""EV1 extraction.
    .venv/bin/python scripts/ev1_extract.py batches            # var/ev1/batches/bNN.txt (+ index.json), 100 mentions per Sonnet batch, 8 per local call
    flock var/mac_chat.lock .venv/bin/python scripts/ev1_extract.py local   # L: qwen3:30b under the lock -> var/ev1/events_L.jsonl, compute in runs/ev1/compute.json
Sonnet results are JSON files var/ev1/sonnet/bNN.json = {"events":[{"id": <k>, "event": "..."}]} with k the 1-based number in the batch file."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam import config
from tam.ev1 import lib as E
from tam.tier1.backends import CachedChat, CallCache, make_backend
V = ROOT / "var/ev1"
men = [json.loads(l) for l in open(V / "mentions.jsonl")]
mode = sys.argv[1]
if mode == "batches":
    (V / "batches").mkdir(exist_ok=True); (V / "sonnet").mkdir(exist_ok=True)
    idx = []
    for b in range(0, len(men), 100):
        part = men[b:b + 100]
        (V / "batches" / ("b%02d.txt" % (b // 100))).write_text(E.SYSTEM + "\n\nMentions:\n" + E.prompt_block(part))
        idx.append([m["id"] for m in part])
    (V / "batches/index.json").write_text(json.dumps(idx)); print(len(idx), "batches")
elif mode == "local":
    chat = CachedChat(make_backend("ollama", config.CHAT_MODEL, config.MODEL_URL), CallCache(ROOT / "var/night4/llm_calls.sqlite"), None)
    done = {}
    p = V / "events_L.jsonl"
    if p.exists():
        for l in open(p):
            r = json.loads(l); done[r["id"]] = r
    comp, t0, wall0 = 0.0, time.time(), time.time()
    with open(p, "a") as fo:
        for b in range(0, len(men), 8):
            part = [m for m in men[b:b + 8] if m["id"] not in done]
            if not part:
                continue
            c = chat.complete([{"role": "system", "content": E.SYSTEM}, {"role": "user", "content": "Mentions:\n" + E.prompt_block(part)}],
                              max_tokens=700, think=False, temperature=0.0, json_mode=True)
            ev = E.parse_events(c.text)
            m_ = c.meta or {}
            if not getattr(c, "cached", False):
                comp += m_.get("load_s", 0.0) + m_.get("prompt_eval_s", 0.0) + m_.get("eval_s", 0.0)
            for k, m in enumerate(part, 1):
                fo.write(json.dumps({"id": m["id"], "event": ev.get(k, "")}) + "\n")
            fo.flush()
            if (b // 8) % 10 == 0:
                print(time.strftime("%H:%M:%S"), b, round(comp), flush=True)
    cp = ROOT / "runs/ev1/compute.json"
    d = json.loads(cp.read_text()) if cp.exists() else {}
    d["extract-L"] = {"compute_s": round(comp, 1), "wall_s": round(time.time() - wall0, 1), "rows": len(men), "error_rows": 0}
    cp.write_text(json.dumps(d, indent=1))
