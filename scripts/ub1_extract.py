"""UB1 extraction ceiling.

    flock var/mac_chat.lock .venv/bin/python scripts/ub1_extract.py local      # X-local: reader model extracts (var/ub1/x_local/NN.json)
    .venv/bin/python scripts/ub1_extract.py items                              # build var/ub1/items/XS.jsonl and XL.jsonl (no model)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.tier1.backends import CachedChat, CallCache, make_backend  # noqa: E402
from tam.ub1 import common as C, extract as X  # noqa: E402

P = C.UB / "x_prompts"


def local():
    ids = json.loads((P / "index.json").read_text())
    chat = CachedChat(make_backend("ollama", config.CHAT_MODEL, config.MODEL_URL), CallCache(C.UB / "llm_calls.sqlite"), None)
    (C.UB / "x_local").mkdir(exist_ok=True)
    comp, t0 = 0.0, time.time()
    for i, qid in enumerate(ids):
        out = C.UB / "x_local" / ("%02d.json" % i)
        c = chat.complete([{"role": "user", "content": (P / ("%02d.txt" % i)).read_text()}], max_tokens=3000, think=False,
                          temperature=0.0)
        out.write_text(c.text)
        m = c.meta or {}
        if not getattr(c, "cached", False):
            comp += m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)
        print(time.strftime("%H:%M:%S"), i, flush=True)
    cp = C.RUNS / "compute.json"
    d = json.loads(cp.read_text()) if cp.exists() else {}
    d["X-local-extraction"] = {"compute_s": round(comp, 1), "wall_s": round(time.time() - t0, 1), "rows": len(ids), "error_rows": 0}
    cp.write_text(json.dumps(d, indent=1))


def build_items():
    ids = json.loads((P / "index.json").read_text())
    stats = {}
    for name, d in (("XS", "x_strong"), ("XL", "x_local")):
        with open(C.UB / "items" / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            nev = nd = nempty = 0
            for i, qid in enumerate(ids):
                items = X.s0_items(qid)
                f = C.UB / d / ("%02d.json" % i)
                evs = X.parse_events(f.read_text()) if f.exists() else []
                tl, dropped = X.build_timeline(evs, items)
                nev += len(evs)
                nd += dropped
                nempty += not tl
                fh.write(json.dumps({"qa_id": qid, "arm": name, "items": tl}, ensure_ascii=False) + "\n")
        stats[name] = {"events": nev, "dropped_undated": nd, "questions_with_empty_timeline": nempty}
    (C.RUNS / "extract_stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    {"local": local, "items": build_items}[sys.argv[1]]()
