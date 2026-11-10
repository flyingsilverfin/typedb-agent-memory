"""UB1 answer runs: reader + judge over one rung's items (docs/UB1.md), Tier 1 reader/judge exactly as DR1.

    flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/ub1_run.py R1 [R2 ...]
    ... scripts/ub1_run.py XS XL            # extraction-ceiling rungs, items from var/ub1/items/XS.jsonl / XL.jsonl

Rows go to var/ub1/answers/<rung>.jsonl (dataset text). Per-rung compute seconds (Ollama load + prompt eval + generation of
uncached calls, as DR1) are appended to runs/ub1/compute.json. No score is printed.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.tier1 import items as items_mod  # noqa: E402
from tam.tier1.backends import CachedChat, CallCache, make_backend  # noqa: E402
from tam.tier1.run import RunSpec, judge_question, read_question, items_sha256  # noqa: E402
from tam.ub1 import common as C  # noqa: E402

BUDGET = {"locomo_refined": 24000, "longmemeval_s": 30000, "beam_100k": 30000, "beam_1m": 30000}
READER, JUDGE = config.CHAT_MODEL, "qwen3:14b-q8_0"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def secs(r: dict) -> float:
    s = 0.0
    for c in [r.get("reader_call")] + list((r.get("judge") or {}).get("calls", [])):
        if c and not c.get("cached"):
            m = c.get("meta") or {}
            s += m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)
    return s


def main() -> int:
    rungs = sys.argv[1:]
    qs = {q["qa_id"]: q for q in C.load_questions()}
    cache = CallCache(C.UB / "llm_calls.sqlite")
    sem = threading.Semaphore(1)
    reader = CachedChat(make_backend("ollama", READER, config.MODEL_URL), cache, sem)
    judge = CachedChat(make_backend("ollama", JUDGE, config.MODEL_URL), cache, sem)
    comp_path = C.RUNS / "compute.json"
    for rung in rungs:
        items = items_mod.load_items(C.UB / "items" / f"{rung}.jsonl")
        path = C.UB / "answers" / f"{rung}.jsonl"
        have = {}
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                have[r["qa_id"]] = r
        todo = []
        for qid, its in items.items():
            h = have.get(qid)
            if h and (not h.get("error") or h["error"].startswith("judge-parse")) and h.get("items_sha256") == items_sha256(its):
                continue
            todo.append((qs[qid], its))
        log(rung, "todo", len(todo))
        tok: dict = {}
        specs = {}

        def spec(q):
            ds = q["_dataset"]
            return specs.setdefault(ds, RunSpec(dataset=ds, arm=rung, budget=BUDGET[ds], concurrency=1, top_k=100))

        t0 = time.time()
        rows = [read_question(spec(q), q, its, reader, tok) for q, its in todo]
        log(" readers done %.0f s wall" % (time.time() - t0))
        rows = [judge_question(spec(q), q, r, judge) for (q, its), r in zip(todo, rows)]
        log(" judges done %.0f s wall" % (time.time() - t0))
        with open(path, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=True) + "\n")
        comp = json.loads(comp_path.read_text()) if comp_path.exists() else {}
        e = comp.setdefault(rung, {"compute_s": 0.0, "wall_s": 0.0, "rows": 0, "error_rows": 0})
        e["compute_s"] = round(e["compute_s"] + sum(secs(r) for r in rows), 1)
        e["wall_s"] = round(e["wall_s"] + time.time() - t0, 1)
        e["rows"] += len(rows)
        e["error_rows"] = sum(1 for r in rows if r.get("error") and not r["error"].startswith("judge-parse"))
        comp_path.write_text(json.dumps(comp, indent=1))
        log(" %s compute %.0f s, error rows %d; all rungs so far %.0f s" % (
            rung, e["compute_s"], e["error_rows"], sum(v["compute_s"] for v in comp.values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
