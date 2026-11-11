"""VG2: one Search per sample question against the running service (TAM_DATES on, budget 30000, top_k 100) -> var/vg2/cap.jsonl; per-Search latency in runs/vg2/capture.json.
 . var/night3/env.sh; .venv/bin/python scripts/vg2_capture.py [sample.json] [out.jsonl]"""
import asyncio, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.replay.client import AMLClient
SAMPLE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/vg2/sample.json"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "var/vg2/cap.jsonl"
async def main():
    sample = json.load(open(SAMPLE))["questions"]
    done = {json.loads(l)["key"] for l in open(OUT)} if OUT.exists() else set()
    qs = {}
    for s in sample:
        if s["qa_id"] in done: continue
        for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
            if f'"{s["qa_id"]}"' in line[:200]:
                qs[s["qa_id"]] = json.loads(line); break
    ms = []
    async with AMLClient("http://127.0.0.1:8330", token=os.environ.get("TAM_SERVICE_TOKEN")) as c:
        assert await c.health() == 200
        with open(OUT, "a") as f:
            for qid, q in qs.items():
                r = await c.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100, "options": q.get("options")}, key=qid)
                f.write(json.dumps({"key": qid, "user_id": q["user_id"], "ok": r.ok, "ms": round(r.latency * 1000, 1), "error": r.error, "response": r.body if r.ok else None}) + "\n"); f.flush()
                ms.append(r.latency * 1000)
    if ms:
        import numpy as np
        p = Path(str(OUT.parent / "..") ).resolve()
        meta = {"searches": len(ms), "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)), "max_ms": max(ms), "mean_ms": float(np.mean(ms))}
        (ROOT / "runs" / OUT.parent.name / ("capture_%s.json" % OUT.stem)).write_text(json.dumps(meta)); print(meta)
asyncio.run(main())
