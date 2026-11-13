"""DR2: one Search per sample question against a running service instance (top_k 100, one at a time) -> var/dr2/cap/<name>.jsonl;
per-Search latency (HTTP, ms) -> runs/dr2/capture_<name>.json.   . var/dr2/env.sh; .venv/bin/python scripts/dr2_capture.py <name> <port> <datasets comma> [--conc 8]"""
import asyncio, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.replay.client import AMLClient
name, port, dss = sys.argv[1], sys.argv[2], set(sys.argv[3].split(","))
conc = int(sys.argv[sys.argv.index("--conc") + 1]) if "--conc" in sys.argv else 1
OUT = ROOT / "var/dr2/cap" / (name + ".jsonl")
async def main():
    sample = [s for s in json.load(open(ROOT / "runs/dr2/sample.json"))["questions"] if s["dataset"] in dss]
    if "--limit" in sys.argv: sample = sample[:int(sys.argv[sys.argv.index("--limit") + 1])]
    want = {s["qa_id"] for s in sample}; qs = {}
    for ds in dss:
        for line in open(ROOT / "data/prepared" / ds / "questions.jsonl"):
            q = json.loads(line)
            if q["qa_id"] in want: qs[q["qa_id"]] = q
    done = {json.loads(l)["key"] for l in open(OUT)} if OUT.exists() else set()
    ms, fails = [], 0
    sem = asyncio.Semaphore(conc)
    async with AMLClient("http://127.0.0.1:%s" % port, token=os.environ.get("TAM_SERVICE_TOKEN")) as c:
        assert await c.health() == 200
        with open(OUT, "a") as f:
            async def one(qid):
                nonlocal fails
                async with sem:
                    q = qs[qid]
                    r = await c.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100, "options": q.get("options")}, key=qid)
                    f.write(json.dumps({"key": qid, "user_id": q["user_id"], "ok": r.ok, "ms": round(r.latency * 1000, 1), "error": r.error, "response": r.body if r.ok else None}, ensure_ascii=True) + "\n"); f.flush()
                    ms.append(r.latency * 1000); fails += (not r.ok)
            await asyncio.gather(*[one(s["qa_id"]) for s in sample if s["qa_id"] not in done])
    if ms:
        meta = {"name": name, "searches": len(ms), "failures": fails, "concurrency": conc, "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
                "p99_ms": round(float(np.percentile(ms, 99)), 1), "mean_ms": round(float(np.mean(ms)), 1), "max_ms": round(max(ms), 1)}
        (ROOT / "runs/dr2" / ("capture_%s.json" % name)).write_text(json.dumps(meta)); print(meta)
asyncio.run(main())
