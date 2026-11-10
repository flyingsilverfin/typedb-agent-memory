"""Generic Search capture: requests JSONL {key,user_id,query,options} -> replies JSONL {key,ok,ms,response}.
    . var/night3/env.sh; .venv/bin/python scripts/night3_capture.py REQ.jsonl OUT.jsonl"""
import asyncio, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.replay.client import AMLClient


async def main(req, out):
    reqs = [json.loads(l) for l in open(req)]
    async with AMLClient("http://127.0.0.1:8330", token=os.environ.get("TAM_SERVICE_TOKEN")) as c:
        assert await c.health() == 200
        res = []
        for r in reqs:
            x = await c.search({"query": r["query"], "user_id": r["user_id"], "top_k": 100, "options": r.get("options")}, key=r["key"])
            res.append({"key": r["key"], "ok": x.ok, "ms": round(x.latency * 1000, 1), "error": x.error, "response": x.body if x.ok else None})
    with open(out, "w") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("done", len(res), "failed", sum(not x["ok"] for x in res))

asyncio.run(main(sys.argv[1], sys.argv[2]))
