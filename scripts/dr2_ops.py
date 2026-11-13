"""DR2 operational checks for BEST (docs/DR2.md). Metrics only.
  . var/dr2/env.sh; .venv/bin/python scripts/dr2_ops.py restart-check   stop services, restart TypeDB (development mode), start the BEST service (budget 12000),
        time to ready, first Search, then every non-LoCoMo sample Search again and compare with the earlier capture best12 (ids, contents, scores) -> runs/dr2/ops_restart.json
  . var/dr2/env.sh; .venv/bin/python scripts/dr2_ops.py latency         Search latency over HTTP on the sample (non-LoCoMo), one at a time and 8 in flight, for
        old (dates off), dat (dates on) and best (gated), each pass done twice (second = warm sentence cache)  -> runs/dr2/ops_latency.json"""
import asyncio, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from tam.replay.client import AMLClient
import dr2_ingest as ING
OUT = ROOT / "runs/dr2"
NB = ("longmemeval_s", "beam_100k", "beam_1m")
def sh(cmd):
    t = time.time(); r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True); return r.returncode, time.time() - t
def wait_http(url, timeout=900.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try: urllib.request.urlopen(url, timeout=3).read(); return time.time() - t0
        except Exception: time.sleep(0.5)
    return float("nan")
def questions():
    sample = [s for s in json.load(open(OUT / "sample.json"))["questions"] if s["dataset"] in NB]
    want = {s["qa_id"] for s in sample}; qs = {}
    for ds in NB:
        for line in open(ROOT / "data/prepared" / ds / "questions.jsonl"):
            q = json.loads(line)
            if q["qa_id"] in want: qs[q["qa_id"]] = q
    return [qs[s["qa_id"]] for s in sample]
async def pass_(url, qs, conc):
    lat = []; sem = asyncio.Semaphore(conc)
    async with AMLClient(url, token=os.environ.get("TAM_SERVICE_TOKEN")) as c:
        async def one(q):
            async with sem:
                r = await c.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100, "options": q.get("options")}, key=q["qa_id"])
                lat.append((r.latency * 1000, r.ok))
        await asyncio.gather(*[one(q) for q in qs])
    ms = [x for x, ok in lat if ok]
    return {"n": len(lat), "failures": sum(1 for _, ok in lat if not ok), "p50_ms": ING.pct(ms, 50), "p95_ms": ING.pct(ms, 95), "p99_ms": ING.pct(ms, 99), "mean_ms": round(float(np.mean(ms)), 1)}
async def latency():
    qs = questions(); res = {}
    for name, port in (("old", 8350), ("dat", 8351), ("best", 8352)):
        for conc in (1, 8):
            for rep in ("first", "second"):
                res["%s_conc%d_%s" % (name, conc, rep)] = await pass_("http://127.0.0.1:%d" % port, qs, conc)
    (OUT / "ops_latency.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
async def restart():
    res = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resources_before": ING.snapshot()}
    for n in ("old12", "dat12", "best12", "old24", "dat24", "best24", "dat30", "best30", "ops"): sh([str(ROOT / "scripts/dr2_serve.sh"), "stop", n])
    rc, secs = sh([str(ROOT / ".venv/bin/python"), "-m", "server.ctl", "restart"])
    res["typedb_restart"] = {"rc": rc, "ctl_seconds": round(secs, 1)}
    rc, secs = sh([str(ROOT / "scripts/dr2_serve.sh"), "start", "ops", "8360", "12000", "1", "gated"])
    res["service_start"] = {"rc": rc, "seconds_to_health": round(secs, 1)}
    res["resources_after_restart"] = ING.snapshot()
    qs = questions()
    old = {d["key"]: d for d in map(json.loads, open(ROOT / "var/dr2/cap/best12.jsonl"))}
    lat, same, diff = [], 0, []
    async with AMLClient("http://127.0.0.1:8360", token=os.environ.get("TAM_SERVICE_TOKEN")) as c:
        for i, q in enumerate(qs):
            r = await c.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100, "options": q.get("options")}, key=q["qa_id"])
            lat.append(r.latency * 1000)
            if i == 0: res["first_search_ms"] = round(r.latency * 1000, 1)
            ok = r.ok and [(d["id"], d["content"], d["score"]) for d in r.body["data"]] == [(d["id"], d["content"], d["score"]) for d in old[q["qa_id"]]["response"]["data"]]
            same += int(ok)
            if not ok: diff.append(q["qa_id"])
    res["searches_after_restart"] = {"n": len(qs), "identical_to_earlier_capture": same, "different": diff, "p50_ms": ING.pct(lat, 50), "p99_ms": ING.pct(lat, 99), "max_ms": round(max(lat), 1)}
    res["resources_after_searches"] = ING.snapshot()
    sh([str(ROOT / "scripts/dr2_serve.sh"), "stop", "ops"])
    (OUT / "ops_restart.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("typedb_restart", "service_start", "first_search_ms", "searches_after_restart")}))
if __name__ == "__main__":
    asyncio.run(restart() if sys.argv[1] == "restart-check" else latency())
