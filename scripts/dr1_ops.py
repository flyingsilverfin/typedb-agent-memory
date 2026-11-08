"""DR1 operational checks that need a restart (docs/DR1.md, operational section). Metrics only.

    . var/dr1/env.sh; .venv/bin/python scripts/dr1_ops.py restart-check

Stops the service, restarts TypeDB (python -m server.ctl restart), times how long TypeDB and then the service take to
answer, runs the first Search and then every BEAM 1M sample Search again with the same configuration as the earlier
capture `both_30000`, and compares each reply (ids, contents, scores) with that capture. Writes runs/dr1/ops_restart.json.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tam import config  # noqa: E402
from tam.replay.client import AMLClient  # noqa: E402
import dr1_ingest as ING  # noqa: E402

OUT = ROOT / "runs" / "dr1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd: list) -> tuple[int, float]:
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return r.returncode, time.time() - t


def wait_http(url: str, timeout: float = 900.0) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=3).read()
            return time.time() - t0
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    return float("nan")


async def run() -> int:
    res = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res["resources_before"] = ING.snapshot()
    sh([str(ROOT / "scripts" / "dr1_serve.sh"), "stop"])
    rc, secs = sh([str(ROOT / ".venv" / "bin" / "python"), "-m", "server.ctl", "restart"])
    res["typedb_restart"] = {"rc": rc, "ctl_seconds": round(secs, 1)}
    rc, secs = sh([str(ROOT / "scripts" / "dr1_serve.sh"), "start", "both", "30000"])
    res["service_start"] = {"rc": rc, "seconds_to_health": round(secs, 1)}
    res["resources_after_restart"] = ING.snapshot()
    token = os.environ.get("TAM_SERVICE_TOKEN")
    sample = json.loads((OUT / "sample.json").read_text())
    keep = {q["qa_id"] for q in sample["questions"] + sample["pilot"] if q["dataset"] == "beam_1m"}
    old = {}
    for line in open(config.VAR_DIR / "captures" / "both_30000" / "beam_1m.jsonl"):
        x = json.loads(line)
        if x["qa_id"] in keep:
            old[x["qa_id"]] = x
    qs = [json.loads(l) for l in open(config.DATA_DIR / "prepared" / "beam_1m" / "questions.jsonl")]
    qs = [q for q in qs if q["qa_id"] in keep]
    lat, same, diff = [], 0, []
    async with AMLClient("http://127.0.0.1:8320", token=token) as client:
        for i, q in enumerate(qs):
            r = await client.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100, "options": q.get("options")},
                                    key=q["qa_id"])
            lat.append(r.latency * 1000)
            if i == 0:
                res["first_search_ms"] = round(r.latency * 1000, 1)
            ok = r.ok and [(d["id"], d["content"], d["score"]) for d in r.body["data"]] == \
                [(d["id"], d["content"], d["score"]) for d in old[q["qa_id"]]["response"]["data"]]
            same += int(ok)
            if not ok:
                diff.append(q["qa_id"])
    res["searches_after_restart"] = {"n": len(qs), "identical_to_earlier_capture": same, "different": diff,
                                     "p50_ms": ING.pct(lat, 50), "p99_ms": ING.pct(lat, 99), "max_ms": round(max(lat), 1)}
    res["resources_after_searches"] = ING.snapshot()
    (OUT / "ops_restart.json").write_text(json.dumps(res, indent=1))
    log(json.dumps({k: res[k] for k in ("typedb_restart", "service_start", "first_search_ms", "searches_after_restart")}))
    return 0


def main() -> int:
    if sys.argv[1:] != ["restart-check"]:
        print(__doc__)
        return 2
    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
