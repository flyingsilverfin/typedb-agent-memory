"""DR1 capture: one HTTP Search (top_k 100) per question against the running service, replies kept for the answer runs.

    . var/dr1/env.sh
    .venv/bin/python scripts/dr1_capture.py --url http://127.0.0.1:8320 --name s0_8192 \\
        --datasets locomo_refined,longmemeval_s,beam_100k --scope full [--conc 1]

`--scope full` searches every question of the datasets (the 5 pilot and 126 sample questions included), `--scope sample`
only the pilot and sample questions. Replies (dataset text) go to var/dr1/captures/<name>/<dataset>.jsonl; the metrics
(latency p50/p95/p99/max per dataset and overall, retries, failures, the service's startup report and counters, memory
of TypeDB and the service) go to runs/dr1/capture_<name>.json. One request in flight by default, so the percentiles are
those of an idle service; `--conc N` keeps N in flight.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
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


async def admin_metrics(client: AMLClient, url: str) -> dict:
    r = await client.http.get(url.rstrip("/") + "/admin/metrics", headers=client.auth)
    return r.json() if r.status_code == 200 else {}


async def main_async(a) -> int:
    sample = json.loads((OUT / "sample.json").read_text())
    keep = {q["qa_id"] for q in sample["questions"] + sample["pilot"]}
    token = os.environ.get("TAM_SERVICE_TOKEN")
    cap_dir = config.VAR_DIR / "captures" / a.name
    cap_dir.mkdir(parents=True, exist_ok=True)
    async with AMLClient(a.url, token=token) as client:
        if await client.health() != 200:
            log("service not healthy")
            return 2
        m0 = await admin_metrics(client, a.url)
        res_before = ING.snapshot()
        per_ds = {}
        all_ms: list[float] = []
        t_all = time.time()
        for ds in a.datasets.split(","):
            qs = [json.loads(l) for l in open(config.DATA_DIR / "prepared" / ds / "questions.jsonl")]
            if a.scope == "sample":
                qs = [q for q in qs if q["qa_id"] in keep]
            sem = asyncio.Semaphore(a.conc)
            out: list = [None] * len(qs)
            t0 = time.time()

            async def one(i, q):
                async with sem:
                    payload = {"query": q["query"], "user_id": q["user_id"], "top_k": 100, "options": q.get("options")}
                    r = await client.search(payload, key=q["qa_id"])
                    out[i] = {"qa_id": q["qa_id"], "user_id": q["user_id"], "ms": round(r.latency * 1000, 1),
                              "first_attempt_ms": round(r.attempts[0].latency * 1000, 1) if r.attempts else None,
                              "attempts": r.n_attempts, "ok": r.ok, "error": r.error,
                              "statuses": [x.status for x in r.attempts] if r.n_attempts > 1 else None,
                              "response": r.body if r.ok else None}

            await asyncio.gather(*(one(i, q) for i, q in enumerate(qs)))
            with open(cap_dir / (ds + ".jsonl"), "w") as f:
                for x in out:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
            ms = [x["ms"] for x in out if x["ok"]]
            all_ms += ms
            per_ds[ds] = {"questions": len(qs), "ok": len(ms), "failed": sum(1 for x in out if not x["ok"]),
                          "retried": sum(1 for x in out if x["attempts"] > 1), "wall_s": round(time.time() - t0, 1),
                          "p50_ms": ING.pct(ms, 50), "p95_ms": ING.pct(ms, 95), "p99_ms": ING.pct(ms, 99),
                          "max_ms": max(ms) if ms else None, "mean_items": round(sum(
                              len(x["response"]["data"]) for x in out if x["ok"]) / max(1, len(ms)), 1)}
            log(ds, per_ds[ds])
        m1 = await admin_metrics(client, a.url)
        meta = {"name": a.name, "url": a.url, "scope": a.scope, "concurrency": a.conc,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_all)),
                "wall_s": round(time.time() - t_all, 1), "searches": len(all_ms),
                "overall": {"p50_ms": ING.pct(all_ms, 50), "p95_ms": ING.pct(all_ms, 95), "p99_ms": ING.pct(all_ms, 99),
                            "max_ms": max(all_ms) if all_ms else None},
                "per_dataset": per_ds, "startup": m0.get("startup"), "counters_before": m0.get("counters"),
                "counters_after": m1.get("counters"), "resources_before": res_before, "resources_after": ING.snapshot()}
        # keep the admin payload's unknown shape but drop anything that could be large
        (OUT / ("capture_%s.json" % a.name)).write_text(json.dumps(meta, indent=1, default=str))
        bad = sum(v["failed"] for v in per_ds.values())
        log("overall", meta["overall"], "failed", bad)
        return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8320")
    ap.add_argument("--name", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--scope", choices=["full", "sample"], default="full")
    ap.add_argument("--conc", type=int, default=1)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
