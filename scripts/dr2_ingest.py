"""DR2 ingest: replay the four prepared datasets into the running service over HTTP, as AML calls Add.

    . var/dr2/env.sh; .venv/bin/python scripts/dr2_ingest.py --url http://127.0.0.1:8320 [--datasets locomo_refined,...]

One Add in flight per user and in file order (the service's seq order is the platform's order), `--users` users at
once, the AML client's retry rules (32 attempts on 408/409/425/429/500/502/503/504 and transport errors). After each
dataset every user's stored message count and content digest are checked against the Adds (admin endpoint).
Metrics only go to runs/dr2/ingest_<dataset>.json: wall time, throughput, Add latency p50/p99, retries and failures,
and the memory and disk of TypeDB and the service before and after. Dataset text is never written.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.replay.client import AMLClient  # noqa: E402

OUT = ROOT / "runs" / "dr2"
DATASETS = ["locomo_refined", "beam_100k", "beam_1m", "longmemeval_s"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_adds(ds: str) -> "OrderedDict[str, list[dict]]":
    by_user: OrderedDict[str, list[dict]] = OrderedDict()
    with open(config.DATA_DIR / "prepared" / ds / "adds.jsonl") as f:
        for line in f:
            a = json.loads(line)
            payload = {k: v for k, v in a.items() if not k.startswith("_")}
            payload["messages"] = [{k: v for k, v in m.items() if not k.startswith("_")} for m in a["messages"]]
            by_user.setdefault(payload["user_id"], []).append(payload)
    return by_user


def digest(contents) -> str:
    hexes = sorted(hashlib.sha256(c.encode("utf-8")).hexdigest() for c in contents)
    return hashlib.sha256("".join(hexes).encode("ascii")).hexdigest()


def rss_mb(pid: int | None) -> float | None:
    try:
        for line in open("/proc/%d/status" % pid):
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except Exception:  # noqa: BLE001
        return None
    return None


def du_mb(path: Path) -> float | None:
    try:
        out = subprocess.run(["du", "-sk", str(path)], capture_output=True, text=True, timeout=300).stdout.split()[0]
        return round(int(out) / 1024, 1)
    except Exception:  # noqa: BLE001
        return None


def read_pid(p: Path) -> int | None:
    try:
        return int(p.read_text().strip())
    except Exception:  # noqa: BLE001
        return None


def snapshot() -> dict:
    var = config.VAR_DIR
    tpid, spid = read_pid(var / "typedb" / "server.pid"), read_pid(var / "pids" / "ops.pid")
    return {"t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "typedb_pid": tpid,
            "typedb_rss_mb": rss_mb(tpid), "service_rss_mb": rss_mb(spid),
            "typedb_data_mb": du_mb(var / "typedb" / "data"), "sidecar_mb": du_mb(var / "sidecar")}


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(p / 100.0 * len(xs) + 0.5)) - 1))
    return round(xs[i], 4)


async def ingest(client: AMLClient, ds: str, n_users: int) -> dict:
    by_user = load_adds(ds)
    n_adds = sum(map(len, by_user.values()))
    n_msgs = sum(len(p["messages"]) for v in by_user.values() for p in v)
    log("%s: %d Adds, %d messages, %d users" % (ds, n_adds, n_msgs, len(by_user)))
    before = snapshot()
    sem = asyncio.Semaphore(n_users)
    lat: list[float] = []
    attempts = Counter()
    statuses = Counter()
    failures: list = []
    done = {"adds": 0, "users": 0}
    t0 = time.time()
    sizes: list[float] = []

    async def one_user(uid, adds):
        async with sem:
            for p in adds:
                r = await client.add(p)
                lat.append(r.latency)
                attempts[r.n_attempts] += 1
                for a in r.attempts:
                    if a.status != 200:
                        statuses[str(a.status)] += 1
                if not r.ok:
                    failures.append({"user_id": uid, "request_id": p["request_id"], "error": r.error})
                    return
                done["adds"] += 1
            done["users"] += 1
            if done["users"] % max(1, len(by_user) // 20) == 0:
                log("  %s %d/%d users, %d/%d Adds, %.0f s" % (ds, done["users"], len(by_user), done["adds"], n_adds,
                                                              time.time() - t0))

    await asyncio.gather(*(one_user(u, a) for u, a in by_user.items()))
    wall = time.time() - t0
    after = snapshot()
    # verify what was stored (digest of verbatim contents per user)
    t1 = time.time()
    bad = []
    sem2 = asyncio.Semaphore(8)

    async def check(uid, adds):
        async with sem2:
            status, st = await client.user_stats(uid, deadline_s=300)
            want = [m["content"] for p in adds for m in p["messages"]]
            if status != 200 or st.get("messages") != len(want) or st.get("content_digest") != digest(want):
                bad.append({"user_id": uid, "status": status, "stored": (st or {}).get("messages"), "want": len(want)})

    await asyncio.gather(*(check(u, a) for u, a in by_user.items()))
    res = {"dataset": ds, "users": len(by_user), "adds": n_adds, "messages": n_msgs, "adds_ok": done["adds"],
           "wall_s": round(wall, 1), "adds_per_s": round(done["adds"] / wall, 2),
           "messages_per_s": round(n_msgs / wall, 1), "users_in_flight": n_users,
           "add_latency_s": {"p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99), "max": round(max(lat), 3)},
           "attempts_histogram": dict(sorted(attempts.items())), "retried_adds": sum(v for k, v in attempts.items() if k > 1),
           "non_200_attempt_statuses": dict(statuses), "failures": failures,
           "verify": {"users_checked": len(by_user), "mismatches": bad, "seconds": round(time.time() - t1, 1)},
           "resources_before": before, "resources_after": after,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("ingest_%s.json" % ds)).write_text(json.dumps(res, indent=1))
    log("%s done: %.0f s, %.1f Adds/s, %.0f msgs/s, add p50/p99 %s/%s s, retried %d, failures %d, mismatches %d"
        % (ds, wall, res["adds_per_s"], res["messages_per_s"], res["add_latency_s"]["p50"],
           res["add_latency_s"]["p99"], res["retried_adds"], len(failures), len(bad)))
    return res


async def main_async(a) -> int:
    token = os.environ.get("TAM_SERVICE_TOKEN")
    async with AMLClient(a.url, token=token) as client:
        if await client.health() != 200:
            log("service not healthy")
            return 2
        rc = 0
        for ds in a.datasets.split(","):
            res = await ingest(client, ds, a.users)
            if res["failures"] or res["verify"]["mismatches"]:
                rc = 1
        return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8320")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--users", type=int, default=8)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
