"""CO1 step 0: replay the sampled users' Adds into the CO1 service and capture every sampled question's Search reply
once (top_k 100, the service's own default Search configuration, nothing changed). No chat model.

    . var/co1/env.sh; .venv/bin/python scripts/co1_capture.py --url http://127.0.0.1:8303

Writes var/co1/work/search.jsonl (full replies: they hold dataset text, so they stay out of runs/) and
runs/co1/capture_meta.json (metrics only: the flag state, the Search configuration, source hashes, counts, latency).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.replay.client import AMLClient  # noqa: E402

spec = importlib.util.spec_from_file_location("capture_search", ROOT / "scripts" / "capture_search.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def load_sample_adds(users: set[str]) -> "OrderedDict[str, list[dict]]":
    by_user: OrderedDict[str, list[dict]] = OrderedDict()
    for ds in ("locomo_refined", "beam_100k", "longmemeval_s"):
        with open(ROOT / "data" / "prepared" / ds / "adds.jsonl") as f:
            for line in f:
                a = json.loads(line)
                if a["user_id"] not in users:
                    continue
                payload = {k: v for k, v in a.items() if not k.startswith("_")}
                payload["messages"] = [{k: v for k, v in m.items() if not k.startswith("_")} for m in a["messages"]]
                by_user.setdefault(payload["user_id"], []).append(payload)
    return by_user


async def main_async(a) -> int:
    sample = json.loads((ROOT / "runs" / "co1" / "sample.json").read_text())
    qa_ids = [q["qa_id"] for q in sample["questions"]]
    users = {q["user_id"] for q in sample["questions"]}
    qs = {}
    for ds in ("locomo_refined", "beam_100k", "longmemeval_s"):
        for line in open(ROOT / "data" / "prepared" / ds / "questions.jsonl"):
            q = json.loads(line)
            qs[q["qa_id"]] = q
    questions = [qs[i] for i in qa_ids]
    client = AMLClient(a.url)
    try:
        if await client.health() != 200:
            print("service not healthy", file=sys.stderr)
            return 2
        r = await client.http.get(a.url.rstrip("/") + "/admin/metrics", headers=client.auth)
        metrics = r.json()
        by_user = load_sample_adds(users)
        assert set(by_user) == users, (len(by_user), len(users))
        print("replaying %d Adds of %d users" % (sum(map(len, by_user.values())), len(by_user)), flush=True)
        rep = await cs.replay(client, by_user, a.users, check=True)
        print("replay:", {k: v for k, v in rep.items() if k != "failures"}, flush=True)
        if rep["failures"]:
            print("failures", json.dumps(rep["failures"][:3])[:1500])
            return 1
        t0 = time.time()
        res = await cs.searches(client, questions, 100, a.searches)
        bad = [x for x in res if not x["ok"]]
        work = ROOT / "var" / "co1" / "work"
        work.mkdir(parents=True, exist_ok=True)
        with open(work / "search.jsonl", "w") as f:
            for x in res:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        ms = sorted(x["ms"] for x in res if x["ok"])
        srcs = {}
        for p in sorted((ROOT / "tam" / "service").glob("*.py")) + [ROOT / "tam" / "models.py", ROOT / "scripts" / "run_service.py"]:
            srcs[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
        meta = {
            "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "service": a.url, "typedb": {"grpc": os.environ.get("TAM_TYPEDB_GRPC"), "http": os.environ.get("TAM_TYPEDB_HTTP")},
            "search_config": (metrics.get("startup") or {}).get("search"),
            "forget_config_enabled": ((metrics.get("startup") or {}).get("forget") or {}).get("enabled"),
            "flags": {"TAM_USERTURN": os.environ.get("TAM_USERTURN"),
                      "tam_service_source_mentions_USERTURN": any(
                          "USERTURN" in p.read_text() for p in (ROOT / "tam" / "service").glob("*.py")),
                      "TAM_ASSEMBLY": os.environ.get("TAM_ASSEMBLY"), "TAM_ANSWER_BUDGET": os.environ.get("TAM_ANSWER_BUDGET")},
            "service_source_sha256": srcs,
            "n_users": len(users), "n_adds": sum(map(len, by_user.values())),
            "n_questions": len(res), "n_failed": len(bad), "top_k": 100,
            "search_seconds": round(time.time() - t0, 1),
            "latency_ms": {"p50": ms[len(ms) // 2], "p95": ms[int(len(ms) * 0.95)], "max": ms[-1]} if ms else None,
            "search_jsonl_sha256": hashlib.sha256((work / "search.jsonl").read_bytes()).hexdigest(),
        }
        (ROOT / "runs" / "co1" / "capture_meta.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps({k: v for k, v in meta.items() if k != "service_source_sha256"}, indent=1))
        return 1 if bad else 0
    finally:
        await client.aclose()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8303")
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--searches", type=int, default=2)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
