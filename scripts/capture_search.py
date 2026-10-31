#!/usr/bin/env python
"""Replay a prepared dataset into a running service and record every question's Search reply (for the parity check).

    .venv/bin/python scripts/capture_search.py locomo_refined --url http://127.0.0.1:8190 \\
        --out runs/parity/locomo_fit.jsonl                      # Adds, then one Search per question
    .venv/bin/python scripts/capture_search.py locomo_refined --searches-only --out runs/parity/locomo_8k.jsonl

Adds go through the AML-faithful client (tam/replay/client.py) exactly as data/prepared/<ds>/adds.jsonl holds them,
harness-only `_` fields stripped, one Add in flight per user and in file order (so the service's seq order is the
platform's order, as the offline arms assume), `--users` users at once. With the admin endpoints on, every user's
stored message count and content digest are checked against the Adds. Then every question (with or without evidence
labels) is searched with top_k 100 and written as one JSON line in question order:
{"qa_id", "user_id", "query", "top_k", "ms", "response": {"data": [...]}}. FILE.meta.json records the service's
Search configuration (/admin/metrics startup["search"]) for scripts/compare_arms.py --parity.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.replay.client import AMLClient  # noqa: E402


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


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


async def replay(client: AMLClient, by_user, n_users: int, check: bool) -> dict:
    sem = asyncio.Semaphore(n_users)
    failures: list = []
    done = {"adds": 0, "users": 0}
    t0 = time.time()

    async def one_user(uid, adds):
        async with sem:
            for p in adds:
                r = await client.add(p)
                if not r.ok:
                    failures.append({"user_id": uid, "request_id": p["request_id"], "error": r.error})
                    return
                done["adds"] += 1
            done["users"] += 1
            if check:
                status, st = await client.user_stats(uid, deadline_s=120)
                want = [m["content"] for p in adds for m in p["messages"]]
                if status != 200 or st.get("messages") != len(want) or st.get("content_digest") != digest(want):
                    failures.append({"user_id": uid, "error": "stored messages differ from the Adds",
                                     "stats": st, "want_messages": len(want)})
            log("  %s: %d Adds (%d/%d users, %.0f s)" % (uid, len(adds), done["users"], len(by_user),
                                                        time.time() - t0))

    await asyncio.gather(*(one_user(u, a) for u, a in by_user.items()))
    return {"adds": done["adds"], "users": done["users"], "failures": failures, "seconds": round(time.time() - t0, 1)}


async def searches(client: AMLClient, questions: list, top_k: int, n: int) -> list:
    sem = asyncio.Semaphore(n)
    out: list = [None] * len(questions)

    async def one(i, q):
        async with sem:
            payload = {"query": q["query"], "user_id": q["user_id"], "top_k": top_k, "options": q.get("options")}
            r = await client.search(payload, key=q["qa_id"])
            out[i] = {"qa_id": q["qa_id"], "user_id": q["user_id"], "query": q["query"], "top_k": top_k,
                      "ms": round(r.latency * 1000, 1), "ok": r.ok, "error": r.error,
                      "response": r.body if r.ok else None}
            if (i + 1) % 200 == 0:
                log("  searched %d/%d" % (i + 1, len(questions)))

    await asyncio.gather(*(one(i, q) for i, q in enumerate(questions)))
    return out


async def main_async(args) -> int:
    client = AMLClient(args.url, token=args.token)
    try:
        if await client.health() != 200:
            log("service at %s is not healthy" % args.url)
            return 2
        r = await client.http.get(args.url.rstrip("/") + "/admin/metrics", headers=client.auth)
        metrics = r.json() if r.status_code == 200 else {}
        search_cfg = (metrics.get("startup") or {}).get("search")
        if not search_cfg:
            log("WARNING: no /admin/metrics (start the service with --admin): the capture cannot record the Search "
                "configuration or check the stored messages")
        if not args.searches_only:
            by_user = load_adds(args.dataset)
            log("%s: replaying %d Adds of %d users into %s" % (args.dataset, sum(map(len, by_user.values())),
                                                               len(by_user), args.url))
            rep = await replay(client, by_user, args.users, check=bool(metrics))
            log("replay: %s" % json.dumps({k: v for k, v in rep.items() if k != "failures"}))
            if rep["failures"]:
                log("replay failures: %s" % json.dumps(rep["failures"][:5])[:2000])
                return 1
        qs = [json.loads(x) for x in open(config.DATA_DIR / "prepared" / args.dataset / "questions.jsonl")]
        if args.labelled_only:
            qs = [q for q in qs if q["evidence"]]
        if args.limit:
            qs = qs[:args.limit]
        log("%s: %d Searches (top_k %d, %d at once)" % (args.dataset, len(qs), args.top_k, args.searches))
        t0 = time.time()
        res = await searches(client, qs, args.top_k, args.searches)
        bad = [x for x in res if not x["ok"]]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for x in res:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        ms = sorted(x["ms"] for x in res if x["ok"])
        meta = {"dataset": args.dataset, "url": args.url, "search": search_cfg, "questions": len(res),
                "failed": len(bad), "top_k": args.top_k, "seconds": round(time.time() - t0, 1),
                "latency_ms": {"p50": ms[len(ms) // 2], "p95": ms[int(len(ms) * 0.95)], "max": ms[-1]} if ms else None,
                "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        Path(str(args.out) + ".meta.json").write_text(json.dumps(meta, indent=1))
        log("wrote %s (%d replies, %d failed; latency %s)" % (args.out, len(res), len(bad), meta["latency_ms"]))
        return 1 if bad else 0
    finally:
        await client.aclose()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--url", default="http://127.0.0.1:8190")
    ap.add_argument("--token", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--searches-only", action="store_true", help="skip the Adds (the database already holds them)")
    ap.add_argument("--users", type=int, default=4, help="users replayed at once (one Add in flight per user)")
    ap.add_argument("--searches", type=int, default=2, help="Searches in flight")
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--labelled-only", action="store_true",
                    help="only questions with evidence labels (the ones Tier 0 scores)")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
