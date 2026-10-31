#!/usr/bin/env python
"""Search latency for one large and one small user against a running service (docs/SERVICE.md, Search).

    .venv/bin/python scripts/search_latency.py --url http://127.0.0.1:8190 \\
        --user lat-10k=beam_1m:beam_1m:conv-1,beam_1m:conv-2,... --user lat-500=locomo_refined:locomo_refined:conv-49 \\
        --request-log var/service/requests.log --out runs/latency/fit.json

Each --user NAME=DATASET:UID[,UID...] replays the prepared Adds of those source users under one new user NAME
(session ids prefixed with the source user, so sessions stay apart; --max-messages trims), unless NAME already holds
them. Its queries are the source users' questions whose query embedding is cached (never embeds anything new). Then
every query is searched once, one request at a time (top_k 100), after a short warm-up; client latency and the
service's phase timings (from its request log) are reported as p50 / p95 / max.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.replay.client import AMLClient  # noqa: E402

PHASES = ("queue_ms", "embed_ms", "vector_ms", "bm25_ms", "meta_ms", "layout_ms", "windows_ms", "assemble_ms",
          "fetch_ms", "ms")


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else None


def summary(xs) -> dict:
    return {"p50": round(pct(xs, 0.5), 1), "p95": round(pct(xs, 0.95), 1), "max": round(max(xs), 1),
            "mean": round(statistics.fmean(xs), 1), "n": len(xs)} if xs else {}


def load_user(name: str, ds: str, sources: list[str], max_messages: int):
    adds, n = [], 0
    src = set(sources)
    with open(config.DATA_DIR / "prepared" / ds / "adds.jsonl") as f:
        for line in f:
            if n >= max_messages:
                break
            a = json.loads(line)
            if a["user_id"] not in src:
                continue
            msgs = [{k: v for k, v in m.items() if not k.startswith("_")} for m in a["messages"]][:max_messages - n]
            n += len(msgs)
            adds.append({"request_id": "%s:%s" % (name, a["request_id"]), "user_id": name,
                         "session_id": "%s:%s" % (a["user_id"], a["session_id"]), "messages": msgs})
    qs = [json.loads(x) for x in open(config.DATA_DIR / "prepared" / ds / "questions.jsonl")]
    qs = [q["query"] for q in qs if q["user_id"] in src]
    return adds, n, qs


def cached_only(queries: list[str]) -> list[str]:
    from tam.models import Embedder, EmbeddingCache
    e = Embedder()
    texts = ["Instruct: %s\nQuery:%s" % (e.query_task, q) for q in queries]
    keys = [EmbeddingCache.key(e.model, e.dims, t) for t in texts]
    hit = e._cache.get_many(list(set(keys)))
    return [q for q, k in zip(queries, keys) if k in hit]


async def replay(url: str, adds: list[dict]) -> None:
    async with AMLClient(url) as c:
        for p in adds:
            r = await c.add(p)
            if not r.ok:
                raise SystemExit("Add %s failed: %s" % (p["request_id"], r.error))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8190")
    ap.add_argument("--user", action="append", required=True, help="NAME=DATASET:UID[,UID...]")
    ap.add_argument("--max-messages", type=int, default=10_000_000)
    ap.add_argument("--queries", type=int, default=100, help="queries per user (cached ones only)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--request-log", type=Path, default=config.VAR_DIR / "service" / "requests.log")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    http = httpx.Client(base_url=args.url, timeout=600)
    report: dict = {"url": args.url, "search": (http.get("/admin/metrics").json().get("startup") or {}).get("search"),
                    "users": {}}
    for spec in args.user:
        name, _, rest = spec.partition("=")
        ds, _, uids = rest.partition(":")
        adds, n, queries = load_user(name, ds, uids.split(","), args.max_messages)
        have = http.post("/admin/user_stats", json={"user_id": name}).json()["messages"]
        if have != n:
            if have:
                raise SystemExit("%s holds %d messages, expected %d: use a fresh database" % (name, have, n))
            t0 = time.time()
            asyncio.run(replay(args.url, adds))
            log("%s: replayed %d Adds, %d messages in %.0f s" % (name, len(adds), n, time.time() - t0))
        queries = cached_only(list(dict.fromkeys(queries)))[:args.queries]
        ref = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
        for q in queries[:args.warmup]:
            http.post("/search", json={"query": q, "user_id": name, "top_k": args.top_k})
        t_start = time.time()
        lat, items, chars = [], [], []
        for q in queries:
            t0 = time.perf_counter()
            r = http.post("/search", json={"query": q, "user_id": name, "top_k": args.top_k})
            lat.append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200, r.text[:300]
            data = r.json()["data"]
            items.append(len(data))
            chars.append(sum(len(d["content"]) for d in data))
        recs = []
        since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t_start - 1)) + "Z"
        if args.request_log.exists():
            for line in open(args.request_log):
                rec = json.loads(line)
                if rec.get("path") == "/search" and rec.get("user") == ref and rec.get("ts", "") >= since:
                    recs.append(rec)
        recs = recs[-len(queries):]
        u = {"messages": n, "sessions": len({a["session_id"] for a in adds}), "queries": len(queries),
             "client_ms": summary(lat), "items": summary(items), "content_chars": summary(chars),
             "service": {p: summary([r[p] for r in recs if p in r]) for p in PHASES},
             "rungs": {str(k): sum(1 for r in recs if r.get("rung") == k) for k in sorted({r.get("rung") for r in recs
                                                                                        if "rung" in r})},
             "tokens": summary([r["tokens"] for r in recs if "tokens" in r])}
        report["users"][name] = u
        log("%s (%d messages, %d queries): client p50 %s ms, p95 %s ms; rungs %s"
            % (name, n, len(queries), u["client_ms"].get("p50"), u["client_ms"].get("p95"), u["rungs"]))
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
