#!/usr/bin/env python
"""S0: the "user turns first" prior in the served Search (docs/S0.md). Sampling, replay, capture, parity, recall,
latency. Every step reads its inputs from var/s0 (TAM_VAR_DIR) and writes metrics-only JSON to runs/s0/.

    export TAM_VAR_DIR=$PWD/var/s0 TAM_TYPEDB_GRPC=127.0.0.1:50629 TAM_TYPEDB_HTTP=http://127.0.0.1:51629
    .venv/bin/python scripts/s0_eval.py sample                     # runs/s0/sample.json (seeded)
    .venv/bin/python scripts/s0_eval.py cachecheck                 # every text of the sample is in the cache?
    .venv/bin/python scripts/s0_eval.py replay --url http://127.0.0.1:8304
    .venv/bin/python scripts/s0_eval.py capture --url ... --name on_32768     # var/s0/captures/on_32768.jsonl
    .venv/bin/python scripts/s0_eval.py parity --on on_32768 --off off_32768 --orig orig_32768 --budget 32768
    .venv/bin/python scripts/s0_eval.py latency --names on_32768,off_32768

No chat model is called; embeddings come from the cache (the service runs scripts/s0_service.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402

DATASETS = ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m")
# sample: dataset -> (users: "all" or N random, questions: "all" or N random among the chosen users' labelled ones)
PLAN = {"locomo_refined": ("all", 240), "beam_100k": ("all", "all"), "longmemeval_s": (100, "all"),
        "beam_1m": (8, "all")}
SEED = 20261107
S0_DIR = Path(config.VAR_DIR)
CAP_DIR = S0_DIR / "captures"
OUT_DIR = config.RUNS_DIR / "s0"


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def prepared(ds: str) -> Path:
    return config.DATA_DIR / "prepared" / ds


def load_questions(ds: str) -> list[dict]:
    return [json.loads(l) for l in open(prepared(ds) / "questions.jsonl", encoding="utf-8")]


def load_sample() -> dict:
    return json.loads((OUT_DIR / "sample.json").read_text())


def sample_questions(sample: dict) -> list[dict]:
    """The sampled labelled questions, in a fixed order (dataset, then file order)."""
    out = []
    for ds in DATASETS:
        want = set(sample["datasets"][ds]["qa_ids"])
        out += [dict(q, dataset=ds) for q in load_questions(ds) if q["qa_id"] in want]
    return out


# ------------------------------------------------------------------------------------------------ sample
def cmd_sample(args) -> int:
    rng = random.Random(SEED)
    sample: dict = {"seed": SEED, "plan": {k: list(v) for k, v in PLAN.items()}, "datasets": {}}
    for ds in DATASETS:
        users_n, q_n = PLAN[ds]
        qs = [q for q in load_questions(ds) if q["evidence"]]
        all_users = sorted({q["user_id"] for q in qs}, key=lambda u: int("".join(c for c in u.split(":")[-1]
                                                                                 if c.isdigit()) or 0))
        users = all_users if users_n == "all" else sorted(rng.sample(all_users, users_n))
        qs = [q for q in qs if q["user_id"] in set(users)]
        if q_n != "all" and len(qs) > q_n:
            keep = {q["qa_id"] for q in rng.sample(qs, q_n)}
            qs = [q for q in qs if q["qa_id"] in keep]
        sample["datasets"][ds] = {"users": users, "qa_ids": [q["qa_id"] for q in qs]}
    sample["total_questions"] = sum(len(d["qa_ids"]) for d in sample["datasets"].values())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "sample.json").write_text(json.dumps(sample, indent=1))
    log("sample: %s" % {k: (len(v["users"]), len(v["qa_ids"])) for k, v in sample["datasets"].items()},
        "total", sample["total_questions"])
    return 0


# ------------------------------------------------------------------------------------------------ cache check
def cmd_cachecheck(args) -> int:
    from tam.models import Embedder, EmbeddingCache
    from tam.service.core import truncate_tokens
    emb = Embedder()
    sample = load_sample()
    res = {}
    for ds in DATASETS:
        users = set(sample["datasets"][ds]["users"])
        texts = []
        with open(prepared(ds) / "adds.jsonl") as f:
            for line in f:
                a = json.loads(line)
                if a["user_id"] in users:
                    texts += [m["content"] for m in a["messages"]]
        qs = [q for q in load_questions(ds) if q["qa_id"] in set(sample["datasets"][ds]["qa_ids"])]
        qtexts = ["Instruct: %s\nQuery:%s" % (emb.query_task, truncate_tokens(q["query"], 8192) or " ") for q in qs]
        keys = list({EmbeddingCache.key(emb.model, emb.dims, t) for t in texts + qtexts})
        have = emb._cache.get_many(keys)
        res[ds] = {"messages": len(texts), "queries": len(qs), "distinct_texts": len(keys),
                   "missing": len(keys) - len(have)}
        log(ds, res[ds])
    (OUT_DIR / "cachecheck.json").write_text(json.dumps(res, indent=1))
    return 0 if all(r["missing"] == 0 for r in res.values()) else 1


# ------------------------------------------------------------------------------------------------ replay
def _payloads(sample: dict) -> "OrderedDict[str, list[dict]]":
    by_user: OrderedDict = OrderedDict()
    for ds in DATASETS:
        users = set(sample["datasets"][ds]["users"])
        with open(prepared(ds) / "adds.jsonl") as f:
            for line in f:
                a = json.loads(line)
                if a["user_id"] in users:
                    payload = {k: v for k, v in a.items() if not k.startswith("_")}
                    payload["messages"] = [{k: v for k, v in m.items() if not k.startswith("_")}
                                           for m in a["messages"]]
                    by_user.setdefault(payload["user_id"], []).append(payload)
    return by_user


def _digest(contents) -> str:
    hexes = sorted(hashlib.sha256(c.encode("utf-8")).hexdigest() for c in contents)
    return hashlib.sha256("".join(hexes).encode("ascii")).hexdigest()


def cmd_replay(args) -> int:
    """Every Add of the sampled users, in platform order, one Add in flight per user; each user's stored message
    count and content digest are checked against the Adds."""
    import httpx
    from concurrent.futures import ThreadPoolExecutor
    sample = load_sample()
    by_user = _payloads(sample)
    t0 = time.time()
    fails: list = []

    def one(item):
        uid, adds = item
        with httpx.Client(base_url=args.url, timeout=1800) as c:
            for a in adds:
                for attempt in range(6):
                    r = c.post("/add", json=a)
                    if r.status_code == 200 and r.json().get("success") is True:
                        break
                    if r.status_code not in (408, 409, 425, 429, 500, 502, 503, 504):
                        break
                    time.sleep(2 ** attempt)
                else:
                    pass
                if r.status_code != 200:
                    fails.append({"user_id": uid, "request_id": a["request_id"], "status": r.status_code,
                                  "error": r.text[:200]})
                    return
            st = c.post("/admin/user_stats", json={"user_id": uid}).json()
            want = [m["content"] for a in adds for m in a["messages"]]
            if st.get("messages") != len(want) or st.get("content_digest") != _digest(want):
                fails.append({"user_id": uid, "error": "stored messages differ from the Adds", "stats": st,
                              "want": len(want)})
            log("  %s: %d Adds, %d messages (%.0f s)" % (uid, len(adds), len(want), time.time() - t0))

    with ThreadPoolExecutor(args.users) as ex:
        list(ex.map(one, by_user.items()))
    rep = {"users": len(by_user), "adds": sum(len(v) for v in by_user.values()),
           "messages": sum(len(a["messages"]) for v in by_user.values() for a in v),
           "seconds": round(time.time() - t0, 1), "failures": fails}
    (OUT_DIR / "replay.json").write_text(json.dumps(rep, indent=1))
    log("replay:", json.dumps({k: v for k, v in rep.items() if k != "failures"}), "failures", len(fails))
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------------ capture
def _pct(xs: list, q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def lat_summary(xs: list) -> dict:
    return {"n": len(xs), "p50": round(_pct(xs, 0.5), 1), "p95": round(_pct(xs, 0.95), 1),
            "p99": round(_pct(xs, 0.99), 1), "mean": round(statistics.mean(xs), 1) if xs else None,
            "max": round(max(xs), 1) if xs else None}


def cmd_capture(args) -> int:
    """One Search (top_k 100) per sampled question, one at a time, after a short warm-up; the replies go to
    var/s0/captures/<name>.jsonl, the timings (client and the service's own request log) to <name>.meta.json."""
    import httpx
    import os
    sample = load_sample()
    qs = sample_questions(sample)
    CAP_DIR.mkdir(parents=True, exist_ok=True)
    log_path = S0_DIR / "service" / "requests.log"
    c = httpx.Client(base_url=args.url, timeout=1800)
    if c.get("/health").status_code != 200:
        log("service at %s is not healthy" % args.url)
        return 2
    metrics = c.get("/admin/metrics").json()
    for q in qs[:args.warmup]:
        c.post("/search", json={"query": q["query"], "user_id": q["user_id"], "top_k": args.top_k})
    off0 = log_path.stat().st_size if log_path.exists() else 0
    load0 = os.getloadavg()
    rows, bad = [], 0
    t_start = time.time()
    for i, q in enumerate(qs):
        payload = {"query": q["query"], "user_id": q["user_id"], "top_k": args.top_k}
        t0 = time.perf_counter()
        r = c.post("/search", json=payload)
        ms = (time.perf_counter() - t0) * 1000
        ok = r.status_code == 200
        bad += not ok
        rows.append({"qa_id": q["qa_id"], "dataset": q["dataset"], "user_id": q["user_id"], "ms": round(ms, 1),
                     "status": r.status_code, "response": r.json() if ok else {"error": r.text[:300]}})
        if (i + 1) % 200 == 0:
            log("  searched %d/%d" % (i + 1, len(qs)))
    load1 = os.getloadavg()
    with open(CAP_DIR / (args.name + ".jsonl"), "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    svc_rows = []
    if log_path.exists():
        with open(log_path, "rb") as f:
            f.seek(off0)
            for line in f.read().decode().splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("path") == "/search" and d.get("status") == 200:
                    svc_rows.append(d)
    phases = ("ms", "embed_ms", "vector_ms", "meta_ms", "layout_ms", "windows_ms", "assemble_ms", "queue_ms")
    meta = {"name": args.name, "url": args.url, "questions": len(rows), "failed": bad, "top_k": args.top_k,
            "seconds": round(time.time() - t_start, 1), "search": (metrics.get("startup") or {}).get("search"),
            "userturn": (metrics.get("startup") or {}).get("userturn"), "load_avg_before_after": [list(load0), list(load1)],
            "client_ms": lat_summary([x["ms"] for x in rows if x["status"] == 200]),
            "service_ms": {k: lat_summary([d[k] for d in svc_rows if k in d]) for k in phases},
            "counters": {k: v for k, v in (c.get("/admin/metrics").json().get("counters") or {}).items()
                         if k.startswith("search_")},
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (CAP_DIR / (args.name + ".meta.json")).write_text(json.dumps(meta, indent=1))
    log("captured %s: %d replies, %d failed, client %s" % (args.name, len(rows), bad, meta["client_ms"]))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ analysis
def load_capture(name: str) -> dict:
    out = {}
    with open(CAP_DIR / (name + ".jsonl")) as f:
        for line in f:
            x = json.loads(line)
            out[x["qa_id"]] = x
    return out


def userturn_pipeline(ex, V, p, budget: int, top_k: int = 100):
    """The offline arm on a given vector list V = [(Msg, score)] (tam/graph/expand.py `search` -> `assemble_with`,
    with the baseline from `base_for`, written out so that V can be the service's own candidate order)."""
    from tam.graph.expand import FRAMING_TOKENS
    base = ex.a2._fit(V, top_k, budget)
    cum = n = 0
    bp: set = set()
    for it in base:
        t = ex.tok(it.content) + FRAMING_TOKENS
        if cum + t > budget:
            break
        cum += t
        n += 1
        bp |= it.message_ids
    blocking = frozenset(base[n].message_ids) if n < len(base) else frozenset()
    X = [[(m, s) for m, s in V if m.role == "user"]]
    R = ex.capped(ex.fused(V, X, p.w), frozenset(bp), p, budget, blocking)
    return ex.a2._fit(R, top_k, budget)


class ServiceVector:
    """The service's own vector candidate order for a question (admin debug `_vector`), from an in-process
    MemoryService on the sampled database: the input the offline arm must be given to settle a tie in cosine."""

    def __init__(self):
        self.svc = None
        self.cache: dict = {}

    def order(self, uid: str, query: str) -> list:
        key = (uid, query)
        if key not in self.cache:
            if self.svc is None:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                import s0_service
                from tam.service.core import MemoryService, ServiceConfig
                from tam.typedb import TypeDB
                cfg = ServiceConfig(database="s0", admin=True)
                self.svc = MemoryService(cfg, embedder=s0_service.CacheOnlyEmbedder(base_url="http://127.0.0.1:9/v1"),
                                         db=TypeDB(timeout=cfg.typedb_timeout_s))
                self.svc.start()
            out = self.svc.search({"query": query, "user_id": uid, "top_k": 100, "_debug": True}, {})
            self.cache[key] = [mid for mid, _ in out["_vector"]]
        return self.cache[key]

    def close(self):
        if self.svc is not None:
            self.svc.close()


def cmd_analyze(args) -> int:
    from tam.arms.parity import compare_lists, reply_items
    from tam.graph.expand import Expander, Params
    from tam.graph.runner import Context
    from tam.service import prior as P
    from tam.tier0v2 import FRAMING_TOKENS, paired_diff, score_items
    sample = load_sample()
    budgets = [int(b) for b in args.budgets.split(",")]
    qs_all = sample_questions(sample)
    res: dict = {b: {"parity": {}, "off_vs_orig": {}, "recall": {}, "rows": {}} for b in budgets}
    sv = ServiceVector()
    for ds in DATASETS:
        users = sample["datasets"][ds]["users"]
        want_ids = set(sample["datasets"][ds]["qa_ids"])
        log("loading the offline arm for %s (%d users, cache-only embeddings)" % (ds, len(users)))
        ctx = Context(ds, source="none", users=users, max_uncached=0)
        ex = Expander(ctx)
        by_mid = {m.service_id[4:]: m for m in ctx.ix.data.msgs}
        qs = [q for q in qs_all if q["dataset"] == ds]
        assert {q["qa_id"] for q in qs} == want_ids
        for b in budgets:
            p = P.params_for_budget(b)
            caps = {k: load_capture("%s_%d" % (k, b)) for k in ("on", "off", "orig")}
            par = {k: {"identical": 0, "ties": 0, "input-ties": 0, "split-turn": 0, "different": 0, "score_mismatch": 0,
                       "content_mismatch": 0, "n": 0, "cases": []} for k in ("on", "off")}
            offorig = {"identical": 0, "different": 0, "n": 0, "cases": []}
            rows = {k: [] for k in ("served_on", "served_off", "offline_on", "offline_off", "served_orig")}
            sane = 0
            for q in qs:
                uid, qa = q["user_id"], q["qa_id"]
                serv = {k: caps[k][qa] for k in caps}
                for k, x in serv.items():
                    if x["status"] != 200:
                        raise SystemExit("capture %s_%d: %s failed with %s" % (k, b, qa, x["status"]))
                want = {"on": ex.search(uid, q["query"], Params("userturn", w=p.w, cap=p.cap), 100, budget=b),
                        "off": ex.search(uid, q["query"], Params("base"), 100, budget=b)}
                if sane < 15:   # the written-out pipeline equals the arm
                    V = ex.ix.fused(uid, q["query"], 0.0, 100)
                    mine = userturn_pipeline(ex, V, Params("userturn", w=p.w, cap=p.cap), b)
                    assert [(i.item_id, i.content) for i in mine] == [(i.item_id, i.content) for i in want["on"]]
                    sane += 1
                for k in ("on", "off"):
                    r = compare_lists(want[k], serv[k]["response"]["data"], top_k=100)
                    if r["status"] == "different" and not r.get("content_mismatch"):
                        # settle ties in cosine: give the arm the service's own candidate order
                        V = [(by_mid[mid], 1.0 / (61 + i)) for i, mid in enumerate(sv.order(uid, q["query"]))]
                        aligned = (userturn_pipeline(ex, V, Params("userturn", w=p.w, cap=p.cap), b) if k == "on"
                                   else ex.a2._fit(V, 100, b))
                        r2 = compare_lists(aligned, serv[k]["response"]["data"], top_k=100)
                        if r2["status"] in ("identical", "ties"):
                            r = dict(r2, status="input-ties", first_diff=r["first_diff"])
                        else:
                            # the arm tests "already in the baseline prefix" by evidence id, where the parts of a
                            # split turn are one message; the service stores the parts as messages. At message level:
                            saved = [(m.mid, m.base) for m in ctx.ix.data.msgs]
                            for m in ctx.ix.data.msgs:   # every stored message its own unit (no folded parts)
                                m.mid = m.mid.replace("#p", "~p")
                                m.base = m.mid
                            try:
                                aligned = (userturn_pipeline(ex, V, Params("userturn", w=p.w, cap=p.cap), b)
                                           if k == "on" else ex.a2._fit(V, 100, b))
                            finally:
                                for m, (mid0, base0) in zip(ctx.ix.data.msgs, saved):
                                    m.mid, m.base = mid0, base0
                            r3 = compare_lists(aligned, serv[k]["response"]["data"], top_k=100)
                            if r3["status"] in ("identical", "ties"):
                                r = dict(r3, status="split-turn", first_diff=r["first_diff"])
                    d = par[k]
                    d["n"] += 1
                    d[r["status"]] += 1
                    d["score_mismatch"] += r["score_mismatch"]
                    d["content_mismatch"] += r.get("content_mismatch", 0)
                    if r["status"] != "identical":
                        d["cases"].append({"qa_id": qa, "status": r["status"], "first_diff": r["first_diff"],
                                           "n_service": r["n_service"], "n_expected": r["n_expected"]})
                offorig["n"] += 1
                if serv["off"]["response"] == serv["orig"]["response"]:
                    offorig["identical"] += 1
                else:
                    offorig["different"] += 1
                    offorig["cases"].append(qa)
                for k, key in (("on", "served_on"), ("off", "served_off"), ("orig", "served_orig")):
                    items = reply_items(ex.ix, serv[k]["response"]["data"])
                    rows[key].append(score_items(q, items, budgets=(b,), framing=FRAMING_TOKENS, tok=ctx.tok,
                                                 budget_items={b: items}))
                for k, key in (("on", "offline_on"), ("off", "offline_off")):
                    rows[key].append(score_items(q, want[k], budgets=(b,), framing=FRAMING_TOKENS, tok=ctx.tok,
                                                 budget_items={b: want[k]}))
            res[b]["parity"][ds] = par
            res[b]["off_vs_orig"][ds] = offorig
            res[b]["rows"][ds] = rows
            log("%s @%d: parity on %s, off %s, off vs original differ %d" % (
                ds, b, {k: par["on"][k] for k in ("identical", "ties", "input-ties", "split-turn", "different")},
                {k: par["off"][k] for k in ("identical", "ties", "input-ties", "split-turn", "different")}, offorig["different"]))
        ctx.close()
    sv.close()
    out = {}
    for b in budgets:
        key = "budget%d" % b
        rec = {"budget": b, "params": P.params_for_budget(b).as_dict(), "parity": {}, "off_vs_orig": {}, "recall": {}}
        for k in ("on", "off"):
            tot = {x: sum(res[b]["parity"][ds][k][x] for ds in DATASETS) for x in
                   ("n", "identical", "ties", "input-ties", "split-turn", "different", "score_mismatch",
                    "content_mismatch")}
            rec["parity"][k] = {"total": tot, "by_dataset": {ds: {x: res[b]["parity"][ds][k][x] for x in
                                                                  ("n", "identical", "ties", "input-ties",
                                                                   "split-turn", "different")}
                                                              for ds in DATASETS},
                                "non_identical": {ds: res[b]["parity"][ds][k]["cases"] for ds in DATASETS
                                                  if res[b]["parity"][ds][k]["cases"]}}
        rec["off_vs_orig"] = {"n": sum(res[b]["off_vs_orig"][ds]["n"] for ds in DATASETS),
                              "identical": sum(res[b]["off_vs_orig"][ds]["identical"] for ds in DATASETS),
                              "different": sum(res[b]["off_vs_orig"][ds]["different"] for ds in DATASETS),
                              "different_cases": {ds: res[b]["off_vs_orig"][ds]["cases"] for ds in DATASETS
                                                  if res[b]["off_vs_orig"][ds]["cases"]}}
        allrows = {k: [r for ds in DATASETS for r in res[b]["rows"][ds][k]] for k in
                   ("served_on", "served_off", "offline_on", "offline_off", "served_orig")}
        rec["recall"]["all"] = {k: round(100 * statistics.mean(r[key] for r in v), 2) for k, v in allrows.items()}
        rec["recall"]["all"]["n"] = len(allrows["served_on"])
        rec["recall"]["paired_on_minus_off"] = paired_diff(allrows["served_on"], allrows["served_off"], key)
        rec["recall"]["paired_offline_on_minus_off"] = paired_diff(allrows["offline_on"], allrows["offline_off"], key)
        rec["recall"]["by_dataset"] = {}
        for ds in DATASETS:
            rr = res[b]["rows"][ds]
            rec["recall"]["by_dataset"][ds] = {
                "n": len(rr["served_on"]),
                "served_on": round(100 * statistics.mean(r[key] for r in rr["served_on"]), 2),
                "served_off": round(100 * statistics.mean(r[key] for r in rr["served_off"]), 2),
                "served_orig": round(100 * statistics.mean(r[key] for r in rr["served_orig"]), 2),
                "offline_on": round(100 * statistics.mean(r[key] for r in rr["offline_on"]), 2),
                "offline_off": round(100 * statistics.mean(r[key] for r in rr["offline_off"]), 2),
                "paired_on_minus_off": paired_diff(rr["served_on"], rr["served_off"], key)}
        out[key] = rec
        (OUT_DIR / ("analysis_%d.json" % b)).write_text(json.dumps(rec, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ latency
def cmd_latency(args) -> int:
    """In-process paired latency: one MemoryService (this code) on the sampled database, every sampled question
    searched with the prior on and off, alternating which goes first, so shared-machine load drift hits both alike.
    Measures MemoryService.search (embedding from the cache, TypeDB, assembly), not HTTP."""
    import os
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import s0_service
    from tam.service.core import MemoryService, ServiceConfig
    from tam.typedb import TypeDB
    sample = load_sample()
    qs = sample_questions(sample)[::args.every]
    out: dict = {"every": args.every, "questions": len(qs), "warm_each": args.warm_each,
                 "load_avg_start": list(os.getloadavg()), "budgets": {}}
    for b in [int(x) for x in args.budgets.split(",")]:
        cfg = ServiceConfig(database="s0", admin=False, answer_budget=b)
        svc = MemoryService(cfg, embedder=s0_service.CacheOnlyEmbedder(base_url="http://127.0.0.1:9/v1"),
                            db=TypeDB(timeout=cfg.typedb_timeout_s))
        svc.start()
        times = {True: [], False: []}
        for q in qs[:args.warmup]:
            for flag in (True, False):
                cfg.userturn = flag
                svc.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100})
        for i, q in enumerate(qs):
            if args.warm_each:   # one untimed Search first: the question's pages are cached for both timed ones
                cfg.userturn = True
                svc.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100}, {})
            for flag in ((True, False) if i % 2 == 0 else (False, True)):
                cfg.userturn = flag
                t0 = time.perf_counter()
                svc.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100}, {})
                times[flag].append((time.perf_counter() - t0) * 1000)
        svc.close()
        on, off = times[True], times[False]
        diff = [a - c for a, c in zip(on, off)]
        out["budgets"][str(b)] = {"on": lat_summary(on), "off": lat_summary(off), "paired_on_minus_off_ms": {
            "mean": round(statistics.mean(diff), 1), "median": round(statistics.median(diff), 1),
            "p90": round(_pct(diff, 0.9), 1)}, "ratio_of_medians": round(statistics.median(on) / statistics.median(off), 2),
            "on_slower_share": round(sum(1 for d in diff if d > 0) / len(diff), 3)}
        log("latency @%d: on %s off %s" % (b, out["budgets"][str(b)]["on"], out["budgets"][str(b)]["off"]))
    out["load_avg_end"] = list(os.getloadavg())
    (OUT_DIR / ("latency_inprocess%s.json" % ("_warm" if args.warm_each else ""))).write_text(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ summary
def cmd_summary(args) -> int:
    """runs/s0/summary.json: the sample, replay, parity and recall of both budgets, and the captured latencies."""
    out: dict = {"sample": {ds: {"users": len(d["users"]), "questions": len(d["qa_ids"])}
                            for ds, d in load_sample()["datasets"].items()},
                 "replay": {k: v for k, v in json.loads((OUT_DIR / "replay.json").read_text()).items()
                            if k != "failures"} | {"failures": len(json.loads((OUT_DIR / "replay.json").read_text())["failures"])},
                 "cachecheck": json.loads((OUT_DIR / "cachecheck.json").read_text()),
                 "cache_misses_logged": (S0_DIR / "s0_cache_misses.log").exists(),
                 "budgets": {}, "latency_http": {}}
    for b in [int(x) for x in args.budgets.split(",")]:
        out["budgets"][str(b)] = json.loads((OUT_DIR / ("analysis_%d.json" % b)).read_text())
        for k in ("on", "off", "orig"):
            m = json.loads((CAP_DIR / ("%s_%d.meta.json" % (k, b))).read_text())
            out["latency_http"]["%s_%d" % (k, b)] = {
                "client_ms": m["client_ms"], "service_ms": {x: m["service_ms"][x] for x in ("ms", "vector_ms", "meta_ms",
                                                                                           "windows_ms", "assemble_ms")
                                                            if m["service_ms"][x]["n"]},
                "load_avg_before_after": m["load_avg_before_after"], "seconds": m["seconds"]}
    for suffix in ("", "_warm"):
        lat = OUT_DIR / ("latency_inprocess%s.json" % suffix)
        if lat.exists():
            out["latency_inprocess%s" % suffix] = json.loads(lat.read_text())
    (OUT_DIR / "summary.json").write_text(json.dumps(out, indent=1))
    log("wrote", OUT_DIR / "summary.json")
    return 0


COMMANDS = {"sample": cmd_sample, "cachecheck": cmd_cachecheck, "replay": cmd_replay, "capture": cmd_capture, "analyze": cmd_analyze, "latency": cmd_latency, "summary": cmd_summary}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        sp = sub.add_parser(name)
        sp.add_argument("--url", default="http://127.0.0.1:8304")
        sp.add_argument("--name", default="")
        sp.add_argument("--users", type=int, default=6, help="replay: users at once")
        sp.add_argument("--warmup", type=int, default=5)
        sp.add_argument("--top-k", type=int, default=100)
        sp.add_argument("--budgets", default="8192,32768")
        sp.add_argument("--every", type=int, default=1, help="latency: every Nth sampled question")
        sp.add_argument("--warm-each", action="store_true", help="latency: an untimed Search before each timed pair")
    args = ap.parse_args()
    return COMMANDS[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
