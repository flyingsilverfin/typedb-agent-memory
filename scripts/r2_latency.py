#!/usr/bin/env python
"""R2: Search latency through the served path (docs/R2.md, "Latency protocol"). Replays the eight BEAM 1M users of the S0
sample into a service, then times Search at 1 and at 16 requests in flight. The service is started by the caller (one
configuration per run; the caller restarts it between blocks); this script only drives and times it.

    export TAM_VAR_DIR=$PWD/var/r2 TAM_TYPEDB_GRPC=127.0.0.1:60629 TAM_TYPEDB_HTTP=http://127.0.0.1:61629
    .venv/bin/python scripts/r2_latency.py replay  --url http://127.0.0.1:8307
    .venv/bin/python scripts/r2_latency.py measure --url http://127.0.0.1:8307 --name today_1
    .venv/bin/python scripts/r2_latency.py summary --arm P=recall500 --out runs/r2/latency.json
        # pools blocks "<name>_1", "<name>_2" of `today` and of each arm; p50/p99 at 1 and 16 in flight and their ratios

Raw per-request latencies (numbers only) go to var/r2/lat/<name>.json; the summary in runs/r2/ is metrics only.
No chat model is called; the service runs scripts/s0_service.py (cache-only embedder).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402

DS = "beam_1m"
SAMPLE = config.RUNS_DIR / "s0" / "sample.json"
LAT_DIR = Path(config.VAR_DIR) / "lat"
OUT = config.RUNS_DIR / "r2"
SEED = 20261107


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def sample():
    d = json.loads(SAMPLE.read_text())["datasets"][DS]
    prepared = config.DATA_DIR / "prepared" / DS
    want = set(d["qa_ids"])
    qs = [json.loads(l) for l in open(prepared / "questions.jsonl", encoding="utf-8")]
    return d["users"], [q for q in qs if q["qa_id"] in want]


def _digest(contents):
    hexes = sorted(hashlib.sha256(c.encode("utf-8")).hexdigest() for c in contents)
    return hashlib.sha256("".join(hexes).encode("ascii")).hexdigest()


def cmd_replay(args) -> int:
    import httpx
    users, _ = sample()
    by_user: dict = {}
    with open(config.DATA_DIR / "prepared" / DS / "adds.jsonl") as f:
        for line in f:
            a = json.loads(line)
            if a["user_id"] in set(users):
                p = {k: v for k, v in a.items() if not k.startswith("_")}
                p["messages"] = [{k: v for k, v in m.items() if not k.startswith("_")} for m in a["messages"]]
                by_user.setdefault(p["user_id"], []).append(p)
    fails = []
    t0 = time.time()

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
                if r.status_code != 200:
                    fails.append({"user_id": uid, "request_id": a["request_id"], "status": r.status_code})
                    return
            st = c.post("/admin/user_stats", json={"user_id": uid}).json()
            want = [m["content"] for a in adds for m in a["messages"]]
            if st.get("messages") != len(want) or st.get("content_digest") != _digest(want):
                fails.append({"user_id": uid, "error": "stored messages differ from the Adds"})
            log("  %s: %d Adds, %d messages (%.0f s)" % (uid, len(adds), len(want), time.time() - t0))

    with ThreadPoolExecutor(args.users) as ex:
        list(ex.map(one, by_user.items()))
    rep = {"users": len(by_user), "adds": sum(len(v) for v in by_user.values()),
           "messages": sum(len(a["messages"]) for v in by_user.values() for a in v),
           "seconds": round(time.time() - t0, 1), "failures": fails}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latency_replay.json").write_text(json.dumps(rep, indent=1))
    log("replay:", json.dumps(rep))
    return 1 if fails else 0


def cmd_measure(args) -> int:
    import httpx
    _, qs = sample()
    LAT_DIR.mkdir(parents=True, exist_ok=True)
    c = httpx.Client(base_url=args.url, timeout=1800)
    if c.get("/health").status_code != 200:
        log("service at %s is not healthy" % args.url)
        return 2
    metrics = c.get("/admin/metrics").json()
    for q in qs[:args.warmup]:
        c.post("/search", json={"query": q["query"], "user_id": q["user_id"], "top_k": 100})
    replies: list = []
    out = {"name": args.name, "url": args.url, "questions": len(qs),
           "search_config": (metrics.get("startup") or {}).get("search"),
           "userturn": (metrics.get("startup") or {}).get("userturn"), "conc": {}, "load_avg": {}}
    for conc in [int(x) for x in args.conc.split(",")]:
        order = list(qs)
        random.Random(SEED + conc).shuffle(order)
        lat, bad = [], 0
        load0 = os.getloadavg()[0]

        def one(q):
            with httpx.Client(base_url=args.url, timeout=1800) as cl:
                t0 = time.perf_counter()
                r = cl.post("/search", json={"query": q["query"], "user_id": q["user_id"], "top_k": 100})
                ms = (time.perf_counter() - t0) * 1000
                if args.save_replies and conc == 1 and r.status_code == 200:
                    replies.append({"qa_id": q["qa_id"], "items": [[d["id"], d["content"]] for d in r.json()["data"]]})
                return ms, r.status_code

        t_start = time.time()
        if conc == 1:
            res = [one(q) for q in order]
        else:
            with ThreadPoolExecutor(conc) as ex:
                res = list(ex.map(one, order))
        for ms, st in res:
            if st == 200:
                lat.append(ms)
            else:
                bad += 1
        out["conc"][str(conc)] = {"ms": [round(x, 1) for x in lat], "failed": bad, "seconds": round(time.time() - t_start, 1)}
        out["load_avg"][str(conc)] = [round(load0, 1), round(os.getloadavg()[0], 1)]
        log("%s c=%d: %d ok, %d failed, p50 %.0f p99 %.0f ms" % (args.name, conc, len(lat), bad, pct(lat, .5), pct(lat, .99)))
    (LAT_DIR / (args.name + ".json")).write_text(json.dumps(out))
    if replies:   # replies hold dataset text: they stay under var/, never under runs/
        (LAT_DIR / (args.name + ".replies.jsonl")).write_text("\n".join(json.dumps(r) for r in replies) + "\n")
    return 0


def _load(name):
    return json.loads((LAT_DIR / (name + ".json")).read_text())


def _first(base):
    for i in (1, 2):
        if (LAT_DIR / ("%s_%d.json" % (base, i))).exists():
            return _load("%s_%d" % (base, i))
    raise FileNotFoundError(base)


def _pooled(base, conc):
    xs = []
    for i in (1, 2):
        if (LAT_DIR / ("%s_%d.json" % (base, i))).exists():
            xs += _load("%s_%d" % (base, i))["conc"][str(conc)]["ms"]
    return xs


def cmd_summary(args) -> int:
    res = {"protocol": "docs/R2.md, Latency protocol: blocks today, arm, today, arm; p50/p99 pooled over the two blocks",
           "questions": len(sample()[1]), "arms": {}, "today": {}}
    for conc in (1, 16):
        t = _pooled("today", conc)
        res["today"]["c%d" % conc] = {"n": len(t), "p50": round(pct(t, .5), 1), "p99": round(pct(t, .99), 1)}
    notes = dict(n.split("=", 1) for n in args.note)
    for spec in args.arm:
        arm, name = spec.split("=")
        name, _, tname = name.partition(":")      # ARM=name[:blocks of `today` to compare with]
        tname = tname or "today"
        e = {"name": name, "compared_with": tname}
        for conc in (1, 16):
            a, t = _pooled(name, conc), _pooled(tname, conc)
            e["c%d" % conc] = {"n": len(a), "p50": round(pct(a, .5), 1), "p99": round(pct(a, .99), 1)}
            e["p99_ratio_c%d" % conc] = round(pct(a, .99) / pct(t, .99), 3)
            e["p50_ratio_c%d" % conc] = round(pct(a, .5) / pct(t, .5), 3)
        e["blocks"] = sum(1 for i in (1, 2) if (LAT_DIR / ("%s_%d.json" % (name, i))).exists())
        e["load_avg"] = _first(name)["load_avg"]
        e["search_config"] = _first(name)["search_config"]
        if arm in notes:
            e["note"] = notes[arm]
        res["arms"][arm] = e
    res["today"]["search_config"] = _first("today")["search_config"]
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--url", required=True)
    r.add_argument("--users", type=int, default=4)
    m = sub.add_parser("measure")
    m.add_argument("--url", required=True)
    m.add_argument("--name", required=True)
    m.add_argument("--conc", default="1,16")
    m.add_argument("--warmup", type=int, default=5)
    m.add_argument("--save-replies", action="store_true", help="keep the replies of the one-at-a-time pass (parity)")
    s = sub.add_parser("summary")
    s.add_argument("--arm", action="append", default=[], help="ARM=name (blocks name_1, name_2)")
    s.add_argument("--note", action="append", default=[], help="ARM=text kept with the arm and added to its status")
    s.add_argument("--out", default=str(OUT / "latency.json"))
    args = ap.parse_args()
    return {"replay": cmd_replay, "measure": cmd_measure, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
