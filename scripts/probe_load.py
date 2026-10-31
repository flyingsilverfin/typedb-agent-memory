"""Short load probe for the Stage 1 service (not the soak): concurrent Adds and Searches from LongMemEval-S.

    python scripts/probe_load.py --users 200 --add-workers 64 --search-workers 32 --minutes 10

By default it starts its own service (scripts/run_service.py --embedder hash --admin) on a free port against a fresh
database `tam_probe_<timestamp>`, so it measures TypeDB and the service, not the embedding model. --url targets a
running service instead (it must have --admin for the final checks).

Adds: each worker takes the next user and sends that user's Adds in platform order (underscore fields stripped),
retrying like AML (408/409/425/429/5xx/524, up to 32 attempts). Searches: workers loop over questions of users that
already have at least one Add, top_k 100. Every 10 s a progress line goes to stdout and timeline.jsonl. At the end it
checks every finished user with /admin/user_stats (message count and content digest against adds.jsonl) and checks
the owners of a sample of returned ids with /admin/owner. Output: var/probe_load/<timestamp>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

ADD_RETRY = {408, 409, 425, 429, 500, 502, 503, 504, 524}
SEARCH_RETRY = {408, 425, 429, 500, 502, 503, 504}


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(p / 100 * len(s) + 0.5)) - 1))
    return s[k]


def rss_mb(pid: int) -> float | None:
    try:
        for line in open("/proc/%d/status" % pid):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def tcp_states(port: int) -> dict[str, int]:
    """Counts of TCP sockets to or from `port` by state (ESTABLISHED, TIME_WAIT), from /proc/net/tcp*."""
    names = {"01": "established", "06": "time_wait"}
    out = {"established": 0, "time_wait": 0}
    hexport = ":%04X" % port
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = open(f).read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) > 3 and (parts[1].endswith(hexport) or parts[2].endswith(hexport)) and parts[3] in names:
                out[names[parts[3]]] += 1
    return out


def typedb_pid() -> int | None:
    try:
        return int((config.VAR_DIR / "typedb" / "server.pid").read_text().strip())
    except (OSError, ValueError):
        return None


def load_data(dataset: str, n_users: int):
    d = config.DATA_DIR / "prepared" / dataset
    adds: dict[str, list[dict]] = {}
    order: list[str] = []
    with open(d / "adds.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            u = rec["user_id"]
            if u not in adds:
                if len(order) >= n_users:
                    break
                adds[u] = []
                order.append(u)
            adds[u].append({k: v for k, v in rec.items() if not k.startswith("_")})
    qs = []
    with open(d / "questions.jsonl") as f:
        for line in f:
            q = json.loads(line)
            if q["user_id"] in adds:
                qs.append({"query": q["query"], "user_id": q["user_id"], "options": q.get("options")})
    return order, adds, qs


def expected_stats(user_adds: list[dict]) -> dict:
    contents = [m["content"] for a in user_adds for m in a["messages"]]
    digests = sorted(hashlib.sha256(c.encode("utf-8")).hexdigest() for c in contents)
    return {"messages": len(contents), "add_requests": len(user_adds),
            "sessions": len({a["session_id"] for a in user_adds}),
            "content_digest": hashlib.sha256("".join(digests).encode("ascii")).hexdigest()}


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.lat: dict[str, list[float]] = defaultdict(list)      # endpoint -> latencies of successful calls (s)
        self.window: dict[str, list[float]] = defaultdict(list)
        self.status: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.failures: dict[str, int] = defaultdict(int)          # gave up after retries
        self.adds_done = 0
        self.msgs_done = 0
        self.searches_done = 0
        self.exceptions: dict[str, int] = defaultdict(int)

    def record(self, ep: str, status: int, secs: float):
        with self.lock:
            self.status[ep][status] += 1
            if status == 200:
                self.lat[ep].append(secs)
                self.window[ep].append(secs)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="longmemeval_s")
    ap.add_argument("--users", type=int, default=200)
    ap.add_argument("--add-workers", type=int, default=64)
    ap.add_argument("--search-workers", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--url", default=None, help="probe a running service instead of starting one")
    ap.add_argument("--db", default=None, help="database for the spawned service (default tam_probe_<ts>)")
    ap.add_argument("--write-slots", type=int, default=None)
    ap.add_argument("--read-slots", type=int, default=None)
    ap.add_argument("--search-slots", type=int, default=None)
    ap.add_argument("--switch-interval", type=float, default=None)
    ap.add_argument("--keep-db", action="store_true", help="keep the spawned service's database")
    ap.add_argument("--check-owner-every", type=int, default=10, help="owner-check every Nth search")
    args = ap.parse_args(argv)

    ts = time.strftime("%Y%m%dT%H%M%S")
    out = config.VAR_DIR / "probe_load" / ts
    out.mkdir(parents=True, exist_ok=True)
    order, adds, questions = load_data(args.dataset, args.users)
    n_adds = sum(len(v) for v in adds.values())
    n_msgs = sum(len(a["messages"]) for v in adds.values() for a in v)
    print("loaded %d users, %d adds, %d messages, %d questions" % (len(order), n_adds, n_msgs, len(questions)),
          flush=True)

    proc = None
    db_name = args.db or "tam_probe_%s" % ts
    if args.url:
        url = args.url.rstrip("/")
    else:
        port = free_port()
        url = "http://127.0.0.1:%d" % port
        env = dict(os.environ, TAM_DB=db_name)
        cmd = [sys.executable, str(ROOT / "scripts" / "run_service.py"), "--port", str(port), "--embedder", "hash",
               "--admin"]
        if args.write_slots:
            cmd += ["--write-slots", str(args.write_slots)]
        if args.read_slots:
            cmd += ["--read-slots", str(args.read_slots)]
        if args.search_slots:
            cmd += ["--search-slots", str(args.search_slots)]
        if args.switch_interval:
            cmd += ["--switch-interval", str(args.switch_interval)]
        svc_log = open(out / "service.out", "w")
        env["TAM_VAR_DIR"] = str(config.VAR_DIR)
        proc = subprocess.Popen(cmd, env=env, stdout=svc_log, stderr=subprocess.STDOUT, cwd=str(ROOT))
        for _ in range(240):
            try:
                if httpx.get(url + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if proc.poll() is not None:
                print("service exited early; see", out / "service.out")
                return 1
            time.sleep(0.5)
        print("spawned service pid %d on %s, database %s" % (proc.pid, url, db_name), flush=True)

    headers = {}
    if os.environ.get("TAM_SERVICE_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["TAM_SERVICE_TOKEN"]

    st = Stats()
    stop = threading.Event()
    user_q: queue.Queue = queue.Queue()
    for u in order:
        user_q.put(u)
    started_users: list[str] = []
    finished_users: list[str] = []
    acked: dict[str, int] = defaultdict(int)  # user -> number of leading Adds acknowledged with 200
    ids_to_check: list[tuple[str, list[str]]] = []
    ul = threading.Lock()

    def call(client: httpx.Client, ep: str, body: dict, retry: set[int], attempts: int = 32):
        delay = 0.5
        for a in range(attempts):
            if stop.is_set() and ep == "search":
                return None
            t0 = time.perf_counter()
            try:
                r = client.post(ep if ep.startswith("/") else "/" + ep, json=body)
                status = r.status_code
            except httpx.HTTPError as e:
                status = 599
                with st.lock:
                    st.exceptions[type(e).__name__] += 1
                r = None
            st.record(ep.strip("/"), status, time.perf_counter() - t0)
            if status == 200:
                return r.json()
            if status not in retry and status != 599:
                break
            time.sleep(delay * random.uniform(0.5, 1.5))
            delay = min(delay * 2, 10)
        with st.lock:
            st.failures[ep.strip("/")] += 1
        return None

    def add_worker():
        client = httpx.Client(base_url=url, timeout=600, headers=headers)
        while not stop.is_set():
            try:
                u = user_q.get_nowait()
            except queue.Empty:
                return
            with ul:
                started_users.append(u)
            ok = True
            for a in adds[u]:
                if stop.is_set():
                    ok = False
                    break
                if call(client, "/add", a, ADD_RETRY) is None:
                    ok = False
                    break
                acked[u] += 1
                with st.lock:
                    st.adds_done += 1
                    st.msgs_done += len(a["messages"])
            if ok:
                with ul:
                    finished_users.append(u)

    def search_worker(seed: int):
        rnd = random.Random(seed)
        client = httpx.Client(base_url=url, timeout=600, headers=headers)
        n = 0
        while not stop.is_set():
            with ul:
                known = set(started_users)
            cands = [q for q in questions if q["user_id"] in known]
            if not cands:
                time.sleep(0.2)
                continue
            q = rnd.choice(cands)
            res = call(client, "/search", {"query": q["query"], "user_id": q["user_id"], "top_k": args.top_k,
                                           "options": q["options"]}, SEARCH_RETRY, attempts=8)
            if res is None:
                continue
            with st.lock:
                st.searches_done += 1
            n += 1
            if n % args.check_owner_every == 0 and res.get("data"):
                with ul:
                    ids_to_check.append((q["user_id"], [d["id"] for d in res["data"]]))

    threads = [threading.Thread(target=add_worker, daemon=True) for _ in range(args.add_workers)]
    threads += [threading.Thread(target=search_worker, args=(i,), daemon=True) for i in range(args.search_workers)]
    t_start = time.time()
    for t in threads:
        t.start()
    tdb_pid = typedb_pid()
    timeline = open(out / "timeline.jsonl", "w")
    last = (0, 0, 0)
    deadline = t_start + args.minutes * 60
    rss_series = []
    try:
        while time.time() < deadline:
            time.sleep(10)
            el = time.time() - t_start
            with st.lock:
                cur = (st.adds_done, st.msgs_done, st.searches_done)
                win = {k: v[:] for k, v in st.window.items()}
                st.window.clear()
                errs = {ep: {s: c for s, c in d.items() if s != 200} for ep, d in st.status.items()}
            rec = {"t": round(el, 1), "adds": cur[0], "messages": cur[1], "searches": cur[2],
                   "adds_per_s": round((cur[0] - last[0]) / 10, 2), "msgs_per_s": round((cur[1] - last[1]) / 10, 1),
                   "searches_per_s": round((cur[2] - last[2]) / 10, 2),
                   "add_p50_ms": round(pct(win.get("add", []), 50) * 1000, 1),
                   "add_p95_ms": round(pct(win.get("add", []), 95) * 1000, 1),
                   "search_p50_ms": round(pct(win.get("search", []), 50) * 1000, 1),
                   "search_p95_ms": round(pct(win.get("search", []), 95) * 1000, 1),
                   "typedb_rss_mb": rss_mb(tdb_pid) if tdb_pid else None,
                   "service_rss_mb": rss_mb(proc.pid) if proc else None,
                   "typedb_tcp": tcp_states(int(config.TYPEDB_HTTP.rsplit(":", 1)[1].split("/")[0])),
                   "non200": errs}
            rss_series.append(rec["typedb_rss_mb"])
            last = cur
            timeline.write(json.dumps(rec) + "\n")
            timeline.flush()
            print(json.dumps(rec), flush=True)
            if all(not t.is_alive() for t in threads[:args.add_workers]) and user_q.empty():
                print("all Adds done at %.0f s" % el, flush=True)
                break
    except KeyboardInterrupt:
        pass
    stop.set()
    elapsed = time.time() - t_start
    for t in threads:
        t.join(timeout=120)

    # ---------------------------------------------------------------------------------------- checks
    client = httpx.Client(base_url=url, timeout=600, headers=headers)
    mismatches = []
    checked = 0
    for u in started_users:  # finished users and the acknowledged prefix of the others
        if not acked[u]:
            continue
        exp = expected_stats(adds[u][:acked[u]])
        got = client.post("/admin/user_stats", json={"user_id": u}).json()
        checked += 1
        bad = {k: (got.get(k), v) for k, v in exp.items() if got.get(k) != v}
        if got.get("distinct_messages") != exp["messages"]:
            bad["distinct_messages"] = (got.get("distinct_messages"), exp["messages"])
        if bad:
            mismatches.append({"user": u, "diff": bad})
    foreign = 0
    owner_checked = 0
    for u, ids in ids_to_check:
        owners = client.post("/admin/owner", json={"ids": ids}).json()["owners"]
        owner_checked += len(ids)
        foreign += sum(1 for i in ids if owners.get(i) != u)
    metrics = client.get("/admin/metrics").json()

    summary = {
        "dataset": args.dataset, "users": len(order), "users_started": len(started_users),
        "users_finished": len(finished_users), "add_workers": args.add_workers,
        "search_workers": args.search_workers, "elapsed_s": round(elapsed, 1),
        "adds": st.adds_done, "messages": st.msgs_done, "searches": st.searches_done,
        "adds_per_s": round(st.adds_done / elapsed, 2), "messages_per_s": round(st.msgs_done / elapsed, 1),
        "searches_per_s": round(st.searches_done / elapsed, 2),
        "latency_ms": {ep: {"n": len(v), "p50": round(pct(v, 50) * 1000, 1), "p95": round(pct(v, 95) * 1000, 1),
                            "p99": round(pct(v, 99) * 1000, 1), "max": round(max(v) * 1000, 1) if v else None}
                       for ep, v in st.lat.items()},
        "status_counts": {ep: dict(d) for ep, d in st.status.items()},
        "gave_up": dict(st.failures), "client_exceptions": dict(st.exceptions),
        "stats_checked_users": checked, "stats_mismatches": mismatches[:20], "n_stats_mismatches": len(mismatches),
        "owner_checked_ids": owner_checked, "foreign_ids": foreign,
        "typedb_rss_mb": {"first": rss_series[0] if rss_series else None,
                          "last": rss_series[-1] if rss_series else None,
                          "max": max([r for r in rss_series if r] or [0])},
        "service_metrics": metrics.get("counters"), "database": db_name if proc else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if proc is not None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if not args.keep_db:
            try:
                TypeDB().delete_database(db_name)
            except Exception as e:  # noqa: BLE001
                print("could not delete", db_name, e)
            for f in (config.VAR_DIR / "sidecar").glob(db_name + ".sqlite*"):
                f.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
