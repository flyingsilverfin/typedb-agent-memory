"""In-memory implementation of docs/SERVICE.md for testing the replay client. Not a memory system.

    python scripts/mock_service.py --port 8090 [--token SECRET] [--latency 0.01,0.05]
    python scripts/mock_service.py --port 8090 --faults                # random 500/429/503, commit-then-fail, lag
    python scripts/mock_service.py --port 8090 --broken drop-write     # or leak-row, dup-write (gate must FAIL)
    python scripts/mock_service.py --restart-running http://127.0.0.1:8090 --down 2   # simulated restart

Thread-safe, idempotent per request_id (409 on a reused request_id with a different payload), synchronous Add,
naive keyword ranking that always returns up to top_k of the user's messages, and the admin endpoints
(/admin/user_stats, /admin/owner; on by default here, --no-admin to turn them off). It rejects any key starting
with `_` so a replay that leaks harness-only fields fails loudly. `--port 0` picks a free port; the first stdout
line is `mock service listening on http://HOST:PORT`.

A simulated restart (POST /_mock/restart, or --restart-running) closes the listening socket for --down seconds
(connections refused; requests on open keep-alive connections get 503) and keeps the data, like a service
restart over a durable database.

Stdlib only, so it runs under any Python 3.9+.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN_RE = re.compile(r"\w+", re.UNICODE)
CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def tokens(text: str) -> frozenset:
    out = set()
    for t in TOKEN_RE.findall(text.lower()):
        out.add(t)
        if CJK_RE.search(t):
            out.update(t[i:i + 2] for i in range(len(t) - 1))
    return frozenset(out)


def iso(ms):
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("[%Y-%m-%d %H:%M] ") if ms is not None else ""


def has_underscore_key(obj) -> bool:
    if isinstance(obj, dict):
        return any(k.startswith("_") or has_underscore_key(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(has_underscore_key(v) for v in obj)
    return False


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def validate_add(body):
    if not isinstance(body, dict):
        return "body must be a JSON object"
    if has_underscore_key(body):
        return "harness-only field (key starting with _) must never be sent"
    for key in ("request_id", "user_id", "session_id"):
        if not isinstance(body.get(key), str) or not body[key]:
            return f"{key} must be a non-empty string"
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return "messages must be a non-empty array"
    for msg in msgs:
        if not isinstance(msg, dict):
            return "each message must be an object"
        if msg.get("role") not in ("user", "assistant"):
            return "role must be user or assistant"
        if not isinstance(msg.get("content"), str) or not msg["content"]:
            return "content must be a non-empty string"
        if "timestamp" in msg and msg["timestamp"] is not None and not is_int(msg["timestamp"]):
            return "timestamp must be integer Unix milliseconds"
    return None


def validate_search(body):
    if not isinstance(body, dict):
        return "body must be a JSON object"
    if has_underscore_key(body):
        return "harness-only field (key starting with _) must never be sent"
    if not isinstance(body.get("query"), str) or not body["query"]:
        return "query must be a non-empty string"
    if not isinstance(body.get("user_id"), str) or not body["user_id"]:
        return "user_id must be a non-empty string"
    if not is_int(body.get("top_k")) or body["top_k"] < 1:
        return "top_k must be a positive integer"
    opts = body.get("options")
    if opts is not None and not (isinstance(opts, list) and all(isinstance(o, str) for o in opts)):
        return "options must be an array of strings"
    return None


class Store:
    def __init__(self, broken=None):
        self.lock = threading.Lock()
        self.users = {}  # user_id -> list of message dicts
        self.requests = {}  # request_id -> {"hash", "reply"}
        self.owner = {}  # message id -> user_id
        self.seq = 0
        self.broken = broken
        self.new_adds = 0
        self.searches_with_results = 0
        self.broke = False

    def add(self, body):
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        reply = {"success": True, "request_id": body["request_id"], "user_id": body["user_id"],
                 "session_id": body["session_id"]}
        with self.lock:
            prev = self.requests.get(body["request_id"])
            if prev is not None:
                if prev["hash"] != digest:
                    return 409, {"detail": "request_id reused with a different payload"}
                if self.broken != "dup-write":
                    return 200, prev["reply"]
            else:
                self.new_adds += 1
            self.requests[body["request_id"]] = {"hash": digest, "reply": reply}
            if self.broken == "drop-write" and self.new_adds == 3 and not self.broke:
                self.broke = True  # acknowledge without storing: a lost write
                return 200, reply
            rows = self.users.setdefault(body["user_id"], [])
            for i, msg in enumerate(body["messages"]):
                self.seq += 1
                mid = f"m{self.seq:09d}"
                rows.append({"id": mid, "seq": self.seq, "request_id": body["request_id"], "index": i,
                             "session_id": body["session_id"], "role": msg["role"], "content": msg["content"],
                             "ts": msg.get("timestamp"), "tokens": tokens(msg["content"])})
                self.owner[mid] = body["user_id"]
        return 200, reply

    def search(self, body):
        q = tokens(body["query"] + " " + " ".join(body.get("options") or []))
        with self.lock:
            docs = list(self.users.get(body["user_id"], ()))
        ranked = sorted(docs, key=lambda d: (-len(q & d["tokens"]), -d["seq"]))[:body["top_k"]]
        data = []
        for d in ranked:
            item = {"id": d["id"], "content": stamp(d["ts"]) + d["content"],
                    "score": round(len(q & d["tokens"]) / (len(q) or 1), 4)}
            if d["ts"] is not None:
                item["created_at"] = iso(d["ts"])
            data.append(item)
        if self.broken == "leak-row" and data:
            with self.lock:
                self.searches_with_results += 1
                fire = self.searches_with_results == 3 and not self.broke
                other = next((rows[0] for uid, rows in self.users.items() if uid != body["user_id"] and rows), None)
                if fire and other is not None:
                    self.broke = True
                    leak = {"id": other["id"], "content": other["content"], "score": 0.0}
                    data = (data[:-1] if len(data) >= body["top_k"] else data) + [leak]
        return 200, {"data": data}

    def user_stats(self, user_id):
        with self.lock:
            rows = list(self.users.get(user_id, ()))
        hexes = sorted(hashlib.sha256(r["content"].encode("utf-8", "surrogatepass")).hexdigest() for r in rows)
        return {"user_id": user_id, "messages": len(rows),
                "distinct_messages": len({(r["request_id"], r["index"]) for r in rows}),
                "add_requests": len({r["request_id"] for r in rows}),
                "sessions": len({r["session_id"] for r in rows}),
                "content_digest": hashlib.sha256("".join(hexes).encode()).hexdigest()}


class Mock:
    def __init__(self, args):
        self.args = args
        self.store = Store(args.broken)
        self.down = threading.Event()
        self.restart = threading.Event()
        self.down_seconds = 0.0
        self.server = None
        self.rng = random.Random(args.seed)
        self.rng_lock = threading.Lock()
        lo, _, hi = (args.latency or "0,0").partition(",")
        self.latency = (float(lo), float(hi or lo))

    def rand(self):
        with self.rng_lock:
            return self.rng.random()


def make_handler(mock: Mock):
    args = mock.args

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # no 40 ms delayed-ACK stalls

        def log_message(self, *a):
            pass

        def send(self, code, payload, headers=None, close=False):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def authorized(self):
            if not args.token:
                return True
            auth = self.headers.get("Authorization", "")
            return auth in (f"Bearer {args.token}", f"Token {args.token}") or \
                self.headers.get("X-Api-Key") == args.token

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                if mock.down.is_set():
                    self.send(503, {"status": "restarting"}, close=True)
                else:
                    self.send(200, {"status": "ok"})
            else:
                self.send(404, {"detail": "not found"})

        def do_POST(self):
            try:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            except (ConnectionResetError, ValueError):
                self.close_connection = True
                return
            path = self.path.split("?", 1)[0].rstrip("/")
            if mock.down.is_set():
                self.send(503, {"detail": "restarting"}, close=True)
                return
            if path == "/_mock/restart":
                try:
                    mock.down_seconds = float(json.loads(raw or b"{}").get("down_seconds", 2.0))
                except (ValueError, AttributeError):
                    mock.down_seconds = 2.0
                mock.down.set()
                mock.restart.set()
                self.send(202, {"restarting_for_s": mock.down_seconds}, close=True)
                threading.Thread(target=mock.server.shutdown, daemon=True).start()
                return
            if not self.authorized():
                self.send(401, {"detail": "invalid or missing credentials"})
                return
            is_admin = path.startswith("/admin/")
            if is_admin and not args.admin:
                self.send(404, {"detail": "admin endpoints disabled"})
                return
            try:
                body = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                self.send(400, {"detail": "invalid JSON"})
                return
            commit_then = None
            if path in ("/add", "/search"):
                lo, hi = mock.latency
                if hi > 0:
                    time.sleep(lo + (hi - lo) * mock.rand())
                if args.faults:
                    if args.fault_latency > 0 and mock.rand() < 0.3:
                        time.sleep(args.fault_latency * mock.rand())
                    if mock.rand() < args.fault_rate:
                        kind = mock.rand()
                        if kind < 0.3:
                            self.send(500, {"detail": "injected fault"})
                            return
                        if kind < 0.4:
                            self.send(429, {"detail": "injected throttle"}, headers={"Retry-After": "1"})
                            return
                        if kind < 0.5:
                            self.send(429, {"detail": "injected throttle, no Retry-After"})
                            return
                        if kind < 0.65:
                            self.send(503, {"detail": "injected unavailable"})
                            return
                        commit_then = "fail" if kind < 0.85 else "drop"
            if path == "/add":
                err = validate_add(body)
                if err:
                    self.send(400, {"detail": err})
                    return
                code, reply = mock.store.add(body)
            elif path == "/search":
                err = validate_search(body)
                if err:
                    self.send(400, {"detail": err})
                    return
                code, reply = mock.store.search(body)
            elif path == "/admin/user_stats":
                if not isinstance(body, dict) or not isinstance(body.get("user_id"), str):
                    self.send(400, {"detail": "user_id required"})
                    return
                self.send(200, mock.store.user_stats(body["user_id"]))
                return
            elif path == "/admin/owner":
                ids = body.get("ids") if isinstance(body, dict) else None
                if not isinstance(ids, list):
                    self.send(400, {"detail": "ids must be an array"})
                    return
                with mock.store.lock:
                    owners = {i: mock.store.owner.get(i) for i in ids if isinstance(i, str)}
                self.send(200, {"owners": owners})
                return
            else:
                self.send(404, {"detail": "not found"})
                return
            if commit_then == "fail":
                self.send(502 if path == "/search" else 500, {"detail": "injected fault after commit"})
                return
            if commit_then == "drop":
                self.close_connection = True  # no response at all: the client sees a dropped connection
                return
            self.send(code, reply)

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024
    allow_reuse_address = True


def serve(args) -> None:
    mock = Mock(args)
    handler = make_handler(mock)
    port = args.port
    first = True
    while True:
        for attempt in range(100):
            try:
                server = Server((args.host, port), handler)
                break
            except OSError:
                if first or attempt == 99:
                    raise
                time.sleep(0.05)
        mock.server = server
        if first:
            port = server.server_address[1]
            print(f"mock service listening on http://{args.host}:{port}", flush=True)
            if args.pid_file:
                with open(args.pid_file, "w") as fh:
                    fh.write(f"{os.getpid()}\n")
            first = False
        mock.down.clear()
        server.serve_forever(poll_interval=0.05)
        server.server_close()
        if not mock.restart.is_set():
            return
        time.sleep(mock.down_seconds)
        mock.restart.clear()


def restart_running(url: str, down: float, timeout: float) -> int:
    url = url.rstrip("/")
    req = urllib.request.Request(url + "/_mock/restart", data=json.dumps({"down_seconds": down}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        print(f"restart requested: HTTP {r.status}", flush=True)
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    print(f"healthy again after {time.time() - t0:.2f}s", flush=True)
                    return 0
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.1)
    print("not healthy again in time", flush=True)
    return 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--token", default=None, help="require Bearer/Token/X-Api-Key with this value")
    p.add_argument("--no-admin", dest="admin", action="store_false", help="disable /admin/* (404)")
    p.add_argument("--latency", default=None, help="'lo,hi' seconds of uniform latency on Add and Search")
    p.add_argument("--faults", action="store_true", help="inject 500/429/503, commit-then-fail, drops, lag")
    p.add_argument("--fault-rate", type=float, default=0.15)
    p.add_argument("--fault-latency", type=float, default=0.2)
    p.add_argument("--broken", choices=["drop-write", "leak-row", "dup-write"], default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pid-file", default=None)
    p.add_argument("--restart-running", metavar="URL", default=None,
                   help="ask the mock at URL to simulate a restart, wait until /health is 200, exit")
    p.add_argument("--down", type=float, default=2.0, help="seconds of downtime for --restart-running")
    p.add_argument("--timeout", type=float, default=60.0)
    args = p.parse_args()
    if args.restart_running:
        return restart_running(args.restart_running, args.down, args.timeout)
    try:
        serve(args)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
