"""I8 probe: connection behaviour of the TypeDB HTTP API under light load.

    probe.py all     setup + (c) headers + (b) idle keep-alive probe + (a) TIME_WAIT load + (d) commit ambiguity
    probe.py hold    keep one idle keep-alive connection open while the server is stopped; report what reuse gets

Server address from TAM_TYPEDB_HTTP. Stdlib plus the project's client (tam/typedb.py). Prints one JSON line per part
and a summary; run through repro/I8/run.sh.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import select
import socket
import sys
import threading
import time
from collections import Counter
from urllib.parse import urlsplit

sys.path.insert(0, "/home/user/typedb-agent-memory")
from tam.typedb import TypeDB, TypeDBError  # noqa: E402

BASE = os.environ["TAM_TYPEDB_HTTP"]
HOST, PORT = urlsplit(BASE).hostname, urlsplit(BASE).port
DB = "i8"
SCHEMA = "define attribute n, value integer; entity item, owns n;"
WRITE = "insert $x isa item, has n %d;"
READ = "match $x isa item, has n 7; limit 1;"

THREADS = int(os.environ.get("I8_THREADS", "32"))       # half writers, half readers
LOAD_SECONDS = float(os.environ.get("I8_LOAD_SECONDS", "15"))
IDLE_REUSE_AT = (3, 31, 61, 91)                         # seconds idle before each connection is reused


def out(part: str, **kw) -> dict:
    kw = {"part": part, **kw}
    print(json.dumps(kw), flush=True)
    return kw


# ------------------------------------------------------------------------------------------------ sockets
def tcp_states() -> dict[str, int]:
    """Sockets with the server's HTTP port at one end, by state and side, from /proc/net/tcp{,6}.
    side 'server' = the socket whose local port is the server port (held by TypeDB's process)."""
    hexp = "%04X" % PORT
    c = Counter()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        with open(f) as fh:
            for line in fh.read().splitlines()[1:]:
                p = line.split()
                lp, rp, st = p[1].rsplit(":", 1)[1], p[2].rsplit(":", 1)[1], p[3]
                side = "server" if lp == hexp else "client" if rp == hexp else None
                if side and st in ("01", "06"):
                    c["%s_%s" % ("est" if st == "01" else "tw", side)] += 1
    return {k: c.get(k, 0) for k in ("tw_server", "tw_client", "est_server", "est_client")}


def server_side_timer(client_port: int) -> str:
    """The 'tr:when' timer field of the server-side socket for a client's ephemeral port (02 = keepalive timer)."""
    hexp, hexc = "%04X" % PORT, "%04X" % client_port
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        with open(f) as fh:
            for line in fh.read().splitlines()[1:]:
                p = line.split()
                if p[1].rsplit(":", 1)[1] == hexp and p[2].rsplit(":", 1)[1] == hexc:
                    return p[5]
    return "?"


def http_exchange(conn: http.client.HTTPConnection, method: str, path: str, body: bytes | None = None,
                  headers: dict | None = None) -> tuple[int, list, bytes]:
    conn.request(method, path, body=body, headers=headers or {})
    r = conn.getresponse()
    return r.status, r.getheaders(), r.read()


def peer_closed(sock: socket.socket) -> str | None:
    """None while the idle socket is quiet; 'EOF' / 'RST' / 'data' once the server has done something."""
    try:
        if not select.select([sock], [], [], 0)[0]:
            return None
        return "EOF" if sock.recv(1, socket.MSG_PEEK) == b"" else "data"
    except ConnectionResetError:
        return "RST"


# ------------------------------------------------------------------------------------------------ parts
def setup(db: TypeDB) -> None:
    db.recreate_database(DB)
    db.query(DB, SCHEMA, tx="schema")


def headers_part() -> dict:
    """(c) What the server says about keep-alive in its response headers, per request style."""
    res = {}
    cases = [("GET /v1/version HTTP/1.1 keep-alive (default)", "GET", "/v1/version", {}, "HTTP/1.1"),
             ("GET /v1/version HTTP/1.1 Connection: close", "GET", "/v1/version", {"Connection": "close"}, "HTTP/1.1"),
             ("GET /v1/version HTTP/1.0", "GET", "/v1/version", {}, "HTTP/1.0"),
             ("GET /v1/version HTTP/1.0 Connection: keep-alive", "GET", "/v1/version",
              {"Connection": "keep-alive"}, "HTTP/1.0")]
    for name, method, path, hdrs, ver in cases:
        s = socket.create_connection((HOST, PORT), timeout=5)
        req = "%s %s %s\r\nHost: %s:%d\r\n" % (method, path, ver, HOST, PORT)
        req += "".join("%s: %s\r\n" % kv for kv in hdrs.items()) + "\r\n"
        s.sendall(req.encode())
        r = http.client.HTTPResponse(s, method=method)
        r.begin()
        r.read()
        time.sleep(0.2)
        closed = peer_closed(s)
        res[name] = {"status_line": "HTTP/%s %d %s" % ("1.1" if r.version == 11 else "1.0", r.status, r.reason),
                     "connection_hdr": r.getheader("connection"), "keep_alive_hdr": r.getheader("keep-alive"),
                     "server_closed_after_response": closed in ("EOF", "RST")}
        if name.endswith("(default)"):
            res[name]["all_headers"] = r.getheaders()
        s.close()
    advertised = any(v["keep_alive_hdr"] for v in res.values()) or bool(
        res["GET /v1/version HTTP/1.1 keep-alive (default)"]["connection_hdr"])
    return out("c_headers", cases=res, keep_alive_policy_advertised=advertised)


class IdleProbe(threading.Thread):
    """(b) Keep-alive connections left idle for IDLE_REUSE_AT seconds, watched for a server-side close, then reused."""

    def __init__(self):
        super().__init__(daemon=True)
        self.conns = []
        for d in IDLE_REUSE_AT:
            c = http.client.HTTPConnection(HOST, PORT, timeout=10)
            http_exchange(c, "GET", "/v1/version")
            self.conns.append({"idle_s": d, "conn": c, "port": c.sock.getsockname()[1],
                               "server_close": None, "reuse": None})
        self.t0 = time.monotonic()
        self.timer_field = None

    def run(self) -> None:
        while any(x["reuse"] is None for x in self.conns):
            now = time.monotonic() - self.t0
            if self.timer_field is None and now > 2:
                self.timer_field = server_side_timer(self.conns[-1]["port"])
            for x in self.conns:
                if x["reuse"] is not None:
                    continue
                if x["server_close"] is None:
                    ev = peer_closed(x["conn"].sock)
                    if ev:
                        x["server_close"] = "%s after %.1f s idle" % (ev, now)
                if now >= x["idle_s"]:
                    c = x["conn"]
                    try:
                        st, _, _ = http_exchange(c, "GET", "/v1/version")
                        same = c.sock is not None and c.sock.getsockname()[1] == x["port"]
                        x["reuse"] = "HTTP %d on the same connection" % st if same else "HTTP %d (reconnected)" % st
                    except Exception as e:  # noqa: BLE001
                        x["reuse"] = "%s: %s" % (type(e).__name__, e)
                    x["reuse_at_s"] = round(now, 1)
                    c.close()
            time.sleep(0.25)

    def report(self) -> dict:
        rows = [{"idle_s": x["idle_s"], "server_closed_while_idle": x["server_close"], "reuse": x["reuse"]}
                for x in self.conns]
        closed = [r for r in rows if r["server_closed_while_idle"] or not str(r["reuse"]).startswith("HTTP 200 on")]
        return out("b_idle_keepalive", connections=rows, server_side_socket_timer=self.timer_field,
                   idle_timeout_observed=bool(closed),
                   max_idle_survived_s=max([r["idle_s"] for r in rows if r not in closed] or [0]))


def load_part(mode: str) -> dict:
    """(a) THREADS clients (half one-shot write+commit, half one-shot reads) for LOAD_SECONDS seconds."""
    db = TypeDB(BASE, pooled=(mode == "keep-alive pool"), timeout=30)
    db.signin()
    deadline = time.monotonic() + LOAD_SECONDS
    ok = Counter()
    errs: Counter = Counter()
    lock = threading.Lock()

    def worker(i: int) -> None:
        rnd, mine = random.Random(i), Counter()
        while time.monotonic() < deadline:
            try:
                if i % 2 == 0:
                    db.query(DB, WRITE % rnd.randrange(1_000_000), tx="write")
                    mine["write"] += 1
                else:
                    db.query(DB, READ)
                    mine["read"] += 1
            except Exception as e:  # noqa: BLE001
                with lock:
                    errs["%s: %s" % (type(e).__name__, str(e)[:160])] += 1
        with lock:
            ok.update(mine)

    before = tcp_states()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(THREADS)]
    t0 = time.monotonic()
    for t in ths:
        t.start()
    peak, samples = dict(before), []
    while any(t.is_alive() for t in ths):
        time.sleep(1.0)
        s = tcp_states()
        samples.append(s["tw_server"] + s["tw_client"])
        peak = {k: max(peak[k], s[k]) for k in s}
    elapsed = time.monotonic() - t0
    end = tcp_states()
    db.close()
    req = ok["write"] + ok["read"]
    tw_new = (end["tw_server"] + end["tw_client"]) - (before["tw_server"] + before["tw_client"])
    return out("a_time_wait", mode=mode, threads=THREADS, seconds=round(elapsed, 1), requests=req,
               writes=ok["write"], reads=ok["read"], req_per_s=round(req / elapsed, 1),
               time_wait_before=before, time_wait_end=end, time_wait_new=tw_new,
               time_wait_new_per_s=round(tw_new / elapsed, 1), established_peak=peak["est_server"],
               time_wait_per_second_samples=samples, errors=dict(errs))


def _timed_post(db: TypeDB, path: str, body: bytes, client_timeout: float) -> tuple[str, float]:
    """POST with a client-side socket timeout; returns what the client saw and how long it waited."""
    c = http.client.HTTPConnection(HOST, PORT, timeout=5)
    c.connect()
    c.sock.settimeout(client_timeout)
    t0 = time.perf_counter()
    try:
        st, _, resp = http_exchange(c, "POST", path, body,
                                    {"Authorization": "Bearer " + db._token, "Content-Type": "application/json"})
        saw = "HTTP %d %s" % (st, resp[:700].decode(errors="replace"))
    except Exception as e:  # noqa: BLE001
        saw = "%s: %s" % (type(e).__name__, e)
    c.close()  # the client gives up: closes its socket, as any client does after a timeout
    return saw, round((time.perf_counter() - t0) * 1e3, 1)


def _retry_commit(db: TypeDB, tx_id: str) -> str:
    try:
        db._request("POST", "/v1/transactions/%s/commit" % tx_id)
        return "HTTP 200 (second commit accepted)"
    except TypeDBError as e:
        return "HTTP %d %s: %s" % (e.status, e.code, e.message.replace("\n", " "))


def ambiguity_part(db: TypeDB) -> dict:
    """(d) Commits whose response the client never sees, and what a retry of the commit can tell it."""
    n, res = 2000, {}
    count = "match $x isa item, has n $v; $v >= %d; $v < %d; reduce $c = count;"
    ins = lambda lo: "insert " + " ".join("$x%d isa item, has n %d;" % (i, lo + i) for i in range(n))  # noqa: E731

    # d1: explicit transaction; the client times out 2 ms into POST /commit
    lo = 10**9 + random.randrange(10**5) * 10**4  # a range no other write uses
    tx = db.transaction(DB, "write")
    tx.query(ins(lo))
    saw, ms = _timed_post(db, "/v1/transactions/%s/commit" % tx.id, b"", 0.002)
    time.sleep(1.5)
    res["d1 POST /v1/transactions/{id}/commit, client timeout 2 ms"] = {
        "client_saw": saw, "client_waited_ms": ms, "rows_committed": db.query(DB, count % (lo, lo + n)).scalar("c"),
        "of": n, "retry_commit": _retry_commit(db, tx.id)}
    tx.open = False

    # d2: one-shot POST /v1/query (insert + commit); the client times out 5 ms in
    lo = 2 * 10**9 + random.randrange(10**5) * 10**4
    body = json.dumps({"databaseName": DB, "transactionType": "write", "query": ins(lo), "commit": True}).encode()
    saw, ms = _timed_post(db, "/v1/query", body, 0.005)
    time.sleep(1.5)
    res["d2 POST /v1/query commit=true, client timeout 5 ms"] = {
        "client_saw": saw, "client_waited_ms": ms, "rows_committed": db.query(DB, count % (lo, lo + n)).scalar("c"),
        "of": n, "retry_commit": "n/a (no transaction id is returned)"}

    # d3: a commit that really fails (owns defaults to @card(0..1)); response received, then retried
    tx = db.transaction(DB, "write")
    tx.query("insert $x isa item, has n 1, has n 2;")
    saw, ms = _timed_post(db, "/v1/transactions/%s/commit" % tx.id, b"", 30)
    res["d3 failing commit (cardinality), response received"] = {
        "client_saw": saw.replace("\n", " "), "client_waited_ms": ms, "of": 1,
        "rows_committed": db.query(DB, "match $x isa item, has n 1, has n 2; reduce $c = count;").scalar("c"),
        "retry_commit": _retry_commit(db, tx.id)}
    tx.open = False

    v1, v2, v3 = res.values()
    timeout_committed = "Timeout" in v1["client_saw"] and v1["rows_committed"] == n
    timeout_not_committed = "Timeout" in v2["client_saw"] and v2["rows_committed"] == 0
    same_retry = v1["retry_commit"] == v3["retry_commit"]
    return out("d_commit_ambiguity", cases=res, timeout_then_committed=timeout_committed,
               timeout_then_not_committed=timeout_not_committed,
               retry_after_success_equals_retry_after_failure=same_retry,
               ambiguous=timeout_committed and (timeout_not_committed or same_retry))


# ------------------------------------------------------------------------------------------------ commands
def cmd_all() -> int:
    db = TypeDB(BASE, timeout=60)
    print("version %s" % json.dumps(db.version()), flush=True)
    setup(db)
    c = headers_part()
    idle = IdleProbe()
    idle.start()
    a1 = load_part("keep-alive pool")
    a2 = load_part("no keep-alive (urllib, new connection per request)")
    d = ambiguity_part(db)
    idle.join(max(IDLE_REUSE_AT) + 15)
    b = idle.report()
    db.close()

    pool_tw, nka_tw = a1["time_wait_new"], a2["time_wait_new"]
    a_ok = nka_tw >= 500 and nka_tw >= 20 * max(pool_tw, 1) and pool_tw <= 64
    print("\n=== evidence ===")
    for a in (a2, a1):
        print("(a) %s: %d requests in %.0f s (%d req/s, %d errors); TIME_WAIT %d before -> %d after "
              "(+%d, %.0f/s; held by server %d, by client %d); server connections open at peak %d" % (
                  a["mode"], a["requests"], a["seconds"], a["req_per_s"], sum(a["errors"].values()),
                  a["time_wait_before"]["tw_server"] + a["time_wait_before"]["tw_client"],
                  a["time_wait_end"]["tw_server"] + a["time_wait_end"]["tw_client"], a["time_wait_new"],
                  a["time_wait_new_per_s"], a["time_wait_end"]["tw_server"], a["time_wait_end"]["tw_client"],
                  a["established_peak"]))
    for r in b["connections"]:
        print("(b) idle %3d s: server close while idle: %-5s reuse: %s" % (
            r["idle_s"], r["server_closed_while_idle"] or "none", r["reuse"]))
    print("    server-side socket timer field (tr:when, 02 = TCP keepalive): %s" % b["server_side_socket_timer"])
    for name, v in c["cases"].items():
        print("(c) %-48s -> %s  connection: %s  keep-alive: %s  closed after: %s" % (
            name, v["status_line"], v["connection_hdr"], v["keep_alive_hdr"], v["server_closed_after_response"]))
    for name, v in d["cases"].items():
        print("(d) %s:\n      client saw: %s (after %.1f ms)\n      rows committed: %d/%d\n      retrying the "
              "commit -> %s" % (name, v["client_saw"], v["client_waited_ms"], v["rows_committed"], v["of"],
                                v["retry_commit"]))
    print("\n=== verdict ===")
    print("(a) TIME_WAIT pile-up without keep-alive, none with a pool: %s" % ("REPRODUCED" if a_ok else "NOT REPRODUCED"))
    print("(b) server closes idle keep-alive connections: %s" % (
        "REPRODUCED" if b["idle_timeout_observed"] else
        "NOT REPRODUCED (no idle timeout; still open after %d s)" % b["max_idle_survived_s"]))
    print("(c) keep-alive policy advertised in headers: %s" % ("yes" if c["keep_alive_policy_advertised"] else "no"))
    print("(d) a client timeout on commit can mean committed or not, and a retried commit cannot tell: %s" % (
        "REPRODUCED" if d["ambiguous"] else "NOT REPRODUCED"))
    overall = a_ok or d["ambiguous"]
    print("I8 %s" % ("REPRODUCED" if overall else "NOT REPRODUCED"))
    return 0


def cmd_hold(seconds: float = 60.0) -> int:
    """Hold an idle keep-alive connection (raw http.client and the tam pool) until the server goes away."""
    c = http.client.HTTPConnection(HOST, PORT, timeout=10)
    http_exchange(c, "GET", "/v1/version")
    db = TypeDB(BASE, timeout=5)
    db.version()  # leaves one idle connection in the pool
    print("hold: idle connections open; waiting for the server to close them", flush=True)
    t0 = time.monotonic()
    ev = None
    while time.monotonic() - t0 < seconds and not ev:
        ev = peer_closed(c.sock)
        time.sleep(0.1)
    try:
        st, _, _ = http_exchange(c, "GET", "/v1/version")
        raw = "HTTP %d" % st
    except Exception as e:  # noqa: BLE001
        raw = "%s: %s" % (type(e).__name__, e)
    try:
        db.version()
        pooled = "answered"
    except Exception as e:  # noqa: BLE001
        pooled = "%s: %s" % (type(e).__name__, str(e)[:140])
    print("(e) at server stop: server-side close of an idle keep-alive connection = %s; reusing it -> %s; "
          "tam pooled client -> %s" % (ev or "none within %.0f s" % seconds, raw, pooled), flush=True)
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    sys.exit(cmd_all() if cmd == "all" else cmd_hold())
