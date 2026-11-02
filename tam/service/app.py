"""Threaded HTTP transport for MemoryService (stdlib only). Thin: parse JSON, authenticate, dispatch, log.

Endpoints (docs/SERVICE.md): POST /add, POST /search, GET /health (unauthenticated), and with admin enabled
POST /admin/user_stats, POST /admin/owner, POST /admin/retractions (the D1 audit), GET /admin/metrics.
Auth: when a token is configured (TAM_SERVICE_TOKEN), every endpoint except /health needs
`Authorization: Bearer <token>`, `Authorization: Token <token>` or `X-Api-Key: <token>`.
Every request is logged with its latency to var/service/requests.log as one JSON line, without message content.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

from tam.service.core import MemoryService, ServiceError

log = logging.getLogger("tam.service.http")

MAX_BODY = 64 * 1024 * 1024


class RequestLog:
    """Append-only JSON-lines request log, safe across threads."""

    def __init__(self, path: Optional[Path]):
        self.path = path
        self._lock = threading.Lock()
        self._fh = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(path, "a", encoding="utf-8", buffering=1)

    def write(self, rec: dict) -> None:
        """Never raises: a failing request log must not break the request."""
        try:
            line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
            with self._lock:
                if self._fh is not None:
                    self._fh.write(line + "\n")
        except Exception:  # noqa: BLE001
            log.exception("request log write failed")

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


class ServiceHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024
    allow_reuse_address = True

    def __init__(self, addr, service: MemoryService, *, token: Optional[str], admin: bool,
                 request_log: RequestLog):
        self.service = service
        self.token = token or None
        self.admin = admin
        self.request_log = request_log
        super().__init__(addr, Handler)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ServiceHTTPServer
    timeout = 300  # idle keep-alive connections are dropped after this many seconds

    # quiet the default stderr access log; requests.log has everything
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    # -------------------------------------------------------------------------------------------- plumbing
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if status == 503:
                self.send_header("Retry-After", "2")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        except OSError:  # client went away (broken pipe, reset, aborted, timeout)
            self.close_connection = True

    def _drain(self) -> None:
        """Read and discard the request body so the keep-alive connection stays usable (or close it)."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if 0 <= n <= MAX_BODY and "chunked" not in self.headers.get("Transfer-Encoding", "").lower():
            if n:
                self.rfile.read(n)
        else:
            self.close_connection = True

    def _authorized(self) -> bool:
        tok = self.server.token
        if not tok:
            return True
        cands = []
        auth = self.headers.get("Authorization", "")
        if auth:
            scheme, _, cred = auth.strip().partition(" ")
            if scheme.lower() in ("bearer", "token"):
                cands.append(cred.strip())
        key = self.headers.get("X-Api-Key")
        if key:
            cands.append(key.strip())
        return any(hmac.compare_digest(c.encode(), tok.encode()) for c in cands)

    def _read_json(self) -> Any:
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            self.close_connection = True
            raise ServiceError("chunked request bodies are not supported; send Content-Length", status=411)
        length = self.headers.get("Content-Length")
        if length is None:
            self.close_connection = True
            raise ServiceError("Content-Length required", status=411)
        try:
            n = int(length)
        except ValueError:
            self.close_connection = True
            raise ServiceError("bad Content-Length", status=400) from None
        if n < 0 or n > MAX_BODY:
            self.close_connection = True
            raise ServiceError("body too large (max %d bytes)" % MAX_BODY, status=413)
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ServiceError("invalid JSON: %s" % e, status=400) from None

    def _route(self) -> tuple[str, Optional[Callable[[Any, dict], dict]]]:
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        svc = self.server.service
        routes: dict[str, Callable] = {"/add": svc.add, "/search": svc.search}
        if self.server.admin:
            routes["/admin/user_stats"] = svc.user_stats
            routes["/admin/owner"] = svc.owner
            routes["/admin/retractions"] = svc.retractions
        return path, routes.get(path)

    def _log(self, path: str, status: int, t0: float, info: dict, error: Optional[str] = None) -> None:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z", "method": self.command, "path": path,
               "status": status, "ms": round((time.perf_counter() - t0) * 1000, 1)}
        rec.update(info)
        if error:
            rec["error"] = error[:300]
        self.server.request_log.write(rec)

    # -------------------------------------------------------------------------------------------- verbs
    def do_GET(self) -> None:  # noqa: N802
        t0 = time.perf_counter()
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        svc = self.server.service
        if path == "/health":
            ok = svc.health()
            self._send(200 if ok else 503, {"status": "ok" if ok else "unavailable"})
            return  # not logged: health checks are frequent
        if path == "/admin/metrics" and self.server.admin:
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            self._send(200, svc.metrics_snapshot())
            self._log(path, 200, t0, {})
            return
        _, handler = self._route()
        status = 405 if handler is not None else 404
        self._send(status, {"error": "method not allowed" if status == 405 else "not found"})
        self._log(path, status, t0, {})

    def do_POST(self) -> None:  # noqa: N802
        t0 = time.perf_counter()
        path, handler = self._route()
        info: dict = {}
        if handler is None:
            self._drain()
            self._send(404, {"error": "not found"})
            self._log(path, 404, t0, info)
            return
        if not self._authorized():
            try:
                small = int(self.headers.get("Content-Length") or 0) <= 1_000_000
            except ValueError:
                small = False
            if small:
                self._drain()
            else:  # do not read a large body from an unauthenticated client
                self.close_connection = True
            self._send(401, {"error": "unauthorized"})
            self._log(path, 401, t0, info)
            return
        error: Optional[str] = None
        try:
            body = self._read_json()
            reply = handler(body, info)
            status, out = 200, reply
        except ServiceError as e:
            if e.status == 409:
                log.warning("409 on %s: %s", path, e.message)
            status, error = e.status, e.message
            out = {"error": e.message, "code": e.code} if e.code else {"error": e.message}
        except Exception as e:  # never leak a traceback to the client; AML retries 500
            log.error("unhandled error on %s: %s", path, type(e).__name__, exc_info=True)
            status, error = 500, type(e).__name__
            out = {"error": "internal error: %s" % type(e).__name__}
        self._send(status, out)  # exactly one response per request
        self._log(path, status, t0, info, error)

    def do_PUT(self) -> None:  # noqa: N802
        self.close_connection = True  # the body was not read
        self._send(405, {"error": "method not allowed"})

    do_DELETE = do_PUT
    do_PATCH = do_PUT


def make_server(service: MemoryService, host: str = "127.0.0.1", port: int = 8090, *,
                token: Optional[str] = None, admin: bool = False,
                request_log: Optional[Path] = None) -> ServiceHTTPServer:
    if token is None:
        token = os.environ.get("TAM_SERVICE_TOKEN") or None
    return ServiceHTTPServer((host, port), service, token=token, admin=admin,
                             request_log=RequestLog(request_log))


def serve_in_thread(server: ServiceHTTPServer) -> threading.Thread:
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True,
                         name="tam-service-http")
    t.start()
    return t
