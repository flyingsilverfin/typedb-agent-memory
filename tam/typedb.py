"""Small stdlib client for the TypeDB 3 HTTP API, as served by the pinned vector-search snapshot.

    db = TypeDB()                                     # signs in lazily with tam.config defaults
    db.create_database("mem", exist_ok=True)
    res = db.query("mem", 'given $q: vector(1024, "float32"); match ...', given_rows=[{"q": vector_given(v)}])
    for row in res.rows: ...

    with db.transaction("mem", "write") as tx:       # several statements, one commit
        tx.query("insert ...")
        tx.query("match ... insert ...")
        tx.commit()                                   # leaving the block without commit() closes (discards) it

Query vectors travel as JSON `givenRows` values (vector_given). Never bind a query vector from a stored attribute
(`let $qv = $attr`): that crashes the pinned server (server/README.md).
"""
from __future__ import annotations

import http.client
import json
import re
import select
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence
from urllib.parse import quote, urlsplit

from tam import config

TxType = Literal["read", "write", "schema"]
Row = dict[str, Any]
GivenRows = Sequence[Mapping[str, Any]]

_CODE_RE = re.compile(r"\[([A-Z]{2,6}\d+)\]")


class TypeDBError(Exception):
    """The server answered with an error. `code` is the server's primary code, the root cause ('SRV3', 'REP44', ...);
    `codes` lists the whole chain as the server prints it, root cause first, e.g. ['INF2', 'QUA1', 'QEX8', ...]."""

    def __init__(self, status: int, code: str, message: str, path: str = ""):
        self.status = status
        self.code = code
        self.message = message
        self.path = path
        self.codes = _CODE_RE.findall(message) or ([code] if code else [])
        super().__init__("HTTP %d %s %s: %s" % (status, path, code, message))

    def has(self, code: str) -> bool:
        return code in self.codes


class TypeDBConnectionError(Exception):
    """The HTTP exchange failed (timeout, reset) but the server still answers /health."""


class ServerDied(TypeDBConnectionError):
    """The HTTP exchange failed and /health no longer answers: the server is down (crashed, or never started)."""


# ------------------------------------------------------------------------------------------------ values
def vector_given(v: Iterable[float]) -> dict[str, Any]:
    """A `given` row entry for a float32 vector value."""
    vals = [float(x) for x in v]
    return {"kind": "value", "valueType": 'vector(%d, "float32")' % len(vals), "value": vals}


def vector_json(v: Iterable[float]) -> str:
    """JSON array text for a vector; %.9g round-trips float32 exactly and is much smaller than repr(float)."""
    return "[" + ",".join("%.9g" % float(x) for x in v) + "]"


def vector_given_json(v: Sequence[float]) -> str:
    """vector_given() as pre-serialised JSON text, for building large givenRows payloads quickly."""
    return '{"kind":"value","valueType":"vector(%d, \\"float32\\")","value":%s}' % (len(v), vector_json(v))


def vector_literal(v: Iterable[float]) -> str:
    """A TypeQL vector literal: vector([...], "float32")."""
    return 'vector([' + ", ".join("%.9g" % float(x) for x in v) + '], "float32")'


def string_literal(s: str) -> str:
    """A TypeQL string literal."""
    return '"%s"' % s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def cell_value(cell: Optional[Mapping[str, Any]]) -> Any:
    """Python value of one answer cell: attribute/value -> its value, entity/relation -> iid, type -> label."""
    if cell is None:
        return None
    kind = cell.get("kind")
    if kind in ("attribute", "value"):
        return cell.get("value")
    if kind in ("entity", "relation"):
        return cell.get("iid")
    return cell.get("label", cell)


@dataclass
class QueryResult:
    query_type: str
    answer_type: str
    answers: list[Any]
    warning: Optional[str]
    seconds: float

    @property
    def rows(self) -> list[Row]:
        """Concept rows as {variable: python value} (see cell_value). Empty for document answers."""
        if self.answer_type != "conceptRows":
            return []
        return [{k: cell_value(c) for k, c in a["data"].items()} for a in self.answers]

    def column(self, var: str) -> list[Any]:
        return [r.get(var) for r in self.rows]

    def scalar(self, var: str) -> Any:
        rows = self.rows
        if len(rows) != 1:
            raise ValueError("expected exactly one row, got %d" % len(rows))
        return rows[0].get(var)

    def __len__(self) -> int:
        return len(self.answers)

    @classmethod
    def from_body(cls, body: Mapping[str, Any], seconds: float) -> "QueryResult":
        return cls(query_type=body.get("queryType", ""), answer_type=body.get("answerType", ""),
                   answers=body.get("answers") or [], warning=body.get("warning"), seconds=seconds)


# ------------------------------------------------------------------------------------------------ client
class _ConnectionPool:
    """Keep-alive HTTP/1.1 connections to one server, shared by threads (LIFO). An idle connection the server has
    closed (readable at checkout) is dropped instead of reused."""

    def __init__(self, base: str, max_idle: int):
        u = urlsplit(base)
        self.https = u.scheme == "https"
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or (443 if self.https else 80)
        self.prefix = u.path.rstrip("/")
        self.max_idle = max_idle
        self._idle: list[http.client.HTTPConnection] = []
        self._lock = threading.Lock()

    @staticmethod
    def _stale(c: http.client.HTTPConnection) -> bool:
        sock = c.sock
        if sock is None:
            return False
        try:
            readable, _, _ = select.select([sock], [], [], 0)
            return bool(readable)  # an idle keep-alive socket with data or EOF pending is unusable
        except (OSError, ValueError):
            return True

    def get(self, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        with self._lock:
            while self._idle:
                c = self._idle.pop()
                if self._stale(c):
                    c.close()
                    continue
                c.timeout = timeout
                if c.sock is not None:
                    c.sock.settimeout(timeout)
                return c, True
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout), False

    def put(self, c: http.client.HTTPConnection) -> None:
        with self._lock:
            if len(self._idle) < self.max_idle:
                self._idle.append(c)
                return
        c.close()

    def close(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, []
        for c in idle:
            c.close()


class TypeDB:
    """pooled=True (default) reuses keep-alive connections across requests and threads; pooled=False opens a new
    connection per request (urllib), the original behaviour."""

    def __init__(self, url: str = config.TYPEDB_HTTP, username: str = config.TYPEDB_USER,
                 password: str = config.TYPEDB_PASSWORD, timeout: float = 600.0, *, pooled: bool = True,
                 pool_max_idle: int = 128):
        self.base = url.rstrip("/")
        self.username = username
        self.password = password
        self.timeout = timeout
        self._token: Optional[str] = None
        self._pool = _ConnectionPool(self.base, pool_max_idle) if pooled else None

    def close(self) -> None:
        """Close idle pooled connections (the client stays usable)."""
        if self._pool is not None:
            self._pool.close()

    # -------------------------------------------------------------------------------------------- transport
    def _exchange(self, method: str, path: str, data: Optional[bytes], headers: dict[str, str],
                  timeout: float) -> tuple[int, bytes, str]:
        """One HTTP exchange -> (status, body, reason). Raises OSError / HTTPException on transport failure."""
        if self._pool is None:
            req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.status, resp.read(), resp.reason
            except urllib.error.HTTPError as e:
                return e.code, e.read(), str(e.reason)
        for attempt in (0, 1):
            conn, reused = self._pool.get(timeout)
            try:
                conn.request(method, self._pool.prefix + path, body=data, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
            except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                conn.close()
                if reused and attempt == 0:  # the server closed this idle connection before reading the request
                    continue
                raise
            except BaseException:
                conn.close()
                raise
            if resp.will_close:
                conn.close()
            else:
                self._pool.put(conn)
            return resp.status, body, resp.reason
        raise AssertionError("unreachable")

    def _request(self, method: str, path: str, body: Any = None, *, raw: Optional[bytes] = None,
                 timeout: Optional[float] = None, auth: bool = True) -> Any:
        if auth and self._token is None:
            self.signin()
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        for attempt in (0, 1):
            headers = {"Content-Type": "application/json"}
            if auth and self._token:
                headers["Authorization"] = "Bearer " + self._token
            try:
                status, payload, reason = self._exchange(method, path, data, headers, timeout or self.timeout)
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError) as e:
                time.sleep(0.5)
                if self.health():
                    raise TypeDBConnectionError("%s %s failed but the server is up: %r" % (method, path, e)) from e
                raise ServerDied("%s %s failed and %s/health does not answer: %r" % (method, path, self.base, e)) from e
            if status < 300:
                text = payload.decode()
                return json.loads(text) if text else None
            if status == 401 and auth and attempt == 0:  # token expired (or server restarted): sign in again once
                self.signin()
                continue
            text = payload.decode(errors="replace")
            try:
                err = json.loads(text) if text else {}
            except json.JSONDecodeError:
                err = {}
            code = err.get("code", "") if isinstance(err, dict) else ""
            msg = err.get("message", text) if isinstance(err, dict) else text
            raise TypeDBError(status, code, msg or reason, path)
        raise AssertionError("unreachable")

    def health(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=timeout) as r:
                return r.status < 300
        except Exception:
            return False

    def signin(self) -> None:
        body = self._request("POST", "/v1/signin", {"username": self.username, "password": self.password}, auth=False)
        self._token = body["token"]

    def version(self) -> dict[str, str]:
        return self._request("GET", "/v1/version", auth=False)

    # -------------------------------------------------------------------------------------------- databases
    def databases(self) -> list[str]:
        return [d["name"] for d in self._request("GET", "/v1/databases")["databases"]]

    def database_exists(self, name: str) -> bool:
        try:
            self._request("GET", "/v1/databases/" + quote(name, safe=""))
            return True
        except TypeDBError as e:
            if e.status == 404 or e.has("SRV3") or "not found" in e.message.lower():
                return False
            raise

    def create_database(self, name: str, *, exist_ok: bool = False) -> None:
        if exist_ok and self.database_exists(name):
            return
        self._request("POST", "/v1/databases/" + quote(name, safe=""))

    def delete_database(self, name: str, *, missing_ok: bool = True) -> None:
        if missing_ok and not self.database_exists(name):
            return
        self._request("DELETE", "/v1/databases/" + quote(name, safe=""))

    def recreate_database(self, name: str) -> None:
        self.delete_database(name, missing_ok=True)
        self.create_database(name)

    # -------------------------------------------------------------------------------------------- queries
    def query(self, database: str, query: str, *, tx: TxType = "read", commit: Optional[bool] = None,
              given_rows: Optional[GivenRows] = None, given_rows_json: Optional[str] = None,
              timeout: Optional[float] = None) -> QueryResult:
        """One query in its own transaction. Write and schema queries commit unless commit=False.
        given_rows: list of {variable: value} (vector_given() for vectors). given_rows_json: the same list as
        pre-serialised JSON text, for big vector batches."""
        payload: dict[str, Any] = {"databaseName": database, "transactionType": tx, "query": query,
                                   "queryOptions": {"includeQueryStructure": False}}
        if tx != "read":
            payload["commit"] = True if commit is None else commit
        t0 = time.perf_counter()
        body = self._request("POST", "/v1/query", **_payload_args(payload, given_rows, given_rows_json),
                             timeout=timeout)
        return QueryResult.from_body(body, time.perf_counter() - t0)

    def transaction(self, database: str, tx: TxType = "write", *,
                    timeout_millis: Optional[int] = None) -> "Transaction":
        """Open an explicit transaction; use as a context manager. Call commit() to keep a write."""
        payload: dict[str, Any] = {"databaseName": database, "transactionType": tx}
        if timeout_millis is not None:
            payload["transactionOptions"] = {"transactionTimeoutMillis": timeout_millis}
        body = self._request("POST", "/v1/transactions/open", payload)
        return Transaction(self, body["transactionId"], tx)


class Transaction:
    def __init__(self, client: TypeDB, tx_id: str, tx_type: TxType):
        self.client = client
        self.id = tx_id
        self.type = tx_type
        self.open = True

    def query(self, query: str, *, given_rows: Optional[GivenRows] = None,
              given_rows_json: Optional[str] = None, timeout: Optional[float] = None) -> QueryResult:
        if not self.open:
            raise RuntimeError("transaction %s is closed" % self.id)
        payload: dict[str, Any] = {"query": query, "queryOptions": {"includeQueryStructure": False}}
        t0 = time.perf_counter()
        body = self.client._request("POST", "/v1/transactions/%s/query" % self.id,
                                    **_payload_args(payload, given_rows, given_rows_json), timeout=timeout)
        return QueryResult.from_body(body, time.perf_counter() - t0)

    def commit(self) -> None:
        # The server closes the transaction after a commit attempt, successful or not. If the request itself is lost,
        # the server-side transaction lingers until its own timeout.
        self.open = False
        self.client._request("POST", "/v1/transactions/%s/commit" % self.id)

    def rollback(self) -> None:
        self.client._request("POST", "/v1/transactions/%s/rollback" % self.id)

    def close(self) -> None:
        if self.open:
            self.open = False
            try:
                self.client._request("POST", "/v1/transactions/%s/close" % self.id)
            except TypeDBError:
                pass  # already gone (timed out or failed): nothing to release

    def __enter__(self) -> "Transaction":
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            self.close()
        except TypeDBConnectionError:
            if exc[0] is None:  # do not mask the body's own exception (e.g. the ServerDied that ended it)
                raise


def _payload_args(payload: dict[str, Any], given_rows: Optional[GivenRows],
                  given_rows_json: Optional[str]) -> dict[str, Any]:
    if given_rows is not None and given_rows_json is not None:
        raise ValueError("pass given_rows or given_rows_json, not both")
    if given_rows_json is not None:
        head = json.dumps(payload)
        return {"raw": (head[:-1] + ', "givenRows": ' + given_rows_json + "}").encode()}
    if given_rows is not None:
        payload["givenRows"] = list(given_rows)
    return {"body": payload}
