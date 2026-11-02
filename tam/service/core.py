"""MemoryService: AML Add and Search over TypeDB plus the BM25 sidecar, independent of the HTTP transport.

Data layout (one shared database, schema/memory.tql v0.2):
- one `memory_space` per AML user_id (user_key = the user_id verbatim);
- `session` keyed by `<sha256(user_id)[:16]>:<session_id>`, owned by the space;
- one `chat_source` per message: message_id = 32 hex of sha256 over (user_id, request_id, index), speaker from role,
  speaker_name from the platform's "<label>: " prefix, verbatim content, said_at from timestamp, seq = order within
  the user across Adds, recorded_at, msg_embedding; owned by the space, contained in the session;
- one `add_request` per Add: request_id = 32 hex of sha256 over (user_id, request_id) (scoped, and free of the shared
  prefixes that make the alpha's string lookups scan), payload_hash, recorded_at; owned by the space.
Everything for one Add is one write transaction. Search item ids are "msg_" + message_id.

Concurrency: Adds of one user are serialised by an in-process lock (so concurrent chunks never race on the same
space/session strings); different users run in parallel. Bounded write and read slots keep TypeDB's load bounded.
Commit conflicts (STC2: e.g. two users storing the same long text or identical vector at once) are retried with
jittered backoff. The service assumes it is the only writer of its database (the per-user seq cache relies on it).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from tam import config
from tam.schema import define_schema, has_schema
from tam.service import queries as Q
from tam.service.assemble import (AML_ANSWER_BUDGET, DEFAULT_ANSWER_BUDGET, ASSEMBLIES, FIT_LADDER, FRAMING_TOKENS, FitResult, Row,
                                  SessionLayout, Span, TokenCounter, assemble_fit, assemble_messages, build_spans,
                                  item_message_ids, public_id, render_time, weighted_rrf)
from tam.service.keywords import KeywordIndex
from tam.typedb import ServerDied, TypeDB, TypeDBConnectionError, TypeDBError

log = logging.getLogger("tam.service")

ROLES = ("user", "assistant", "system", "tool")  # schema @values of `speaker`
# speaker_name: the first "<label>: " prefix, on the first line and under 100 characters. Informational only: AML's
# scored LoCoMo traffic sends every message as role "user" with the speaker only in this label, and some datasets
# start content with non-speaker prefixes ("Corpus: {json}"). Nothing in Add or Search depends on role or label.
_LABEL_RE = re.compile(r"^([^\n]{1,99}?): ")
EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()


# ------------------------------------------------------------------------------------------------ errors
class ServiceError(Exception):
    status = 500

    def __init__(self, message: str, *, status: Optional[int] = None, code: str = ""):
        super().__init__(message)
        self.message = message
        if status is not None:
            self.status = status
        self.code = code


class BadRequest(ServiceError):
    status = 400


class PayloadConflict(ServiceError):
    status = 409


class Unavailable(ServiceError):
    status = 503


# ------------------------------------------------------------------------------------------------ config
def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str) -> Optional[float]:
    v = os.environ.get(name, "").strip()
    return float(v) if v else None


@dataclass
class ServiceConfig:
    database: str = field(default_factory=lambda: os.environ.get("TAM_DB", "tam"))
    sidecar_dir: Path = field(default_factory=lambda: config.VAR_DIR / "sidecar")
    log_dir: Path = field(default_factory=lambda: config.VAR_DIR / "service")
    write_slots: int = field(default_factory=lambda: _env_int("TAM_WRITE_SLOTS", 4))
    read_slots: int = field(default_factory=lambda: _env_int("TAM_READ_SLOTS", 16))
    # Searches processed at once (embedding, both recalls, fusion, fetch). The service is one Python process, so
    # unbounded concurrent Searches crowd every Add's TypeDB calls out of the GIL; waiting Searches cost nothing.
    search_slots: int = field(default_factory=lambda: _env_int("TAM_SEARCH_SLOTS", 8))
    slot_wait_s: float = 120.0          # waiting longer for a TypeDB slot returns 503 (AML retries it)
    commit_attempts: int = 10           # per Add, for commit conflicts and lost connections while TypeDB is up
    lost_exchange_attempts: int = 2     # of those, attempts whose HTTP exchange was lost (timeout, reset)
    add_retry_budget_s: float = 60.0    # no new attempt after this long; AML's own retries carry the rest
    typedb_timeout_s: float = 120.0
    tx_timeout_ms: int = 120_000
    # Search (docs/SERVICE.md). assembly "fit" is the Stage 2 window assembler (the offline arm A2 fit), "msg" the
    # Stage 1 single-message list. keyword_weight scales the BM25 list in the fusion; None means 0.0 (vectors only)
    # under fit and 1.0 under msg, so TAM_ASSEMBLY=msg alone reproduces the Stage 1 soak's Search.
    assembly: str = field(default_factory=lambda: os.environ.get("TAM_ASSEMBLY", "fit").strip().lower())
    keyword_weight: Optional[float] = field(default_factory=lambda: _env_float("TAM_KEYWORD_WEIGHT"))
    recall_n: int = field(default_factory=lambda: _env_int("TAM_RECALL_N", 200))    # vector candidates per Search
    bm25_n: int = field(default_factory=lambda: _env_int("TAM_KEYWORD_N", 200))     # keyword candidates per Search
    answer_budget: int = field(default_factory=lambda: _env_int("TAM_ANSWER_BUDGET", DEFAULT_ANSWER_BUDGET))
    framing_tokens: int = FRAMING_TOKENS  # per-item allowance in the budget check (as Tier 0)
    rrf_k: int = 60
    max_top_k: int = 1000
    max_messages_per_add: int = 2000
    max_query_tokens: int = 8192        # the embedder sees at most this many tokens of a query
    startup_wait_s: float = 120.0       # how long start() waits for TypeDB
    check_dry_run: bool = True          # also dry-run every template at startup (uncommitted)
    rebuild_on_mismatch: bool = True    # rebuild the sidecar at startup when its row count differs from TypeDB
    admin: bool = field(default_factory=lambda: os.environ.get("TAM_ADMIN", "") not in ("", "0", "false"))

    @property
    def kw_weight(self) -> float:
        if self.keyword_weight is not None:
            return float(self.keyword_weight)
        return 1.0 if self.assembly == "msg" else 0.0

    def check_search(self) -> None:
        """Raise ValueError on a Search configuration the service cannot serve as documented."""
        if self.assembly not in ASSEMBLIES:
            raise ValueError("TAM_ASSEMBLY must be one of %s, not %r" % (ASSEMBLIES, self.assembly))
        if not (math.isfinite(self.kw_weight) and self.kw_weight >= 0):
            raise ValueError("TAM_KEYWORD_WEIGHT must be a finite number >= 0")
        if not 1 <= self.recall_n <= Q.RECALL_LIMITS[-1]:
            raise ValueError("TAM_RECALL_N must be between 1 and %d (the largest recall template)"
                             % Q.RECALL_LIMITS[-1])
        if self.bm25_n < 1:
            raise ValueError("TAM_KEYWORD_N must be >= 1")
        if self.answer_budget < 1:
            raise ValueError("TAM_ANSWER_BUDGET must be >= 1")

    def search_config(self) -> dict[str, Any]:
        return {"assembly": self.assembly, "keyword_weight": self.kw_weight, "recall_n": self.recall_n,
                "keyword_n": self.bm25_n, "rrf_k": self.rrf_k, "answer_budget": self.answer_budget,
                "framing_tokens": self.framing_tokens,
                "fit_ladder": list(FIT_LADDER) if self.assembly == "fit" else None}

    @property
    def sidecar_path(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", self.database)
        return Path(self.sidecar_dir) / ("%s.sqlite" % safe)


# ------------------------------------------------------------------------------------------------ helpers
def _h(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(list(parts), ensure_ascii=False).encode("utf-8")).hexdigest()


def message_key(user_id: str, request_id: str, index: int) -> str:
    return _h("msg", user_id, request_id, index)[:32]


def request_key(user_id: str, request_id: str) -> str:
    return _h("req", user_id, request_id)[:32]


def session_key(user_id: str, session_id: str) -> str:
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16] + ":" + session_id


def user_ref(user_id: str) -> str:
    """Short hash of a user id for logs."""
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]


def internal_id(pid: str) -> str:
    return pid[4:] if pid.startswith("msg_") else pid


def speaker_label(content: str) -> Optional[str]:
    m = _LABEL_RE.match(content)
    if not m:
        return None
    label = m.group(1).strip()
    return label or None


def _check_text(name: str, v: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(v, str):
        raise BadRequest("%s must be a string" % name)
    if not v and not allow_empty:
        raise BadRequest("%s must be a non-empty string" % name)
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        raise BadRequest("%s is not valid unicode (lone surrogate)" % name) from None
    return v


_EPOCH = dt.datetime(1970, 1, 1)


def timestamp_to_datetime(ts: Any, where: str) -> Optional[tuple[str, Any]]:
    """AML Unix-ms timestamp -> (TypeDB datetime string, canonical json value). None when absent."""
    if ts is None:
        return None
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        raise BadRequest("%s.timestamp must be Unix milliseconds (a number)" % where)
    try:
        if isinstance(ts, float):
            if not math.isfinite(ts):
                raise BadRequest("%s.timestamp must be finite" % where)
            us = round(ts * 1000)
            canon: Any = int(ts) if ts.is_integer() else ts
        else:
            us = ts * 1000
            canon = ts
        t = _EPOCH + dt.timedelta(microseconds=us)
    except (OverflowError, ValueError):
        raise BadRequest("%s.timestamp is out of range" % where) from None
    if not (1 <= t.year <= 9999):
        raise BadRequest("%s.timestamp is out of range" % where)
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f"), canon


@dataclass
class Message:
    role: str
    content: str
    said_at: Optional[str]
    name: Optional[str]


@dataclass
class AddRequest:
    request_id: str
    user_id: str
    session_id: str
    messages: list[Message]
    payload_hash: str

    def reply(self) -> dict:
        return {"success": True, "request_id": self.request_id, "user_id": self.user_id,
                "session_id": self.session_id}


def parse_add(body: Any, max_messages: int = 2000) -> AddRequest:
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    rid = _check_text("request_id", body.get("request_id"))
    uid = _check_text("user_id", body.get("user_id"))
    sid = _check_text("session_id", body.get("session_id"))
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("messages must be a non-empty list")
    if len(msgs) > max_messages:
        raise BadRequest("too many messages in one Add (%d > %d)" % (len(msgs), max_messages))
    out: list[Message] = []
    canon_msgs = []
    for i, m in enumerate(msgs):
        where = "messages[%d]" % i
        if not isinstance(m, dict):
            raise BadRequest(where + " must be an object")
        role_raw = m.get("role")
        # AML: "Each item includes role and non-empty content." A missing or non-string role is malformed (400).
        # Any role string is accepted, because AML never retries a 400 and a rejected chunk would be lost: it is
        # stored as the speaker when the schema allows it (user, assistant, system, tool), otherwise as "user".
        # Nothing downstream reads meaning into the role.
        _check_text(where + ".role", role_raw)
        role = role_raw.strip().lower()
        if role not in ROLES:
            role = "user"
        content = _check_text(where + ".content", m.get("content"))
        ts = timestamp_to_datetime(m.get("timestamp"), where)
        cm: dict[str, Any] = {"content": content}
        if role_raw is not None:
            cm["role"] = role_raw
        if ts is not None:
            cm["timestamp"] = ts[1]
        canon_msgs.append(cm)
        out.append(Message(role=role, content=content, said_at=ts[0] if ts else None, name=speaker_label(content)))
    canon = {"request_id": rid, "user_id": uid, "session_id": sid, "messages": canon_msgs}
    ph = hashlib.sha256(json.dumps(canon, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                        .encode("utf-8")).hexdigest()
    return AddRequest(request_id=rid, user_id=uid, session_id=sid, messages=out, payload_hash=ph)


@dataclass
class SearchRequest:
    query: str
    user_id: str
    top_k: int
    options: Optional[list[str]]


def parse_search(body: Any, max_top_k: int = 1000) -> SearchRequest:
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    query = _check_text("query", body.get("query"), allow_empty=True)
    uid = _check_text("user_id", body.get("user_id"))
    if "top_k" not in body:
        raise BadRequest("top_k is required")
    top_k = body["top_k"]
    if isinstance(top_k, float) and top_k.is_integer():
        top_k = int(top_k)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise BadRequest("top_k must be a positive integer")
    opts = body.get("options")
    if opts is not None:
        if not isinstance(opts, list) or not all(isinstance(o, str) for o in opts):
            raise BadRequest("options must be a list of strings or null")
    return SearchRequest(query=query, user_id=uid, top_k=min(top_k, max_top_k), options=opts)


_enc = None
_enc_failed = False


def truncate_tokens(text: str, max_tokens: int) -> str:
    """At most max_tokens tokens (o200k_base; about 4*max_tokens characters if tiktoken is unavailable)."""
    global _enc, _enc_failed
    if len(text.encode("utf-8")) <= max_tokens:  # every token is at least one byte
        return text
    if _enc is None and not _enc_failed:
        try:
            import tiktoken
            _enc = tiktoken.get_encoding("o200k_base")
        except Exception:  # offline without a cached vocabulary: fall back to characters
            _enc_failed = True
    if _enc is None:
        return text[:4 * max_tokens]
    toks = _enc.encode(text, disallowed_special=())
    if len(toks) <= max_tokens:
        return text
    return _enc.decode(toks[:max_tokens])


class KeyedLocks:
    """One lock per key, created on demand and dropped when nobody holds or waits for it."""

    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._locks: dict[str, list] = {}

    @contextmanager
    def hold(self, key: str) -> Iterator[None]:
        with self._mu:
            ent = self._locks.get(key)
            if ent is None:
                ent = self._locks[key] = [threading.Lock(), 0]
            ent[1] += 1
        try:
            with ent[0]:
                yield
        finally:
            with self._mu:
                ent[1] -= 1
                if ent[1] == 0:
                    del self._locks[key]


class Metrics:
    def __init__(self) -> None:
        self._mu = threading.Lock()
        self.counters: dict[str, int] = {}

    def inc(self, name: str, n: int = 1) -> None:
        with self._mu:
            self.counters[name] = self.counters.get(name, 0) + n

    def snapshot(self) -> dict[str, int]:
        with self._mu:
            return dict(self.counters)


def is_conflict(e: TypeDBError) -> bool:
    return e.has("STC2") or "isolation conflict" in e.message.lower()


# ------------------------------------------------------------------------------------------------ the service
class MemoryService:
    def __init__(self, cfg: ServiceConfig, *, embedder: Any, db: Optional[TypeDB] = None,
                 keywords: Optional[KeywordIndex] = None):
        self.cfg = cfg
        self.db = db or TypeDB(timeout=cfg.typedb_timeout_s)
        self.embedder = embedder
        self.keywords = keywords or KeywordIndex(cfg.sidecar_path)
        self.user_locks = KeyedLocks()
        self.write_slots = threading.BoundedSemaphore(cfg.write_slots)
        self.read_slots = threading.BoundedSemaphore(cfg.read_slots)
        self.search_slots = threading.BoundedSemaphore(cfg.search_slots)
        self.metrics = Metrics()
        self.ready = False
        self.startup: dict[str, Any] = {}
        self._health_lock = threading.Lock()
        self._health_at = 0.0
        self._health_ok = False
        self._cache_lock = threading.Lock()
        self._spaces: set[str] = set()              # users whose space is committed (spaces are never deleted)
        self._sessions: dict[str, set[str]] = {}    # user -> committed session keys
        self._next_seq: OrderedDict[str, int] = OrderedDict()  # per-user next seq, valid after our own commits
        self.tok: Optional[TokenCounter] = None     # fit assembly: o200k_base counts, loaded at start

    # -------------------------------------------------------------------------------------------- lifecycle
    def start(self) -> dict[str, Any]:
        """Wait for TypeDB, make sure the database and schema exist, check the query library (TemplateError on
        failure), and reconcile the sidecar."""
        t0 = time.time()
        self.cfg.check_search()
        if self.cfg.assembly == "fit" and self.tok is None:
            self.tok = TokenCounter()
        deadline = t0 + self.cfg.startup_wait_s
        while not self.db.health():
            if time.time() > deadline:
                raise RuntimeError("TypeDB at %s did not answer within %.0f s"
                                   % (self.db.base, self.cfg.startup_wait_s))
            time.sleep(1.0)
        self.db.signin()
        name = self.cfg.database
        created = False
        if not self.db.database_exists(name):
            self.db.create_database(name)
            created = True
        if not has_schema(self.db, name):
            define_schema(self.db, name)
            created = True
        probe = self._embed(["embedder check"])  # fails fast on a wrong dimension or an unreachable model
        assert probe.shape == (1, Q.DIM)
        check = Q.check_library(self.db, name, dry_run=self.cfg.check_dry_run)
        info: dict[str, Any] = {"database": name, "created_schema": created, "templates": check,
                                "search": self.cfg.search_config()}
        info["sidecar"] = self._reconcile_sidecar()
        info["seconds"] = round(time.time() - t0, 2)
        self.startup = info
        self.ready = True
        self._health_ok, self._health_at = True, time.time()
        return info

    def _reconcile_sidecar(self) -> dict[str, Any]:
        n_db = self._count_all_messages()
        n_kw = self.keywords.count()
        out: dict[str, Any] = {"typedb_messages": n_db, "sidecar_rows": n_kw}
        if n_db != n_kw:
            log.warning("sidecar has %d rows but TypeDB has %d messages", n_kw, n_db)
            if self.cfg.rebuild_on_mismatch:
                out["repaired"] = self._repair_mismatched_users()
        return out

    def _repair_mismatched_users(self) -> dict[str, Any]:
        """Rebuild the sidecar only for users whose row count differs from TypeDB's message count.

        A mismatch comes from Adds cut off between the TypeDB commit and the sidecar write; AML retries those
        and the replay path repairs them too, so this is a safety net. Rebuilding every user took ~250 s at 0.9M
        messages; per-user counts take seconds."""
        t0 = time.time()
        res = Q.run(self.db, Q.LIBRARY["count_messages_by_user"], database=self.cfg.database)
        db_counts = {u: int(n) for u, n in zip(res.column("u"), res.column("n"))}
        kw_counts = self.keywords.counts_by_user()
        bad = sorted(u for u in set(db_counts) | set(kw_counts) if db_counts.get(u, 0) != kw_counts.get(u, 0))
        rows = sum(self.rebuild_keywords(u)["rows"] for u in bad)
        out = {"users": len(bad), "rows": rows, "seconds": round(time.time() - t0, 2)}
        log.info("repaired keyword sidecar for users whose counts differed: %s", out)
        return out

    def _count_all_messages(self) -> int:
        res = self.db.query(self.cfg.database, "match $m isa chat_source; reduce $n = count;")
        return int(res.scalar("n") or 0)

    def close(self) -> None:
        self.keywords.close()

    def health(self) -> bool:
        if not self.ready:
            return False
        now = time.time()
        with self._health_lock:
            if now - self._health_at < 1.0:
                return self._health_ok
        ok = self.db.health(timeout=2.0)
        with self._health_lock:
            self._health_ok, self._health_at = ok, time.time()
        return ok

    def _mark_down(self) -> None:
        with self._health_lock:
            self._health_ok, self._health_at = False, time.time()

    # -------------------------------------------------------------------------------------------- slots
    @contextmanager
    def _slot(self, sem: threading.BoundedSemaphore, kind: str) -> Iterator[None]:
        t0 = time.perf_counter()
        if not sem.acquire(timeout=self.cfg.slot_wait_s):
            self.metrics.inc("slot_timeout_" + kind)
            raise Unavailable("TypeDB is busy (no %s slot within %.0f s)" % (kind, self.cfg.slot_wait_s))
        waited = time.perf_counter() - t0
        if waited > 0.05:
            self.metrics.inc("slot_waits_" + kind)
        try:
            yield
        finally:
            sem.release()

    @contextmanager
    def _typedb_errors(self) -> Iterator[None]:
        """Map transport failures to 503 (AML retries it) and mark the service unhealthy."""
        try:
            yield
        except (ServerDied, TypeDBConnectionError) as e:
            self._mark_down()
            self.metrics.inc("typedb_unavailable")
            raise Unavailable("TypeDB is unavailable: %s" % type(e).__name__) from e

    # -------------------------------------------------------------------------------------------- embeddings
    def _embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        try:
            vecs = self.embedder.embed_queries(texts) if query else self.embedder.embed(texts)
        except Exception as e:  # model server down or failing: retryable
            self.metrics.inc("embed_errors")
            raise Unavailable("embedder failed: %s" % type(e).__name__) from e
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.shape != (len(texts), Q.DIM) or not np.all(np.isfinite(vecs)):
            raise ServiceError("embedder returned %s or non-finite values" % (vecs.shape,))
        return vecs

    # -------------------------------------------------------------------------------------------- Add
    def add(self, body: Any, info: Optional[dict] = None) -> dict:
        """AML Add. Returns the reply; raises ServiceError. `info` collects fields for the request log."""
        info = {} if info is None else info
        req = parse_add(body, self.cfg.max_messages_per_add)
        info.update(user=user_ref(req.user_id), request_id=req.request_id, messages=len(req.messages))
        rk = request_key(req.user_id, req.request_id)
        mids = [message_key(req.user_id, req.request_id, i) for i in range(len(req.messages))]
        vecs = self._embed([m.content for m in req.messages])
        t_lock = time.perf_counter()
        with self.user_locks.hold(req.user_id):
            info["lock_wait_ms"] = round((time.perf_counter() - t_lock) * 1000, 1)
            with self._slot(self.write_slots, "write"), self._typedb_errors():
                outcome, attempts = self._add_with_retries(req, rk, mids, vecs)
            info["outcome"], info["attempts"] = outcome, attempts
            rows = [(mid, m.content) for mid, m in zip(mids, req.messages)]
            try:
                if outcome == "written":
                    self.keywords.add(req.user_id, rows)
                else:  # idempotent replay: repair rows a crash may have lost between the TypeDB commit and here
                    repaired = self.keywords.add(req.user_id, rows)
                    if repaired:
                        info["sidecar_repaired"] = repaired
                        self.metrics.inc("sidecar_repaired", repaired)
            except Exception as e:
                self.metrics.inc("sidecar_errors")
                raise ServiceError("keyword sidecar write failed (%s); retry the Add" % type(e).__name__) from e
        self.metrics.inc("add_" + outcome)
        return req.reply()

    def _add_with_retries(self, req: AddRequest, rk: str, mids: list[str], vecs: np.ndarray) -> tuple[str, int]:
        delay = 0.05
        deadline = time.monotonic() + self.cfg.add_retry_budget_s
        lost = 0
        for attempt in range(1, self.cfg.commit_attempts + 1):
            last = attempt == self.cfg.commit_attempts or time.monotonic() > deadline
            try:
                return self._add_tx(req, rk, mids, vecs), attempt
            except PayloadConflict:
                raise
            except TypeDBError as e:
                self._forget_user(req.user_id)
                if is_conflict(e):
                    self.metrics.inc("commit_conflicts")
                    if last:
                        raise Unavailable("commit conflicts persisted after %d attempts" % attempt,
                                          code="STC2") from e
                else:
                    self.metrics.inc("typedb_errors")
                    # error codes only: TypeDB messages can quote given values (user content)
                    log.error("Add %s: TypeDB error %s", user_ref(req.user_id), ",".join(e.codes) or e.code)
                    raise ServiceError("TypeDB error %s" % e.code, code=e.code) from e
            except ServerDied:
                self._forget_user(req.user_id)
                raise
            except TypeDBConnectionError:
                # A lost exchange while the server is up leaves the commit outcome unknown; the next attempt re-reads
                # the add_request first, so retrying is safe.
                self._forget_user(req.user_id)
                lost += 1
                self.metrics.inc("typedb_lost_exchange")
                if last or lost >= self.cfg.lost_exchange_attempts:
                    raise
            except Exception:
                self._forget_user(req.user_id)
                raise
            time.sleep(delay * random.uniform(0.5, 1.5))
            delay = min(delay * 2, 2.0)
        raise AssertionError("unreachable")

    def _forget_user(self, user_id: str) -> None:
        """Drop every cached fact about a user after a failed attempt; the next attempt re-reads them."""
        with self._cache_lock:
            self._next_seq.pop(user_id, None)
            self._spaces.discard(user_id)
            self._sessions.pop(user_id, None)

    def _add_tx(self, req: AddRequest, rk: str, mids: list[str], vecs: np.ndarray) -> str:
        L = Q.LIBRARY
        uid = req.user_id
        skey = session_key(uid, req.session_id)
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%S.%f")
        with self._cache_lock:
            space_known = uid in self._spaces
            session_known = skey in self._sessions.get(uid, ())
            next_seq = self._next_seq.get(uid)
        with self.db.transaction(self.cfg.database, "write", timeout_millis=self.cfg.tx_timeout_ms) as tx:
            found = Q.run(tx, L["find_add_request"], [{"rk": rk}]).rows
            if found:
                if found[0]["h"] == req.payload_hash:
                    return "replay"
                self.metrics.inc("add_409")
                raise PayloadConflict("request_id %r was already used with a different payload" % req.request_id)
            if not space_known:
                space_known = bool(Q.run(tx, L["find_space"], [{"u": uid}]).rows)
                if not space_known:
                    Q.run(tx, L["insert_space"], [{"u": uid}])
                    next_seq = 0
                    session_known = False
            if next_seq is None:
                mx = Q.run(tx, L["max_seq"], [{"u": uid}]).rows
                cur = mx[0].get("max") if mx else None
                next_seq = 0 if cur is None else int(cur) + 1
            if not session_known:
                if not Q.run(tx, L["find_session"], [{"sk": skey}]).rows:
                    _expect(Q.run(tx, L["insert_session"], [{"u": uid, "sk": skey}]), 1, "insert_session")
            groups: dict[str, tuple[list[dict], list]] = {}
            for i, (m, mid) in enumerate(zip(req.messages, mids)):
                row = {"u": uid, "sk": skey, "mid": mid, "spk": m.role, "c": m.content, "seq": next_seq + i,
                       "rec": now}
                name = "insert_message"
                if m.name is not None:
                    name += "_named"
                    row["name"] = m.name
                if m.said_at is not None:
                    name += "_timed"
                    row["t"] = m.said_at
                rows, vs = groups.setdefault(name, ([], []))
                rows.append(row)
                vs.append(vecs[i])
            for name, (rows, vs) in groups.items():
                _expect(Q.run(tx, L[name], rows, vectors={"e": vs}), len(rows), name)
            _expect(Q.run(tx, L["insert_add_request"], [{"u": uid, "rk": rk, "ph": req.payload_hash, "rec": now}]),
                    1, "insert_add_request")
            tx.commit()
        with self._cache_lock:
            if len(self._spaces) > 200_000:  # crude bound; entries are re-learnt from TypeDB
                self._spaces.clear()
                self._sessions.clear()
            self._spaces.add(uid)
            self._sessions.setdefault(uid, set()).add(skey)
            self._next_seq[uid] = next_seq + len(req.messages)
            self._next_seq.move_to_end(uid)
            while len(self._next_seq) > 100_000:
                self._next_seq.popitem(last=False)
        return "written"

    # -------------------------------------------------------------------------------------------- Search
    def search(self, body: Any, info: Optional[dict] = None) -> dict:
        """AML Search. Returns the reply; raises ServiceError. `info` collects fields for the request log."""
        info = {} if info is None else info
        req = parse_search(body, self.cfg.max_top_k)
        info.update(user=user_ref(req.user_id), top_k=req.top_k)
        t0 = time.perf_counter()
        with self._slot(self.search_slots, "search"):
            info["queue_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return self._search(req, info)

    def _search(self, req: SearchRequest, info: dict) -> dict:
        cfg = self.cfg
        weight = cfg.kw_weight
        n_vec = max(cfg.recall_n, min(req.top_k, Q.TOP_K_RECALL_CAP))
        tmpl = Q.recall_template(n_vec)
        t0 = time.perf_counter()
        qv = self._embed([truncate_tokens(req.query, cfg.max_query_tokens) or " "], query=True)
        info["embed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        t0 = time.perf_counter()
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            vec_rows = Q.run(self.db, tmpl, [{"u": req.user_id}], vectors={"q": [qv[0]]},
                             database=cfg.database).rows
        info["vector_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        kw_hits: list = []
        if weight > 0:  # weight 0 is vectors only: the keyword list would add nothing to any score
            t0 = time.perf_counter()
            kw_hits = self.keywords.search(req.user_id, req.query, cfg.bm25_n)
            info["bm25_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        fused = weighted_rrf([[r["mid"] for r in vec_rows], [m for m, _ in kw_hits]], (1.0, weight), cfg.rrf_k)
        info["candidates"] = {"vector": len(vec_rows), "bm25": len(kw_hits), "fused": len(fused)}
        if not fused:
            return {"data": []}
        if cfg.assembly == "msg":
            return self._search_messages(req, fused, info)
        return self._search_fit(req, fused, info)

    def _search_messages(self, req: SearchRequest, fused: list[tuple[str, float]], info: dict) -> dict:
        """Stage 1: one item per message in fused order."""
        want = [m for m, _ in fused[:req.top_k + 16]]
        t0 = time.perf_counter()
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            rows = Q.run(self.db, Q.LIBRARY["fetch_messages"], [{"u": req.user_id, "mid": m} for m in want],
                         database=self.cfg.database).rows
        info["fetch_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        owned = {r["mid"]: r for r in rows}
        foreign = [m for m in want if m not in owned]
        if foreign:  # the post-filter caught ids the user's space does not own (stale sidecar rows): never return them
            self.metrics.inc("search_filtered_ids", len(foreign))
            info["filtered"] = len(foreign)
        score = dict(fused)
        items = assemble_messages(((Row(mid, owned[mid]["c"], owned[mid].get("t"), 0, ""), score[mid])
                                   for mid in want if mid in owned), req.top_k)
        info["items"] = len(items)
        return {"data": [it.reply() for it in items]}

    # ------------------------------------------------------------------------------------------- Search: fit windows
    def _search_fit(self, req: SearchRequest, fused: list[tuple[str, float]], info: dict) -> dict:
        """Stage 2: the budget-aware window assembler (tam/service/assemble.py), the offline arm A2 `fit`.

        TypeDB round trips: fused candidates with seq and session (fetch_messages_meta, isolation post-filter, more
        on demand while filling), one walk of every session a seed belongs to (session_index: seq and message id of
        each of its messages, so positions are exact even for sessions written interleaved with others), then the
        content of the widest rung's window members that are not fused candidates already (fetch_messages)."""
        cfg, uid = self.cfg, req.user_id
        assert self.tok is not None, "fit assembly needs the token counter (MemoryService.start)"
        timings = {"meta_ms": 0.0}
        rows = _FusedRows(fused, lambda mids: self._fetch_meta(uid, mids, timings),
                          first=max(req.top_k, FIT_LADDER[0]) + 16)
        seeds = rows.head(FIT_LADDER[0])
        t0 = time.perf_counter()
        layouts, index = self._session_index(uid, {r.session for r, _ in seeds})
        info["layout_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        seed_pos = [(r.session, layouts[r.session].pos(r.seq), s) for r, s in seeds]
        widest = build_spans(seed_pos, layouts, req.top_k)
        t0 = time.perf_counter()
        members = self._fetch_members(uid, widest, layouts, index, rows)
        info["windows_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        def member(sess: str, seq: int) -> Row:
            r = members.get((sess, seq))
            if r is None:
                raise ServiceError("window member (%s, seq %d) was not fetched" % (user_ref(uid), seq))
            return r

        t0, meta0 = time.perf_counter(), timings["meta_ms"]
        res: FitResult = assemble_fit(rows, seeds, layouts, member, req.top_k, cfg.answer_budget, self.tok,
                                      framing=cfg.framing_tokens)
        info["assemble_ms"] = round((time.perf_counter() - t0) * 1000 - (timings["meta_ms"] - meta0), 1)
        info["meta_ms"] = round(timings["meta_ms"], 1)
        if rows.filtered:
            self.metrics.inc("search_filtered_ids", rows.filtered)
            info["filtered"] = rows.filtered
        # isolation guard: every message an item names was returned by a template that bound this user's space
        mine = rows.owned | {m.mid for m in members.values()}
        if any(mid not in mine for it in res.items for mid in item_message_ids(it.id)):
            raise ServiceError("a Search item of %s names a message outside the user's space" % user_ref(uid))
        info.update(items=len(res.items), rung=res.seeds, tokens=res.tokens,
                    windows=sum(1 for it in res.items if it.n_messages > 1), meta_fetches=rows.fetches)
        self.metrics.inc("search_fit_rung_%d" % res.seeds)
        if not res.fits:
            self.metrics.inc("search_over_budget")
        return {"data": [it.reply() for it in res.items]}

    def _fetch_meta(self, uid: str, mids: list[str], timings: dict) -> dict[str, Row]:
        t0 = time.perf_counter()
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            res = Q.run(self.db, Q.LIBRARY["fetch_messages_meta"], [{"u": uid, "mid": m} for m in mids],
                        database=self.cfg.database).rows
        prefix = _user_prefix(uid)
        out = {}
        for r in res:
            if not r["sk"].startswith(prefix):
                raise ServiceError("session key of %s does not belong to the user" % user_ref(uid))
            out[r["mid"]] = Row(r["mid"], r["c"], r.get("t"), int(r["s"]), r["sk"])
        timings["meta_ms"] += (time.perf_counter() - t0) * 1000
        return out

    def _session_index(self, uid: str, sessions: set[str]) \
            -> tuple[dict[str, SessionLayout], dict[tuple[str, int], str]]:
        """Walk each given session once: its layout (seqs in order) and the message id at each (session, seq)."""
        if not sessions:
            return {}, {}
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            res = Q.run(self.db, Q.LIBRARY["session_index"], [{"u": uid, "sk": k} for k in sorted(sessions)],
                        database=self.cfg.database).rows
        prefix = _user_prefix(uid)
        seqs: dict[str, list[int]] = {}
        index: dict[tuple[str, int], str] = {}
        for r in res:
            sk, sq = r["sk"], int(r["s"])
            if not sk.startswith(prefix):
                raise ServiceError("session key of %s does not belong to the user" % user_ref(uid))
            seqs.setdefault(sk, []).append(sq)
            index[(sk, sq)] = r["mid"]
        missing = sessions - set(seqs)
        if missing:
            raise ServiceError("no messages for %d session(s) of %s" % (len(missing), user_ref(uid)))
        layouts = {k: SessionLayout.from_seqs(v) for k, v in seqs.items()}
        gapped = sum(1 for lay in layouts.values() if lay.seqs is not None)
        if gapped:  # sessions written interleaved with other sessions: positions still exact (seq order)
            self.metrics.inc("search_gapped_sessions", gapped)
        return layouts, index

    def _fetch_members(self, uid: str, spans: Sequence[Span], layouts: dict[str, SessionLayout],
                       index: dict[tuple[str, int], str], rows: "_FusedRows") -> dict[tuple[str, int], Row]:
        """Every message of the given spans, keyed (session key, seq): fused candidates already fetched are reused,
        the rest come from fetch_messages, which returns only messages the user's space owns."""
        out: dict[tuple[str, int], Row] = {}
        known = {(r.session, r.seq): r for r, _ in rows.rows}
        need: dict[str, tuple[str, int]] = {}
        for sp in spans:
            lay = layouts[sp.session]
            for p in range(sp.lo, sp.hi + 1):
                key = (sp.session, lay.seq(p))
                if key in known:
                    out[key] = known[key]
                else:
                    need[index[key]] = key
        if need:
            with self._slot(self.read_slots, "read"), self._typedb_errors():
                res = Q.run(self.db, Q.LIBRARY["fetch_messages"], [{"u": uid, "mid": m} for m in need],
                            database=self.cfg.database).rows
            for r in res:
                sk, sq = need[r["mid"]]
                out[(sk, sq)] = Row(r["mid"], r["c"], r.get("t"), sq, sk)
            if len(res) != len(need):
                raise ServiceError("window of %s came back incomplete" % user_ref(uid))
        return out

    # -------------------------------------------------------------------------------------------- admin
    def _user_messages(self, user_id: str, window: int = 5000) -> list[dict]:
        L = Q.LIBRARY
        mx = Q.run(self.db, L["max_seq"], [{"u": user_id}], database=self.cfg.database).rows
        top = mx[0].get("max") if mx else None
        if top is None:
            return []
        out: list[dict] = []
        for lo in range(0, int(top) + 1, window):
            out.extend(Q.run(self.db, L["user_messages"], [{"u": user_id, "lo": lo, "hi": lo + window}],
                             database=self.cfg.database).rows)
        return out

    def user_stats(self, body: Any, info: Optional[dict] = None) -> dict:
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        uid = _check_text("user_id", body.get("user_id"))
        if info is not None:
            info["user"] = user_ref(uid)
        L = Q.LIBRARY
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            msgs = self._user_messages(uid)
            n_msgs = Q.run(self.db, L["count_messages"], [{"u": uid}], database=self.cfg.database).rows
            n_req = Q.run(self.db, L["count_add_requests"], [{"u": uid}], database=self.cfg.database).rows
            n_ses = Q.run(self.db, L["count_sessions"], [{"u": uid}], database=self.cfg.database).rows
        count = lambda rows: int(rows[0].get("n") or 0) if rows else 0  # noqa: E731
        digests = sorted(hashlib.sha256(r["c"].encode("utf-8")).hexdigest() for r in msgs)
        reply = {"user_id": uid, "messages": count(n_msgs), "distinct_messages": len({r["mid"] for r in msgs}),
                 "add_requests": count(n_req), "sessions": count(n_ses),
                 "content_digest": hashlib.sha256("".join(digests).encode("ascii")).hexdigest()}
        if len(msgs) != reply["messages"]:
            log.error("user_stats %s: %d messages counted but %d read by seq window", user_ref(uid),
                      reply["messages"], len(msgs))
        return reply

    def owner(self, body: Any, info: Optional[dict] = None) -> dict:
        if not isinstance(body, dict) or not isinstance(body.get("ids"), list):
            raise BadRequest("body must be {\"ids\": [...]}")
        ids = body["ids"]
        if len(ids) > 100_000 or not all(isinstance(i, str) for i in ids):
            raise BadRequest("ids must be a list of at most 100000 strings")
        owners: dict[str, Optional[str]] = {i: None for i in ids}
        uniq = sorted({m for i in ids if i for m in item_message_ids(i)})
        found: dict[str, str] = {}
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            for k in range(0, len(uniq), 1000):
                part = uniq[k:k + 1000]
                for r in Q.run(self.db, Q.LIBRARY["message_owner"], [{"mid": m} for m in part],
                               database=self.cfg.database).rows:
                    found[r["mid"]] = r["u"]
        for i in ids:  # a window id names its first and last message: it has an owner only when both share it
            got = {found.get(m) for m in item_message_ids(i)} if i else {None}
            owners[i] = got.pop() if len(got) == 1 else None
        if info is not None:
            info["ids"] = len(ids)
        return {"owners": owners}

    def metrics_snapshot(self) -> dict[str, Any]:
        return {"counters": self.metrics.snapshot(), "startup": self.startup}

    # -------------------------------------------------------------------------------------------- sidecar rebuild
    def rebuild_keywords(self, user_id: Optional[str] = None) -> dict[str, Any]:
        """Rebuild the BM25 sidecar from TypeDB: every user (atomically) or one user."""
        t0 = time.time()
        if user_id is not None:
            rows = [(r["mid"], r["c"]) for r in self._user_messages(user_id)]
            n = self.keywords.replace_user(user_id, rows)
            return {"users": 1, "rows": n, "seconds": round(time.time() - t0, 2)}
        users = sorted(set(Q.run(self.db, Q.LIBRARY["list_users"], database=self.cfg.database).column("u")))

        def gen():
            for u in users:
                yield u, [(r["mid"], r["c"]) for r in self._user_messages(u)]

        out = self.keywords.replace_all(gen())
        out["seconds"] = round(time.time() - t0, 2)
        log.info("rebuilt keyword sidecar: %s", out)
        return out


def _user_prefix(user_id: str) -> str:
    """Every session key of a user starts with this (session_key)."""
    return session_key(user_id, "")


class _FusedRows:
    """The fused candidates as (Row, score), owned messages only, in fused order, fetched from TypeDB on demand:
    `first` candidates at once, the rest in one more batch if the fill step reaches them."""

    def __init__(self, fused: Sequence[tuple[str, float]], fetch, first: int):
        self.fused, self.fetch, self.first = fused, fetch, first
        self.rows: list[tuple[Row, float]] = []
        self.owned: set[str] = set()
        self.done = self.filtered = self.fetches = 0

    def _more(self) -> bool:
        if self.done >= len(self.fused):
            return False
        n = self.first if self.done == 0 else len(self.fused) - self.done
        part = self.fused[self.done:self.done + n]
        got = self.fetch([m for m, _ in part])
        for mid, score in part:
            r = got.get(mid)
            if r is None:  # the post-filter: an id the user's space does not own is never returned
                self.filtered += 1
                continue
            self.rows.append((r, score))
            self.owned.add(mid)
        self.done += len(part)
        self.fetches += 1
        return True

    def head(self, n: int) -> list[tuple[Row, float]]:
        while len(self.rows) < n and self._more():
            pass
        return self.rows[:n]

    def __iter__(self):
        i = 0
        while True:
            while i >= len(self.rows):
                if not self._more():
                    return
            yield self.rows[i]
            i += 1


def _expect(res: Q.QueryResult, n: int, what: str) -> None:
    if len(res) != n:
        raise ServiceError("%s: expected %d inserted rows, got %d (a match failed)" % (what, n, len(res)))


def rrf(lists: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion: score(id) = sum over lists of 1 / (k + rank), rank from 1. Ties keep the order of
    first appearance (vector list first)."""
    score: dict[str, float] = {}
    order: dict[str, int] = {}
    for lst in lists:
        for rank, mid in enumerate(lst, start=1):
            score[mid] = score.get(mid, 0.0) + 1.0 / (k + rank)
            order.setdefault(mid, len(order))
    return sorted(score.items(), key=lambda kv: (-kv[1], order[kv[0]]))
