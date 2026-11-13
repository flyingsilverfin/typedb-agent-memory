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

import bisect
import dataclasses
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
from tam.service import vg as VG            # DR2 (docs/DR2.md): version-group blocks, behind TAM_VERSION_GROUPS
from tam.service import dates as DT           # SH1 (docs/SH1.md): resolved relative dates, behind TAM_DATES
from tam.service import prior as P
from tam.service import queries as Q
from tam.service.assemble import (AML_ANSWER_BUDGET, DEFAULT_ANSWER_BUDGET, ASSEMBLIES, FIT_LADDER, FRAMING_TOKENS, FitResult, OutItem, PACK_PREFIX, Row,
                                  SessionLayout, Span, TokenCounter, assemble_fit, assemble_messages, build_spans,
                                  item_message_ids, parse_pack, public_id, render_time, single_item, weighted_rrf)
from tam.service.keywords import KeywordIndex
from tam.typedb import ServerDied, TypeDB, TypeDBConnectionError, TypeDBError
from tam.forget import scope as FS
from tam.forget import scope2 as FS2          # FV2 (docs/FV2.md): statement-level retraction, behind TAM_FORGET_V2
from tam.forget import spans as SPN
from tam.forget import detect2 as D2
from tam.forget.detect import Request as ForgetRequest, classify as classify_request, is_clause
from tam.forget.schema import define_extension, define_extension_v2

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


def _env_float_or(name: str, default: float) -> float:
    v = _env_float(name)
    return default if v is None else v


def _env_onoff(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return default
    if v in ("on", "1", "true", "yes"):
        return True
    if v in ("off", "0", "false", "no"):
        return False
    raise ValueError("%s must be on or off, not %r" % (name, v))


def _env_rule():
    """TAM_FORGET_RULE: a JSON object of TopicRule fields (tam/forget/scope.py), or a path to a file holding one."""
    v = os.environ.get("TAM_FORGET_RULE", "").strip()
    if not v:
        return FS.DEFAULT_RULE
    if not v.startswith("{"):
        v = Path(v).read_text()
    return FS.TopicRule.from_json(v)


def _env_rule2():
    """TAM_FORGET_V2_RULE: a JSON object of Rule2 fields (tam/forget/scope2.py), or a path to a file holding one."""
    v = os.environ.get("TAM_FORGET_V2_RULE", "").strip()
    if not v:
        return FS2.DEFAULT_RULE2
    if not v.startswith("{"):
        v = Path(v).read_text()
    return FS2.Rule2.from_json(v)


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
    # S0 (docs/S0.md): the "user turns first" prior in the fit assembly's ranking (the offline arm fitw0 + userturn).
    # Off = Search exactly as before. It is defined for vectors-only fusion (keyword weight 0) and the fit assembly;
    # otherwise it stays off (the startup report's "userturn"."active"). w / cap: None = the arm's choice for the budget.
    userturn: bool = field(default_factory=lambda: _env_onoff("TAM_USERTURN", True))
    userturn_w: Optional[float] = field(default_factory=lambda: _env_float("TAM_USERTURN_W"))
    userturn_cap: Optional[int] = field(default_factory=lambda: (_env_int("TAM_USERTURN_CAP", 0)
                                                                 if os.environ.get("TAM_USERTURN_CAP", "").strip()
                                                                 else None))
    # SH1 (docs/SH1.md): two measured retrieval changes, both off by default (off = the Search of the S0 service,
    # byte for byte). tail_pack (docs/R2.md): fill the unused part of the reader's budget with the next-ranked
    # candidates (an extension of the S0 prior's path: inactive when the prior is). dates (docs/DT1.md): write the
    # resolved date after relative time expressions in the returned items, relative rules only, with the assembler
    # counting the added tokens (fit assembly).
    tail_pack: bool = field(default_factory=lambda: _env_onoff("TAM_TAIL_PACK", False))
    dates: bool = field(default_factory=lambda: _env_onoff("TAM_DATES", True))
    # DR2 (docs/DR2.md): version groups, off | on | gated, default off (off = the Search without them, byte for byte)
    version_groups: str = field(default_factory=lambda: VG.mode_from_env(os.environ.get("TAM_VERSION_GROUPS", "")))
    # D1 deletion (docs/D1.md): detect forget / withhold / undo requests at Add time, record them in TypeDB, and make
    # every Search path skip what they hide. Off = the Stage 2 service exactly (no extension, no detector).
    forget: bool = field(default_factory=lambda: _env_onoff("TAM_FORGET", True))
    forget_notice: bool = field(default_factory=lambda: _env_onoff("TAM_FORGET_NOTICE", True))
    forget_rule: Any = field(default_factory=lambda: _env_rule())
    notice_rank: int = field(default_factory=lambda: _env_int("TAM_NOTICE_RANK", FS.DEFAULT_NOTICE.rank))
    notice_scope_cos: float = field(default_factory=lambda: _env_float_or("TAM_NOTICE_SCOPE_COS",
                                                                          FS.DEFAULT_NOTICE.scope_cos))
    notice_max: int = FS.DEFAULT_NOTICE.max_items   # notice items per Search at most
    notice_show_rank: int = field(default_factory=lambda: _env_int("TAM_NOTICE_SHOW_RANK",
                                                                   FS.DEFAULT_NOTICE.notice_rank))
    notice_show_cos: float = field(default_factory=lambda: _env_float_or("TAM_NOTICE_SHOW_COS",
                                                                         FS.DEFAULT_NOTICE.notice_cos))
    # Users without an active retraction run the Stage 2 templates unchanged (no per-row visibility check)
    forget_fast_path: bool = field(default_factory=lambda: _env_onoff("TAM_FORGET_FAST_PATH", True))
    # FV2 (docs/FV2.md): forget the content, not the message. On: requests are read by detector v2 (D1's rules, then a
    # model-confirmed gate candidate), a retraction hides statements (spans) and what restates them instead of whole
    # messages, and Search cuts hidden statements out of a message at render time. Off (default) = D1 exactly.
    forget_v2: bool = field(default_factory=lambda: _env_onoff("TAM_FORGET_V2", False))
    forget_v2_rule: Any = field(default_factory=lambda: _env_rule2())
    # where gate candidates are confirmed: "" (none: D1's rules only), a path to a verdict file written by
    # scripts/fv2_confirm.py, or "ollama" (the chat model, cached; local experiments only)
    forget_confirm: str = field(default_factory=lambda: os.environ.get("TAM_FORGET_CONFIRM", "").strip())

    @property
    def notice_rule(self) -> "FS.NoticeRule":
        return FS.NoticeRule(rank=self.notice_rank, scope_cos=self.notice_scope_cos, notice_rank=self.notice_show_rank,
                             notice_cos=self.notice_show_cos, max_items=self.notice_max)

    @property
    def kw_weight(self) -> float:
        if self.keyword_weight is not None:
            return float(self.keyword_weight)
        return 1.0 if self.assembly == "msg" else 0.0

    @property
    def userturn_active(self) -> bool:
        """The prior applies to the fit assembly over vectors only (the offline arm's definition)."""
        return self.userturn and self.assembly == "fit" and self.kw_weight == 0

    @property
    def tail_pack_active(self) -> bool:
        """The tail pack tops up the list of the prior's path (the R2 arm is defined on `fitw0 + userturn`)."""
        return self.tail_pack and self.userturn_active

    @property
    def dates_active(self) -> bool:
        """The annotation is counted by the fit assembler's rungs; the single-message assembly ignores the flag."""
        return self.dates and self.assembly == "fit"

    @property
    def vg_active(self) -> bool:
        """Blocks are built from the fit assembler's items; the single-message assembly ignores the flag."""
        return self.version_groups != "off" and self.assembly == "fit"

    def vg_config(self) -> dict[str, Any]:
        return {"mode": self.version_groups, "active": self.vg_active}

    def check_search(self) -> None:
        """Raise ValueError on a Search configuration the service cannot serve as documented."""
        if self.version_groups not in VG.MODES:
            raise ValueError("TAM_VERSION_GROUPS must be one of %s, not %r" % (VG.MODES, self.version_groups))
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
        if self.userturn_w is not None and not (math.isfinite(self.userturn_w) and self.userturn_w > 0):
            raise ValueError("TAM_USERTURN_W must be a finite number > 0")
        if self.userturn_cap is not None and self.userturn_cap < 0:
            raise ValueError("TAM_USERTURN_CAP must be >= 0")

    def search_config(self) -> dict[str, Any]:
        return {"assembly": self.assembly, "keyword_weight": self.kw_weight, "recall_n": self.recall_n,
                "keyword_n": self.bm25_n, "rrf_k": self.rrf_k, "answer_budget": self.answer_budget,
                "framing_tokens": self.framing_tokens,
                "fit_ladder": list(FIT_LADDER) if self.assembly == "fit" else None}

    def userturn_config(self) -> dict[str, Any]:
        out: dict[str, Any] = {"enabled": self.userturn, "active": self.userturn_active}
        if self.userturn_active:   # the parameters for the configured budget (a Search with notices uses its own)
            out.update(P.params_for_budget(self.answer_budget, self.userturn_w, self.userturn_cap).as_dict())
        return out

    def tail_pack_config(self) -> dict[str, Any]:
        return {"enabled": self.tail_pack, "active": self.tail_pack_active}

    def dates_config(self) -> dict[str, Any]:
        out: dict[str, Any] = {"enabled": self.dates, "active": self.dates_active}
        if self.dates_active:
            out["rules"] = "relative"
            out["kinds"] = len(DT.RELATIVE_KINDS)
        return out

    def forget_config(self) -> dict[str, Any]:
        if not self.forget:
            return {"enabled": False}
        out = {"enabled": True, "notice": self.forget_notice, "rule": dataclasses.asdict(self.forget_rule),
               "engagement": dataclasses.asdict(self.notice_rule), "fast_path": self.forget_fast_path}
        if self.forget_v2:
            out["v2"] = {"enabled": True, "rule2": dataclasses.asdict(self.forget_v2_rule),
                         "gate": D2.GATE_VERSION, "confirm_prompt": D2.PROMPT_VERSION,
                         "confirm": self.forget_confirm or "off"}
        return out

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
    debug: bool = False     # "_debug": true asks an admin-enabled service for each item's message ids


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
    return SearchRequest(query=query, user_id=uid, top_k=min(top_k, max_top_k), options=opts,
                         debug=body.get("_debug") is True)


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
        self.confirmer = self._make_confirmer() if cfg.forget_v2 else D2.NullConfirmer()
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
        self.anchors = DT.AnchorTracker()           # SH1: per user, are all timestamps 16:00:00 UTC (date-only source)
        self.vg_cache = VG.SentenceCache(lambda texts: self._embed(list(texts)))   # DR2: sentence vectors for the blocks
        self._dated_tokens: dict = {}               # SH1: annotated token counts by (shifted, item key)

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
        if self.cfg.forget:   # schema/retraction.tql (idempotent: nothing happens when it is there)
            define_extension(self.db, name)
            if self.cfg.forget_v2:   # schema/retraction_v2.tql (FV2; idempotent)
                define_extension_v2(self.db, name)
        probe = self._embed(["embedder check"])  # fails fast on a wrong dimension or an unreachable model
        assert probe.shape == (1, Q.DIM)
        temps = None if self.cfg.forget else [t for t in Q.LIBRARY.values() if t.name not in FS.FORGET_TEMPLATES]
        if self.cfg.forget and self.cfg.forget_v2:   # the v2 templates (not in Q.LIBRARY) need the v2 schema
            temps = list(Q.LIBRARY.values()) + list(FS2.V2_LIBRARY.values())
        check = Q.check_library(self.db, name, temps, dry_run=self.cfg.check_dry_run)
        info: dict[str, Any] = {"database": name, "created_schema": created, "templates": check,
                                "search": self.cfg.search_config(), "forget": self.cfg.forget_config(),
                "userturn": self.cfg.userturn_config(), "tail_pack": self.cfg.tail_pack_config(),
                "dates": self.cfg.dates_config(), "version_groups": self.cfg.vg_config()}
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
        fplan = self._detect(req) if self.cfg.forget else []
        texts = [m.content for m in req.messages]
        for fr in fplan:   # topic phrases: scored against messages (topic instruction) and kept as the scope phrase
            if fr.request.scope == "topic" and fr.request.topic:
                fr.tv_index, fr.sv_index = len(texts), len(texts) + 1
                texts += [FS.topic_text(fr.request.topic, self.embedder), fr.request.topic]
        vecs = self._embed(texts)
        for fr in fplan:
            if fr.tv_index is not None:
                fr.tv, fr.sv = vecs[fr.tv_index], vecs[fr.sv_index]
        vecs = vecs[:len(req.messages)]
        if fplan:
            info["forget_requests"] = len(fplan)
        t_lock = time.perf_counter()
        with self.user_locks.hold(req.user_id):
            info["lock_wait_ms"] = round((time.perf_counter() - t_lock) * 1000, 1)
            with self._slot(self.write_slots, "write"), self._typedb_errors():
                outcome, attempts = self._add_with_retries(req, rk, mids, vecs, fplan, info)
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
        if outcome == "written":   # counted once per committed Add (attempts that conflicted are not)
            for k in ("retractions", "revocations", "acknowledgements", "restores_without_target"):
                n = (info.get("forget") or {}).get(k)
                if n:
                    self.metrics.inc("forget_" + k, n)
        return req.reply()

    def _detect(self, req: AddRequest) -> list["_Planned"]:
        """Forget / withhold / undo requests among the Add's user messages (tam/forget/detect.py)."""
        out = []
        for i, m in enumerate(req.messages):
            if m.role != "user":
                continue
            if self.cfg.forget_v2:   # D1's rules, then a gate candidate confirmed by the model (tam/forget/detect2.py)
                d2 = D2.classify2(m.content, _naive(m.said_at), self.confirmer)
                if d2.request is not None:
                    out.append(_Planned(i, d2.request, replacement=d2.replacement))
                    self.metrics.inc("forget_detected_" + d2.request.action)
                    self.metrics.inc("forget_v2_source_" + d2.source)
                elif d2.candidate:
                    self.metrics.inc("forget_v2_candidate_unconfirmed")
                elif d2.undecided:
                    self.metrics.inc("forget_undecided")
                continue
            det = classify_request(m.content, _naive(m.said_at))
            if det.request is not None:
                out.append(_Planned(i, det.request))
                self.metrics.inc("forget_detected_" + det.request.action)
            elif det.undecided:
                self.metrics.inc("forget_undecided")
        return out

    def _make_confirmer(self):
        spec = self.cfg.forget_confirm
        if not spec:
            return D2.NullConfirmer()
        if spec == "ollama":
            from tam.tier1.backends import CachedChat, CallCache, OllamaNative
            return D2.ChatConfirmer(CachedChat(OllamaNative(config.CHAT_MODEL, timeout=900, attempts=3),
                                               CallCache(config.VAR_DIR / "llm_calls.sqlite")))
        return D2.CacheConfirmer.load(spec)

    def _add_with_retries(self, req: AddRequest, rk: str, mids: list[str], vecs: np.ndarray,
                          fplan: Sequence["_Planned"] = (), info: Optional[dict] = None) -> tuple[str, int]:
        delay = 0.05
        deadline = time.monotonic() + self.cfg.add_retry_budget_s
        lost = 0
        for attempt in range(1, self.cfg.commit_attempts + 1):
            last = attempt == self.cfg.commit_attempts or time.monotonic() > deadline
            try:
                return self._add_tx(req, rk, mids, vecs, fplan, info), attempt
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

    def _add_tx(self, req: AddRequest, rk: str, mids: list[str], vecs: np.ndarray,
                fplan: Sequence["_Planned"] = (), info: Optional[dict] = None) -> str:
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
            fresh = False
            if not space_known:
                space_known = bool(Q.run(tx, L["find_space"], [{"u": uid}]).rows)
                if not space_known:
                    Q.run(tx, L["insert_space"], [{"u": uid}])
                    next_seq = 0
                    session_known = False
                    fresh = True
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
            if self.cfg.forget:
                t0 = time.perf_counter()
                fsum = self._forget_tx(tx, req, mids, next_seq, skey, fplan, now)
                if info is not None and (fsum or fplan):
                    fsum["forget_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    info["forget"] = fsum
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
        if self.cfg.dates:
            self.anchors.note_add(uid, [m.said_at for m in req.messages], fresh)
        return "written"

    def _forget_tx(self, tx, req: AddRequest, mids: list[str], next_seq: int, skey: str,
                   fplan: Sequence["_Planned"], now: str) -> dict:
        """Inside the Add's write transaction, after its messages: one retraction (or revocation) per detected request,
        resolved against the user's earlier messages (docs/D1.md), plus the acknowledgement rule (the assistant's
        reply right after a request is retracted with it, also when it opens the next Add)."""
        uid = req.user_id
        out: dict[str, Any] = {}
        v2 = self.cfg.forget_v2
        resolver = FS2.Resolver2(self.cfg.forget_rule, self.cfg.forget_v2_rule) if v2 else FS.Resolver(self.cfg.forget_rule)
        lead = 0
        while lead < len(req.messages) and req.messages[lead].role == "assistant":
            lead += 1
        if lead and next_seq > 0:
            rids = set(Q.run(tx, Q.LIBRARY["fg_prev_request"],
                             [{"u": uid, "sk": skey, "pseq": next_seq - 1}]).column("rid"))
            for rid in sorted(rids):
                resolver.link(tx, uid, rid, mids[:lead], "fg_link_retracted")
                out["acknowledgements"] = out.get("acknowledgements", 0) + lead
        for fr in fplan:
            r, i = fr.request, fr.index
            m = req.messages[i]
            if r.action == "restore":
                rids = resolver.restore_targets(tx, uid, r, fr.tv)
                for rid in rids:
                    resolver.write_revocation(tx, uid, rid, mids[i], now)
                    out["revocations"] = out.get("revocations", 0) + 1
                if not rids:
                    out["restores_without_target"] = out.get("restores_without_target", 0) + 1
                continue
            if v2:
                ack = []
                j = i + 1
                while j < len(req.messages) and req.messages[j].role == "assistant":   # its acknowledgement
                    ack.append(mids[j])
                    j += 1
                whole = [mids[i]] if (r.scope == "topic" and (is_clause(r.topic or "") or fr.replacement)) else []
                res2 = resolver.resolve2(tx, uid, r, mids[i], next_seq + i, m.role, m.name, skey, fr.tv,
                                         lambda texts: self._embed(list(texts)), ack, whole)
                rid = resolver.write_retraction2(tx, uid, r, mids[i], res2, now, se=fr.sv)
                if fr.replacement:
                    resolver.write_replacement(tx, uid, rid, fr.replacement)
                out["retractions"] = out.get("retractions", 0) + 1
                out["hidden"] = out.get("hidden", 0) + len(res2.hard_msgs)
                out["borderline"] = out.get("borderline", 0) + len(res2.soft_msgs)
                out["spans_hidden"] = out.get("spans_hidden", 0) + res2.detail.get("spans_hidden", 0)
                out["spans_borderline"] = out.get("spans_borderline", 0) + res2.detail.get("spans_borderline", 0)
                out["cut_messages"] = out.get("cut_messages", 0) + len(res2.cut_msgs)
                out["restated"] = out.get("restated", 0) + res2.detail.get("restated", 0)
                continue
            res = resolver.resolve(tx, uid, r, mids[i], next_seq + i, m.role, m.name, skey, fr.tv)
            if r.scope == "topic" and is_clause(r.topic or ""):
                res.hard.append(mids[i])   # "forget that my salary is ...": the request restates the fact
            j = i + 1
            while j < len(req.messages) and req.messages[j].role == "assistant":   # its acknowledgement
                if mids[j] not in res.hard:
                    res.hard.append(mids[j])
                j += 1
            res.soft = [x for x in res.soft if x not in set(res.hard)]
            resolver.write_retraction(tx, uid, r, mids[i], res, now, se=fr.sv)
            out["retractions"] = out.get("retractions", 0) + 1
            out["hidden"] = out.get("hidden", 0) + len(res.hard)
            out["borderline"] = out.get("borderline", 0) + len(res.soft)
        return out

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
        t0 = time.perf_counter()
        qv = self._embed([truncate_tokens(req.query, cfg.max_query_tokens) or " "], query=True)
        info["embed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        req._qv = qv[0]   # type: ignore[attr-defined]  # the version groups score sentences against the query vector
        vis = _Vis()
        active: list[FS.Active] = []
        if cfg.forget:
            t0 = time.perf_counter()
            active = self._active(req.user_id)
            vis.live = bool(active) or not cfg.forget_fast_path
            if active:
                hidden, evidence = self._hidden(req.user_id)
                vis.hidden, vis.ev = hidden | evidence, bool(evidence)
                if cfg.forget_v2:
                    vis.spans = self._hidden_spans(req.user_id, active)
            info["forget_active_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        t0 = time.perf_counter()
        vec_rows = self._recall(req.user_id, qv[0], n_vec, vis)
        info["vector_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if active:
            t0 = time.perf_counter()
            vec_rows = self._engage(req, qv[0], n_vec, vis, active, vec_rows, info)
            info["forget_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        kw_hits: list = []
        if weight > 0:  # weight 0 is vectors only: the keyword list would add nothing to any score
            t0 = time.perf_counter()
            kw_hits = [(m, sc) for m, sc in self.keywords.search(req.user_id, req.query, cfg.bm25_n)
                       if m not in vis.hidden]   # the sidecar knows nothing of retractions; the live fetch rechecks
            info["bm25_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        fused = weighted_rrf([[r["mid"] for r in vec_rows], [m for m, _ in kw_hits]], (1.0, weight), cfg.rrf_k)
        info["candidates"] = {"vector": len(vec_rows), "bm25": len(kw_hits), "fused": len(fused)}
        if not fused and not vis.notices:
            out: dict = {"data": []}
        elif cfg.assembly == "msg":
            out = self._search_messages(req, fused, info, vis)
        elif cfg.userturn_active:
            out = self._search_fit_userturn(req, fused, info, vis)
        else:
            out = self._search_fit(req, fused, info, vis)
        if cfg.forget and not vis.live and not getattr(req, "_rechecked", False):
            # fast path (no active retraction when the Search began): if a retraction committed meanwhile, the reads
            # above may predate it; run again on the live path, so a reply never ignores a committed retraction
            if self._active(req.user_id):
                self.metrics.inc("search_forget_recheck")
                req._rechecked = True   # type: ignore[attr-defined]
                return self._search(req, info)
        if cfg.forget_v2 and active and not getattr(req, "_rechecked", False):
            # FV2: the statements to cut were read before the recall; if a retraction committed (or was revoked) meanwhile
            # the reply could carry an uncut message, so run again on the new list (the D1 templates already filter
            # whole messages inside the query)
            if {a.rid for a in self._active(req.user_id)} != {a.rid for a in active}:
                self.metrics.inc("search_forget_v2_recheck")
                req._rechecked = True   # type: ignore[attr-defined]
                return self._search(req, info)
        if cfg.admin and req.debug:
            out["_vector"] = [[r["mid"], float(r["s"])] for r in vec_rows]   # the vector candidates, in rank order
        if cfg.admin and req.debug and cfg.forget:
            out["_forget"] = vis.debug
        return out

    # ------------------------------------------------------------------------------------------- Search: forget (D1)
    def _recall(self, uid: str, qv: np.ndarray, n_vec: int, vis: "_Vis") -> list[dict]:
        tmpl = FS.recall_live_template(n_vec, vis.suffix) if vis.live else Q.recall_template(n_vec)
        row = vis.row(u=uid)
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            rows = Q.run(self.db, tmpl, [row], vectors={"q": [qv]}, database=self.cfg.database).rows
        return self._post_filter(rows, vis)

    def _post_filter(self, rows: list[dict], vis: "_Vis") -> list[dict]:
        """The defensive post-filter: a row naming a hidden message never reaches an item (the live templates already
        exclude them; a hit here is counted as a bug)."""
        if not vis.hidden:
            return rows
        out = [r for r in rows if r["mid"] not in vis.hidden]
        if len(out) != len(rows):
            self.metrics.inc("forget_postfilter_dropped", len(rows) - len(out))
            log.error("forget post-filter dropped %d rows that a live template returned", len(rows) - len(out))
        return out

    def _hidden(self, uid: str) -> tuple[set[str], set[str]]:
        """(messages active retractions retract, messages that are evidence of retracted memories): the post-filter,
        and whether the live templates must check memory evidence."""
        db = self.cfg.database
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            hidden = set(Q.run(self.db, Q.LIBRARY["hidden_index"], [{"u": uid}], database=db).column("mid"))
            evidence = set(Q.run(self.db, Q.LIBRARY["hidden_evidence_index"], [{"u": uid}], database=db).column("mid"))
        return hidden, evidence

    def _hidden_spans(self, uid: str, active: list[FS.Active]) -> dict[str, list]:
        """FV2: the statements active retractions hide, per message (tier and retraction id kept: the borderline tier
        is cut only for engaged retractions), and the replacement text of replace requests (for the notices)."""
        db = self.cfg.database
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            rows = Q.run(self.db, FS2.V2_LIBRARY["fg2_hidden_spans"], [{"u": uid}], database=db).rows
            rep = {r["rid"]: r["txt"] for r in Q.run(self.db, FS2.V2_LIBRARY["fg2_replacements"], [{"u": uid}],
                                                    database=db).rows}
        for a in active:
            a.replacement = rep.get(a.rid)
        out: dict[str, list] = {}
        for r in rows:
            out.setdefault(r["mid"], []).append((int(r["a"]), int(r["b"]), r["tier"], r["rid"]))
        return out

    def _cut(self, vis: "_Vis", mid: str, content: str) -> str:
        """FV2: the message with the statements hidden for this Search cut out (the hard tier always, the borderline
        tier of engaged retractions). "" cannot happen for a message the templates returned (a message with no
        surviving statement is hidden whole); if the union of several retractions left nothing, the label stays with
        a note that the content was removed and the event is counted."""
        hs = vis.spans.get(mid)
        if not hs:
            return content
        eng = set(vis.eng_ids)
        rng = [(a, b) for a, b, tier, rid in hs if tier == "hard" or rid in eng]
        if not rng:
            return content
        out = SPN.cut(content, rng)
        if out == "":
            self.metrics.inc("search_v2_empty_cut")
            return content[:SPN.body_start(content)] + "[removed at the user's request]"
        if out != content:
            self.metrics.inc("search_v2_cut")
        return out

    def _active(self, uid: str) -> list[FS.Active]:
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            rows = Q.run(self.db, Q.LIBRARY["fg_active"], [{"u": uid}], database=self.cfg.database).rows
        out: dict[str, FS.Active] = {}
        for r in rows:   # a kind-less (v0) retraction suppresses as a forget with an unknown scope
            rid = r.get("rid") or "v0-" + r["rmid"]
            out.setdefault(rid, FS.Active(rid, r.get("k") or "forget", r.get("sc") or "message", r.get("st"),
                                          r.get("t"), r.get("nm"), int(r["rs"])))
        return list(out.values())

    def _engage(self, req: SearchRequest, qv: np.ndarray, n_vec: int, vis: "_Vis", active: list[FS.Active],
                vec_rows: list[dict], info: dict) -> list[dict]:
        """Which active retractions this Search is about (FS.engaged): their borderline messages are hidden too (a
        second recall when any is engaged) and each gets a notice item. Fills vis.hidden for the post-filter."""
        cfg, uid = self.cfg, req.user_id
        rule = cfg.notice_rule
        db = cfg.database
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            best = {r["rid"]: float(r["best"]) for r in Q.run(self.db, Q.LIBRARY["notice_best"], [{"u": uid}],
                                                               vectors={"q": [qv]}, database=db).rows
                    if r.get("best") is not None}
            scope = {r["rid"]: float(r["s"]) for r in Q.run(self.db, Q.LIBRARY["notice_scope"], [{"u": uid}],
                                                             vectors={"q": [qv]}, database=db).rows}
            if cfg.forget_v2:   # messages a retraction cuts in part count for engagement like messages it hides
                for r in Q.run(self.db, FS2.V2_LIBRARY["notice_best_cut"], [{"u": uid}], vectors={"q": [qv]},
                               database=db).rows:
                    if r.get("best") is not None:
                        best[r["rid"]] = max(best.get(r["rid"], -2.0), float(r["best"]))
        hidden = set(vis.hidden)
        for a in active:
            a.best, a.scope_cos = best.get(a.rid), scope.get(a.rid)
        scores = [float(r["s"]) for r in vec_rows]
        nr = min(rule.rank, n_vec)
        kth = scores[nr - 1] if len(scores) >= nr else None
        nr = min(rule.notice_rank, n_vec)   # "would have been a candidate": never deeper than this Search's recall
        kth_notice = scores[nr - 1] if len(scores) >= nr else None
        eng = FS.engaged(active, kth, rule)
        shown = FS.noticed(active, {a.rid for a in eng}, kth_notice, rule)
        vis.hidden = hidden
        ids = [a.rid for a in eng][:FS.N_ENGAGED]
        vis.eng_ids = tuple(ids)
        if ids:
            with self._slot(self.read_slots, "read"), self._typedb_errors():
                border = Q.run(self.db, Q.LIBRARY["borderline_index"], [{"u": uid}], database=db).rows
            soft = {r["mid"] for r in border if r["rid"] in set(ids)}
            vis.hidden = hidden | soft
            if soft:
                vis.eng = FS.eng_params(ids)
                vec_rows = self._recall(uid, qv, n_vec, vis)
            else:
                vec_rows = self._post_filter(vec_rows, vis)
            self.metrics.inc("search_forget_engaged")
        else:
            vec_rows = self._post_filter(vec_rows, vis)
        if cfg.forget_notice and req.top_k > 1:
            for a in shown[:min(rule.max_items, req.top_k - 1)]:
                text = FS.notice_text(a.kind, a.scope, a.scope_text, a.said_at, a.name, a.replacement)
                created = render_time(a.said_at)[1] if a.said_at else None
                vis.notices.append(OutItem(FS.notice_id(a.rid), text, 0.0, created, ("ntc", a.rid, text)))
            if vis.notices:
                self.metrics.inc("search_notice_items", len(vis.notices))
        info["forget"] = {"active": len(active), "engaged": len(eng), "notices": len(vis.notices),
                          "hidden": len(vis.hidden)}
        vis.debug = {"engaged": [a.rid for a in eng], "noticed": [a.rid for a in shown], "hidden": sorted(vis.hidden)}
        return vec_rows

    def _notice_items(self, vis: "_Vis", top_score: float) -> list[OutItem]:
        for n in vis.notices:
            n.score = top_score
        return vis.notices

    def _search_messages(self, req: SearchRequest, fused: list[tuple[str, float]], info: dict,
                         vis: Optional["_Vis"] = None) -> dict:
        """Stage 1: one item per message in fused order."""
        vis = vis or _Vis()
        want = [m for m, _ in fused[:req.top_k + 16]]
        t0 = time.perf_counter()
        rows = []
        if want:
            with self._slot(self.read_slots, "read"), self._typedb_errors():
                rows = Q.run(self.db, vis.template("fetch_messages"), [vis.row(u=req.user_id, mid=m) for m in want],
                             database=self.cfg.database).rows
            rows = self._post_filter(rows, vis)
        info["fetch_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        owned = {r["mid"]: r for r in rows}
        foreign = [m for m in want if m not in owned]
        if foreign:  # the post-filter caught ids the user's space does not own (stale sidecar rows): never return them
            self.metrics.inc("search_filtered_ids", len(foreign))
            info["filtered"] = len(foreign)
        score = dict(fused)
        notices = self._notice_items(vis, score[want[0]] if want else 0.0)
        items = assemble_messages(((Row(mid, self._cut(vis, mid, owned[mid]["c"]) if vis.spans else owned[mid]["c"],
                                        owned[mid].get("t"), 0, ""), score[mid])
                                   for mid in want if mid in owned), req.top_k - len(notices))
        info["items"] = len(items) + len(notices)
        data = [it.reply() for it in notices + items]
        if self.cfg.admin and req.debug:
            for d, it in zip(data, notices + items):
                d["_members"] = [] if it.id.startswith("ntc_") else [it.key[0]]
        return {"data": data}

    # ------------------------------------------------------------------------------------------- Search: fit windows
    def _search_fit(self, req: SearchRequest, fused: list[tuple[str, float]], info: dict,
                    vis: Optional["_Vis"] = None) -> dict:
        """Stage 2: the budget-aware window assembler (tam/service/assemble.py), the offline arm A2 `fit`.

        TypeDB round trips: fused candidates with seq and session (fetch_messages_meta, isolation post-filter, more
        on demand while filling), one walk of every session a seed belongs to (session_index: seq and message id of
        each of its messages, so positions are exact even for sessions written interleaved with others), then the
        content of the widest rung's window members that are not fused candidates already (fetch_messages)."""
        cfg, uid = self.cfg, req.user_id
        vis = vis or _Vis()
        assert self.tok is not None, "fit assembly needs the token counter (MemoryService.start)"
        notices = self._notice_items(vis, fused[0][1] if fused else 0.0)
        top_k = req.top_k - len(notices)
        budget = cfg.answer_budget - sum(self.tok(n) + cfg.framing_tokens for n in notices)
        ann, tok = self._dates_for(uid, info)
        timings = {"meta_ms": 0.0}
        rows = _FusedRows(fused, lambda mids: self._fetch_meta(uid, mids, timings, vis),
                          first=max(top_k, FIT_LADDER[0]) + 16)
        seeds = rows.head(FIT_LADDER[0])
        t0 = time.perf_counter()
        layouts, index = self._session_index(uid, {r.session for r, _ in seeds}, vis)
        info["layout_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        seed_pos = [(r.session, layouts[r.session].pos(r.seq), s) for r, s in seeds]
        widest = build_spans(seed_pos, layouts, top_k)
        t0 = time.perf_counter()
        members = self._fetch_members(uid, widest, layouts, index, rows, vis)
        info["windows_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        def member(sess: str, seq: int) -> Row:
            r = members.get((sess, seq))
            if r is None:
                raise ServiceError("window member (%s, seq %d) was not fetched" % (user_ref(uid), seq))
            return r

        t0, meta0 = time.perf_counter(), timings["meta_ms"]
        res: FitResult = assemble_fit(rows, seeds, layouts, member, top_k, max(1, budget), tok,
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
        where = {r.mid: k for k, r in members.items()}
        if vis.hidden and any(mid in vis.hidden for it in res.items
                              for mid in self._item_members(it, layouts, index, where)):
            raise ServiceError("a Search item of %s holds a hidden message" % user_ref(uid))
        info.update(items=len(res.items) + len(notices), rung=res.seeds, tokens=res.tokens,
                    windows=sum(1 for it in res.items if it.n_messages > 1), meta_fetches=rows.fetches)
        self.metrics.inc("search_fit_rung_%d" % res.seeds)
        if not res.fits:
            self.metrics.inc("search_over_budget")
        out_items = self._dated(res.items, ann, info)
        mem_rows = {m.mid: m for m in members.values()} if cfg.vg_active else {}
        blocks, out_items = self._version_groups(req, vis, notices, out_items, budget, top_k,
                                                 lambda it: self._item_members(it, layouts, index, where),
                                                 mem_rows, mine, info)
        data = [it.reply() for it in blocks + notices + out_items]
        if cfg.admin and req.debug:   # admin harness only: the internal message ids of every item
            for d, it in zip(data, blocks + notices + out_items):
                d["_members"] = VG.parse_vg_id(it.id) if it.id.startswith(VG.VG_PREFIX) else (
                    [] if it.id.startswith("ntc_") else self._item_members(it, layouts, index, where))
        return {"data": data}

    def _search_fit_userturn(self, req: SearchRequest, fused: list[tuple[str, float]], info: dict,
                             vis: Optional["_Vis"] = None) -> dict:
        """S0: the fit assembler with the "user turns first" prior (tam/service/prior.py, docs/S0.md), the offline arm
        A2 `fitw0` + `userturn`. All vector candidates are fetched at once with their speaker; the baseline list (the
        fit assembler on the vector order) gives the reader's prefix; the candidates fused with their user turns are
        capped against that prefix and assembled. The session walks and window members of both seed sets are fetched
        together (a seed of the capped list outside both is fetched on its own, which is rare)."""
        cfg, uid = self.cfg, req.user_id
        vis = vis or _Vis()
        assert self.tok is not None, "fit assembly needs the token counter (MemoryService.start)"
        notices = vis.notices
        top_k = req.top_k - len(notices)
        budget = max(1, cfg.answer_budget - sum(self.tok(n) + cfg.framing_tokens for n in notices))
        p = P.params_for_budget(cfg.answer_budget, cfg.userturn_w, cfg.userturn_cap)
        ann, tok = self._dates_for(uid, info)
        timings = {"meta_ms": 0.0}
        rows = _FusedRows(fused, lambda mids: self._fetch_meta(uid, mids, timings, vis, speaker=True),
                          first=max(len(fused), 1))
        cands = rows.head(len(fused))
        layouts: dict[str, SessionLayout] = {}
        index: dict[tuple[str, int], str] = {}
        known: dict[tuple[str, int], Row] = {(r.session, r.seq): r for r, _ in cands}
        where: dict[str, tuple[str, int]] = {r.mid: (r.session, r.seq) for r, _ in cands}
        members: dict[tuple[str, int], Row] = {}
        walk_ms = [0.0]

        def prepare(*seed_lists: Sequence[tuple[Row, float]]) -> None:
            t0 = time.perf_counter()
            need = {r.session for sl in seed_lists for r, _ in sl} - set(layouts)
            if need:
                lay, idx = self._session_index(uid, need, vis)
                layouts.update(lay)
                index.update(idx)
            spans: list[Span] = []
            for sl in seed_lists:
                spans += build_spans([(r.session, layouts[r.session].pos(r.seq), s) for r, s in sl], layouts, top_k)
            got = self._fetch_members(uid, spans, layouts, index, None, vis, known)
            members.update(got)
            known.update(got)
            where.update({r.mid: k for k, r in got.items()})
            walk_ms[0] += (time.perf_counter() - t0) * 1000

        def member(sess: str, seq: int) -> Row:
            r = known.get((sess, seq))
            if r is None:
                raise ServiceError("window member (%s, seq %d) was not fetched" % (user_ref(uid), seq))
            return r

        def item_mids(it: OutItem) -> list[str]:
            return self._item_members(it, layouts, index, where)

        t0 = time.perf_counter()
        out = P.rank_with_prior(cands, p, rrf_k=cfg.rrf_k, top_k=top_k, budget=budget, tok=tok,
                                framing=cfg.framing_tokens, prepare=prepare, layouts=layouts, member=member,
                                item_mids=item_mids)
        res, base, counts = out.fit, out.base, out.counts
        packed = 0
        if cfg.tail_pack:   # SH1: fill what the budget leaves with the next-ranked candidates (docs/R2.md, P-pack)
            items, packed, total = P.pack_tail(res.items, out.ranked, budget, top_k, tok, cfg.framing_tokens,
                                               item_mids, annotate=ann)
            if packed:
                res = FitResult(items, res.seeds, total, res.fits, res.tried)
        self._notice_items(vis, out.top_score)
        info["windows_ms"] = round(walk_ms[0], 1)
        info["assemble_ms"] = round((time.perf_counter() - t0) * 1000 - walk_ms[0], 1)
        info["meta_ms"] = round(timings["meta_ms"], 1)
        if rows.filtered:
            self.metrics.inc("search_filtered_ids", rows.filtered)
            info["filtered"] = rows.filtered
        # isolation guard: every message an item names was returned by a template that bound this user's space
        mine = rows.owned | {m.mid for m in members.values()}
        if any(mid not in mine for it in res.items for mid in item_message_ids(it.id)):
            raise ServiceError("a Search item of %s names a message outside the user's space" % user_ref(uid))
        if vis.hidden and any(mid in vis.hidden for it in res.items for mid in item_mids(it)):
            raise ServiceError("a Search item of %s holds a hidden message" % user_ref(uid))
        info.update(items=len(res.items) + len(notices), rung=res.seeds, tokens=res.tokens,
                    windows=sum(1 for it in res.items if it.n_messages > 1), meta_fetches=rows.fetches,
                    prior={"w": p.w, "cap": p.cap, "candidates": len(cands), "user_turns": out.user_turns,
                           "base_rung": base.seeds, "new_kept": counts["new"], "moved": counts["moved"]})
        self.metrics.inc("search_fit_rung_%d" % res.seeds)
        self.metrics.inc("search_userturn")
        if cfg.tail_pack:
            info["pack"] = {"added": packed}
            if packed:
                self.metrics.inc("search_tail_pack")
        if not res.fits:
            self.metrics.inc("search_over_budget")
        out_items = self._dated(res.items, ann, info)
        mem_rows = {r.mid: r for r in known.values()} if cfg.vg_active else {}
        blocks, out_items = self._version_groups(req, vis, notices, out_items, budget, top_k, item_mids, mem_rows,
                                                 mine, info)
        data = [it.reply() for it in blocks + notices + out_items]
        if cfg.admin and req.debug:   # admin harness only: the internal message ids of every item
            for d, it in zip(data, blocks + notices + out_items):
                d["_members"] = VG.parse_vg_id(it.id) if it.id.startswith(VG.VG_PREFIX) else (
                    [] if it.id.startswith("ntc_") else item_mids(it))
        return {"data": data}

    # ------------------------------------------------------------------------------------------- Search: dates (SH1)
    def _dates_for(self, uid: str, info: dict) -> tuple[Optional[DT.Annotator], Any]:
        """(annotator, token counter) for a Search: with TAM_DATES the counter counts annotated text, so the assembler's
        rung, the baseline prefix and the cap's bound all see what the reader will see; otherwise (None, the plain
        counter)."""
        if not self.cfg.dates_active:
            return None, self.tok
        ann = DT.Annotator(self._shifted(uid, info))
        return ann, DT.AnnotatedCounter(self.tok, ann, self._dated_tokens)

    # ------------------------------------------------------------------------------------------- Search: version groups
    def _version_groups(self, req: SearchRequest, vis: "_Vis", notices: list[OutItem], items: list[OutItem], budget: int,
                        top_k: int, item_mids: Any, rows: dict, owned: set, info: dict) -> tuple[list[OutItem], list[OutItem]]:
        """(blocks, items) for TAM_VERSION_GROUPS: the blocks in front, then the list with the tail items that no longer
        fit the budget (or `top_k`) dropped whole. Built only from the rows this Search fetched (already free of hidden
        messages and cut of hidden spans). A failure here (the embedder) serves the list without blocks."""
        cfg = self.cfg
        if not cfg.vg_active:
            return [], items
        t0 = time.perf_counter()
        try:
            blocks, st = VG.build_blocks(cfg.version_groups, items, item_mids, rows.get, req.query,
                                         getattr(req, "_qv"), self.vg_cache)
        except Exception as e:  # noqa: BLE001
            self.metrics.inc("search_vg_errors")
            log.warning("version groups skipped for %s: %s", user_ref(req.user_id), type(e).__name__)
            return [], items
        info["vg_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        info["vg"] = {"blocks": len(blocks), "sentences": st["sentences"]}
        if not blocks:
            return [], items
        # the guarantee: a block names only messages this Search holds, none of them hidden, all of this user's
        for b in blocks:
            for mid in VG.parse_vg_id(b.id):
                if mid not in owned or mid in vis.hidden:
                    raise ServiceError("a version-group block of %s holds a message outside what the Search may return"
                                       % user_ref(req.user_id))
        cost = lambda it: self.tok.count_text(it.content) + cfg.framing_tokens   # noqa: E731
        room, keep, used = max(1, budget), 0, 0
        for b in blocks:
            used += cost(b)
        for it in items:
            c = cost(it)
            if used + c > room or len(blocks) + keep + 1 > max(1, top_k):
                break
            used += c
            keep += 1
        info["vg"]["dropped"] = len(items) - keep
        self.metrics.inc("search_version_groups")
        return blocks, items[:keep]

    def _shifted(self, uid: str, info: dict) -> bool:
        """Are all of the user's timestamps exactly 16:00:00 UTC (a date-only source read at UTC+8)? Scanned once per
        user (the grouped `user_said_at` query), then kept by the Adds this process commits."""
        known = self.anchors.shifted(uid)
        if known is None:
            t0 = time.perf_counter()
            gen = self.anchors.generation(uid)
            with self._slot(self.read_slots, "read"), self._typedb_errors():
                rows = DT.read_times(Q.run(self.db, DT.USER_TIMES, [{"u": uid}], database=self.cfg.database).rows)
            self.anchors.learn(uid, rows, gen)
            known = bool(rows) and all(DT.at_16_utc(t) for t, _ in rows)
            info["anchor_scan_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self.metrics.inc("search_anchor_scans")
        return known

    def _dated(self, items: list[OutItem], ann: Optional[DT.Annotator], info: dict) -> list[OutItem]:
        if ann is None:
            return items
        out = DT.annotate_items(items, ann)
        self.metrics.inc("search_dates")
        info["dates"] = {"shifted": ann.shifted}
        return out

    @staticmethod
    def _item_members(it: OutItem, layouts: dict[str, SessionLayout], index: dict[tuple[str, int], str],
                      where: dict[str, tuple[str, int]]) -> list[str]:
        """The internal message ids an item holds (a window: every member between its first and last message; a
        packed item: its base item's, then the messages appended to it)."""
        if it.id.startswith(PACK_PREFIX):
            base, extras = parse_pack(it.id)
            if len(base) == 1:
                return base + extras
            (sa, qa), (sb, qb) = where[base[0]], where[base[1]]
            lay = layouts[sa]
            return [index[(sa, lay.seq(p))] for p in range(lay.pos(qa), lay.pos(qb) + 1)] + extras
        if it.n_messages == 1:
            return [it.key[0]]
        (sa, qa), (sb, qb) = where[it.key[0]], where[it.key[1]]
        lay = layouts[sa]
        return [index[(sa, lay.seq(p))] for p in range(lay.pos(qa), lay.pos(qb) + 1)]

    def _fetch_meta(self, uid: str, mids: list[str], timings: dict, vis: Optional["_Vis"] = None,
                    speaker: bool = False) -> dict[str, Row]:
        t0 = time.perf_counter()
        vis = vis or _Vis()
        tmpl = vis.template("fetch_messages_meta")
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            res = Q.run(self.db, P.meta_template(tmpl) if speaker else tmpl, [vis.row(u=uid, mid=m) for m in mids],
                        database=self.cfg.database).rows
        res = self._post_filter(res, vis)
        prefix = _user_prefix(uid)
        out = {}
        for r in res:
            if not r["sk"].startswith(prefix):
                raise ServiceError("session key of %s does not belong to the user" % user_ref(uid))
            out[r["mid"]] = Row(r["mid"], self._cut(vis, r["mid"], r["c"]) if vis.spans else r["c"], r.get("t"),
                                int(r["s"]), r["sk"], r.get("spk") or "")
        timings["meta_ms"] += (time.perf_counter() - t0) * 1000
        return out

    def _session_index(self, uid: str, sessions: set[str], vis: Optional["_Vis"] = None) \
            -> tuple[dict[str, SessionLayout], dict[tuple[str, int], str]]:
        """Walk each given session once: its layout (seqs in order) and the message id at each (session, seq). With
        retractions, hidden messages are not in the layout, so windows skip them."""
        if not sessions:
            return {}, {}
        vis = vis or _Vis()
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            res = Q.run(self.db, vis.template("session_index"), [vis.row(u=uid, sk=k) for k in sorted(sessions)],
                        database=self.cfg.database).rows
        res = self._post_filter(res, vis)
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
                       index: dict[tuple[str, int], str], rows: Optional["_FusedRows"],
                       vis: Optional["_Vis"] = None, known: Optional[dict] = None) -> dict[tuple[str, int], Row]:
        """Every message of the given spans, keyed (session key, seq): fused candidates already fetched are reused
        (`rows`, or `known` already keyed (session key, seq)), the rest come from fetch_messages, which returns only
        messages the user's space owns."""
        out: dict[tuple[str, int], Row] = {}
        if known is None:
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
            vis = vis or _Vis()
            with self._slot(self.read_slots, "read"), self._typedb_errors():
                res = Q.run(self.db, vis.template("fetch_messages"), [vis.row(u=uid, mid=m) for m in need],
                            database=self.cfg.database).rows
            res = self._post_filter(res, vis)
            for r in res:
                sk, sq = need[r["mid"]]
                out[(sk, sq)] = Row(r["mid"], self._cut(vis, r["mid"], r["c"]) if vis.spans else r["c"], r.get("t"),
                                    sq, sk)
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
        notices = sorted({i[4:] for i in ids if i.startswith("ntc_")})
        uniq = sorted({m for i in ids if i and not i.startswith("ntc_") for m in item_message_ids(i)})
        found: dict[str, str] = {}
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            for k in range(0, len(uniq), 1000):
                part = uniq[k:k + 1000]
                for r in Q.run(self.db, Q.LIBRARY["message_owner"], [{"mid": m} for m in part],
                               database=self.cfg.database).rows:
                    found[r["mid"]] = r["u"]
            if notices and self.cfg.forget:   # notice items (D1): the owner of the retraction's request message
                for r in Q.run(self.db, Q.LIBRARY["retraction_owner"], [{"rid": x} for x in notices],
                               database=self.cfg.database).rows:
                    found["ntc_" + r["rid"]] = r["u"]
        for i in ids:  # a window id names its first and last message: it has an owner only when both share it
            got = ({found.get(i)} if i.startswith("ntc_") else {found.get(m) for m in item_message_ids(i)}) \
                if i else {None}
            owners[i] = got.pop() if len(got) == 1 else None
        if info is not None:
            info["ids"] = len(ids)
        return {"owners": owners}

    def retractions(self, body: Any, info: Optional[dict] = None) -> dict:
        """The audit (D1): every retraction of one user (or of everyone), with its request message, kind, scope, how
        many messages it hides and holds as borderline, and its revocation. One pre-registered query
        (audit_retractions / audit_retractions_all) plus the borderline counts."""
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        if not self.cfg.forget:
            raise BadRequest("forget handling is off (TAM_FORGET=off)")
        uid = body.get("user_id")
        db = self.cfg.database
        with self._slot(self.read_slots, "read"), self._typedb_errors():
            if uid is None:
                rows = Q.run(self.db, Q.LIBRARY["audit_retractions_all"], database=db).rows
                border: dict[str, int] = {r["rid"]: int(r["n"]) for r in Q.run(
                    self.db, Q.LIBRARY["audit_borderline_all"], database=db).rows}
            else:
                uid = _check_text("user_id", uid)
                rows = Q.run(self.db, Q.LIBRARY["audit_retractions"], [{"u": uid}], database=db).rows
                border = {r["rid"]: int(r["n"]) for r in Q.run(self.db, Q.LIBRARY["audit_borderline"], [{"u": uid}],
                                                                database=db).rows}
        spans: dict[str, dict[str, int]] = {}
        cut: dict[str, int] = {}
        if self.cfg.forget_v2:   # FV2: statements each retraction hides (by reason and tier), messages it cuts in part
            with self._slot(self.read_slots, "read"), self._typedb_errors():
                if uid is None:
                    srows = Q.run(self.db, FS2.V2_LIBRARY["audit_spans_all"], database=db).rows
                    crows = Q.run(self.db, FS2.V2_LIBRARY["audit_cut_all"], database=db).rows
                else:
                    srows = Q.run(self.db, FS2.V2_LIBRARY["audit_spans"], [{"u": uid}], database=db).rows
                    crows = Q.run(self.db, FS2.V2_LIBRARY["audit_cut"], [{"u": uid}], database=db).rows
            for r in srows:
                spans.setdefault(r["rid"], {})["%s/%s" % (r["tier"], r["why"])] = int(r["n"])
            cut = {r["rid"]: int(r["n"]) for r in crows}
        out = []
        for r in sorted(rows, key=lambda r: (r.get("uk") or "", int(r.get("rs") or 0))):
            out.append({"user_id": r.get("uk"), "retraction_id": r.get("rid"), "kind": r.get("k"),
                        "scope_kind": r.get("sc"), "scope_text": r.get("st"), "scope_from": r.get("sf"),
                        "scope_to": r.get("sto"), "rule": r.get("rule"), "request_message": "msg_" + r["rmid"],
                        "request_seq": int(r["rs"]), "request_said_at": r.get("rat"), "recorded_at": r.get("rec"),
                        "hides": int(r.get("hides") or 0), "borderline": border.get(r.get("rid"), 0),
                        "revoked_by": ("msg_" + r["vmid"]) if r.get("vmid") else None,
                        **({"spans": spans.get(r.get("rid"), {}), "cuts": cut.get(r.get("rid"), 0)}
                           if self.cfg.forget_v2 else {})})
        if info is not None:
            info["retractions"] = len(out)
        return {"retractions": out}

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


@dataclass
class _Vis:
    """What one Search may return (D1): live templates or not (and which variant: memory evidence checked, engaged
    retractions' borderline tiers hidden through $e1..$e4), the hidden message ids for the post-filter, and the
    notice items."""
    live: bool = False
    spans: dict = field(default_factory=dict)      # FV2: message id -> [(start, end, tier, retraction id)] to cut
    eng_ids: tuple = ()                            # FV2: engaged retraction ids (their borderline statements are cut)
    ev: bool = False                 # the user has messages hidden as evidence of retracted memories
    eng: dict = field(default_factory=dict)
    hidden: set = field(default_factory=set)
    notices: list = field(default_factory=list)
    debug: dict = field(default_factory=dict)

    @property
    def suffix(self) -> str:
        return ("_ev" if self.ev else "") + ("_eng" if self.eng else "")

    def template(self, base: str) -> "Q.Template":
        return Q.LIBRARY[base + "_live" + self.suffix if self.live else base]

    def row(self, **kw) -> dict:
        return dict(self.eng, **kw) if self.live and self.eng else kw


@dataclass
class _Planned:
    """A request detected in an Add, with its topic vectors once embedded."""
    index: int
    request: ForgetRequest
    tv_index: Optional[int] = None
    sv_index: Optional[int] = None
    tv: Any = None      # the topic phrase with the topic instruction (scores candidates, matches an undo)
    sv: Any = None      # the topic phrase as a document (the retraction's scope_embedding)
    replacement: Optional[str] = None   # v2: the new value of a replace request (rendered in the notice)


def _naive(said_at: Optional[str]) -> Optional[dt.datetime]:
    """TypeDB datetime text (UTC) -> naive datetime, for the detector's relative time expressions."""
    if not said_at:
        return None
    return dt.datetime.strptime(said_at[:19], "%Y-%m-%dT%H:%M:%S")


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
