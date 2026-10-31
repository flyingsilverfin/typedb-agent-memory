"""Query library v1: every TypeQL statement the memory service runs, as named, pre-registered templates.

Rules (see server/README.md and the alpha notes):
- Every value travels as a `given` parameter in givenRows. Nothing is string-formatted into TypeQL, so no user text
  ever reaches the TypeQL parser (string-literal `\\uXXXX` escapes panic the alpha's parser).
- Query vectors come from the client (`given $q: vector(...)`), never from a stored attribute; no function takes a
  vector parameter; nothing matches a vector by equality.
- Vector recall uses the per-user bound shape: bind the space by user_key, then its messages, then their embeddings,
  then search. The search therefore scores exactly that user's vectors (exact cosine, no HNSW, no other user's rows).

`check_library` verifies every template against the database's schema at startup: first the server's analyze
endpoint (parse + type inference, no execution), then a dry run of every template with sample values inside
transactions that are closed without commit. It raises TemplateError naming the first template that fails.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

from tam.typedb import QueryResult, Transaction, TypeDB, TypeDBError, vector_given_json, vector_json

DIM = 1024
VEC = 'vector(%d, "float32")' % DIM


@dataclass(frozen=True)
class Template:
    name: str
    text: str
    kind: Literal["read", "write"]  # write templates insert; read templates may also run inside a write transaction
    doc: str = ""
    params: tuple[str, ...] = field(default=())

    def given_vars(self) -> tuple[str, ...]:
        return self.params


class TemplateError(RuntimeError):
    def __init__(self, name: str, stage: str, detail: str):
        self.name = name
        self.stage = stage
        super().__init__("query template %r failed the %s check: %s" % (name, stage, detail))


LIBRARY: dict[str, Template] = {}


def _t(name: str, kind: str, params: str, body: str, doc: str = "") -> Template:
    decl = "given " + params.strip() + "; " if params else ""
    names = tuple(re.findall(r"\$(\w+)\s*:", params))
    t = Template(name=name, text=decl + " ".join(body.split()), kind=kind, doc=doc, params=names)  # type: ignore[arg-type]
    if name in LIBRARY:
        raise ValueError("duplicate template " + name)
    LIBRARY[name] = t
    return t


SPACE = "$sp isa memory_space, has user_key == $u;"

# ------------------------------------------------------------------------------------------------ Add
_t("find_add_request", "read", "$rk: string",
   "match $r isa add_request, has request_id == $rk, has payload_hash $h; select $h;",
   "the payload hash recorded for a scoped request key, if any")
_t("find_space", "read", "$u: string", "match " + SPACE + " select $sp;")
_t("max_seq", "read", "$u: string",
   "match " + SPACE + " $_ isa ownership, links (owner: $sp, owned: $m); $m isa chat_source, has seq $s; "
   "reduce $max = max($s);", "the highest message seq of a user (None when the user has no messages)")
_t("find_session", "read", "$sk: string", "match $se isa session, has session_key == $sk; select $se;")
_t("insert_space", "write", "$u: string", "insert $sp isa memory_space, has user_key == $u;")
_t("insert_session", "write", "$u: string, $sk: string",
   "match " + SPACE + " insert $se isa session, has session_key == $sk; (owner: $sp, owned: $se) isa ownership;")

_MSG_PARAMS = ("$u: string, $sk: string, $mid: string, $spk: string, $c: string, $seq: integer, $rec: datetime, "
               "$e: " + VEC)
_MSG_MATCH = "match " + SPACE + " $se isa session, has session_key == $sk;"
_MSG_INSERT = ("insert $m isa chat_source, has message_id == $mid, has speaker == $spk, has content == $c, "
               "has seq == $seq, has recorded_at == $rec, has msg_embedding == $e{extra}; "
               "(owner: $sp, owned: $m) isa ownership; (whole: $se, part: $m) isa containment;")
# Optional attributes cannot be expressed in one given-row shape, so each combination is its own template.
_t("insert_message", "write", _MSG_PARAMS, _MSG_MATCH + " " + _MSG_INSERT.format(extra=""))
_t("insert_message_named", "write", _MSG_PARAMS + ", $name: string",
   _MSG_MATCH + " " + _MSG_INSERT.format(extra=", has speaker_name == $name"))
_t("insert_message_timed", "write", _MSG_PARAMS + ", $t: datetime",
   _MSG_MATCH + " " + _MSG_INSERT.format(extra=", has said_at == $t"))
_t("insert_message_named_timed", "write", _MSG_PARAMS + ", $name: string, $t: datetime",
   _MSG_MATCH + " " + _MSG_INSERT.format(extra=", has speaker_name == $name, has said_at == $t"))
_t("insert_add_request", "write", "$u: string, $rk: string, $ph: string, $rec: datetime",
   "match " + SPACE + " insert $r isa add_request, has request_id == $rk, has payload_hash == $ph, "
   "has recorded_at == $rec; (owner: $sp, owned: $r) isa ownership;")

# ------------------------------------------------------------------------------------------------ Search
# Per-user bound exact cosine: $e is bound by this user's messages before the search, so the planner scores exactly
# those vectors (cost grows with the user's message count, not the database). Threshold -1.0 admits every message.
# The limit is part of the template text (TypeQL takes no variable limit); see recall_template().
_RECALL = ("match " + SPACE + " $_ isa ownership, links (owner: $sp, owned: $m); "
           "$m isa chat_source, has msg_embedding $e, has message_id $mid; "
           "let $e, $s in cosine_similarity_search(msg_embedding, $q, -1.0); sort $s desc; limit {limit}; "
           "select $mid, $s;")
RECALL_LIMITS = (50, 100, 200, 400, 1000, 2000)  # TAM_RECALL_N may be at most the largest
TOP_K_RECALL_CAP = 400  # a large top_k raises the vector candidates up to this (Stage 1); TAM_RECALL_N goes higher
for _lim in RECALL_LIMITS:
    _t("vector_recall_%d" % _lim, "read", "$u: string, $q: " + VEC, _RECALL.format(limit=_lim))

_t("fetch_messages", "read", "$u: string, $mid: string",
   "match " + SPACE + " $m isa chat_source, has message_id == $mid, has content $c; "
   "$_ isa ownership, links (owner: $sp, owned: $m); try { $m has said_at $t; }; select $mid, $c, $t;",
   "content and time of the given message ids, only where the user's space owns them (the isolation post-filter)")

# Window assembly (Stage 2 `fit`, tam/service/assemble.py). Every template binds the user's space by user_key and
# requires the space to own both the session and each message, so a window never leaves its user even if a session
# key were guessed. Positions inside a session are positions in `seq` order.
_t("fetch_messages_meta", "read", "$u: string, $mid: string",
   "match " + SPACE + " $m isa chat_source, has message_id == $mid, has content $c, has seq $s; "
   "$_ isa ownership, links (owner: $sp, owned: $m); $_ isa containment, links (whole: $se, part: $m); "
   "$se has session_key $sk; try { $m has said_at $t; }; select $mid, $c, $t, $s, $sk;",
   "fetch_messages plus seq and session key: the fused candidates the assembler expands (isolation post-filter)")
_SESSION = ("match " + SPACE + " $se isa session, has session_key == $sk; "
            "$_ isa ownership, links (owner: $sp, owned: $se); $_ isa containment, links (whole: $se, part: $m); "
            "$m isa chat_source, has seq $s; ")
_t("session_bounds", "read", "$u: string, $sk: string",
   _SESSION + "$se has session_key $k; reduce $lo = min($s), $hi = max($s), $n = count groupby $k;",
   "per session key: lowest and highest seq and the message count (contiguous when hi - lo + 1 == n); one given row "
   "per session; grouped by the session's own key because a reduce drops given variables")
_t("session_seqs", "read", "$u: string, $sk: string", _SESSION + "select $sk, $s;",
   "every seq of the given sessions (only for sessions whose seqs are not contiguous)")
_t("session_range", "read", "$u: string, $sk: string, $lo: integer, $hi: integer",
   _SESSION + "$s >= $lo; $s <= $hi; $m has message_id $mid, has content $c; "
   "$_ isa ownership, links (owner: $sp, owned: $m); try { $m has said_at $t; }; select $mid, $c, $t, $s, $sk;",
   "the messages of one session with lo <= seq <= hi (one given row per window span)")

# ------------------------------------------------------------------------------------------------ admin, rebuild
_t("user_messages", "read", "$u: string, $lo: integer, $hi: integer",
   "match " + SPACE + " $_ isa ownership, links (owner: $sp, owned: $m); "
   "$m isa chat_source, has message_id $mid, has content $c, has seq $s; $s >= $lo; $s < $hi; select $mid, $c, $s;",
   "a seq window of one user's messages (admin stats and the keyword rebuild)")
_t("count_messages", "read", "$u: string",
   "match " + SPACE + " $_ isa ownership, links (owner: $sp, owned: $m); $m isa chat_source; reduce $n = count;")
_t("count_add_requests", "read", "$u: string",
   "match " + SPACE + " $_ isa ownership, links (owner: $sp, owned: $r); $r isa add_request; reduce $n = count;")
_t("count_sessions", "read", "$u: string",
   "match " + SPACE + " $_ isa ownership, links (owner: $sp, owned: $se); $se isa session; reduce $n = count;")
_t("message_owner", "read", "$mid: string",
   "match $m isa chat_source, has message_id == $mid; $_ isa ownership, links (owner: $sp, owned: $m); "
   "$sp isa memory_space, has user_key $u; select $mid, $u;")
_t("list_users", "read", "", "match $sp isa memory_space, has user_key $u; select $u;")
_t("count_messages_by_user", "read", "",
   "match $sp isa memory_space, has user_key $u; $_ isa ownership, links (owner: $sp, owned: $m); "
   "$m isa chat_source; reduce $n = count groupby $u;",
   "per-user message counts (start-up reconciliation of the keyword sidecar)")


def recall_template(n: int) -> Template:
    """The smallest registered vector_recall template whose limit is >= n (capped at the largest)."""
    for lim in RECALL_LIMITS:
        if lim >= n:
            return LIBRARY["vector_recall_%d" % lim]
    return LIBRARY["vector_recall_%d" % RECALL_LIMITS[-1]]


# ------------------------------------------------------------------------------------------------ execution
def rows_json(t: Template, rows: Sequence[Mapping[str, Any]], vectors: Optional[Mapping[str, Sequence]] = None) -> str:
    """givenRows JSON for template t. rows: one mapping per given row with every non-vector parameter; vectors:
    {param: one vector per row}, serialised directly (much faster than json.dumps on float lists)."""
    n = len(rows) if rows else (len(next(iter(vectors.values()))) if vectors else 0)
    out = []
    for i in range(n):
        r = rows[i] if rows else {}
        have = set(r) | set(vectors or ())
        if have != set(t.params):
            raise ValueError("template %s: row %d has parameters %s, expected %s"
                             % (t.name, i, sorted(have), sorted(t.params)))
        items = ["%s: %s" % (json.dumps(k), json.dumps(v, ensure_ascii=False)) for k, v in r.items()]
        for k, vs in (vectors or {}).items():
            items.append("%s: %s" % (json.dumps(k), vector_given_json(vs[i])))
        out.append("{" + ", ".join(items) + "}")
    return "[" + ", ".join(out) + "]"


def run(target: TypeDB | Transaction, t: Template, rows: Sequence[Mapping[str, Any]] = (), *,
        vectors: Optional[Mapping[str, Sequence]] = None, database: Optional[str] = None,
        timeout: Optional[float] = None) -> QueryResult:
    """Run template t with given rows, either inside an open Transaction or as a one-shot read on `database`."""
    gj = rows_json(t, rows, vectors) if t.params else None
    if isinstance(target, Transaction):
        return target.query(t.text, given_rows_json=gj, timeout=timeout)
    if database is None:
        raise ValueError("database is required for one-shot queries")
    if t.kind != "read":
        raise ValueError("one-shot runs are for read templates; writes go through a transaction")
    return target.query(database, t.text, tx="read", given_rows_json=gj, timeout=timeout)


# ------------------------------------------------------------------------------------------------ startup check
def _sample_vector(seed: str) -> list[float]:
    import numpy as np
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little"))
    v = rng.standard_normal(DIM)
    return (v / np.linalg.norm(v)).astype(np.float32).tolist()


def _dry_run_plan() -> list[tuple[str, list[dict], Optional[dict], Optional[int]]]:
    """(template, rows, vectors, expected answer rows or None) in execution order, all in one write transaction
    that is closed without commit. The check user is random, so it never meets a real user."""
    import uuid
    u = "__tam_template_check__%s" % uuid.uuid4().hex
    sk, rec = u + ":s", "2026-01-01T00:00:00.000"
    base = {"u": u, "sk": sk, "spk": "user", "c": "template check", "seq": 0, "rec": rec}
    vec = lambda s: {"e": [_sample_vector(s)]}  # noqa: E731
    plan: list[tuple[str, list[dict], Optional[dict], Optional[int]]] = [
        ("find_add_request", [{"rk": u + "-rk"}], None, 0),
        ("find_space", [{"u": u}], None, None),
        ("insert_space", [{"u": u}], None, 1),
        ("find_space", [{"u": u}], None, 1),
        ("find_session", [{"sk": sk}], None, 0),
        ("insert_session", [{"u": u, "sk": sk}], None, 1),
        ("find_session", [{"sk": sk}], None, 1),
        ("insert_message", [dict(base, mid=u + "-m0")], vec("m0"), 1),
        ("insert_message_named", [dict(base, mid=u + "-m1", seq=1, name="Check")], vec("m1"), 1),
        ("insert_message_timed", [dict(base, mid=u + "-m2", seq=2, t="2026-01-01T00:00:01.500")], vec("m2"), 1),
        ("insert_message_named_timed", [dict(base, mid=u + "-m3", seq=3, name="Check",
                                             t="2026-01-01T00:00:02.000")], vec("m3"), 1),
        ("insert_add_request", [{"u": u, "rk": u + "-rk", "ph": "check-ph", "rec": rec}], None, 1),
        ("find_add_request", [{"rk": u + "-rk"}], None, 1),
        ("max_seq", [{"u": u}], None, 1),
        ("fetch_messages", [{"u": u, "mid": u + "-m0"}, {"u": u, "mid": u + "-m2"}, {"u": u, "mid": "nope"}],
         None, 2),
        ("fetch_messages_meta", [{"u": u, "mid": u + "-m1"}, {"u": u, "mid": u + "-m3"}, {"u": u, "mid": "nope"}],
         None, 2),
        ("session_bounds", [{"u": u, "sk": sk}, {"u": u, "sk": sk + "-none"}], None, 1),
        ("session_seqs", [{"u": u, "sk": sk}], None, 4),
        ("session_range", [{"u": u, "sk": sk, "lo": 1, "hi": 2}, {"u": u + "-other", "sk": sk, "lo": 0, "hi": 9}],
         None, 2),
        ("user_messages", [{"u": u, "lo": 0, "hi": 10}], None, 4),
        ("count_messages", [{"u": u}], None, 1),
        ("count_add_requests", [{"u": u}], None, 1),
        ("count_sessions", [{"u": u}], None, 1),
        ("message_owner", [{"mid": u + "-m1"}], None, 1),
        ("list_users", [], None, None),
        ("count_messages_by_user", [], None, None),
    ]
    for lim in RECALL_LIMITS:
        plan.append(("vector_recall_%d" % lim, [{"u": u}], {"q": [_sample_vector("q")]}, 4))
    return plan


def analyze(client: TypeDB, tx: Transaction, t: Template) -> Any:
    return client._request("POST", "/v1/transactions/%s/analyze" % tx.id, {"query": t.text})


def check_library(client: TypeDB, database: str, templates: Optional[Iterable[Template]] = None, *,
                  dry_run: bool = True) -> dict[str, Any]:
    """Check templates against `database`'s schema; raise TemplateError(name) on the first failure.
    Returns {"analyzed": n, "dry_run": n, "seconds": s}."""
    import time
    t0 = time.perf_counter()
    temps = list(templates) if templates is not None else list(LIBRARY.values())
    by_name = {t.name: t for t in temps}
    with client.transaction(database, "read") as tx:
        for t in temps:
            try:
                analyze(client, tx, t)
            except TypeDBError as e:
                raise TemplateError(t.name, "analyze", "%s %s" % (e.code, e.message.splitlines()[0][:300])) from None
    n_dry = 0
    if dry_run:
        with client.transaction(database, "write") as tx:  # closed without commit: nothing is written
            for name, rows, vectors, expect in _dry_run_plan():
                t = by_name.get(name)
                if t is None:
                    continue
                try:
                    res = run(tx, t, rows, vectors=vectors)
                except TypeDBError as e:
                    raise TemplateError(name, "dry-run", "%s %s" % (e.code, e.message.splitlines()[0][:300])) from None
                if expect is not None and len(res) != expect:
                    raise TemplateError(name, "dry-run", "expected %d answer rows, got %d" % (expect, len(res)))
                n_dry += 1
    return {"analyzed": len(temps), "dry_run": n_dry, "seconds": round(time.perf_counter() - t0, 3)}


__all__ = ["LIBRARY", "Template", "TemplateError", "check_library", "recall_template", "run", "rows_json",
           "vector_json"]
