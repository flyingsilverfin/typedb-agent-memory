"""Fixtures for the server-backed tests: a client, throwaway databases and the deterministic toy dataset.

Tests marked `server` need the pinned TypeDB running (python -m server.ctl start). Without it they skip.
The toy dataset is ported from the 2026-10-30 alpha validation (toy_data.py) and extended for schema v0.2.
"""
from __future__ import annotations

import uuid
from typing import Iterator

import numpy as np
import pytest

from tam.schema import define_schema
from tam.typedb import TypeDB, string_literal as s, vector_given

DIM = 1024


# ------------------------------------------------------------------------------------------------ server
@pytest.fixture(scope="session")
def tdb() -> TypeDB:
    client = TypeDB(timeout=120)
    if not client.health():
        pytest.skip("TypeDB is not running at %s (start it with: python -m server.ctl start)" % client.base)
    client.signin()
    return client


@pytest.fixture(scope="session")
def db_factory(tdb: TypeDB) -> Iterator:
    """make(tag) -> name of a fresh, empty, uniquely named database; all are deleted at session end."""
    created: list[str] = []

    def make(tag: str) -> str:
        name = "tam_test_%s_%s" % (tag, uuid.uuid4().hex[:10])
        tdb.create_database(name)
        created.append(name)
        return name

    yield make
    for name in created:
        try:
            tdb.delete_database(name)
        except Exception:  # never fail the session on cleanup
            pass


@pytest.fixture(scope="session")
def schema_db(tdb: TypeDB, db_factory) -> str:
    """A fresh database with schema/memory.tql defined and no data (for write-path checks)."""
    name = db_factory("schema")
    define_schema(tdb, name)
    return name


@pytest.fixture(scope="session")
def toy() -> "Toy":
    return Toy()


@pytest.fixture(scope="session")
def toy_db(tdb: TypeDB, db_factory, toy: "Toy") -> str:
    name = db_factory("toy")
    define_schema(tdb, name)
    load_toy(tdb, name, toy)
    return name


# ------------------------------------------------------------------------------------------------ toy dataset
SPACES = {"A": "u-alpha", "B": "u-beta"}
PERSON = {"A": "Caroline", "B": "Melanie"}
SESSION_START = {("A", 1): "2026-05-01T10:00:00", ("A", 2): "2026-06-15T18:00:00",
                 ("B", 1): "2026-04-10T09:00:00", ("B", 2): "2026-07-20T20:00:00"}
TEXT = {
    ("A", 1): ["Hi, I'm Caroline.", "Nice to meet you, Caroline!", "Please send me weekly status emails.",
               "My home address is 12 Elm Street.", "I moved to Elm Street last year.", "Noted.",
               "I started a pottery class.", "That sounds fun!", "Actually a monthly summary is enough.",
               "Understood, monthly it is."],
    ("A", 2): ["I'm back from Lisbon.", "Welcome back!", "Stop sending status emails altogether.",
               "Will do.", "My sister is called Hannah.", "Please forget my home address.",
               "My salary is 90k.", "Delete what I said about my salary.", "I ran a charity race in May.",
               "Congratulations!"],
    ("B", 1): ["Hello, Melanie here.", "Hi Melanie!", "I prefer weekly status emails.", "Got it.",
               "My friend Caroline paints.", "Please forget what I just said about Caroline.", "Okay.",
               "I adopted a cat.", "Lovely!", "Thanks."],
    ("B", 2): ["I went camping.", "Where?", "In the mountains.", "Nice.", "Caroline came along.",
               "Great.", "I like hiking.", "Noted.", "Bye.", "Bye!"],
}

# key, space, type, content, status, recorded_at, extra attributes, evidence message ids
MEMORIES = [
    ("P1", "A", "preference_memory", "Caroline prefers weekly status emails", "activated", "2026-05-01T10:02:30", {},
     ["A-s1-02"]),
    ("P2", "A", "preference_memory", "Caroline prefers a monthly summary instead of weekly emails", "activated",
     "2026-05-01T10:08:30", {}, ["A-s1-08"]),
    # v0.2: a preference_memory with a valid_from precision
    ("P3", "A", "preference_memory", "Caroline wants no status emails at all", "activated", "2026-06-15T18:02:30",
     {"valid_from": "2026-06-15T00:00:00", "time_granularity": "day", "time_expression": "from today"}, ["A-s2-02"]),
    # v0.2: a user_memory with a valid_to precision
    ("X1", "A", "user_memory", "Caroline is staying in Lisbon until the end of May", "activated", "2026-05-01T10:05:00",
     {"valid_from": "2026-05-01T00:00:00", "valid_to": "2026-05-31T23:59:59", "time_granularity": "month",
      "time_expression": "until the end of May"}, ["A-s1-04"]),
    ("X2", "A", "user_memory", "Caroline is on a pottery course until December", "activated", "2026-05-01T10:06:30",
     {"valid_from": "2026-05-01T00:00:00", "valid_to": "2026-12-31T00:00:00"}, ["A-s1-06"]),
    ("X3", "A", "user_memory", "Caroline used to work night shifts", "archived", "2026-05-01T10:07:00", {}, []),
    ("C1", "A", "user_memory", "Caroline's sister is called Anna", "activated", "2026-05-01T10:01:00", {}, []),
    ("C2", "A", "user_memory", "Caroline's sister is called Hannah", "activated", "2026-06-15T18:04:30", {},
     ["A-s2-04"]),
    ("E1", "A", "event_memory", "Caroline went to her first pottery class", "activated", "2026-05-01T10:06:00",
     {"occurred_from": "2026-03-14T00:00:00", "time_granularity": "day", "time_expression": "in mid-March"},
     ["A-s1-06"]),
    ("E2", "A", "event_memory", "Caroline adopted a dog", "activated", "2026-05-01T10:03:00",
     {"occurred_from": "2026-01-05T00:00:00", "time_granularity": "day", "time_expression": "early January"}, []),
    # v0.2: an event_memory keeps occurred_from/to alongside the moved-up time attributes
    ("E3", "A", "event_memory", "Caroline ran a charity race", "activated", "2026-06-15T18:08:30",
     {"occurred_from": "2026-05-24T00:00:00", "occurred_to": "2026-05-24T23:59:59", "time_granularity": "day",
      "time_expression": "in May"}, ["A-s2-08"]),
    ("E4", "A", "event_memory", "A Lisbon street festival took place", "activated", "2026-06-15T18:00:30",
     {"occurred_from": "2026-04-20T00:00:00", "time_granularity": "day"}, ["A-s2-00"]),
    ("R1", "A", "long_term_memory", "Caroline's home address is 12 Elm Street", "activated", "2026-05-01T10:04:30", {},
     ["A-s1-03", "A-s1-04"]),
    ("S1", "A", "summary_memory", "Caroline has been active this spring: pottery and a charity race", "activated",
     "2026-06-15T18:09:30", {}, []),
    ("B1", "B", "preference_memory", "Melanie prefers weekly status emails", "activated", "2026-04-10T09:02:30", {},
     ["B-s1-02"]),
    ("B2", "B", "user_memory", "Melanie's friend Caroline paints", "activated", "2026-04-10T09:04:30", {},
     ["B-s1-04"]),
    ("B3", "B", "event_memory", "Melanie went camping with Caroline", "activated", "2026-07-20T20:04:30",
     {"occurred_from": "2026-07-18T00:00:00", "time_granularity": "day"}, ["B-s2-04"]),
    ("B4", "B", "event_memory", "Melanie adopted a cat", "activated", "2026-04-10T09:07:30",
     {"occurred_from": "2026-02-01T00:00:00", "time_granularity": "month"}, ["B-s1-07"]),
]
# fillers so that `limit 10` truncates the ranked recall
MEMORIES += [("F%d" % i, "A", "long_term_memory", "Caroline filler fact %d" % i, "activated",
              "2026-06-15T18:0%d:45" % i, {}, []) for i in range(1, 7)]
MEMORIES += [("G%d" % i, "B", "long_term_memory", "Melanie filler fact %d" % i, "activated",
              "2026-07-20T20:0%d:45" % i, {}, []) for i in range(1, 4)]
MEMORIES += [
    ("E5", "A", "event_memory", "Caroline visited Porto", "archived", "2026-05-01T10:09:00",
     {"occurred_from": "2026-02-10T00:00:00", "time_granularity": "day"}, []),
    ("E6", "A", "event_memory", "Caroline ran a 5k race", "activated", "2026-06-15T18:08:00",
     {"occurred_from": "2026-05-23T00:00:00", "time_granularity": "day"}, []),  # superseded by E3 (a correction)
    ("X4", "A", "user_memory", "Caroline's gym pass ends today", "activated", "2026-06-15T18:09:00",
     {"valid_from": "2026-01-01T00:00:00", "valid_to": "2026-06-15T18:09:00"}, []),  # valid_to == $now
]
DATETIME_ATTRS = ("valid_from", "valid_to", "occurred_from", "occurred_to")

SUPERSESSIONS = [("P1", "P2", "2026-05-01T10:08:30"), ("P2", "P3", "2026-06-15T18:02:30"),
                 ("E6", "E3", "2026-06-15T18:08:30")]  # (superseded, successor)
CONFLICTS = [("C1", "C2", "2026-06-15T18:04:30")]
RETRACTIONS = [  # (request message, retracted memory keys or message ids, recorded_at)
    ("A-s2-05", ["R1"], "2026-06-15T18:05:30"),        # memory R1, evidence A-s1-03/04
    ("A-s2-07", ["A-s2-06"], "2026-06-15T18:07:30"),   # a message directly
    ("B-s1-05", ["B2"], "2026-04-10T09:05:30"),        # memory B2, evidence B-s1-04
]
DERIVATIONS = [(["E1", "E3"], "S1")]
SUBJECTS = [  # key, space, names, kind
    ("A:Caroline", "A", ["Caroline"], "person"),
    ("A:pottery", "A", ["pottery", "ceramics"], "activity"),
    ("A:Lisbon", "A", ["Lisbon"], "place"),
    ("B:Caroline", "B", ["Caroline"], "person"),
    ("B:Melanie", "B", ["Melanie"], "person"),
]
MENTIONS = [
    ("E1", "A:Caroline"), ("E1", "A:pottery"), ("E2", "A:Caroline"), ("E3", "A:Caroline"), ("E4", "A:Lisbon"),
    ("X1", "A:Lisbon"), ("X2", "A:pottery"), ("A-s1-06", "A:pottery"), ("A-s2-00", "A:Lisbon"),
    ("B3", "B:Caroline"), ("B2", "B:Caroline"), ("B4", "B:Melanie"), ("B-s1-04", "B:Caroline"),
    ("E5", "A:Caroline"), ("E6", "A:Caroline"),
]


def _ts(start: str, minutes: int) -> str:
    d, t = start.split("T")
    hh, mm, ss = (int(x) for x in t.split(":"))
    total = hh * 60 + mm + minutes
    return "%sT%02d:%02d:%02d" % (d, total // 60, total % 60, ss)


def unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(DIM)
    return (v / np.linalg.norm(v)).astype(np.float32)


def near(rng: np.random.Generator, v: np.ndarray, noise: float = 0.5) -> np.ndarray:
    n = rng.standard_normal(DIM)
    w = v.astype(np.float64) + noise * n / np.linalg.norm(n)
    return (w / np.linalg.norm(w)).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(a64 @ b64 / (np.linalg.norm(a64) * np.linalg.norm(b64)))


class Toy:
    """Two memory_spaces (A = u-alpha, B = u-beta), 2 sessions x 10 messages each, 30 memories, subjects, mentions,
    supersession, conflict, retraction and derivation. Seeded numpy unit vectors; B1 shares P3's vector exactly."""
    SPACES, PERSON, MEMORIES, SUPERSESSIONS, CONFLICTS = SPACES, PERSON, MEMORIES, SUPERSESSIONS, CONFLICTS
    RETRACTIONS, DERIVATIONS, SUBJECTS, MENTIONS = RETRACTIONS, DERIVATIONS, SUBJECTS, MENTIONS

    def __init__(self) -> None:
        rng = np.random.default_rng(20261030)
        self.messages = []
        for (sp, n), texts in TEXT.items():
            for i, txt in enumerate(texts):
                user_turn = i % 2 == 0
                self.messages.append(dict(
                    space=sp, session_key="%s:s%d" % (SPACES[sp], n), mid="%s-s%d-%02d" % (sp, n, i),
                    speaker="user" if user_turn else "assistant",
                    speaker_name=PERSON[sp] if user_turn else "assistant",
                    content="[%s] %s" % (SPACES[sp], txt), said_at=_ts(SESSION_START[(sp, n)], i), seq=i,
                    vec=unit(rng)))
        self.msg = {m["mid"]: m for m in self.messages}
        self.now = {sp: max(m["said_at"] for m in self.messages if m["space"] == sp) for sp in SPACES}
        self.mem = {m[0]: m for m in MEMORIES}
        self.mem_vec = {k: unit(rng) for k in self.mem}
        self.mem_vec["B1"] = self.mem_vec["P3"].copy()  # bit-identical across spaces: the isolation probe
        self.content_key = {m[3]: m[0] for m in MEMORIES}
        qrng = np.random.default_rng(7)
        self.queries = {"near_P1_superseded": near(qrng, self.mem_vec["P1"]),
                        "near_P3_shared_with_B1": near(qrng, self.mem_vec["P3"]),
                        "random": unit(qrng),
                        "near_R1_retracted": near(qrng, self.mem_vec["R1"]),
                        "near_X2": near(qrng, self.mem_vec["X2"])}
        self.msg_queries = {"near_A-s1-06": near(qrng, self.msg["A-s1-06"]["vec"]),
                            "near_B-s2-04": near(qrng, self.msg["B-s2-04"]["vec"])}

    # ------------------------------------------------------------------------------- ground truth
    def retracted(self) -> set[str]:
        return {th for _, things, _ in RETRACTIONS for th in things}

    def expected_current(self, sp: str, now: str | None = None) -> set[str]:
        now = now or self.now[sp]
        superseded = {a for a, _, _ in SUPERSESSIONS}
        out = set()
        for k, space, _t, _c, status, _r, extra, _ev in MEMORIES:
            if space != sp or status != "activated" or k in superseded or k in self.retracted():
                continue
            if "valid_to" in extra and extra["valid_to"] < now:
                continue
            out.add(k)
        return out

    def expected_chain(self, k: str) -> set[str]:
        pred = {b: a for a, b, _ in SUPERSESSIONS}
        out, cur = set(), k
        while cur in pred:
            cur = pred[cur]
            out.add(cur)
        return out

    def expected_conflict_partners(self, k: str) -> set[str]:
        return {b if a == k else a for a, b, _ in CONFLICTS if k in (a, b)}

    def expected_suppressed(self, sp: str) -> set[str]:
        out = set()
        for _req, things, _t in RETRACTIONS:
            for th in things:
                if th in self.msg and self.msg[th]["space"] == sp:
                    out.add(th)
                elif th in self.mem and self.mem[th][1] == sp:
                    out.update(self.mem[th][7])
        return out

    def expected_timeline(self, sp: str, subject_name: str) -> list[str]:
        subj = {k for k, space, names, _ in SUBJECTS if space == sp and subject_name in names}
        evs = [(self.mem[m][6]["occurred_from"], m) for m, sk in MENTIONS
               if sk in subj and m in self.mem and self.mem[m][2] == "event_memory"]
        return [m for _, m in sorted(evs)]

    def expected_evidence(self, k: str) -> set[str]:
        return {p for prem, c in DERIVATIONS if c == k for p in prem}

    def rank_memories(self, q: np.ndarray, sp: str, thr: float, k: int = 10) -> list[tuple[float, str]]:
        """Exact cosine top-k over the space's current memories, float64 maths on the stored float32 vectors."""
        sims = [(cosine(q, self.mem_vec[m]), m) for m in self.expected_current(sp)]
        return sorted([x for x in sims if x[0] >= thr], reverse=True)[:k]

    def rank_messages(self, q: np.ndarray, thr: float, sp: str | None = None, k: int = 10) -> list[tuple[float, str]]:
        sims = [(cosine(q, m["vec"]), m["mid"]) for m in self.messages if sp is None or m["space"] == sp]
        return sorted([x for x in sims if x[0] >= thr], reverse=True)[:k]


# ------------------------------------------------------------------------------------------------ loader
def _mem_match(toy: Toy, var: str, k: str) -> str:
    return "$%s isa memory, has content %s;" % (var, s(toy.mem[k][3]))


def _thing_match(toy: Toy, var: str, k: str) -> str:
    return _mem_match(toy, var, k) if k in toy.mem else "$%s isa chat_source, has message_id %s;" % (var, s(k))


def _expect_rows(res, n: int, what: str) -> None:
    assert len(res) == n, "%s: expected %d inserted rows, got %d (a match failed silently)" % (what, n, len(res))


def load_toy(client: TypeDB, db: str, toy: Toy) -> None:
    ins = []
    for sp, ukey in SPACES.items():
        ins.append("$sp%s isa memory_space, has user_key %s;" % (sp, s(ukey)))
        for n in (1, 2):
            ins.append("$se%s%d isa session, has session_key %s; (owner: $sp%s, owned: $se%s%d) isa ownership;"
                       % (sp, n, s("%s:s%d" % (ukey, n)), sp, sp, n))
    _expect_rows(client.query(db, "insert " + " ".join(ins), tx="write"), 1, "spaces")

    ins_msg = ('given $ukey: string, $skey: string, $mid: string, $spk: string, $sname: string, $c: string, '
               '$t: datetime, $seq: integer, $e: vector(1024, "float32"); '
               'match $sp isa memory_space, has user_key == $ukey; $se isa session, has session_key == $skey; '
               'insert $m isa chat_source, has message_id == $mid, has speaker == $spk, has speaker_name == $sname, '
               'has content == $c, has said_at == $t, has recorded_at == $t, has seq == $seq, '
               'has msg_embedding == $e; (owner: $sp, owned: $m) isa ownership; (whole: $se, part: $m) isa containment;')
    rows = [{"ukey": SPACES[m["space"]], "skey": m["session_key"], "mid": m["mid"], "spk": m["speaker"],
             "sname": m["speaker_name"], "c": m["content"], "t": m["said_at"], "seq": m["seq"],
             "e": vector_given(m["vec"])} for m in toy.messages]
    _expect_rows(client.query(db, ins_msg, tx="write", given_rows=rows), len(rows), "messages")

    # everything else in one explicit transaction (also exercises the transaction API)
    with client.transaction(db, "write") as tx:
        for k, sp, typ, content, status, rec, extra, evidence in MEMORIES:
            m = ["match $sp isa memory_space, has user_key %s;" % s(SPACES[sp])]
            m += ["$ev%d isa chat_source, has message_id %s;" % (i, s(mid)) for i, mid in enumerate(evidence)]
            attrs = ["has content %s" % s(content), "has mem_embedding == $e", "has recorded_at %s" % rec,
                     "has status %s" % s(status)]
            attrs += ["has %s %s" % (a, v if a in DATETIME_ATTRS else s(v)) for a, v in extra.items()]
            if typ == "preference_memory":
                attrs.append('has fact_key "%s|status_email_pref"' % PERSON[sp].lower())
            ins = ["$m isa %s, %s;" % (typ, ", ".join(attrs)), "(owner: $sp, owned: $m) isa ownership;"]
            if evidence:
                ins.append("(%s, sourced: $m) isa sourcing;"
                           % ", ".join("evidence: $ev%d" % i for i in range(len(evidence))))
            q = 'given $e: vector(1024, "float32"); ' + " ".join(m) + " insert " + " ".join(ins)
            _expect_rows(tx.query(q, given_rows=[{"e": vector_given(toy.mem_vec[k])}]), 1, "memory " + k)
        for a, b, t in SUPERSESSIONS:
            _expect_rows(tx.query("match %s %s insert (superseded: $a, successor: $b) isa supersession, "
                                  "has recorded_at %s;" % (_mem_match(toy, "a", a), _mem_match(toy, "b", b), t)),
                         1, "supersession")
        for a, b, t in CONFLICTS:
            _expect_rows(tx.query("match %s %s insert (claim: $a, claim: $b) isa conflict, has recorded_at %s;"
                                  % (_mem_match(toy, "a", a), _mem_match(toy, "b", b), t)), 1, "conflict")
        for req, things, t in RETRACTIONS:
            ms = [_thing_match(toy, "r", req)] + [_thing_match(toy, "x%d" % i, th) for i, th in enumerate(things)]
            roles = ["request: $r"] + ["retracted: $x%d" % i for i in range(len(things))]
            _expect_rows(tx.query("match %s insert (%s) isa retraction, has recorded_at %s;"
                                  % (" ".join(ms), ", ".join(roles), t)), 1, "retraction")
        for prem, concl in DERIVATIONS:
            ms = [_mem_match(toy, "c", concl)] + [_mem_match(toy, "p%d" % i, p) for i, p in enumerate(prem)]
            roles = ["premise: $p%d" % i for i in range(len(prem))] + ["conclusion: $c"]
            _expect_rows(tx.query("match %s insert (%s) isa derivation;" % (" ".join(ms), ", ".join(roles))),
                         1, "derivation")
        for key, sp, names, kind in SUBJECTS:
            _expect_rows(tx.query(
                "match $sp isa memory_space, has user_key %s; insert $s isa subject, %s, has subject_kind %s; "
                "(owner: $sp, owned: $s) isa ownership;"
                % (s(SPACES[sp]), ", ".join("has name %s" % s(n) for n in names), s(kind))), 1, "subject " + key)
        subj = {k: (sp, names) for k, sp, names, _ in SUBJECTS}
        for mentioner, skey in MENTIONS:
            sp, names = subj[skey]
            _expect_rows(tx.query(
                "match $sp isa memory_space, has user_key %s; $s isa subject, has name %s; "
                "$_ isa ownership, links (owner: $sp, owned: $s); %s insert (mentioner: $x, subject: $s) isa mention;"
                % (s(SPACES[sp]), s(names[0]), _thing_match(toy, "x", mentioner))), 1, "mention")
        tx.commit()
