"""Schema v0.2 on the pinned TypeDB vector snapshot: define, read back, the five functions, v0.2 time attributes,
cross-user isolation and the two recall shapes the report publishes. Ported from the 2026-10-30 alpha validation
(t1_schema.py, t3_checks.py) and extended for v0.2. Needs the server: python -m server.ctl start.
"""
from __future__ import annotations

import pytest

from tam.schema import MEMORY_TYPES, define_schema, read_back
from tam.typedb import TypeDB, TypeDBError, string_literal as s, vector_given, vector_literal

pytestmark = pytest.mark.server

UA, UB = "u-alpha", "u-beta"
SIM_TOL = 1e-5


def space(u: str) -> str:
    return "match $sp isa memory_space, has user_key %s;" % s(u)


def keys(toy, res, var: str = "c") -> list[str]:
    return [toy.content_key.get(c, "?" + str(c)) for c in res.column(var)]


def same_set(got: list[str], expected) -> bool:
    return sorted(got) == sorted(expected) and len(got) == len(set(got))


# ------------------------------------------------------------------------------------------------ schema
def test_schema_defines_on_fresh_db_and_reads_back(tdb: TypeDB, db_factory):
    db = db_factory("define")
    secs = define_schema(tdb, db)
    assert secs < 60
    types = read_back(tdb, db)
    assert types["memory_types"] == sorted(MEMORY_TYPES)
    assert len(types["attribute_types"]) == 25
    assert {"mem_embedding", "msg_embedding", "time_granularity", "time_expression", "occurred_from",
            "occurred_to"} <= set(types["attribute_types"])
    assert len(types["relation_types"]) == 13
    assert "retraction" in types["relation_types"] and "mention" in types["relation_types"]


def test_v02_time_attributes_moved_up_to_memory(tdb: TypeDB, schema_db: str):
    def owners(attr: str) -> list[str]:
        return sorted(set(tdb.query(schema_db, "match $t owns %s; select $t;" % attr).column("t")))
    assert owners("time_granularity") == sorted(MEMORY_TYPES)
    assert owners("time_expression") == sorted(MEMORY_TYPES)
    assert owners("occurred_from") == ["event_memory"]
    assert owners("occurred_to") == ["event_memory"]


def test_v02_every_memory_kind_accepts_time_attributes(tdb: TypeDB, schema_db: str, toy):
    v = toy.mem_vec["F1"]
    kinds = [t for t in MEMORY_TYPES if t != "memory"]
    with tdb.transaction(schema_db, "write") as tx:
        for i, kind in enumerate(kinds):
            extra = ', has occurred_from 2026-03-01T00:00:00, has occurred_to 2026-03-31T23:59:59' \
                if kind == "event_memory" else ""
            res = tx.query('given $e: vector(1024, "float32"); insert $m isa %s, has content "v02 %s", '
                           'has mem_embedding == $e, has recorded_at 2026-06-01T00:00:00, has status "activated", '
                           'has valid_from 2026-03-01T00:00:00, has time_granularity "month", '
                           'has time_expression "in March"%s;' % (kind, kind, extra),
                           given_rows=[{"e": vector_given(v)}])
            assert len(res) == 1
        tx.commit()
    rows = tdb.query(schema_db, 'match $m isa memory, has content $c, has time_granularity "month", '
                                'has time_expression "in March"; $c like "^v02 "; select $c;').column("c")
    assert sorted(rows) == sorted("v02 " + k for k in kinds)
    ev = tdb.query(schema_db, 'match $m isa event_memory, has content "v02 event_memory", has occurred_from $f, '
                              'has occurred_to $t, has time_granularity $g; select $f, $t, $g;').rows
    assert len(ev) == 1 and ev[0]["g"] == "month"
    assert ev[0]["f"].startswith("2026-03-01T00:00:00") and ev[0]["t"].startswith("2026-03-31T23:59:59")


@pytest.mark.parametrize("bad", [
    ('user_memory', 'has occurred_from 2026-01-01T00:00:00'),   # occurred_* stays on event_memory
    ('user_memory', 'has time_granularity "decade"'),           # @values
])
def test_v02_rejects_invalid_time_attributes(tdb: TypeDB, schema_db: str, toy, bad):
    kind, attr = bad
    with pytest.raises(TypeDBError):
        tdb.query(schema_db, 'given $e: vector(1024, "float32"); insert $m isa %s, has content "bad", '
                             'has mem_embedding == $e, has recorded_at 2026-06-01T00:00:00, has status "activated", '
                             '%s;' % (kind, attr), tx="write", given_rows=[{"e": vector_given(toy.mem_vec["F2"])}])


def test_toy_v02_attributes_read_back(tdb: TypeDB, toy_db: str, toy):
    q = ('match $m isa %s, has content %s, has time_granularity $g, has time_expression $x; select $g, $x;')
    for k, typ in (("X1", "user_memory"), ("P3", "preference_memory"), ("E3", "event_memory")):
        rows = tdb.query(toy_db, q % (typ, s(toy.mem[k][3]))).rows
        extra = toy.mem[k][6]
        assert rows == [{"g": extra["time_granularity"], "x": extra["time_expression"]}], k


def test_toy_counts(tdb: TypeDB, toy_db: str, toy):
    def count(q: str) -> int:
        return tdb.query(toy_db, q + " reduce $n = count;").scalar("n")
    assert count("match $m isa memory;") == len(toy.MEMORIES)
    assert count("match $m isa chat_source;") == len(toy.messages)
    assert count("match $e isa mem_embedding;") == len(toy.MEMORIES) - 1  # B1 shares P3's attribute


# ------------------------------------------------------------------------------------------------ current_memories
@pytest.mark.parametrize("sp,u", [("A", UA), ("B", UB)])
def test_current_memories_literal_now(tdb, toy_db, toy, sp, u):
    res = tdb.query(toy_db, space(u) + " let $m in current_memories($sp, %s); $m has content $c; select $c;"
                    % toy.now[sp])
    assert same_set(keys(toy, res), toy.expected_current(sp))


def test_current_memories_excludes_superseded_expired_archived_retracted(tdb, toy_db, toy):
    res = tdb.query(toy_db, space(UA) + " let $m in current_memories($sp, %s); $m has content $c; select $c;"
                    % toy.now["A"])
    got = set(keys(toy, res))
    assert not got & {"P1", "P2", "E6"}, "superseded"
    assert "X1" not in got, "expired (valid_to < now)"
    assert not got & {"X3", "E5"}, "archived"
    assert "R1" not in got, "retracted (v0.1 fix)"
    assert {"P3", "X2", "X4", "C1", "C2", "S1"} <= got


def test_current_memories_given_now(tdb, toy_db, toy):
    res = tdb.query(toy_db, "given $now: datetime; " + space(UA) +
                    " let $m in current_memories($sp, $now); $m has content $c; select $c;",
                    given_rows=[{"now": toy.now["A"]}])
    assert same_set(keys(toy, res), toy.expected_current("A"))


def test_current_memories_now_computed_in_pipeline(tdb, toy_db, toy):
    res = tdb.query(toy_db, space(UA) + " $_ isa ownership, links (owner: $sp, owned: $msg); "
                    "$msg isa chat_source, has said_at $t; reduce $now = max($t) groupby $sp; "
                    "match let $m in current_memories($sp, $now); $m has content $c; select $c;")
    assert same_set(keys(toy, res), toy.expected_current("A"))


def test_current_memories_earlier_now_keeps_x1(tdb, toy_db, toy):
    now = "2026-05-15T00:00:00"
    res = tdb.query(toy_db, space(UA) + " let $m in current_memories($sp, %s); $m has content $c; select $c;" % now)
    assert "X1" in keys(toy, res)
    assert same_set(keys(toy, res), toy.expected_current("A", now))


def test_current_memories_boundary_valid_to_equals_now(tdb, toy_db, toy):
    assert toy.mem["X4"][6]["valid_to"] == toy.now["A"]
    res = tdb.query(toy_db, space(UA) + " let $m in current_memories($sp, %s); $m has content %s; "
                    "$m has content $c; select $c;" % (toy.now["A"], s(toy.mem["X4"][3])))
    assert keys(toy, res) == ["X4"]


# ------------------------------------------------------------------------------------------------ other functions
@pytest.mark.parametrize("k", ["P3", "P2", "P1", "E3"])
def test_superseded_chain(tdb, toy_db, toy, k):
    res = tdb.query(toy_db, "match $m isa memory, has content %s; let $old in superseded_chain($m); "
                    "$old has content $c; select $c;" % s(toy.mem[k][3]))
    assert same_set(keys(toy, res), toy.expected_chain(k))


@pytest.mark.parametrize("k", ["C1", "C2", "P3"])
def test_conflict_partners(tdb, toy_db, toy, k):
    res = tdb.query(toy_db, "match $m isa memory, has content %s; let $o in conflict_partners($m); "
                    "$o has content $c; select $c;" % s(toy.mem[k][3]))
    assert same_set(keys(toy, res), toy.expected_conflict_partners(k))


@pytest.mark.parametrize("sp,u", [("A", UA), ("B", UB)])
def test_suppressed_messages(tdb, toy_db, toy, sp, u):
    res = tdb.query(toy_db, space(u) + " let $msg in suppressed_messages($sp); $msg has message_id $id; select $id;")
    got = res.column("id")
    assert same_set(got, toy.expected_suppressed(sp))
    # both branches: a directly retracted message and the evidence of a retracted memory
    if sp == "A":
        assert "A-s2-06" in got and {"A-s1-03", "A-s1-04"} <= set(got)
    assert all(m.startswith(sp + "-") for m in got), "no leakage across spaces"


def test_messages_minus_suppressed(tdb, toy_db, toy):
    n = tdb.query(toy_db, space(UA) + " $_ isa ownership, links (owner: $sp, owned: $msg); $msg isa chat_source; "
                  "not { let $x in suppressed_messages($sp); $x is $msg; }; reduce $n = count;").scalar("n")
    assert n == 20 - len(toy.expected_suppressed("A"))


@pytest.mark.parametrize("k", ["S1", "E1"])
def test_evidence(tdb, toy_db, toy, k):
    res = tdb.query(toy_db, "match $m isa memory, has content %s; let $p in evidence($m); $p has content $c; "
                    "select $c;" % s(toy.mem[k][3]))
    assert same_set(keys(toy, res), toy.expected_evidence(k))


TIMELINE = ('match $sp isa memory_space, has user_key "%s"; $_ isa ownership, links (owner: $sp, owned: $s); '
            '$s isa subject, has name "%s"; $_ isa mention, links (mentioner: $ev, subject: $s); '
            '$ev isa event_memory, has occurred_from $t, has content $c; sort $t asc; select $t, $c;')


@pytest.mark.parametrize("sp,u,name", [("A", UA, "Caroline"), ("B", UB, "Caroline"), ("A", UA, "ceramics")])
def test_timeline(tdb, toy_db, toy, sp, u, name):
    assert keys(toy, tdb.query(toy_db, TIMELINE % (u, name))) == toy.expected_timeline(sp, name)


def test_timeline_current_only(tdb, toy_db, toy):
    res = tdb.query(toy_db, space(UA) + ' $_ isa ownership, links (owner: $sp, owned: $s); '
                    '$s isa subject, has name "Caroline"; let $ev in current_memories($sp, %s); '
                    '$_ isa mention, links (mentioner: $ev, subject: $s); '
                    '$ev isa event_memory, has occurred_from $t, has content $c; sort $t desc; select $t, $c;'
                    % toy.now["A"])
    expected = [k for k in reversed(toy.expected_timeline("A", "Caroline")) if k in toy.expected_current("A")]
    assert keys(toy, res) == expected == ["E3", "E1", "E2"]


# ------------------------------------------------------------------------------------------------ vector recall
# The per-user bound shape the report publishes: bind the space, filter with current_memories, then rank in a second
# match. The second stage receives $e already bound, so the planner scores exactly those vectors (no HNSW, exact).
PER_USER_RECALL = ('given $q: vector(1024, "float32"); '
                   'match $sp isa memory_space, has user_key "{u}"; let $m in current_memories($sp, {now}); '
                   '$m has mem_embedding $e, has content $c; '
                   'match let $e, $sim in cosine_similarity_search(mem_embedding, $q, {thr}); '
                   'sort $sim desc; limit 10; select $c, $sim;')


def check_ranked(toy, res, expected: list[tuple[float, str]], sp: str) -> None:
    got = list(zip(keys(toy, res), res.column("sim")))
    assert [k for k, _ in got] == [k for _, k in expected], "order differs from exact numpy ranking"
    assert all(toy.mem[k][1] == sp for k, _ in got), "row from another user's space"
    assert max([abs(g - e) for (_, g), (e, _) in zip(got, expected)] or [0.0]) < SIM_TOL


@pytest.mark.parametrize("thr", ["-1.0", "0.0"])
@pytest.mark.parametrize("qname", ["near_P1_superseded", "near_P3_shared_with_B1", "random", "near_R1_retracted",
                                   "near_X2"])
def test_per_user_bound_recall(tdb, toy_db, toy, qname, thr):
    q = toy.queries[qname]
    res = tdb.query(toy_db, PER_USER_RECALL.format(u=UA, now=toy.now["A"], thr=thr),
                    given_rows=[{"q": vector_given(q)}])
    check_ranked(toy, res, toy.rank_memories(q, "A", float(thr)), "A")


def test_per_user_recall_top_hit_and_exclusions(tdb, toy_db, toy):
    for qname, top, absent in (("near_P3_shared_with_B1", "P3", {"B1"}), ("near_X2", "X2", set()),
                               ("near_P1_superseded", None, {"P1"}), ("near_R1_retracted", None, {"R1"})):
        res = tdb.query(toy_db, PER_USER_RECALL.format(u=UA, now=toy.now["A"], thr="-1.0"),
                        given_rows=[{"q": vector_given(toy.queries[qname])}])
        got = keys(toy, res)
        if top:
            assert got[0] == top, qname
        assert not set(got) & absent, qname


def test_cross_user_isolation_identical_embedding(tdb, toy_db, toy):
    """B1 (u-beta) has a bit-identical embedding to P3 (u-alpha): one shared attribute, two owners."""
    q = toy.queries["near_P3_shared_with_B1"]
    res_b = tdb.query(toy_db, PER_USER_RECALL.format(u=UB, now=toy.now["B"], thr="-1.0"),
                      given_rows=[{"q": vector_given(q)}])
    check_ranked(toy, res_b, toy.rank_memories(q, "B", -1.0), "B")
    assert keys(toy, res_b)[0] == "B1"
    res_a = tdb.query(toy_db, PER_USER_RECALL.format(u=UA, now=toy.now["A"], thr="-1.0"),
                      given_rows=[{"q": vector_given(q)}])
    assert keys(toy, res_a)[0] == "P3" and "B1" not in keys(toy, res_a)
    # contrast: a global search returns both owners of the shared attribute
    glob = tdb.query(toy_db, 'given $q: vector(1024, "float32"); '
                     'match let $e, $sim in cosine_similarity_search(mem_embedding, $q, 0.5); '
                     '$m isa memory, has mem_embedding $e, has content $c; select $c, $sim;',
                     given_rows=[{"q": vector_given(q)}])
    assert sorted(keys(toy, glob)) == ["B1", "P3"]


def test_per_user_recall_literal_vector(tdb, toy_db, toy):
    q = toy.queries["near_P3_shared_with_B1"]
    query = PER_USER_RECALL.format(u=UA, now=toy.now["A"], thr="-1.0")
    query = query.replace('given $q: vector(1024, "float32"); ', "").replace("$q", vector_literal(q))
    check_ranked(toy, tdb.query(toy_db, query), toy.rank_memories(q, "A", -1.0), "A")


def test_per_user_recall_now_from_query_local_function(tdb, toy_db, toy):
    """No client clock: $now = the space's latest said_at, via a query-local function (no vector parameter)."""
    q = toy.queries["near_X2"]
    query = ('with fun space_now($space: memory_space) -> datetime: '
             'match $_ isa ownership, links (owner: $space, owned: $msg); $msg isa chat_source, has said_at $t; '
             'return max($t); '
             'given $q: vector(1024, "float32"); ' + space(UA) +
             ' let $now = space_now($sp); let $m in current_memories($sp, $now); '
             '$m has mem_embedding $e, has content $c; '
             'match let $e, $sim in cosine_similarity_search(mem_embedding, $q, -1.0); '
             'sort $sim desc; limit 10; select $c, $sim;')
    check_ranked(toy, tdb.query(toy_db, query, given_rows=[{"q": vector_given(q)}]),
                 toy.rank_memories(q, "A", -1.0), "A")


def test_known_limitation_reduce_drops_given_vector(tdb, toy_db, toy):
    """Pinned-build behaviour: a reduce stage drops `given $q` ([REP44]). If this starts passing, the workaround
    (query-local `with fun space_now`) is no longer needed."""
    with pytest.raises(TypeDBError) as e:
        tdb.query(toy_db, 'given $q: vector(1024, "float32"); ' + space(UA) +
                  ' $_ isa ownership, links (owner: $sp, owned: $msg); $msg isa chat_source, has said_at $t; '
                  'reduce $now = max($t) groupby $sp; '
                  'match let $m in current_memories($sp, $now); $m has mem_embedding $e; '
                  'match let $e, $sim in cosine_similarity_search(mem_embedding, $q, -1.0); '
                  'sort $sim desc; limit 10;', given_rows=[{"q": vector_given(toy.queries["random"])}])
    assert e.value.has("REP44")


# Two-stage HNSW shape: stage 1 is the search alone (attribute unbound -> the planner uses the HNSW index),
# over-fetching with limit; stage 2 joins the hits to messages, owners and spaces.
TWO_STAGE = ('given $q: vector(1024, "float32"); '
             'match let $e, $s in cosine_similarity_search(msg_embedding, $q, {thr}); sort $s desc; limit 200; '
             'match $m isa chat_source, has msg_embedding $e, has message_id $mid; '
             '$_ isa ownership, links (owner: $sp, owned: $m); $sp isa memory_space, has user_key {u}; '
             'sort $s desc; limit 10; select $mid, $u, $s;')


@pytest.mark.parametrize("qname,top", [("near_A-s1-06", "A-s1-06"), ("near_B-s2-04", "B-s2-04")])
@pytest.mark.parametrize("thr", ["0.0", "0.1"])
def test_two_stage_hnsw_messages(tdb, toy_db, toy, qname, top, thr):
    q = toy.msg_queries[qname]
    res = tdb.query(toy_db, TWO_STAGE.format(thr=thr, u="$u"), given_rows=[{"q": vector_given(q)}])
    expected = toy.rank_messages(q, float(thr))
    assert res.column("mid") == [m for _, m in expected]
    assert res.column("mid")[0] == top
    assert max(abs(g - e) for g, (e, _) in zip(res.column("s"), expected)) < SIM_TOL
    for mid, u in zip(res.column("mid"), res.column("u")):
        assert toy.SPACES[toy.msg[mid]["space"]] == u


@pytest.mark.parametrize("sp,u", [("A", UA), ("B", UB)])
def test_two_stage_hnsw_messages_per_user_filter(tdb, toy_db, toy, sp, u):
    """The same shape with the space fixed in stage 2 never returns another user's message."""
    q = toy.msg_queries["near_B-s2-04"]
    query = TWO_STAGE.format(thr="-1.0", u=s(u)).replace("select $mid, $u, $s;", "select $mid, $s;")
    res = tdb.query(toy_db, query, given_rows=[{"q": vector_given(q)}])
    assert res.column("mid") == [m for _, m in toy.rank_messages(q, -1.0, sp=sp)]
    assert all(m.startswith(sp + "-") for m in res.column("mid"))


def test_per_user_bound_message_recall(tdb, toy_db, toy):
    """Per-user bound shape on messages (one match; $e bound by the space's messages, so exact scoring)."""
    q = toy.msg_queries["near_A-s1-06"]
    res = tdb.query(toy_db, 'given $q: vector(1024, "float32"); ' + space(UA) +
                    ' $_ isa ownership, links (owner: $sp, owned: $m); $m isa chat_source, has msg_embedding $e, '
                    'has message_id $mid; let $e, $s in cosine_similarity_search(msg_embedding, $q, 0.0); '
                    'sort $s desc; limit 10; select $mid, $s;', given_rows=[{"q": vector_given(q)}])
    assert res.column("mid") == [m for _, m in toy.rank_messages(q, 0.0, sp="A")]
    assert res.column("mid")[0] == "A-s1-06"
