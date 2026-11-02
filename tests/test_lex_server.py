"""N1 TypeDB checks on a throwaway database: the lexicon schema, the recursive closure functions, and the
disjunction pitfall behind wsd_mass (variables local to one branch are not part of the answers).

    .venv/bin/python -m pytest tests/test_lex_server.py -q -m server     # needs the server (python -m server.ctl start)
"""
from __future__ import annotations

import pytest

from tam.lex import db as LDB

pytestmark = pytest.mark.server

# a toy lexicon: s1 -> s2 -> s3 -> s4 (hypernym chain), s5 part of s2, s6 similar to s1
SYN = ["s1", "s2", "s3", "s4", "s5", "s6"]
HYP = [("s1", "s2"), ("s2", "s3"), ("s3", "s4")]


@pytest.fixture(scope="module")
def lexdb(tdb, db_factory):
    name = db_factory("lex")
    tdb.query(name, LDB.SCHEMA_PATH.read_text(encoding="utf-8"), tx="schema")
    tdb.query(name, LDB.WSD_SCHEMA.read_text(encoding="utf-8"), tx="schema")
    d = LDB.LexDB(tdb, name)
    d._batched(LDB._INS_SYNSET, [{"s": s, "p": "n", "g": f"gloss {s}"} for s in SYN])
    d._batched(LDB._INS_HYP, [{"a": a, "b": b} for a, b in HYP])
    d._batched(LDB._INS_MERO, [{"a": "s5", "b": "s2", "k": "part"}])
    d._batched(LDB._INS_SIM, [{"a": "s1", "b": "s6", "k": "similar"}])
    return d


def _ids(rows, var):
    return {r[var] for r in rows}


def test_hypernym_closure(lexdb):
    rows, _ = lexdb.q(LDB.HYPERNYMS, [{"s": "s1"}])
    assert _ids(rows, "aid") == {"s2", "s3", "s4"}
    rows, _ = lexdb.q(LDB.HYPERNYMS_WITHIN, [{"s": "s1", "k": 2}])
    assert {r["aid"]: int(r["dmin"]) for r in rows} == {"s2": 1, "s3": 2}


def test_lex_neighbourhood(lexdb):
    rows, _ = lexdb.q(LDB.NEIGHBOURHOOD, [{"s": "s1", "k": 1}])
    assert _ids(rows, "tid") == {"s2", "s6"}
    rows, _ = lexdb.q(LDB.NEIGHBOURHOOD, [{"s": "s1", "k": 2}])
    # two steps: s2's neighbours (s1, s3, its part s5) and s6's (s1) join the one-step set
    assert _ids(rows, "tid") == {"s1", "s2", "s3", "s5", "s6"}


def test_disjunction_branch_local_variables_collapse(tdb, lexdb):
    """Two branches binding different variables: equal values collapse unless a shared variable tells them apart."""
    name = lexdb.name
    tdb.query(name, 'insert $a isa user_space, has user_key "u"; $m isa memory, has mem_id "m"; '
                    '(space: $a, item: $m) isa holding;', tx="write")
    lexdb._batched(LDB._INS_SENSEUSE, [{"u": "u", "s": s, "df": 1, "w": 1.5} for s in ("s1", "s2")])
    lexdb._batched(LDB._INS_MEMSYN, [{"id": "m", "s": s} for s in ("s1", "s2")])
    collapsed = ('match $m isa memory, has mem_id "m"; (space: $s, item: $m) isa holding; '
                 '{ (item: $m, synset: $y) isa mem_synset; (space: $s, synset: $y) isa sense_use, has tag_idf $w; } '
                 'or { $m has tag $t; $c isa tag_concept, has tag $t; '
                 '(space: $s, concept: $c) isa tag_use, has tag_idf $w; }; reduce $sum = sum($w);')
    assert abs(float(tdb.query(name, collapsed).rows[0]["sum"]) - 1.5) < 1e-9          # 1.5 + 1.5 counted once
    rows = tdb.query(name, 'match $m isa memory, has mem_id "m"; let $x = wsd_mass($m); select $x;').rows
    assert abs(float(rows[0]["x"]) - 3.0) < 1e-9                                          # the shared-$k form
