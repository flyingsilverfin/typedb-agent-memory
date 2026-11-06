"""E2b: the link rules (tam/typed/links.py) — settings, the test and order of each form, the features (no server);
and the succession relation and its functions on a throwaway database (marked `server`, HashEmbedder vectors)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from tam.models import HashEmbedder
from tam.typed import links as LK
from tam.typed.extract_v5 import RawStatement
from tam.typed.memstore import Mem, MemStore
from tam.typed.registry import Registry

ROOT = Path(__file__).resolve().parent.parent


def feat(**kw):
    f = {"rule": "D-quantity", "cos": 0.9, "jac": 0.5, "cue": False, "strong": False, "names_old": False,
         "shared_ev": False, "slot_n": 1, "user_subj": False}
    f.update(kw)
    return f


def test_grids_and_labels():
    assert [LK.label(s) for s in LK.grid("specific")][-1] == "specific:off"
    assert len(LK.grid("thing")) == len(LK.THING_TC) * len(LK.THING_TJ) + 1
    assert len(LK.grid("change")) == 3 * 2 + 1 and len(LK.grid("specific")) == 5 * 2 + 1
    assert LK.grid("rules") == [{"form": "rules", "off": True}]
    assert LK.grid("thing")[0] == {"form": "thing", "tc": 0.6, "tj": 0.1}      # first-listed parameter is the outer loop
    assert LK.grid("thing")[1] == {"form": "thing", "tc": 0.6, "tj": 0.2}
    assert LK.label(None) == "e1"
    with pytest.raises(ValueError):
        LK.grid("nope")


def test_passes_each_form():
    assert LK.passes({"form": "rules", "K": ["D-date"]}, feat(rule="D-date"))
    assert not LK.passes({"form": "rules", "K": ["D-date"]}, feat(rule="D-quantity"))
    t = {"form": "thing", "tc": 0.8, "tj": 0.2}
    assert LK.passes(t, feat(cos=0.8, jac=0.2)) and not LK.passes(t, feat(cos=0.79)) and \
        not LK.passes(t, feat(jac=0.19)) and not LK.passes(t, feat(cos=None))
    c = {"form": "change", "base": "cue", "excl": "yes"}
    assert LK.passes(c, feat(cue=True)) and LK.passes(c, feat(names_old=True)) and not LK.passes(c, feat())
    assert not LK.passes(c, feat(cue=True, shared_ev=True))
    assert LK.passes({"form": "change", "base": "cue", "excl": "no"}, feat(cue=True, shared_ev=True))
    assert not LK.passes({"form": "change", "base": "old", "excl": "no"}, feat(cue=True, strong=True))
    assert LK.passes({"form": "change", "base": "strong", "excl": "no"}, feat(strong=True))
    s = {"form": "specific", "kmax": 2, "user_ok": "no"}
    assert LK.passes(s, feat(slot_n=2)) and not LK.passes(s, feat(slot_n=3)) and \
        not LK.passes(s, feat(user_subj=True))
    assert LK.passes(dict(s, user_ok="yes"), feat(user_subj=True))
    assert not LK.passes({"form": "thing", "off": True}, feat())


def test_choose_e1_order_and_demotion():
    f = [feat(cos=0.5), feat(cos=0.95), feat(cos=0.7)]        # newest first
    assert LK.choose(None, f) == {"R": 0, "T": None}           # E1: the newest candidate is retired
    assert LK.choose(None, []) == {"R": None, "T": None}
    t = {"form": "thing", "tc": 0.6, "tj": 0.1}
    assert LK.order(t, f) == [1, 2, 0]                         # cosine descending
    assert LK.choose(t, f) == {"R": 1, "T": None}              # the best candidate, not the newest
    assert LK.choose(dict(t, tc=0.99), f) == {"R": None, "T": 0}   # none passes: E1's pick gets a succession
    assert LK.choose({"form": "specific", "off": True}, f) == {"R": None, "T": 0}
    assert LK.order({"form": "specific", "kmax": 1, "user_ok": "yes"}, f) == [0, 1, 2]
    assert LK.choose({"form": "specific", "kmax": 1, "user_ok": "yes"}, [feat(slot_n=1), feat(slot_n=4)]) == \
        {"R": 0, "T": None}
    assert LK.choose({"form": "specific", "kmax": 1, "user_ok": "yes"}, [feat(slot_n=4), feat(slot_n=1)]) == \
        {"R": 1, "T": None}                                    # an older candidate can be the one retired


def mem(mid, text, value, vec, sid="u:s0001", ev=("m0",), att="budget"):
    return Mem(mid, "fact", text, value, "one", "positive", "current", sid, att, f"{sid}|{att}", list(ev),
               ["2024-05-01"], 0, 0, residual=set(), vec=np.asarray(vec, dtype=np.float32))


def test_features():
    a = mem("a", "The garden budget is $500.", "$500", [1.0, 0.0])
    b = mem("b", "The garden budget was raised from $500 to $650.", "$650", [0.6, 0.8], ev=("m0", "m1"))
    f = LK.features(a, b, "D-quantity", 3)
    assert abs(f["cos"] - 0.6) < 1e-6 and f["jac"] == 1.0          # empty residuals: nothing tells them apart
    assert f["shared_ev"] and f["slot_n"] == 3 and not f["user_subj"]
    assert f["cue"] and f["names_old"]                              # "raised to ... from $500"
    c = mem("c", "The garden budget is $650.", "$650", [1.0, 0.0], sid="u:s0000", ev=("m5",))
    g = LK.features(a, c, "D-quantity", 1)
    assert g["user_subj"] and not g["names_old"] and not g["shared_ev"] and abs(g["cos"] - 1.0) < 1e-9
    d = mem("d", "The garden budget is $650.", "$650", [0.0, 0.0])
    d.residual = {"x"}
    a.residual = {"y"}
    assert LK.features(a, d, "D-quantity", 1)["jac"] == 0.0


def test_templates_are_parameterised():
    for name, q in LK.TEMPLATES.items():
        assert q.startswith("given ") and "{" not in q.split(";")[0], name
    assert "succession" in LK.T_SUCCEED and "predecessor" in LK.T_SUCCEED


# ------------------------------------------------------------------------------------------------ server
@pytest.fixture(scope="module")
def e2bdb(tdb, db_factory):
    from tam.schema import define_schema
    name = db_factory("e2b")
    define_schema(tdb, name)
    tdb.query(name, (ROOT / "schema/registry.tql").read_text(), tx="schema")
    tdb.query(name, (ROOT / "schema/links.tql").read_text(), tx="schema")
    return name


def _st(claim, value):
    return RawStatement(claim=claim, kind="fact", polarity="positive", subject="x", attribute="a", subject_kind=None,
                        subject_parent=None, tense="current", value=value, card="one")


def _current(tdb, db, user, fn="current_memories"):
    q = ("match $sp isa memory_space, has user_key == '%s'; let $m in %s($sp, 2030-01-01T00:00:00); "
         "$m has memory_id $id; select $id;" % (user, fn))
    return sorted(r["id"] for r in tdb.query(db, q).rows)


@pytest.mark.server
def test_succession_and_functions_in_typedb(tdb, e2bdb):
    emb = HashEmbedder()
    reg = Registry(tdb, e2bdb, emb)
    t0 = dt.datetime(2024, 5, 1, 9, 0, 0)
    out, proj_sid = {}, {}
    for tag, setting in (("t", {"form": "specific", "kmax": 0, "user_ok": "yes"}), ("r", None)):
        u = f"beam_100k:conv-9{'1' if tag == 't' else '2'}"
        ud = u.replace(":", "_")
        reg.ensure_space(u)
        reg.load(u)
        me = reg.user_subject(u, ud, None)
        proj, _ = reg.resolve_name(u, ud, "garden project", "project", [], me.sid)
        proj_sid[tag] = proj.sid
        store = LK.PolicyMemStore(tdb, e2bdb, setting=setting, classify_on=True)
        store.insert_messages(u, [{"id": f"{u}:m{i}", "role": "user", "content": f"m {i}", "seq": i, "at": t0,
                                   "act": "assertion"} for i in range(4)])
        ms = []
        for pos, (claim, value) in enumerate([("The garden budget is $500.", "$500"),
                                              ("The garden budget rose to $650.", "$650"),
                                              ("The garden budget rose to $800.", "$800")]):
            vec = emb.embed([claim])[0]
            o = store.add(u, ud, _st(claim, value), proj.sid, "budget", [(f"{u}:m{pos}", 0.8)], vec,
                          t0 + dt.timedelta(minutes=pos), pos, pos, t0)
            assert o.action == "inserted"
            ms.append(o)
        out[tag] = (u, store, ms)
    # tier T: nothing is retired, each earlier value is a predecessor; the comparison saw only the newest
    u, store, ms = out["t"]
    m1, m2, m3 = (o.mid for o in ms)
    assert [l[0] for l in ms[1].links] == ["succession"] and ms[1].links[0][1] == m1
    assert [l[0] for l in ms[2].links] == ["succession"] and ms[2].links[0][1] == m2    # m1 was no longer a candidate
    assert _current(tdb, e2bdb, u) == sorted([m1, m2, m3])                              # all three stay current
    assert _current(tdb, e2bdb, u, "timeline_heads") == [m3]
    assert store.timeline(m3) == sorted([m1, m2]) and store.timeline(m1, later=True) == sorted([m2, m3])
    assert store.timeline(m1) == []
    assert [(r["predecessor"], r["follower"]) for r in store.successions(u)] == [(m1, m2), (m2, m3)]
    assert all(store.mems[u][m].current for m in (m1, m2, m3))
    assert [store.mems[u][m].comparable for m in (m1, m2, m3)] == [False, False, True]
    # slot adoption (claim cosine >= 0.92 with a current memory of another slot) skips a timeline's earlier values
    # as it skips retired ones: the same claim as m1 under another attribute is not adopted into m1's slot; the same
    # claim as m3 (comparable) is
    for pos, (claim, att) in enumerate([("The garden budget is $500.", "savings target"),
                                        ("The garden budget rose to $800.", "spending cap")], 4):
        vec = emb.embed([claim])[0]
        o = store.add(u, "beam_100k_conv-91", _st(claim, claim.split()[-1].rstrip(".")), proj_sid["t"], att,
                      [(f"{u}:m3", 0.8)], vec, t0 + dt.timedelta(minutes=pos), pos, pos, t0)
        if pos == 4:
            assert o.adopted is None and o.action == "inserted"
        else:
            assert o.adopted is not None and o.adopted["memory"] == m3 and o.action in ("merged", "refined")
    # E1 policy: the older memory is retired, no succession
    u, store, ms = out["r"]
    m1, m2, m3 = (o.mid for o in ms)
    assert [l[0] for l in ms[1].links] == ["supersession"] and _current(tdb, e2bdb, u) == [m3]
    assert store.successions(u) == [] and _current(tdb, e2bdb, u, "timeline_heads") == [m3]
    # a PolicyMemStore under E1's policy writes what MemStore writes
    assert [o.links for o in ms] == [[], [("supersession", m1, ms[1].links[0][2])], [("supersession", m2, ms[2].links[0][2])]]
    assert not store.rejects and not out["t"][1].rejects


@pytest.mark.server
def test_memstore_default_unchanged(tdb, e2bdb):
    """MemStore itself (E1) still retires the newest update candidate; the hooks changed nothing."""
    emb = HashEmbedder()
    reg = Registry(tdb, e2bdb, emb)
    u = "beam_100k:conv-93"
    ud = u.replace(":", "_")
    reg.ensure_space(u)
    reg.load(u)
    me = reg.user_subject(u, ud, None)
    proj, _ = reg.resolve_name(u, ud, "garden project", "project", [], me.sid)
    store = MemStore(tdb, e2bdb, classify_on=True)
    t0 = dt.datetime(2024, 5, 1, 9, 0, 0)
    store.insert_messages(u, [{"id": f"{u}:m{i}", "role": "user", "content": f"m {i}", "seq": i, "at": t0,
                               "act": "assertion"} for i in range(3)])
    outs = []
    for pos, (claim, value) in enumerate([("The garden budget is $500.", "$500"), ("The garden budget rose to $650.", "$650")]):
        outs.append(store.add(u, ud, _st(claim, value), proj.sid, "budget", [(f"{u}:m{pos}", 0.8)],
                              emb.embed([claim])[0], t0 + dt.timedelta(minutes=pos), pos, pos, t0))
    assert outs[1].links and outs[1].links[0][0] == "supersession"
    assert store.msg_text[f"{u}:m0"] == "m 0"
    assert _current(tdb, e2bdb, u) == [outs[1].mid]
