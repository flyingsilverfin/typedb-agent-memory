"""E2: the middle identity level (families) — the head rule and variants (no server), and the family templates and
functions on a throwaway database (marked `server`, HashEmbedder vectors: equal texts have cosine 1, others ~0)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from tam.models import HashEmbedder
from tam.typed.extract_v5 import RawStatement
from tam.typed.family import PROPERTY_HEADS, TEMPLATES, VARIANTS, FamilyIndex, head_thing
from tam.typed.memstore import MemStore
from tam.typed.registry import Registry

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("att,thing", [("meeting date", "meeting"), ("meeting time", "meeting"),
                                       ("emergency fund goal", "emergency fund"), ("deadline", "deadline"),
                                       ("test coverage", "test coverage"), ("goal", "goal"), ("", "unspecified")])
def test_head_thing(att, thing):
    assert head_thing(att) == thing


def test_variants_and_templates():
    assert set(VARIANTS) == {"slot", "name80", "name72", "claim85", "name80c85", "head", "thing"}   # thing: v5t only
    assert VARIANTS["name80c85"].claim_tau == 0.85 and VARIANTS["name80c85"].name_tau == 0.80
    assert "time" in PROPERTY_HEADS and "fund" not in PROPERTY_HEADS
    for name, q in TEMPLATES.items():                   # every template is parameterised, nothing spliced in
        assert q.startswith("given ") and "{" not in q.split(";")[0], name


@pytest.fixture(scope="module")
def e2db(tdb, db_factory):
    from tam.schema import define_schema
    name = db_factory("e2")
    define_schema(tdb, name)
    tdb.query(name, (ROOT / "schema/registry.tql").read_text(), tx="schema")
    tdb.query(name, (ROOT / "schema/family.tql").read_text(), tx="schema")
    return name


def _st(claim, value):
    return RawStatement(claim=claim, kind="fact", polarity="positive", subject="x", attribute="a", subject_kind=None,
                        subject_parent=None, tense="current", value=value, card="one")


@pytest.mark.server
def test_families_in_typedb(tdb, e2db):
    emb = HashEmbedder()
    reg = Registry(tdb, e2db, emb)
    u = "beam_100k:conv-97"
    reg.ensure_space(u)
    reg.load(u)
    me = reg.user_subject(u, "u97", None)
    proj, _ = reg.resolve_name(u, "u97", "garden project", "project", [], me.sid)
    bed, _ = reg.resolve_name(u, "u97", "north bed", "component", [], me.sid, parent=proj)
    store = MemStore(tdb, e2db, classify_on=True)
    t0 = dt.datetime(2024, 5, 1, 9, 0, 0)
    store.insert_messages(u, [{"id": f"{u}:m{i}", "role": "user", "content": f"m {i}", "seq": i, "at": t0,
                               "act": "assertion"} for i in range(6)])

    def add(fam, claim, value, sid, att, pos, vec=None):
        vec = emb.embed([claim])[0] if vec is None else vec
        o = store.add(u, "u97", _st(claim, value), sid, att, [(f"{u}:m{pos}", 0.8)], vec,
                      t0 + dt.timedelta(minutes=pos), pos, pos, t0)
        m = store.mems[u][o.mid] if o.action == "inserted" else None
        fid = fam.assign(u, "u97", m.mid, m.sid, m.fact_key, m.attribute, m.vec) if m else None
        return o, fid

    # name families (cosine of attribute names): an equal name joins, another name founds a family
    name = FamilyIndex(tdb, e2db, emb, VARIANTS["name80"])
    o1, f1 = add(name, "The garden budget is $500.", "$500", proj.sid, "budget", 0)
    o2, f2 = add(name, "The garden budget rose to $650.", "$650", proj.sid, "budget", 1)      # same slot: same family
    o3, f3 = add(name, "The north bed gets 6 hours of sun.", "6 hours", bed.sid, "sun exposure", 2)
    assert o2.links and o2.links[0][0] == "supersession"            # typed comparison still keyed on the slot
    assert f1 == f2 and f3 != f1
    assert name.mates(o1.mid) == [o2.mid] and name.current(f1) == [o2.mid]
    assert name.subject_families(proj.sid) == sorted({f1, f3})       # its own families and its part's
    assert name.subject_families(bed.sid) == [f3]
    nf, sim = name.nearest_family(proj.sid, emb.embed(["budget"])[0])
    assert nf == f1 and sim > 0.99
    # the claim join: a new slot whose claim has cosine 0.88 with a current memory joins that memory's family (below
    # E1's slot adoption at 0.92, so the memory keeps its own slot)
    claim = FamilyIndex(tdb, e2db, emb, VARIANTS["claim85"])
    claim.counter[u] = 100
    a = np.asarray(emb.embed(["The north bed gets 6 hours of sun."])[0], dtype=np.float64)
    w = np.asarray(emb.embed(["an unrelated direction"])[0], dtype=np.float64)
    w = w - (w @ a) * a
    v = 0.88 * a + np.sqrt(1 - 0.88 ** 2) * w / np.linalg.norm(w)
    o4, f4 = add(claim, "The north bed gets 7 hours of light in June.", "7 hours", bed.sid, "june light", 3,
                 vec=v.astype(np.float32))
    assert f4 == f3 and claim.log[-1]["how"] == "claim" and claim.log[-1]["via"] == o3.mid
    # the head rule: "meeting date" and "meeting time" -> the family "meeting"
    head = FamilyIndex(tdb, e2db, emb, VARIANTS["head"])
    head.counter[u] = 200
    _, f5 = add(head, "The garden meeting is on May 3.", "May 3", proj.sid, "meeting date", 4)
    _, f6 = add(head, "The garden meeting starts at 6 PM.", "6 PM", proj.sid, "meeting time", 5)
    assert f5 == f6 and head.families[f5].label == "meeting"
    d = name.dump(u)
    assert d[o1.mid]["family"] == f1 and d[o4.mid]["family"] == f3 and d[o3.mid]["scope"] == bed.sid
    assert not name.rejects and not claim.rejects and not head.rejects
