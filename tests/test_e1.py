"""E1: the speech-act gate, evidence by code, names and attributes, the v5 reply validation (no server, no model),
and the registry and typed-insert templates on a throwaway database (marked `server`, HashEmbedder vectors)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

from tam.models import HashEmbedder
from tam.typed import evidence as EV
from tam.typed import gate as G
from tam.typed.extract_v5 import EXAMPLES, SCHEMA, Msg, RawStatement, render_chunk, replay
from tam.typed.memstore import MemStore, norm_attribute
from tam.typed.registry import Registry, classes_compatible, name_numbers, norm_name

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------------------------------------ gate
@pytest.mark.parametrize("text,act", [
    ("Craig: I'm building a budget tracker with Flask 2.3 and the deadline is May 1.", "assertion"),
    ("Craig: I'm building a budget tracker with Flask 2.3. Can you help me set up the routes?", "mixed"),
    ("User: What are some good strategies for saving money?", "question"),
    ("User: hmm, do I need to inform the beneficiaries about the transfer beforehand?", "question"),
    ("User: Write me a short poem about autumn.", "request"),
    ("User: Thanks! Sounds good.", "request"),
    ("User: I'd like to try out some of these techniques. Can you recommend a brand?", "request"),
    ("Darryl: What should we do next, considering our diversity metrics improved to 50% female? ->-> 5,7", "mixed"),
    ("User: In the above table, add another column with the sources.", "request"),
    ("User: It's interesting how badgers adapt. Do they ever migrate?", "question"),
])
def test_gate_sentence_rules(text, act):
    assert G.gate_message(text).act == act


def test_gate_pasted_and_code():
    transcript = "User: Here is the interview:\n" + "\n".join(
        f"Interviewer: Question {i} about the town and its history?\nMaria: Answer {i}, it was a long story "
        f"about the harbour and the market." for i in range(8))
    assert G.gate_message(transcript).act == "pasted"
    article = "User: Give me 10 bullet points on this: \"" + ("The market rallied as investors weighed the "
                                                             "central bank's decision on rates. " * 30) + "\""
    assert G.gate_message(article).act == "pasted"
    code = "Craig: I'm fixing a KeyError in my Flask 2.3 handler. Here's my code:\n```python\n" + "x = 1\n" * 200 + "```"
    g = G.gate_message(code)
    assert g.act == "assertion" and "x = 1" not in g.prose
    fields = "Craig: Project update.\nDeadline: May 1\nBudget: $500\nOwner: me\nStatus: on track\n" + "Note: ok. " * 80
    assert G.gate_message(fields).act != "pasted"
    assert G.gate_message("Assistant: Sure!", "assistant").act == "assistant"


def test_gate_matches_e0_labels_regression():
    """E0's 75 labelled messages: every assertion message stays citable; at least 7 of 13 non-assertion messages
    are gated (the others hold first-person facts besides the request that was stored as a fact)."""
    from tam.bench import stores as ST
    labels = json.loads((ROOT / "bench/extraction/speech_acts.json").read_text())["messages"]
    msgs = ST.load_messages({r["user"] for r in labels})
    if not any(msgs.values()):
        pytest.skip("prepared datasets not present")
    kept = gated = n_a = n_n = 0
    for r in labels:
        m = msgs[r["user"]].get(r["message"]) or msgs[r["user"]].get(ST.base_id(r["message"]))
        g = G.gate_message(m["content"])
        if r["label"] == "assertion":
            n_a += 1
            kept += g.fact_citable
        elif r["label"] == "non-assertion":
            n_n += 1
            gated += not g.fact_citable
    assert (kept, n_a) == (60, 60)
    assert gated >= 7 and n_n == 13


# ------------------------------------------------------------------------------------------------ evidence
def test_evidence_picks_user_turn_and_drops_assistant_words():
    emb = HashEmbedder()
    contents = ["User: I moved to Lisbon in March and I work at Siemens as an engineer.",
                "Assistant: Lisbon is lovely. You could try the Oceanario and the Jeronimos Monastery.",
                "User: What should I see first?"]
    roles = ["user", "assistant", "user"]
    gates = [G.gate_message(c, r) for c, r in zip(contents, roles)]
    cv = EV.prepare(contents, roles, gates, emb)
    v = emb.embed(["The user moved to Lisbon in March."])[0]
    p = EV.pick(cv, v, "fact", "The user moved to Lisbon in March.", tau=0.2)
    assert p.dropped is None and p.evidence == [0]
    v2 = emb.embed(["The user plans to visit the Oceanario and the Jeronimos Monastery."])[0]
    p2 = EV.pick(cv, v2, "fact", "The user plans to visit the Oceanario and the Jeronimos Monastery.", tau=0.2)
    assert p2.dropped and p2.dropped.startswith("assistant-sourced")
    assert EV.assistant_only_tokens("The user will visit Oceanario.", [contents[0]], [contents[1]]) == ["Oceanario"]
    assert EV.assistant_only_tokens("The user has 1,200 followers.", ["I have 1200 followers"], ["1,200"]) == []


def test_question_message_is_not_citable_for_facts():
    emb = HashEmbedder()
    contents = ["User: Do I need to inform the beneficiaries about the transfer?"]
    gates = [G.gate_message(c) for c in contents]
    cv = EV.prepare(contents, ["user"], gates, emb)
    v = emb.embed(["The user needs to inform the beneficiaries about the transfer."])[0]
    assert EV.pick(cv, v, "fact", "x", tau=0.1).dropped == "gated source"
    assert EV.pick(cv, v, "intent", "x", tau=0.1).dropped == "gated source"     # a one-off question is no plan
    assert EV.pick(cv, v, "retraction_request", "x", tau=0.1).dropped is None
    standing = ["User: From now on, can you always give me recipe quantities in grams?"]
    g2 = [G.gate_message(c) for c in standing]
    assert g2[0].act in ("request", "question") and g2[0].standing
    cv2 = EV.prepare(standing, ["user"], g2, emb)
    v2 = emb.embed(["The user wants recipe quantities in grams."])[0]
    assert EV.pick(cv2, v2, "intent", "x", tau=0.1).dropped is None
    assert EV.pick(cv2, v2, "fact", "x", tau=0.1).dropped == "gated source"


def test_clause_segments_and_ask_clauses():
    t = ("Craig: I'm Craig, a 44-year-old colour technologist, and I'm trying to learn probability basics, so can "
         "you help me figure out how to calculate it? ->-> 1,2")
    segs = {s.text: s.fact_ok for s in EV.user_segments(G.gate_message(t).prose)}
    assert segs["a 44-year-old colour technologist,"] is True
    assert segs["so can you help me figure out how to calculate it?"] is False
    assert not any(ok for x, ok in segs.items() if "can you" in x)
    q = {s.text: s.fact_ok for s in EV.user_segments(
        G.gate_message("User: What should we do next, considering our diversity metrics improved to 50% female?").prose)}
    assert q["considering our diversity metrics improved to 50% female?"] is True and q["What should we do next,"] is False
    assert EV.clauses("I live in Rome, and") == ["I live in Rome, and"]


def test_first_person_and_years():
    assert EV.first_person("Craig Baker is a 44-year-old colour technologist.", ["Craig Baker"]) == \
        "I am a 44-year-old colour technologist."
    assert EV.first_person("The user's sister Ana lives in Porto.", []) == "my sister Ana lives in Porto."
    # a year the model resolved from the message date is not the assistant's word
    assert EV.assistant_only_tokens("The user's deadline is February 1, 2024.", ["my deadline is Feb 1"],
                                    ["by February 1, 2024 you will"]) == []


# ------------------------------------------------------------------------------------------------ names
@pytest.mark.parametrize("raw,norm", [
    ("The First Sprint", "sprint 1"), ("Sprint #2", "sprint 2"), ("sprint one", "sprint 1"),
    ("Craig's budget trackers", "budget tracker"), ("my portfolio site", "portfolio site"), ("Q3", "q3"),
])
def test_norm_name(raw, norm):
    assert norm_name(raw, ["Craig Baker"]) == norm


def test_numbers_and_classes():
    assert name_numbers("sprint 1") != name_numbers("sprint 2") != name_numbers("sprint")
    assert classes_compatible("project", "component") and not classes_compatible("person", "place")


@pytest.mark.parametrize("att,subj,out", [
    ("Sprint 1 deadlines", "sprint 1", "deadline"), ("response_time_ms", "api", "response time"),
    ("the home city", "user", "home city"), ("budget", "budget tracker", "budget"),
])
def test_norm_attribute(att, subj, out):
    assert norm_attribute(att, subj) == out


# ------------------------------------------------------------------------------------------------ v5 replies
def test_examples_follow_the_schema_order_and_kinds():
    item = SCHEMA["properties"]["statements"]["items"]
    assert list(item["properties"]) == sorted(item["properties"])
    for _, out in EXAMPLES:
        for st in out["statements"]:
            assert set(st) == set(item["properties"])
            assert st["kind"] in item["properties"]["kind"]["enum"]
    stmts, issues = replay(json.dumps(EXAMPLES[1][1]))
    assert len(stmts) == 6 and not issues
    assert [s.subject for s in stmts][4] == "sprint 2"


def test_render_chunk_labels_and_caps():
    msgs = [Msg("User: I live in Rome. " + "x" * 3000, "user", "2024-01-01", "assertion"),
            Msg("Assistant: " + "y" * 900, "assistant", "2024-01-01", "assistant"),
            Msg("User: " + "z" * 900, "user", "2024-01-01", "pasted")]
    t = render_chunk(msgs, ["S0 = the user (person)"], None)
    assert "[USER, states facts]" in t and "[ASSISTANT]" in t and "[USER, pasted text" in t
    assert t.count("...[cut]") == 3 and "S0 = the user" in t


# ------------------------------------------------------------------------------------------------ TypeDB
@pytest.fixture(scope="module")
def e1db(tdb, db_factory):
    from tam.schema import define_schema
    name = db_factory("e1")
    define_schema(tdb, name)
    tdb.query(name, (ROOT / "schema/registry.tql").read_text(), tx="schema")
    return name


def _st(claim, kind, value, card="one", pol="positive", tense="current"):
    return RawStatement(claim=claim, kind=kind, polarity=pol, subject="x", attribute="a", subject_kind=None,
                        subject_parent=None, tense=tense, value=value, card=card)


@pytest.mark.server
def test_registry_and_typed_insert(tdb, e1db):
    emb = HashEmbedder()
    reg = Registry(tdb, e1db, emb, name_tau=0.95)
    u = "beam_100k:conv-99"
    reg.ensure_space(u)
    reg.load(u)
    me = reg.user_subject(u, "u99", "Dana Lee")
    proj, how = reg.resolve_name(u, "u99", "Portfolio Site", "project", ["Dana Lee"], me.sid)
    assert how == "new"
    s1, how = reg.resolve_name(u, "u99", "the first sprint", "event_series", ["Dana Lee"], me.sid, parent=proj)
    assert how == "new" and s1.parent == proj.sid
    again, how = reg.resolve_name(u, "u99", "Sprint 1", "event_series", ["Dana Lee"], me.sid)
    assert how == "alias" and again.sid == s1.sid
    s2, how = reg.resolve_name(u, "u99", "sprint 2", "event_series", ["Dana Lee"], me.sid, parent=proj)
    assert how == "new" and s2.sid != s1.sid
    assert reg.resolve_name(u, "u99", "Dana Lee", None, ["Dana Lee"], me.sid)[1] == "self"
    assert sorted(reg.parts(proj.sid)) == sorted([s1.sid, s2.sid]) and reg.wholes(s1.sid) == [proj.sid]
    comp, _ = reg.resolve_name(u, "u99", "contact form", "component", ["Dana Lee"], me.sid, parent=proj)
    field_, _ = reg.resolve_name(u, "u99", "email field", "component", ["Dana Lee"], me.sid, parent=comp)
    assert set(reg.parts(proj.sid)) == {s1.sid, s2.sid, comp.sid, field_.sid}
    assert reg.wholes(field_.sid) and set(reg.wholes(field_.sid)) == {comp.sid, proj.sid}
    near = reg.nearest(u, emb.embed(["sprint 1"]))[0]
    assert max(near, key=near.get) == s1.sid
    menu = reg.menu(u, me.sid, "the portfolio site and sprint 2 are on track", emb.embed(["portfolio"]))
    assert menu[0].sid == me.sid and {proj.sid, s2.sid} <= {s.sid for s in menu}
    moved, att, note = reg.attach_number(u, "u99", proj, "The second sprint of the site ends on May 3.",
                                         "sprint end date", ["Dana Lee"])
    assert moved.sid == s2.sid and att == "end date" and note
    same, att, note = reg.attach_number(u, "u99", proj, "The site is in sprint 2 now.", "current sprint",
                                        ["Dana Lee"], value="sprint 2")
    assert same.sid == proj.sid and att == "current sprint" and note is None
    # a second registry over the same database sees the same subjects
    reg2 = Registry(tdb, e1db, emb)
    assert set(reg2.load(u)) == set(reg.subjects[u])
    assert reg2.subjects[u][s1.sid].parent == proj.sid

    store = MemStore(tdb, e1db)
    t0 = dt.datetime(2024, 3, 15, 10, 0, 0)
    store.insert_messages(u, [{"id": f"{u}:m{i}", "role": "user", "content": f"message {i}", "seq": i, "at": t0,
                               "act": "assertion"} for i in range(4)])
    vec = emb.embed(["x"])[0]

    def add(claim, value, msg, pos, kind="fact", **kw):
        return store.add(u, "u99", _st(claim, kind, value, **kw), s1.sid, "deadline", [(f"{u}:m{msg}", 0.7)],
                         emb.embed([claim])[0], t0 + dt.timedelta(minutes=pos), pos, pos, t0)
    o1 = add("The first sprint ends on 2024-04-01.", "2024-04-01", 0, 0)
    o2 = add("The first sprint ends on April 1, 2024.", "April 1, 2024", 1, 1)
    assert o1.action == "inserted" and o2.action == "merged" and o2.mid == o1.mid
    o3 = add("The first sprint deadline moved to 2024-04-05.", "2024-04-05", 2, 2)
    assert o3.action == "inserted" and o3.links and o3.links[0][0] == "supersession"
    bad = add("The first sprint ends soon.", "soon", 3, 3, kind="opinion")
    assert bad.action == "rejected"                        # claim_kind @values rejects an unknown kind
    bad2 = store.add(u, "u99", RawStatement("x", "fact", "maybe", "x", "a", None, None, "current", "v", "one"),
                     s1.sid, "status", [(f"{u}:m3", 0.7)], vec, t0, 4, 4, t0)
    assert bad2.action == "rejected"                       # claim_polarity @values
    o4 = store.add(u, "u99", RawStatement("The site runs on Python 3.11.", "fact", "positive", "x", "a", None, None,
                                          "current", "Python 3.11", "one"), proj.sid, "python version",
                   [(f"{u}:m0", 0.7)], emb.embed(["py311"])[0], t0, 5, 5, t0)
    o5 = store.add(u, "u99", RawStatement("The site runs on Python 3.11.2.", "fact", "positive", "x", "a", None,
                                          None, "current", "Python 3.11.2", "one"), proj.sid, "python version",
                   [(f"{u}:m1", 0.7)], emb.embed(["py3112"])[0], t0, 6, 6, t0)
    assert o4.action == "inserted" and o5.action == "refined" and o5.mid == o4.mid    # T_REFINE ran
    reg.touch(u, proj, 42)
    assert Registry(tdb, e1db, emb).load(u)[proj.sid].last_used == 42                    # T_TOUCH ran
    d = store.dump(u)
    assert next(m for m in d["memories"] if m["mid"] == o4.mid)["value"] == "Python 3.11.2"
    d["memories"] = [m for m in d["memories"] if m["mid"] != o4.mid]
    assert len(d["memories"]) == 2 and d["supersessions"] == [
        {"superseded": o1.mid, "successor": o3.mid, "rule": d["supersessions"][0]["rule"]}]
    m1 = next(m for m in d["memories"] if m["mid"] == o1.mid)
    assert m1["evidence"] == [f"{u}:m0", f"{u}:m1"] and m1["subject_id"] == s1.sid and m1["kind"] == "fact"
    assert {r["code"] for r in store.rejects} and all(r["code"] != "STC2" for r in store.rejects)


@pytest.mark.server
def test_part_closure_and_scope_memories(tdb, e1db):
    """part_of closures and subject_memories on a branching tree after the statistics refresh (repro/I4 needs real
    statistics and duplicate join values: several parts per whole, several memories per subject)."""
    import time as _time
    emb = HashEmbedder()
    reg = Registry(tdb, e1db, emb, name_tau=0.99)
    u = "beam_100k:conv-98"
    reg.ensure_space(u)
    reg.load(u)
    me = reg.user_subject(u, "u98", None)
    proj, _ = reg.resolve_name(u, "u98", "garden project", "project", [], me.sid)
    kids = {}
    for name, parent in [("north bed", proj), ("south bed", proj), ("pond", proj)]:
        kids[name], _ = reg.resolve_name(u, "u98", name, "component", [], me.sid, parent=parent)
    for name, parent in [("tomato row 1", "north bed"), ("tomato row 2", "north bed"), ("pump", "pond")]:
        kids[name], _ = reg.resolve_name(u, "u98", name, "component", [], me.sid, parent=kids[parent])
    store = MemStore(tdb, e1db, classify_on=False)
    t0 = dt.datetime(2024, 5, 1, 9, 0, 0)
    store.insert_messages(u, [{"id": f"{u}:m0", "role": "user", "content": "garden", "seq": 0, "at": t0,
                               "act": "assertion"}])
    expect = {}
    k = 0
    for name, s in [("garden project", proj)] + list(kids.items()):
        for j in range(2):
            o = store.add(u, "u98", _st(f"{name} fact {j}", "fact", f"value {j}"), s.sid, f"attribute {j}",
                          [(f"{u}:m0", 0.9)], emb.embed([f"{name} {j}"])[0], t0, k, k, t0)
            k += 1
            expect.setdefault(s.sid, []).append(o.mid)
    _time.sleep(2.0)                                    # let the statistics refresh (repro/I4, condition 3)
    for _ in range(3):
        assert set(reg.parts(proj.sid)) == {s.sid for s in kids.values()}
        assert set(reg.wholes(kids["tomato row 2"].sid)) == {kids["north bed"].sid, proj.sid}
        assert reg.scope_memories(kids["north bed"].sid) == sorted(
            expect[kids["north bed"].sid] + expect[kids["tomato row 1"].sid] + expect[kids["tomato row 2"].sid])
        assert reg.scope_memories(proj.sid) == sorted(m for v in expect.values() for m in v)
        assert reg.scope_memories(kids["pump"].sid) == sorted(expect[kids["pump"].sid])
    assert tdb.health()


def test_slot_elements_and_same_thing_guard():
    from tam.typed import thing as TH
    from tam.typed.memstore import slot_element
    assert slot_element("Tennis") == "tennis" and slot_element("candidate pool diversity") == slot_element(
        "diversity of the candidate pool")
    a = TH.residual("Craig believes the probability of getting heads in a coin toss is 1/2.", "user",
                    "understanding probability", "1/2", "Craig Baker")
    b = TH.residual("Craig believes the probability of rolling a 4 on a die is 1/6.", "user",
                    "understanding probability", "1/6", "Craig Baker")
    assert not TH.same_thing(a, b)
    c = TH.residual("The sprint 1 deadline is April 1.", "sprint 1", "deadline", "2024-04-01")
    d = TH.residual("The sprint 1 deadline moved to April 5.", "sprint 1", "deadline", "2024-04-05")
    assert TH.same_thing(c, d)
    e = TH.residual("The user lives in Munich.", "user", "home city", "Munich")
    f = TH.residual("The user moved to Berlin last month.", "user", "home city", "Berlin")
    assert TH.same_thing(e, f)


def test_menu_known_attributes_ranked_by_chunk():
    from tam.typed.memstore import Mem
    emb = HashEmbedder()
    store = MemStore(None, "none")
    u, sid = "u", "u:s0001"
    for i, (att, val, txt) in enumerate([("runtime version", "Python 3.11", "The project uses Python 3.11."),
                                         ("database", "SQLite 3.39", "The project uses SQLite 3.39."),
                                         ("deadline", "2024-04-15", "The MVP deadline is April 15."),
                                         ("hobby", "tennis", "plays tennis")]):
        store.mems.setdefault(u, {})[f"m{i}"] = Mem(f"m{i}", "fact", txt, val, "one", "positive", "current",
                                                     sid if att != "hobby" else "u:s0000", att, f"{sid}|{att}",
                                                     upos=i, vec=emb.embed([txt])[0])
    k = store.known(u, sid, list(emb.embed(["The project uses Python 3.11.2 now."])), 2)
    assert k[0] == "runtime version = Python 3.11" and len(k) == 2 and not any("tennis" in x for x in k)
