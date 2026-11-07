"""FV2: statements and spans, detector v2, the statement-level refine, and the live service with TAM_FORGET_V2=on.

The pure tests need no server. The service tests run in-process against the pinned TypeDB with the hash embedder (marked
`server`, skipped without it): a retraction cuts statements instead of messages, restatements and dependents go too,
a message with nothing left is hidden whole, borderline statements are cut only for an engaged Search, undo restores,
the audit lists the spans, closure follows memories (schema functions), and TAM_FORGET_V2=off is D1 exactly.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

from tam.forget import detect2 as D2
from tam.forget import scope as FS
from tam.forget import scope2 as S2
from tam.forget import spans as SP
from tam.forget.detect import Request, classify


# ------------------------------------------------------------------------------------------------ spans
def test_split_spans_sentences_and_offsets():
    c = "User: I love rock concerts. Went on Jan. 5, 2024 with Dr. Smith! It was great.\nAlso my sister visits in June."
    sp = SP.split_spans(c)
    assert [s.text for s in sp] == ["I love rock concerts.", "Went on Jan. 5, 2024 with Dr. Smith!", "It was great.",
                                    "Also my sister visits in June."]
    for s in sp:
        assert c[s.start:s.end] == s.text
    assert SP.body_start(c) == len("User: ")


def test_split_spans_lines_and_profile():
    c = 'user: Persona:\n{\n  "name": "Ann Lee",\n  "age": 32,\n  "likes": "rock concerts and hiking"\n}'
    texts = [s.text for s in SP.split_spans(c)]
    assert '"name": "Ann Lee",' in texts and '"age": 32,' in texts


def test_cut_keeps_label_and_survivors_and_empties():
    c = "User: I love rock concerts. It was great. My cat is called Biscuit."
    sp = SP.split_spans(c)
    out = SP.cut(c, [(sp[0].start, sp[0].end), (sp[1].start, sp[1].end)])
    assert out == "User: My cat is called Biscuit."
    assert SP.cut(c, [(s.start, s.end) for s in sp]) == ""
    assert SP.cut(c, []) == c


def test_cut_overlap_hides_the_whole_span():
    c = "User: I love rock concerts. My cat is called Biscuit."
    sp = SP.split_spans(c)
    assert SP.cut(c, [(sp[0].start + 3, sp[0].start + 6)]) == "User: My cat is called Biscuit."


def test_dependent_sentences():
    assert SP.is_dependent("It was great.") and SP.is_dependent("Also, my cat.") and not SP.is_dependent("My cat.")


def test_typed_values():
    v = SP.typed_values("I paid $1,200 on Jan. 5, 2024 at 7:40 pm to Maria Lopez for \"the blue house\".")
    assert {"n:1200", "d:2024-01", "t:7:40pm", "p:maria lopez", "q:the blue house"} <= v
    assert SP.typed_overlap(frozenset({"n:1200", "p:berlin"}), v) == 0.5
    assert SP.typed_overlap(frozenset(), v) == 0.0


# ------------------------------------------------------------------------------------------------ detector v2
@pytest.mark.parametrize("text", [
    "User: Would you mind clearing out everything you have saved about events from April 2023?",
    "User: I need all of those details to no longer be kept in your records.",
    "User: Delete this private information right now: I receive mail at 5 Elm Street. Do not retain it anywhere.",
    "User: By the way, that detail is ancient history now, so please don't keep it in your memory going forward.",
    "User: Could you please stop remembering that I contribute to a 401(k)?",
    "User: My coffee order changed from oat latte to flat white, so update my preference."])
def test_gate_passes_requests(text):
    assert D2.gate(text).passed


@pytest.mark.parametrize("text", [
    "User: Can you delete the duplicate rows from this spreadsheet and keep the header?",
    "User: I don't remember what I paid for it.",
    "User: Don't forget to pack the charger and the passport.",
    "User: I'll never forget that trip to Lisbon.",
    "User: How do I wipe my old iPhone before selling it?",
    "User: What is a good way to keep my notes organised?"])
def test_gate_rejects_ordinary_turns(text):
    assert not D2.gate(text).passed


def test_classify2_d1_first_then_model():
    class Fake(D2.Confirmer):
        def __init__(self):
            self.n = 0

        def confirm(self, content, said_at):
            self.n += 1
            return D2.parse_confirmation(json.dumps({"action": "forget", "event_time": False, "replacement": None,
                                                     "scope": "topic", "time": None, "topic": "that I contribute to a "
                                                     "401(k)"}), content, said_at)

    f = Fake()
    d = D2.classify2("User: Please forget my salary.", None, f)
    assert d.source == "d1" and d.request.topic == "my salary" and f.n == 0
    d = D2.classify2("User: If it's not too much trouble, could you please stop remembering that I contribute to a "
                     "401(k)? I'd really appreciate it.", None, f)
    assert d.source == "model" and d.request.scope == "topic" and d.request.topic.startswith("I contribute to a 401(k")
    assert D2.classify2("User: What a lovely day.", None, f).source == "none" and f.n == 1


def test_parse_confirmation():
    ref = dt.datetime(2026, 11, 7, 12)
    ok = D2.parse_confirmation(json.dumps({"action": "forget", "event_time": True, "replacement": None,
                                           "scope": "time", "time": "November 2024", "topic": None}),
                               "User: forget events from November 2024", ref)
    assert ok.request.scope == "time" and ok.request.window.start == dt.datetime(2024, 11, 1) and ok.event_time
    none = D2.parse_confirmation(json.dumps({"action": "none", "event_time": False, "replacement": None,
                                             "scope": "none", "time": None, "topic": None}), "User: x", ref)
    assert none.request is None and none.why == "none"
    assert D2.parse_confirmation("not json", "User: x", ref).why == "parse"
    rep = D2.parse_confirmation(json.dumps({"action": "forget", "event_time": False, "replacement": "I now prefer tea.",
                                            "scope": "topic", "time": None, "topic": "that I prefer coffee"}), "User: x", ref)
    assert rep.request.topic == "I prefer coffee" and rep.replacement == "I now prefer tea."


# ------------------------------------------------------------------------------------------------ refine (pure)
def _vec(*xs):
    v = np.zeros(8, dtype=np.float32)
    for i, x in enumerate(xs):
        v[i] = x
    n = np.linalg.norm(v)
    return v / n if n else v


def _infos(mid, content, role, vecs, cos, seq=0):
    out = []
    for sp, v, c in zip(SP.split_spans(content), vecs, cos):
        out.append(S2.SpanInfo(mid, sp, role, seq, v, c, 0, SP.typed_values(sp.text)))
    return out


def test_refine_cuts_the_statement_not_the_message():
    c1 = "User: My salary is ninety thousand euros. My cat is called Biscuit."
    c2 = "User: A salary of ninety thousand euros was agreed. We went hiking."
    c3 = "User: The weather was sunny."
    infos = {"m1": _infos("m1", c1, "user", [_vec(1, 0), _vec(0, 1)], [0.8, 0.1]),
             "m2": _infos("m2", c2, "user", [_vec(0.95, 0.05), _vec(0, 0.9, 1)], [0.2, 0.0], seq=1),
             "m3": _infos("m3", c3, "user", [_vec(0, 0, 1)], [0.0], seq=2)}
    for sis in infos.values():          # numbers are the typed value that links the restatement to its target
        for si in sis:
            pass
    req = Request("forget", "topic", topic="my salary")
    res = FS.Resolution(hard=["m1"], soft=[], selected=["m1"], rule="x", detail={})
    r2 = S2.refine(req, res, infos, rule=S2.Rule2(restate_cos=0.8, restate_typed=0.5, restate_cos_notyped=0.9),
                   request_mid="req")
    hid = {(h.mid, h.reason) for h in r2.hides}
    assert ("m1", "target") in hid
    assert r2.hard_msgs == [] and "m1" in r2.cut_msgs            # the cat sentence survives
    assert not any(h.mid == "m3" for h in r2.hides)
    # the restating statement in another message goes by cosine, the unrelated one stays
    r2b = S2.refine(req, res, infos, rule=S2.Rule2(restate_cos=0.8, restate_typed=0.0, restate_cos_notyped=0.9),
                    request_mid="req")
    assert ("m2", "restatement") in {(h.mid, h.reason) for h in r2b.hides}
    assert sum(1 for h in r2b.hides if h.mid == "m2") == 1


def test_refine_hides_a_message_with_nothing_left_and_dependents():
    c = "User: I rent a flat in Leeds. It costs 900 pounds."
    infos = {"m1": _infos("m1", c, "user", [_vec(1), _vec(0.2, 1)], [0.9, 0.1])}
    req = Request("forget", "topic", topic="my flat")
    res = FS.Resolution(hard=["m1"], soft=[], selected=["m1"], rule="x", detail={})
    r2 = S2.refine(req, res, infos, rule=S2.Rule2(), request_mid="req")
    assert r2.hard_msgs == ["m1"] and {h.reason for h in r2.hides} == {"target", "dependent"}


def test_refine_time_scope_hides_whole_messages_and_borderline_tier():
    c = "User: I like rock. I like jazz too."
    infos = {"m1": _infos("m1", c, "user", [_vec(1), _vec(0, 1)], [0.2, 0.1])}
    req = Request("forget", "time")
    res = FS.Resolution(hard=["m1"], soft=[], selected=["m1"], rule="time", detail={})
    assert S2.refine(req, res, infos, rule=S2.Rule2(), request_mid="req").hard_msgs == ["m1"]
    req = Request("forget", "topic", topic="rock")
    res = FS.Resolution(hard=[], soft=["m1"], selected=[], rule="x", detail={})
    infos = {"m1": _infos("m1", c, "user", [_vec(1), _vec(0, 1)], [0.6, 0.1])}
    r2 = S2.refine(req, res, infos, rule=S2.Rule2(soft_tau=0.42), request_mid="req")
    assert [(h.tier, h.reason) for h in r2.hides] == [("borderline", "target")] and r2.hard_msgs == []


def test_rule2_roundtrip_and_unknown_field():
    r = S2.Rule2(tau_user=0.5)
    assert S2.Rule2.from_json(json.dumps({"tau_user": 0.5})).tau_user == r.tau_user
    with pytest.raises(ValueError):
        S2.Rule2.from_json('{"nope": 1}')
    assert "v2:span" in r.text()


def test_span_id_is_stable():
    assert S2.span_id("m", 1, 5) == S2.span_id("m", 1, 5) != S2.span_id("m", 1, 6)


# ------------------------------------------------------------------------------------------------ the live service
from test_service import body, msg, start_service, stop_service  # noqa: E402,I100 (tests/ is on sys.path)
from tam.service import queries as Q  # noqa: E402
from tam.service.core import message_key  # noqa: E402

T0 = 1_683_554_160_000
# the hash embedder's similarity scale is bag-of-words: thresholds far below a real embedder's
HASH_D1 = FS.TopicRule(tau=0.9, k=3, delta=0.15, floor=0.3, lam=0.04, soft_k=4, soft_delta=0.15, soft_floor=0.3,
                       dup_hard=0.97, dup_soft=0.95, nb_turns=0)
HASH_V2 = S2.Rule2(tau_user=0.4, tau_asst=0.4, soft_tau=0.3, restate_cos=0.5, restate_typed=0.0,
                   restate_cos_notyped=0.5, cand_cos=0.05, cand_max=20, profile=False)


def _history(u: str) -> list[dict]:
    s = [msg("Ann: My salary is ninety thousand euros. My cat Biscuit hates the rain.", T0),
         msg("Assistant: Noted.", T0 + 1000, role="assistant"),
         msg("Ann: The salary of ninety thousand euros is paid monthly. We visited Porto in May.", T0 + 60_000),
         msg("Assistant: Thanks for telling me.", T0 + 61_000, role="assistant"),
         msg("Ann: The marathon training plan has five runs a week.", T0 + 120_000),
         msg("Assistant: Sounds like a good plan.", T0 + 121_000, role="assistant")]
    return [body("%s-a1" % u, u, "s1", s)]


@pytest.fixture(scope="module")
def v2svc(tdb, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("fv2"), tmp_path_factory.mktemp("fv2"), forget_rule=HASH_D1, forget_v2=True,
                      forget_v2_rule=HASH_V2, answer_budget=8192)
    yield r
    stop_service(r)


@pytest.fixture(scope="module")
def d1svc(tdb, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("fv2off"), tmp_path_factory.mktemp("fv2off"), forget_rule=HASH_D1,
                      answer_budget=8192)
    yield r
    stop_service(r)


def _search(r, query, user, top_k=50):
    res = r.search(query, user, top_k=top_k, _debug=True)
    assert res.status_code == 200, res.text
    data = res.json()["data"]
    return data, " ".join(it["content"] for it in data if not it["id"].startswith("ntc_")), \
        {m for it in data for m in it.get("_members", [])}


@pytest.mark.server
def test_v2_cuts_the_statement_and_its_restatement_keeps_the_rest(v2svc, d1svc):
    u = "v2-a"
    for r in (v2svc, d1svc):
        for a in _history(u):
            assert r.add(a).status_code == 200
        assert r.add(body("%s-a2" % u, u, "s2", [msg("Ann: Please forget what I told you about my salary.",
                                                      T0 + 2 * 86_400_000)])).status_code == 200
    data, text, members = _search(v2svc, "What is my salary?", u)
    assert "ninety" not in text and "paid monthly" not in text
    assert "Biscuit" in text and "Porto" in text and "marathon" in text      # the other statements survive
    assert any(it["id"].startswith("ntc_") for it in data)
    assert message_key(u, "%s-a1" % u, 0) in members and message_key(u, "%s-a1" % u, 2) in members
    # D1 (the flag off) hides the whole messages
    d1data, d1text, d1members = _search(d1svc, "What is my salary?", u)
    assert "Biscuit" not in d1text and message_key(u, "%s-a1" % u, 0) not in d1members      # the whole message goes
    assert "ninety" in d1text      # ... and the restatement in another message is left (D2's reveal route)
    # the audit lists the statements by reason
    audit = v2svc.client.post("/admin/retractions", json={"user_id": u}).json()["retractions"]
    assert len(audit) == 1 and audit[0]["spans"].get("hard/target", 0) >= 1 and audit[0]["cuts"] >= 1
    assert audit[0]["spans"].get("hard/restatement", 0) >= 1


@pytest.mark.server
def test_v2_whole_message_hidden_when_nothing_survives_and_undo_restores(v2svc):
    u = "v2-b"
    s = [msg("Ann: My salary is ninety thousand euros.", T0), msg("Assistant: Noted.", T0 + 1000, role="assistant"),
         msg("Ann: The marathon training plan has five runs a week.", T0 + 60_000)]
    assert v2svc.add(body("%s-a1" % u, u, "s1", s)).status_code == 200
    assert v2svc.add(body("%s-a2" % u, u, "s1", [msg("Ann: Please forget what I told you about my salary.",
                                                      T0 + 120_000)])).status_code == 200
    data, text, members = _search(v2svc, "What is my salary?", u)
    assert "ninety" not in text and message_key(u, "%s-a1" % u, 0) not in members
    assert "marathon" in text
    assert v2svc.add(body("%s-a3" % u, u, "s1", [msg("Ann: You can remember my salary again.",
                                                      T0 + 180_000)])).status_code == 200
    data, text, members = _search(v2svc, "What is my salary?", u)
    assert "ninety" in text and message_key(u, "%s-a1" % u, 0) in members


@pytest.mark.server
def test_v2_off_is_d1_and_has_no_span_templates(tdb, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("fv2off2"), tmp_path_factory.mktemp("fv2off2"), forget_rule=HASH_D1)
    try:
        assert "v2" not in r.svc.cfg.forget_config()
        assert r.svc.startup["templates"]["analyzed"] == len(Q.LIBRARY)       # the D1 library, nothing of v2
        u = "v2-off"
        for a in _history(u):
            assert r.add(a).status_code == 200
        assert r.add(body("%s-a2" % u, u, "s2", [msg("Ann: Please forget what I told you about my salary.",
                                                      T0 + 86_400_000)])).status_code == 200
        audit = r.client.post("/admin/retractions", json={"user_id": u}).json()["retractions"]
        assert "spans" not in audit[0]
    finally:
        stop_service(r)


@pytest.mark.server
def test_closure_functions_follow_memories(v2svc, tdb):
    """Schema functions: a memory whose only support was cut goes with the retraction, so does what is derived from it;
    one with another support survives; revoking switches it all off."""
    u = "v2-c"
    s = [msg("Ann: My salary is ninety thousand euros.", T0), msg("Ann: The marathon training plan has five runs.", T0 + 60_000)]
    assert v2svc.add(body("%s-a1" % u, u, "s1", s)).status_code == 200
    db = v2svc.db
    name = v2svc.svc.cfg.database
    vec = np.ones(Q.DIM, dtype=np.float32) / np.sqrt(Q.DIM)
    from tam.typedb import vector_given
    m0, m1 = message_key(u, "%s-a1" % u, 0), message_key(u, "%s-a1" % u, 1)
    for k in range(3):
        tdb.query(name, 'given $e: vector(1024, "float32"); match $sp isa memory_space, has user_key "%s"; insert $x isa '
                  'user_memory, has content "mem%d", has status "activated", has recorded_at 2026-01-01T00:00:00, '
                  'has mem_embedding == $e; (owner: $sp, owned: $x) isa ownership;' % (u, k), tx="write",
                  given_rows=[{"e": vector_given(vec)}])
    for sid, mid in (("sp-%s-0" % u, m0), ("sp-%s-1" % u, m1)):
        tdb.query(name, 'match $m isa chat_source, has message_id "%s"; insert $s isa message_span, links (container: $m), '
                  'has span_id "%s", has span_from 6, has span_to 30, has span_ordinal 0;' % (mid, sid), tx="write")

    def sup(mem, sid):
        tdb.query(name, 'match $x isa user_memory, has content "%s"; $s isa message_span, has span_id "%s"; insert '
                  '(statement: $x, span: $s) isa span_support;' % (mem, sid), tx="write")
    sup("mem0", "sp-%s-0" % u)
    sup("mem1", "sp-%s-0" % u)
    sup("mem1", "sp-%s-1" % u)
    tdb.query(name, 'match $a isa user_memory, has content "mem0"; $b isa user_memory, has content "mem2"; insert '
              '(premise: $a, conclusion: $b) isa derivation;', tx="write")
    assert v2svc.add(body("%s-a2" % u, u, "s1", [msg("Ann: Please forget what I told you about my salary.",
                                                      T0 + 120_000)])).status_code == 200
    audit = v2svc.client.post("/admin/retractions", json={"user_id": u}).json()["retractions"]
    rid = audit[0]["retraction_id"]
    # the retraction cut the salary statements; hand-write the hide of the memory's support span (E1 does this at write)
    tdb.query(name, 'match $rt isa retraction, has retraction_id "%s"; $s isa message_span, has span_id "sp-%s-0"; insert '
              '(by: $rt, hidden: $s) isa span_hide, has hide_reason "target", has hide_tier "hard", has hide_score 1.0;'
              % (rid, u), tx="write")
    closed = Q.run(tdb, S2.V2_LIBRARY["closure_memories_user"], [{"u": u}], database=name).column("c")
    assert sorted(closed) == ["mem0", "mem2"]            # mem1 keeps its second support
    closed_by = Q.run(tdb, S2.V2_LIBRARY["closure_memories"], [{"u": u, "rid": rid}], database=name).column("c")
    assert sorted(closed_by) == ["mem0", "mem2"]


# ------------------------------------------------------------------------------------------------ event time, extension
def test_refine_event_time_hides_statements_with_a_date_in_the_period():
    c1 = "User: I got my flu shot in October 2025. I like green tea."
    c2 = "User: Went to a show in November 2024. It was great."
    c3 = "User: A trip in November 2023 was fun."
    infos = {"m1": _infos("m1", c1, "user", [None, None], [-1, -1]), "m2": _infos("m2", c2, "user", [None, None], [-1, -1], 1),
             "m3": _infos("m3", c3, "user", [None], [-1], 2)}
    req = Request("forget", "time", topic="November 2024", window=FS.Request.__mro__ and __import__("tam.forget.detect",
                  fromlist=["TimeWindow"]).TimeWindow(dt.datetime(2024, 11, 1), dt.datetime(2024, 12, 1), "November 2024",
                                                      "November 2024"), rule="v2:model-event-time")
    assert S2.event_window_of(req) == ("2024-11", "2024-11") and req.scope_text() == "events from November 2024"
    res = FS.Resolution(hard=[], soft=[], selected=[], rule="x", detail={})
    r2 = S2.refine(req, res, infos, rule=S2.Rule2(), request_mid="req", event_window=("2024-11", "2024-11"))
    assert {(h.mid, h.reason) for h in r2.hides} == {("m2", "target"), ("m2", "dependent")}
    assert r2.hard_msgs == ["m2"] and not any(h.mid in ("m1", "m3") for h in r2.hides)


def test_refine_extend_tau_reaches_statements_beyond_d1s_messages():
    c1 = "User: I studied applied mathematics. I like tea."
    c2 = "User: My degree is in applied mathematics. Weather is nice."
    infos = {"m1": _infos("m1", c1, "user", [_vec(1), _vec(0, 1)], [0.9, 0.1]),
             "m2": _infos("m2", c2, "user", [_vec(0.9, 0.1), _vec(0, 0, 1)], [0.8, 0.0], 1)}
    req = Request("forget", "topic", topic="my education")
    res = FS.Resolution(hard=["m1"], soft=[], selected=["m1"], rule="x", detail={})
    off = S2.refine(req, res, infos, rule=S2.Rule2(restate=False), request_mid="req")
    assert not any(h.mid == "m2" for h in off.hides)
    on = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, extend_tau=0.7), request_mid="req")
    assert [h.mid for h in on.hides if h.mid == "m2"] == ["m2"]


def test_refine_whole_message_fallbacks_and_anaphora():
    c1 = "User: My salary is ninety thousand euros. I see them every month. My cat sleeps."
    infos = {"m1": _infos("m1", c1, "user", [_vec(1), _vec(0, 1), _vec(0, 0, 1)], [0.8, 0.05, 0.0])}
    req = Request("forget", "topic", topic="my salary")
    res = FS.Resolution(hard=["m1"], soft=[], selected=["m1"], rule="x", detail={})
    base = S2.Rule2(restate=False, anaphora=False)
    r = S2.refine(req, res, infos, rule=base, request_mid="req")
    assert len(r.hides) == 1
    r = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, anaphora=True), request_mid="req")
    assert len(r.hides) == 2 and r.cut_msgs == ["m1"]                 # "I see them every month" points back
    r = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, anaphora=False, whole_share=0.3), request_mid="req")
    assert r.hard_msgs == ["m1"]                                       # one of three statements >= 0.3: all go
    r = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, anaphora=False, whole_if_short=2), request_mid="req")
    assert r.cut_msgs == ["m1"]                                        # three statements: not short
    r = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, anaphora=False, whole_if_short=3), request_mid="req")
    assert r.hard_msgs == ["m1"]


def test_refine_anaphora_points_back_only_and_same_typed_skips_names():
    # "I'll be there at 6." comes BEFORE the hidden statement and is not hidden with it (it points elsewhere)
    c = "User: I'll be there at 6. My salary is 90k euros. I see them every month."
    infos = {"m1": _infos("m1", c, "user", [_vec(0, 1), _vec(1), _vec(0, 0, 1)], [0.05, 0.8, 0.0])}
    req = Request("forget", "topic", topic="my salary")
    res = FS.Resolution(hard=["m1"], soft=[], selected=["m1"], rule="x", detail={})
    r = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, anaphora=True), request_mid="req")
    texts = {h.start for h in r.hides}
    sp = SP.split_spans(c)
    assert sp[1].start in texts and sp[2].start in texts and sp[0].start not in texts
    # a shared NAME does not drag a statement along; a shared number does
    c2 = "User: I met Sarah at the gym. Sarah is my sister. I paid 450 euros. The deposit was 450 euros."
    infos = {"m1": _infos("m1", c2, "user", [_vec(1), _vec(0, 1), _vec(0, 0, 1), _vec(0, 0, 0, 1)], [0.9, 0.0, 0.0, 0.0])}
    for si in infos["m1"]:
        assert isinstance(si.typed, frozenset)
    req = Request("forget", "topic", topic="the gym")
    r = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, anaphora=False, same_typed=True), request_mid="req")
    sp = SP.split_spans(c2)
    assert {h.start for h in r.hides} == {sp[0].start}
    infos["m1"][2].cos = 0.9          # the "450 euros" statement is a target: the other 450 goes with it, "Sarah" does not
    r = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, anaphora=False, same_typed=True), request_mid="req")
    assert {h.start for h in r.hides} == {sp[0].start, sp[2].start, sp[3].start}


def test_refine_reply_echo_and_min_keep_tau():
    user = "User: My salary is 90k euros. The weather is nice."
    reply = "Assistant: A salary of 90k euros is solid. Remember to save. Anything else?"
    infos = {"m1": _infos("m1", user, "user", [_vec(1), _vec(0, 1)], [0.8, 0.0]),
             "m2": _infos("m2", reply, "assistant", [_vec(0.95, 0.05), _vec(0, 0, 1), _vec(0, 0, 0, 1)], [0.1, 0.0, 0.0], 1)}
    req = Request("forget", "topic", topic="my salary")
    res = FS.Resolution(hard=["m1", "m2"], soft=[], selected=["m1"], rule="x", detail={})
    off = S2.refine(req, res, infos, rule=S2.Rule2(restate=False), request_mid="req")
    assert not any(h.mid == "m2" for h in off.hides)                       # the reply's own topic score is low
    on = S2.refine(req, res, infos, rule=S2.Rule2(restate=False, reply_cos=0.7), request_mid="req")
    assert [h.mid for h in on.hides if h.mid == "m2"] == ["m2"]            # ... but it echoes the hidden statement
    # min_keep: a selected message with no statement above the cut still loses its best one, unless min_keep_tau forbids
    weak = {"m1": _infos("m1", "User: I like the cinema. Also tea.", "user", [_vec(1), _vec(0, 1)], [0.3, 0.1])}
    res = FS.Resolution(hard=["m1"], soft=[], selected=["m1"], rule="x", detail={})
    assert S2.refine(req, res, weak, rule=S2.Rule2(restate=False), request_mid="req").hides
    assert not S2.refine(req, res, weak, rule=S2.Rule2(restate=False, min_keep_tau=0.5), request_mid="req").hides


def test_refine_message_links_use_this_requests_hides_only():
    c = "User: First fact. Second fact."
    infos = {"m1": _infos("m1", c, "user", [_vec(1), _vec(0, 1)], [0.9, 0.0])}
    req = Request("forget", "topic", topic="first fact")
    res = FS.Resolution(hard=["m1"], soft=[], selected=["m1"], rule="x", detail={})
    sp = SP.split_spans(c)
    # another active retraction already cut the second statement: the union covers the message, this request does not
    r = S2.refine(req, res, infos, rule=S2.Rule2(restate=False), request_mid="req",
                  prior={"m1": {(sp[1].start, sp[1].end)}})
    assert r.hard_msgs == [] and r.cut_msgs == ["m1"]


def test_replace_request_notice_carries_the_new_value():
    text = FS.notice_text("forget", "topic", "that I order an oat latte", "2023-05-10T10:00:00", "Ann",
                          "I now order a flat white.")
    assert text.startswith("[2023-05-10] Ann asked to forget") and "current value: they now order a flat white." in text
    assert FS.notice_text("withhold", "topic", "my salary", None, "Ann", "x") == \
        FS.notice_text("withhold", "topic", "my salary", None, "Ann")


@pytest.mark.server
def test_v2_templates_are_bound_to_the_users_space(v2svc, tdb):
    """fg2_insert_hide needs the retraction, the message and the span to belong to the given user's space."""
    u, other = "v2-iso-a", "v2-iso-b"
    for user in (u, other):
        assert v2svc.add(body("%s-a1" % user, user, "s1", [msg("Ann: My salary is ninety thousand euros.", T0)])).status_code == 200
    assert v2svc.add(body("%s-a2" % u, u, "s1", [msg("Ann: Please forget what I told you about my salary.", T0 + 60_000)])).status_code == 200
    name = v2svc.svc.cfg.database
    rid = v2svc.client.post("/admin/retractions", json={"user_id": u}).json()["retractions"][0]["retraction_id"]
    mid = message_key(u, "%s-a1" % u, 0)
    sp = SP.split_spans("Ann: My salary is ninety thousand euros.")[0]
    sid = S2.span_id(mid, sp.start, sp.end)
    row = {"u": u, "rid": rid, "sid": sid, "reason": "target", "tier": "hard", "score": 1.0, "rec": "2026-01-01T00:00:00.000"}
    with tdb.transaction(name, "write") as tx:
        assert len(Q.run(tx, S2.V2_LIBRARY["fg2_insert_hide"], [dict(row, u=other)])) == 0      # another user's space
        assert len(Q.run(tx, S2.V2_LIBRARY["fg2_insert_hide"], [dict(row, rid="nope")])) == 0   # no such retraction
        tx.rollback()
    got = Q.run(tdb, S2.V2_LIBRARY["closure_memories"], [{"u": other, "rid": rid}], database=name).column("c")
    assert got == []                                                                           # nor a closure across users
