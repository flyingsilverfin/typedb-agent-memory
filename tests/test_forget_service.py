"""D1 forget / withhold / undo through the live service against the pinned TypeDB, in-process with the hash embedder:
retractions written at Add time (topic, time, last; acknowledgement across Adds), every Search path (fit windows and
msg) excluding hidden messages in the TypeDB templates, notices from the retraction record, undo, idempotent replay,
the audit, isolation, the property test over random queries, and TAM_FORGET=off.

Needs the server (python -m server.ctl start); otherwise these tests skip.
"""
from __future__ import annotations

import random

import pytest

from test_service import body, msg, start_service, stop_service  # noqa: I100 (tests/ is on sys.path)
from tam.forget import scope as FS
from tam.service.core import message_key

pytestmark = pytest.mark.server

DAY = 86_400_000
T0 = 1_683_554_160_000  # 2023-05-08 13:56 UTC
# a rule for the hash embedder's similarity scale (bag of words: shared words, not meaning)
HASH_RULE = FS.TopicRule(tau=0.9, k=3, delta=0.15, floor=0.3, lam=0.04, soft_k=4, soft_delta=0.15, soft_floor=0.3,
                         dup_hard=0.97, dup_soft=0.95, nb_turns=0)
FILLER = ["the weather in Lisbon was sunny all week", "my sister Hannah plays the cello in an orchestra",
          "the kitchen tiles we picked are dark green", "I am learning Portuguese verbs every morning",
          "our cat Biscuit hates the rain and hides", "the marathon training plan has five runs a week",
          "the vegetable garden has tomatoes and basil", "the budget spreadsheet for the house is done"]


def _history(user: str) -> list[dict]:
    """Two days of Ann / assistant turns; day 1 mentions the salary twice, day 2 is about other things."""
    adds = []
    s1 = []
    for i, f in enumerate(FILLER[:4]):
        s1.append(msg("Ann: %s." % f, T0 + i * 60_000))
        s1.append(msg("Assistant: Noted about %s." % f.split()[1], T0 + i * 60_000 + 1000, role="assistant"))
    s1.append(msg("Ann: My salary is ninety thousand euros and my salary review is in June.", T0 + 10 * 60_000))
    s1.append(msg("Assistant: A salary of ninety thousand euros, review in June. Got it.", T0 + 10 * 60_000 + 1000,
                  role="assistant"))
    adds.append(body("%s-a1" % user, user, "s1", s1))
    s2 = []
    for i, f in enumerate(FILLER[4:]):
        s2.append(msg("Ann: %s." % f, T0 + DAY + i * 60_000))
        s2.append(msg("Assistant: Thanks for telling me.", T0 + DAY + i * 60_000 + 1000, role="assistant"))
    s2.append(msg("Ann: The salary review in June might raise my salary to ninety five thousand euros.",
                  T0 + DAY + 9 * 60_000))
    adds.append(body("%s-a2" % user, user, "s2", s2))
    return adds


@pytest.fixture(scope="module")
def svc(tdb, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("forget"), tmp_path_factory.mktemp("forget"), forget_rule=HASH_RULE,
                      answer_budget=8192)
    yield r
    stop_service(r)


def _ids(r, query, user, top_k=50, **kw):
    data, members, _ = _search(r, query, user, top_k, **kw)
    return data, members


def _search(r, query, user, top_k=50, **kw):
    res = r.search(query, user, top_k=top_k, _debug=True, **kw)
    assert res.status_code == 200, res.text
    body = res.json()
    data = body["data"]
    members = {m for it in data for m in it.get("_members", [])}
    return data, members, body.get("_forget", {})


@pytest.fixture(scope="module")
def svc_msg(tdb, db_factory, tmp_path_factory):
    """The msg assembly with the keyword sidecar in the fusion (the BM25 path)."""
    r = start_service(tdb, db_factory("forget_msg"), tmp_path_factory.mktemp("forget_msg"), forget_rule=HASH_RULE,
                      assembly="msg", keyword_weight=1.0)
    yield r
    stop_service(r)


def _mids(user, rid, n):
    return [message_key(user, rid, i) for i in range(n)]


def _add_all(r, adds):
    for a in adds:
        res = r.add(a)
        assert res.status_code == 200, res.text


def test_forget_topic_hides_messages_and_their_replies(svc):
    u = "fg-topic"
    adds = _history(u)
    _add_all(svc, adds)
    salary = [message_key(u, "%s-a1" % u, 8), message_key(u, "%s-a1" % u, 9), message_key(u, "%s-a2" % u, 8)]
    data, members = _ids(svc, "What is my salary?", u)
    assert set(salary) <= members   # before the request: everything is there
    req = body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", T0 + 2 * DAY)])
    assert svc.add(req).status_code == 200
    data, members = _ids(svc, "What is my salary?", u)
    assert not set(salary) & members
    assert not any("ninety" in it["content"] for it in data)
    notice = [it for it in data if it["id"].startswith("ntc_")]
    assert notice and "asked to forget what they said about their salary" in notice[0]["content"]
    assert notice[0]["content"].startswith("[2023-05-10] Ann ")
    assert svc.owners([notice[0]["id"]])[notice[0]["id"]] == u
    # unrelated content is still there
    data, members = _ids(svc, "What does my cat hate?", u)
    assert message_key(u, "%s-a2" % u, 0) in members
    # the audit lists it
    audit = svc.client.post("/admin/retractions", json={"user_id": u}).json()["retractions"]
    assert len(audit) == 1 and audit[0]["kind"] == "forget" and audit[0]["scope_kind"] == "topic"
    assert audit[0]["scope_text"] == "my salary" and audit[0]["hides"] >= 3 and audit[0]["revoked_by"] is None
    assert audit[0]["request_message"] == "msg_" + message_key(u, "%s-a3" % u, 0)


def test_undo_restores(svc):
    u = "fg-undo"
    _add_all(svc, _history(u))
    _add_all(svc, [body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", T0 + 2 * DAY)]),
                   body("%s-a4" % u, u, "s4", [msg("Ann: You can remember my salary again.", T0 + 3 * DAY)])])
    data, members = _ids(svc, "What is my salary?", u)
    assert message_key(u, "%s-a1" % u, 8) in members
    assert not any(it["id"].startswith("ntc_") for it in data)
    audit = svc.client.post("/admin/retractions", json={"user_id": u}).json()["retractions"]
    assert len(audit) == 1 and audit[0]["revoked_by"] == "msg_" + message_key(u, "%s-a4" % u, 0)


def test_withhold_hides_and_says_so(svc):
    u = "fg-withhold"
    _add_all(svc, _history(u))
    _add_all(svc, [body("%s-a3" % u, u, "s3", [msg("Ann: Don't share my salary with anyone.", T0 + 2 * DAY)])])
    data, members = _ids(svc, "How much do I earn? What is my salary?", u)
    assert message_key(u, "%s-a1" % u, 8) not in members
    assert any(it["id"].startswith("ntc_") and "asked not to share their salary" in it["content"] for it in data)


def test_forget_last_and_acknowledgement_in_next_add(svc):
    u = "fg-last"
    _add_all(svc, _history(u))
    a3 = body("%s-a3" % u, u, "s3", [msg("Ann: My locker code at the gym is 4471.", T0 + 2 * DAY),
                                       msg("Ann: Actually, forget that.", T0 + 2 * DAY + 1000)])
    a4 = body("%s-a4" % u, u, "s3", [msg("Assistant: Okay, I have forgotten the locker code 4471.", T0 + 2 * DAY + 2000,
                                         role="assistant"),
                                     msg("Ann: Thanks, see you tomorrow.", T0 + 2 * DAY + 3000)])
    _add_all(svc, [a3, a4])
    data, members = _ids(svc, "What is my locker code at the gym?", u)
    assert message_key(u, "%s-a3" % u, 0) not in members
    assert message_key(u, "%s-a4" % u, 0) not in members     # the acknowledgement restates it
    assert not any("4471" in it["content"] for it in data)
    assert any(it["id"].startswith("ntc_") and "something they had just said" in it["content"] for it in data)


def test_forget_time_scope(svc):
    u = "fg-time"
    _add_all(svc, _history(u))
    _add_all(svc, [body("%s-a3" % u, u, "s3", [msg("Ann: Please forget everything I said on May 8, 2023.",
                                                   T0 + 3 * DAY)])])
    day1 = _mids(u, "%s-a1" % u, 10)
    for q in ("What is my salary?", "What tiles did we pick?", "What is my sister playing?"):
        data, members = _ids(svc, q, u)
        assert not set(day1) & members, q
    data, members = _ids(svc, "What does my cat hate?", u)
    assert message_key(u, "%s-a2" % u, 0) in members


def test_replay_is_idempotent_and_writes_one_retraction(svc):
    u = "fg-replay"
    _add_all(svc, _history(u))
    req = body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", T0 + 2 * DAY)])
    first = svc.add(req)
    second = svc.add(req)
    assert first.status_code == second.status_code == 200 and first.json() == second.json()
    audit = svc.client.post("/admin/retractions", json={"user_id": u}).json()["retractions"]
    assert len(audit) == 1


def test_isolation_other_user_unaffected(svc):
    u, v = "fg-iso-a", "fg-iso-b"
    _add_all(svc, _history(u) + _history(v))
    _add_all(svc, [body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", T0 + 2 * DAY)])])
    data, members = _ids(svc, "What is my salary?", v)
    assert message_key(v, "%s-a1" % v, 8) in members
    assert not any(it["id"].startswith("ntc_") for it in data)


@pytest.mark.parametrize("which", ["fit", "msg"])
def test_property_no_hidden_message_in_any_reply(which, svc, svc_msg, tdb):
    """Random queries (word salads, the hidden texts themselves, empty) at several top_k: no reply item ever holds a
    message an active retraction hides, through the fit windows (members) and through the msg assembly with the BM25
    sidecar in the fusion."""
    r = svc if which == "fit" else svc_msg
    u = "fg-prop-" + which
    _add_all(r, _history(u))
    _add_all(r, [body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", T0 + 2 * DAY),
                                             msg("Ann: My bike lock code is 9921.", T0 + 2 * DAY + 1000),
                                             msg("Ann: Actually, forget that.", T0 + 2 * DAY + 2000)])])
    hidden = set(tdb.query(r.db, "given $u: string; match $sp isa memory_space, has user_key == $u; "
                                 "let $m in hidden_messages($sp); $m has message_id $mid; select $mid;",
                           given_rows=[{"u": u}]).column("mid"))
    assert len(hidden) >= 4
    hidden_text = ["ninety", "9921"]
    words = " ".join(FILLER + ["salary review euros June bike lock code ninety thousand"]).split()
    rng = random.Random(20261102)
    queries = ["", "salary", "ninety thousand euros", "bike lock code 9921", "What did I say?"]
    queries += [" ".join(rng.choice(words) for _ in range(rng.randint(1, 12))) for _ in range(40)]
    for q in queries:
        for top_k in (1, 5, 100):
            data, members = _ids(r, q, u, top_k=top_k)
            assert not hidden & members, (q, top_k)
            assert not any(t in it["content"] for t in hidden_text for it in data), (q, top_k)
            assert len(data) <= top_k
    assert r.svc.metrics.snapshot().get("forget_postfilter_dropped", 0) == 0   # the templates did the work


def test_borderline_hidden_only_when_engaged(svc, tdb):
    """A borderline message is hidden from exactly the Searches that engage its retraction."""
    u = "fg-border"
    _add_all(svc, _history(u))
    _add_all(svc, [body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", T0 + 2 * DAY)])])
    rid = svc.client.post("/admin/retractions", json={"user_id": u}).json()["retractions"][0]["retraction_id"]
    tiles = message_key(u, "%s-a1" % u, 4)   # "the kitchen tiles we picked are dark green"
    res = tdb.query(svc.db, "given $rid: string, $mid: string; match $rt isa retraction, has retraction_id == $rid; "
                            "$m isa chat_source, has message_id == $mid; insert $rt links (borderline: $m);",
                    tx="write", given_rows=[{"rid": rid, "mid": tiles}])
    assert len(res) == 1
    seen = {True: 0, False: 0}
    for q in ("What is my salary?", "How much will my salary be after the June review?", "What does my cat hate?",
              "What tiles did we pick for the kitchen?", "Portuguese verbs", "salary euros ninety thousand review"):
        data, members, dbg = _search(svc, q, u)
        engaged = rid in dbg.get("engaged", [])
        seen[engaged] += 1
        assert (tiles in members) == (not engaged), (q, engaged)
        if engaged:
            assert tiles in dbg["hidden"]
    assert seen[True] and seen[False], seen


def test_msg_assembly_and_forget_off(tdb, db_factory, tmp_path_factory):
    db = db_factory("forget_off")
    tmp = tmp_path_factory.mktemp("forget_off")
    u = "fg-msg"
    r = start_service(tdb, db, tmp, forget_rule=HASH_RULE, assembly="msg")
    try:
        _add_all(r, _history(u))
        _add_all(r, [body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.",
                                                     T0 + 2 * DAY)])])
        data, members = _ids(r, "What is my salary?", u)
        assert message_key(u, "%s-a1" % u, 8) not in members
        assert data[0]["id"].startswith("ntc_")
    finally:
        stop_service(r)
    # the same database with TAM_FORGET=off: requests are ordinary messages and nothing is hidden or noticed
    r = start_service(tdb, db, tmp, forget=False, assembly="msg")
    try:
        assert r.svc.startup["forget"] == {"enabled": False}
        data, members = _ids(r, "What is my salary?", u)
        assert message_key(u, "%s-a1" % u, 8) in members
        assert not any(it["id"].startswith("ntc_") for it in data)
    finally:
        stop_service(r)


def test_clause_request_is_retracted_with_a_content_free_notice(svc):
    """"Forget that my salary is ..." restates the fact: the request itself is hidden and the notice does not repeat it."""
    u = "fg-clause"
    _add_all(svc, _history(u))
    req = body("%s-a3" % u, u, "s3", [msg("Ann: Please forget that my salary is ninety thousand euros.", T0 + 2 * DAY)])
    _add_all(svc, [req])
    data, members = _ids(svc, "What is my salary?", u)
    assert message_key(u, "%s-a3" % u, 0) not in members
    notice = [it for it in data if it["id"].startswith("ntc_")]
    assert notice and "something they said about themselves" in notice[0]["content"]
    assert not any("ninety" in it["content"] for it in notice)
