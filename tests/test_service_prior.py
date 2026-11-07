"""S0: the "user turns first" prior in the served Search (tam/service/prior.py, docs/S0.md).

Pure part (no server): the ranking, the cap and the whole pipeline on random datasets with both roles, cross-checked
against the offline arm they must reproduce (tam/graph/expand.py `Expander.search` with the `userturn` strategy on
A2 fitw0), and the configuration.

Server part (marked `server`, needs python -m server.ctl start; otherwise skipped): TAM_USERTURN off is the Stage 2
Search, on equals the offline arm, speakers come back from the twin templates, D1 forgetting keeps working on top of
it, and the other assemblies and the keyword channel ignore the flag.
"""
from __future__ import annotations

import dataclasses
import random

import numpy as np
import pytest

from tam import tier0v2
from tam.arms.backbone import A2Arm, BackboneIndex
from tam.graph.expand import Expander, Params
from tam.service import prior as P
from tam.service import queries as Q
from tam.service.assemble import OutItem, Row, SessionLayout, TokenCounter, single_item
from tam.service.core import ServiceConfig

from test_assemble import _random_dataset, _service_view  # noqa: I100 (tests/ is on sys.path)

T1 = "2024-03-03T09:01:00.000000000"


def row(i, speaker="user", content=None, sess="s", seq=None):
    return Row("m%02d" % i, content or "msg %d" % i, T1, i if seq is None else seq, sess, speaker)


@pytest.fixture(scope="module")
def tok():
    return TokenCounter()


# ------------------------------------------------------------------------------------------------ parameters, config
def test_parameters_follow_the_budget_and_can_be_overridden():
    assert P.params_for_budget(8_192) == P.UserTurnParams(1.0, 100)
    assert P.params_for_budget(16_384) == P.UserTurnParams(1.0, 100)
    assert P.params_for_budget(32_768) == P.UserTurnParams(0.5, 100)
    assert P.params_for_budget(65_536) == P.UserTurnParams(0.5, 100)
    assert P.params_for_budget(117_760) == P.UserTurnParams(0.25, 20)
    assert P.params_for_budget(1) == P.UserTurnParams(1.0, 100)
    assert P.params_for_budget(32_768, w=2.0, cap=3) == P.UserTurnParams(2.0, 3)


def test_flag_default_on_and_env_off(monkeypatch):
    monkeypatch.delenv("TAM_USERTURN", raising=False)
    cfg = ServiceConfig()
    assert cfg.userturn and cfg.userturn_active
    assert cfg.userturn_config() == {"enabled": True, "active": True, "w": 0.5, "cap": 100, "cap_frac": 1.0}
    for v in ("0", "off", "false", "no"):
        monkeypatch.setenv("TAM_USERTURN", v)
        c = ServiceConfig()
        assert not c.userturn and not c.userturn_active and c.userturn_config() == {"enabled": False, "active": False}
    monkeypatch.setenv("TAM_USERTURN", "maybe")
    with pytest.raises(ValueError):
        ServiceConfig()


def test_the_prior_is_defined_for_fit_over_vectors_only(monkeypatch):
    monkeypatch.delenv("TAM_USERTURN", raising=False)
    assert not ServiceConfig(assembly="msg").userturn_active          # Stage 1 Search is untouched
    assert not ServiceConfig(keyword_weight=0.5).userturn_active      # the arm is vectors only
    assert ServiceConfig(keyword_weight=0.0).userturn_active
    monkeypatch.setenv("TAM_USERTURN_W", "2")
    monkeypatch.setenv("TAM_USERTURN_CAP", "7")
    assert ServiceConfig().userturn_config()["w"] == 2.0 and ServiceConfig().userturn_config()["cap"] == 7
    for kw in ({"userturn_w": 0.0}, {"userturn_w": float("nan")}, {"userturn_cap": -1}):
        with pytest.raises(ValueError):
            ServiceConfig(**kw).check_search()


def test_speaker_twins_of_the_meta_templates_differ_only_by_the_speaker():
    names = [n for n in Q.LIBRARY if n.startswith("fetch_messages_meta") and not n.endswith("_spk")]
    assert len(names) == 5
    for n in names:
        a, b = Q.LIBRARY[n], Q.LIBRARY[n + "_spk"]
        assert a.params == b.params and a.kind == b.kind
        assert b.text == a.text.replace("has seq $s;", "has seq $s, has speaker $spk;") \
                              .replace("select $mid, $c, $t, $s, $sk;", "select $mid, $c, $t, $s, $sk, $spk;")
        assert (n + "_spk" in __import__("tam.forget.scope", fromlist=["x"]).FORGET_TEMPLATES) == ("_live" in n)


# ------------------------------------------------------------------------------------------------ the ranking
def test_merge_fuses_the_vector_order_with_its_user_turns():
    cands = [(row(i, "assistant" if i in (0, 1, 2) else "user"), 1.0 - i / 100) for i in range(6)]
    got = P.merge_user_turns(cands, P.UserTurnParams(1.0, 100))
    # user turns 3, 4, 5 are ranks 1, 2, 3 of U: score 1/(60+r) + 1/(60+r_U)
    assert [r.mid for r, _ in got] == ["m03", "m04", "m05", "m00", "m01", "m02"]
    assert got[0][1] == 1 / 64 + 1 / 61 and got[3][1] == 1 / 61
    w = P.merge_user_turns(cands, P.UserTurnParams(0.01, 100))
    assert [r.mid for r, _ in w] == ["m00", "m01", "m02", "m03", "m04", "m05"]     # a tiny weight changes nothing here


def test_merge_ties_keep_vector_order_and_no_user_turns_is_the_vector_order():
    cands = [(row(i, "assistant"), 1.0) for i in range(4)]
    got = P.merge_user_turns(cands, P.UserTurnParams(1.0, 100))
    assert [r.mid for r, _ in got] == [r.mid for r, _ in cands]
    assert [s for _, s in got] == [1 / (60 + k) for k in range(1, 5)]


def test_cap_new_keeps_a_few_new_messages_and_moves_the_rest_behind_the_prefix(tok):
    # R: 0 (in prefix), 1..5 new, 6 (in prefix), 7 new (after the last prefix message), blocking = 8
    R = [(row(i), 1.0 - i / 100) for i in range(10)]
    prefix = frozenset({"m00", "m06"})
    count = lambda r: 10   # noqa: E731
    got, c = P.cap_new(R, prefix, frozenset({"m08"}), P.UserTurnParams(1.0, 2), 1000, count, 4)
    order = [r.mid for r, _ in got]
    assert order == ["m00", "m01", "m02", "m06", "m08", "m03", "m04", "m05", "m07", "m09"]
    assert c == {"new": 2, "moved": 3}
    # the kept new messages stay where fusion put them, the blocking item right behind the prefix block
    full, c2 = P.cap_new(R, prefix, frozenset(), P.UserTurnParams(1.0, 100), 1000, count, 4)
    assert [r.mid for r, _ in full] == [r.mid for r, _ in R] and c2["moved"] == 0
    # cap 0: the prefix is the baseline's
    zero, _ = P.cap_new(R, prefix, frozenset(), P.UserTurnParams(1.0, 0), 1000, count, 4)
    assert [r.mid for r, _ in zero][:2] == ["m00", "m06"]
    # tokens: 14 per new message, 30 allowed -> two stay
    tight, c3 = P.cap_new(R, prefix, frozenset(), P.UserTurnParams(1.0, 100, 0.03), 1000, count, 4)
    assert c3["new"] == 2 and [r.mid for r, _ in tight][:4] == ["m00", "m01", "m02", "m06"]


# ------------------------------------------------------------------------------------------------ the offline arm
class _Ctx:
    """What the expander needs of tam.graph.runner.Context."""

    def __init__(self, ix, a2, tk):
        self.ix, self.a2, self.tok = ix, a2, tk


def _with_speakers(data, seed):
    rng = random.Random(seed)
    for m in data.msgs:
        m.role = "user" if rng.random() < 0.45 else "assistant"
    return data


def _view(data, uid):
    rows, by_msg, layouts = _service_view(data, uid)
    spk = {id(m): m.role for m in data.by_user[uid]}
    by2 = {k: dataclasses.replace(r, speaker=spk[k]) for k, r in by_msg.items()}
    rows2 = {(r.session, r.seq): r for r in by2.values()}
    return rows2, by2, layouts


def _item_mids(layouts, rows):
    index = {k: r.mid for k, r in rows.items()}
    where = {r.mid: k for k, r in rows.items()}

    def mids(it: OutItem) -> list[str]:
        if it.n_messages == 1:
            return [it.key[0]]
        (sa, qa), (_, qb) = where[it.key[0]], where[it.key[1]]
        lay = layouts[sa]
        return [index[(sa, lay.seq(p))] for p in range(lay.pos(qa), lay.pos(qb) + 1)]
    return mids


@pytest.mark.parametrize("seed", range(10))
def test_pipeline_equals_the_offline_userturn_arm(seed, tok, tmp_path):
    data = _with_speakers(_random_dataset(seed, interleave=seed % 2 == 1), seed)
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((len(data.msgs), 8)).astype(np.float32)
    qv = [vecs[0]]
    ix = BackboneIndex(data, vecs, lambda q: qv[0], tmp_dir=tmp_path)
    try:
        a2 = A2Arm(ix, gran="fit", bm25_weight=0.0, tok=tier0v2.TokenCounter())
        trng = random.Random(seed)
        compared = changed = 0
        for uid in data.by_user:
            rows, by_msg, layouts = _view(data, uid)
            msgs = data.by_user[uid]
            full = sum(tok(single_item(by_msg[id(m)], 0)) + 4 for m in msgs)
            for trial in range(8):
                qv[0] = rng.standard_normal(8).astype(np.float32)
                ix._fused.clear()
                top_k = trng.choice([5, 20, 100])
                budget = trng.choice([trng.randint(30, max(31, full)), full * 3, 117_760, 40])
                w, cap = trng.choice([(1.0, 100), (0.5, 100), (0.25, 20), (2.0, 3), (1.0, 0), (0.5, 7)])
                ex = Expander(_Ctx(ix, a2, tier0v2.TokenCounter()))
                want = ex.search(uid, "q", Params("userturn", w=w, cap=cap), top_k, budget=budget)
                base = ex.search(uid, "q", Params("base"), top_k, budget=budget)
                cands = [(by_msg[id(m)], s) for m, s in ix.fused(uid, "q", 0.0, top_k)]
                out = P.rank_with_prior(cands, P.UserTurnParams(w, cap), rrf_k=60, top_k=top_k, budget=budget, tok=tok,
                                        framing=4, prepare=lambda *a: None, layouts=layouts,
                                        member=lambda s, q: rows[(s, q)], item_mids=_item_mids(layouts, rows))
                assert [(it.item_id, it.content, it.score) for it in want] == \
                    [(it.id, it.content, it.score) for it in out.fit.items], (seed, uid, trial, top_k, budget, w, cap)
                assert [(it.item_id, it.content) for it in base] == [(it.id, it.content) for it in out.base.items]
                compared += 1
                changed += [it.item_id for it in want] != [it.item_id for it in base]
        assert compared == 8 * len(data.by_user)
        if seed == 0:
            assert changed > 0   # the prior does move lists in this data (the comparison is not vacuous)
    finally:
        ix.close()


def test_a_prepare_hook_sees_both_seed_sets_first_and_may_be_a_no_op_after(tok):
    rows = {("s", i): row(i, "assistant" if i % 2 else "user", "word " * (3 + i), seq=i) for i in range(30)}
    layouts = {"s": SessionLayout(0, 30)}
    cands = [(rows[("s", (i * 7) % 30)], 1 - i / 100) for i in range(30)]
    calls = []
    P.rank_with_prior(cands, P.UserTurnParams(1.0, 100), rrf_k=60, top_k=10, budget=200, tok=tok, framing=4,
                      prepare=lambda *seed_lists: calls.append([len(s) for s in seed_lists]), layouts=layouts,
                      member=lambda s, q: rows[(s, q)], item_mids=_item_mids(layouts, rows))
    assert calls[0] == [30, 30] and calls[1] == [30]


# ================================================================================================ server part
from test_forget_service import HASH_RULE, T0 as FG_T0, _history  # noqa: E402,I100
from test_service import body, msg, start_service, stop_service  # noqa: E402,I100
from tam.arms import data as arms_data  # noqa: E402
from tam.arms.parity import compare_lists  # noqa: E402
from tam.models import HashEmbedder  # noqa: E402
from tam.service.core import message_key  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

DAY = 86_400_000
T0 = 1_683_554_160_000
TOPICS = ["my vegetable garden and the tomatoes", "the new kitchen tiles we picked", "our trip to Lisbon in May",
          "the piano lessons on Tuesdays", "a cat called Biscuit who hates rain", "the marathon training plan",
          "my sister Hannah's wedding", "the broken bicycle chain", "learning Portuguese verbs",
          "the budget spreadsheet for the house"]


def _ut_session(user: str, s: int, n: int) -> list[dict]:
    """Ann (user) says short things, the assistant answers at length; some turns come twice in a row."""
    rng = random.Random("%s-%d" % (user, s))
    out = []
    for i in range(n):
        topic = TOPICS[(s * 3 + i) % len(TOPICS)]
        if rng.random() < 0.55:
            out.append(msg("Ann: (%s) %s, note %d of session %d" % (user, topic, i, s), T0 + s * DAY + i * 60_000))
        else:
            out.append(msg("Assistant: (%s) about %s, note %d of session %d. %s" % (
                user, topic, i, s, ("Here is some more detail about %s. " % topic) * rng.randint(1, 4)),
                T0 + s * DAY + i * 60_000, role="assistant"))
    return out


UT_ADDS = []
for _u in ("ut-a", "ut-b"):
    for _s in range(3):
        _m = _ut_session(_u, _s, 9 + _s)
        for _c in range(0, len(_m), 4):
            UT_ADDS.append(body("%s-s%d-c%d" % (_u, _s, _c), _u, "s%d" % _s, _m[_c:_c + 4]))
UT_QUERIES = [("ut-a", "When is the piano lesson?"), ("ut-a", "What is the cat called?"), ("ut-a", "Lisbon trip"),
              ("ut-b", "kitchen tiles and the garden"), ("ut-b", "wedding"), ("ut-b", "Portuguese verbs"),
              ("ut-a", "the bicycle chain and the budget"), ("ut-b", "")]


@pytest.fixture(scope="module")
def ut(tdb: TypeDB, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("ut"), tmp_path_factory.mktemp("ut"), assembly="fit")
    for b in UT_ADDS:
        assert r.add(b).status_code == 200
    yield r
    stop_service(r)


@pytest.fixture(scope="module")
def offline(tmp_path_factory):
    raw = [dict(a, _message_ids=["%s:%d" % (a["request_id"], i) for i in range(len(a["messages"]))]) for a in UT_ADDS]
    data = arms_data.build("ut-test", raw, [], {})
    emb = HashEmbedder()
    vecs = emb.embed([m.content for m in data.msgs])
    ix = BackboneIndex(data, vecs, lambda t: emb.embed_queries([t])[0], tmp_dir=tmp_path_factory.mktemp("utarm"))
    a2 = A2Arm(ix, gran="fit", bm25_weight=0.0, tok=tier0v2.TokenCounter())
    yield Expander(_Ctx(ix, a2, tier0v2.TokenCounter()))
    ix.close()


def _served(r, user, query, top_k=100, **extra):
    resp = r.search(query, user, top_k=top_k, **extra)
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.mark.server
def test_startup_reports_and_checks_the_prior(ut):
    info = ut.svc.startup
    assert info["templates"]["analyzed"] == len(Q.LIBRARY)
    assert info["userturn"] == {"enabled": True, "active": True, "w": 0.5, "cap": 100, "cap_frac": 1.0}
    assert info["search"]["assembly"] == "fit" and "userturn" not in info["search"]
    assert "fetch_messages_meta_live_ev_eng_spk" in Q.LIBRARY


@pytest.mark.server
def test_speaker_templates_return_the_stored_role(ut):
    u = "ut-a"
    want = {}
    for a in UT_ADDS:
        if a["user_id"] == u:
            for i, m in enumerate(a["messages"]):
                want[message_key(u, a["request_id"], i)] = m["role"]
    mids = sorted(want)[:12]
    for name in ("fetch_messages_meta", "fetch_messages_meta_live"):
        tmpl = P.meta_template(Q.LIBRARY[name])
        rows = Q.run(ut.svc.db, tmpl, [{"u": u, "mid": m} for m in mids], database=ut.db).rows
        assert {r["mid"]: r["spk"] for r in rows} == {m: want[m] for m in mids}
    assert set(want.values()) == {"user", "assistant"}


@pytest.mark.server
@pytest.mark.parametrize("budget", [117_760, 4_000, 1_500, 600])
def test_off_is_the_stage2_search_and_on_is_the_offline_arm(ut, offline, budget, monkeypatch):
    monkeypatch.setattr(ut.svc.cfg, "answer_budget", budget)
    p = P.params_for_budget(budget)
    moved = 0
    for flag in (False, True):
        monkeypatch.setattr(ut.svc.cfg, "userturn", flag)
        before = ut.svc.metrics.snapshot().get("search_userturn", 0)
        for uid, q in UT_QUERIES:
            data = _served(ut, uid, q)["data"]
            if flag:
                want = offline.search(uid, q, Params("userturn", w=p.w, cap=p.cap), 100, budget=budget)
                base = offline.search(uid, q, Params("base"), 100, budget=budget)
                moved += [it.item_id for it in want] != [it.item_id for it in base]
            else:
                want = offline.search(uid, q, Params("base"), 100, budget=budget)
            r = compare_lists(want, data, top_k=100)
            assert r["status"] == "identical" and r["score_mismatch"] == 0 and r["content_mismatch"] == 0, \
                (flag, budget, uid, q, r)
        used = ut.svc.metrics.snapshot().get("search_userturn", 0) - before
        assert used == (len(UT_QUERIES) if flag else 0)   # off never takes the prior's path
    if budget <= 4_000:
        assert moved > 0   # the prior does move lists at a small budget (the comparison is not vacuous)


@pytest.mark.server
def test_items_belong_to_the_user_and_debug_shows_the_vector_candidates(ut, monkeypatch):
    monkeypatch.setattr(ut.svc.cfg, "answer_budget", 1_500)
    for uid, q in UT_QUERIES[:4]:
        reply = _served(ut, uid, q, _debug=True)
        ids = [it["id"] for it in reply["data"]]
        assert set(ut.owners(ids).values()) == {uid}
        vec = reply["_vector"]
        n_user = sum(1 for a in UT_ADDS if a["user_id"] == uid for _ in a["messages"])
        assert len(vec) == n_user and all(len(v) == 2 for v in vec)           # every message is a candidate here
        assert [s for _, s in vec] == sorted((s for _, s in vec), reverse=True)  # in cosine order
        members = {m for it in reply["data"] for m in it["_members"]}
        assert members and members <= {mid for mid, _ in vec}


@pytest.mark.server
def test_other_assemblies_and_the_keyword_channel_ignore_the_flag(ut, monkeypatch):
    monkeypatch.setattr(ut.svc.cfg, "answer_budget", 1_500)
    monkeypatch.setattr(ut.svc.cfg, "userturn", False)
    monkeypatch.setattr(ut.svc.cfg, "userturn", True)
    for field, value in (("keyword_weight", 0.5), ("assembly", "msg")):
        monkeypatch.setattr(ut.svc.cfg, field, value)
        before = ut.svc.metrics.snapshot().get("search_userturn", 0)
        got = [_served(ut, u, q) for u, q in UT_QUERIES]
        assert ut.svc.metrics.snapshot().get("search_userturn", 0) == before, field
        monkeypatch.setattr(ut.svc.cfg, "userturn", False)
        assert got == [_served(ut, u, q) for u, q in UT_QUERIES], field
        monkeypatch.setattr(ut.svc.cfg, "userturn", True)
        monkeypatch.setattr(ut.svc.cfg, field, "fit" if field == "assembly" else None)


@pytest.fixture(scope="module")
def ut_forget(tdb, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("utfg"), tmp_path_factory.mktemp("utfg"), forget_rule=HASH_RULE,
                      answer_budget=8192)
    yield r
    stop_service(r)


def _forget_search(r, query, user, top_k=50):
    res = r.search(query, user, top_k=top_k, _debug=True)
    assert res.status_code == 200, res.text
    out = res.json()
    return out["data"], {m for it in out["data"] for m in it.get("_members", [])}, out.get("_forget", {})


@pytest.mark.server
def test_forgetting_works_on_top_of_the_prior(ut_forget, monkeypatch):
    """D1 with TAM_USERTURN on and off: hidden messages never reach an item, the notice is there, the same messages
    are hidden, and the prior's path was the one taken."""
    r, u = ut_forget, "ut-fg"
    for a in _history(u):
        assert r.add(a).status_code == 200
    salary = {message_key(u, "%s-a1" % u, 8), message_key(u, "%s-a1" % u, 9), message_key(u, "%s-a2" % u, 8)}
    for flag in (False, True):
        monkeypatch.setattr(r.svc.cfg, "userturn", flag)
        _, members, _ = _forget_search(r, "What is my salary?", u)
        assert salary <= members
    req = body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", FG_T0 + 2 * DAY)])
    assert r.add(req).status_code == 200
    hidden = {}
    for flag in (False, True):
        monkeypatch.setattr(r.svc.cfg, "userturn", flag)
        before = r.svc.metrics.snapshot().get("search_userturn", 0)
        for q in ("What is my salary?", "salary review in June", "What does my cat hate?"):
            data, members, dbg = _forget_search(r, q, u)
            assert not salary & members, (flag, q)
            assert not any("ninety" in it["content"] for it in data), (flag, q)
            hidden.setdefault(q, []).append(sorted(dbg["hidden"]))
        data, members, _ = _forget_search(r, "What is my salary?", u)
        notice = [it for it in data if it["id"].startswith("ntc_")]
        assert notice and "asked to forget what they said about their salary" in notice[0]["content"]
        assert r.owners([notice[0]["id"]])[notice[0]["id"]] == u
        used = r.svc.metrics.snapshot().get("search_userturn", 0) - before
        assert used == (4 if flag else 0)
    assert all(h[0] == h[1] for h in hidden.values()), hidden   # the same messages are hidden with and without the prior
    data, members, _ = _forget_search(r, "What does my cat hate?", u)
    assert message_key(u, "%s-a2" % u, 0) in members   # unrelated content is still there


@pytest.mark.server
def test_prior_runs_with_forgetting_off(tdb, db_factory, tmp_path_factory):
    """TAM_FORGET=off checks and uses only the base templates: the speaker twin of fetch_messages_meta is among them,
    its live twins are not."""
    from tam.forget import scope as FS
    r = start_service(tdb, db_factory("utnof"), tmp_path_factory.mktemp("utnof"), assembly="fit", forget=False,
                      answer_budget=1_500)
    try:
        for b in UT_ADDS[:8]:
            assert r.add(b).status_code == 200
        info = r.svc.startup
        assert info["templates"]["analyzed"] == len(Q.LIBRARY) - len(FS.FORGET_TEMPLATES)
        assert "fetch_messages_meta_spk" not in FS.FORGET_TEMPLATES
        assert "fetch_messages_meta_live_spk" in FS.FORGET_TEMPLATES
        data = _served(r, "ut-a", "Lisbon trip")["data"]
        assert data and r.svc.metrics.snapshot().get("search_userturn") == 1
    finally:
        stop_service(r)
