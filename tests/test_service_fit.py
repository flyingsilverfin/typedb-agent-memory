"""The Stage 2 Search (fit assembly: budget-aware neighbour windows) against the pinned TypeDB, in-process with the hash
embedder: parity with the offline arm A2 fit, isolation, top_k, the budget, windows staying in session and user,
determinism, interleaved sessions, the start-up template check, and the msg flag (Stage 1 behaviour).

Needs the server (python -m server.ctl start); otherwise these tests skip.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from test_service import body, msg, start_service, stop_service  # noqa: I100 (tests/ is on sys.path)
from tam.arms import data as arms_data
from tam.arms.backbone import A2Arm, BackboneIndex
from tam.arms.parity import check_parity
from tam.models import HashEmbedder
from tam.service import queries as Q
from tam.service.assemble import item_message_ids
from tam.service.core import MemoryService, ServiceConfig, message_key
from tam.tier0v2 import TokenCounter
from tam.typedb import TypeDB

pytestmark = pytest.mark.server

DAY = 86_400_000
T0 = 1_683_554_160_000  # 2023-05-08 13:56 UTC
TOPICS = ["my vegetable garden and the tomatoes", "the new kitchen tiles we picked", "our trip to Lisbon in May",
          "the piano lessons on Tuesdays", "a cat called Biscuit who hates rain", "the marathon training plan",
          "my sister Hannah's wedding", "the broken bicycle chain", "learning Portuguese verbs",
          "the budget spreadsheet for the house"]


def _session(user: str, s: int, n: int, day: int, first: int = 0) -> list[dict]:
    out = []
    for i in range(first, first + n):
        who = "Ann" if i % 2 == 0 else "Bob"
        out.append(msg("%s: (%s) about %s, note %d of session %d" % (who, user, TOPICS[(s * 3 + i) % len(TOPICS)],
                                                                      i, s), T0 + day * DAY + i * 60_000))
    return out


def _adds() -> list[dict]:
    adds = []
    for u in ("fit-a", "fit-b"):  # near-identical histories under two users
        for s in range(3):
            msgs = _session(u, s, 7 + s, s)
            for c in range(0, len(msgs), 4):  # chunked Adds, in order
                adds.append(body("%s-s%d-c%d" % (u, s, c), u, "s%d" % s, msgs[c:c + 4]))
    # interleaved sessions: s0 chunk, s1 chunk, s0 chunk -> s0's seqs are not contiguous
    g = "fit-gap"
    adds.append(body("gap-1", g, "s0", _session(g, 0, 4, 0)))
    adds.append(body("gap-2", g, "s1", _session(g, 1, 3, 1)))
    adds.append(body("gap-3", g, "s0", _session(g, 0, 4, 0, first=4)))
    return adds


ADDS = _adds()


def _prepared() -> arms_data.Prepared:
    raw = [dict(a, _message_ids=["%s:%d" % (a["request_id"], i) for i in range(len(a["messages"]))]) for a in ADDS]
    return arms_data.build("fit-test", raw, [], {})


@pytest.fixture(scope="module")
def fit(tdb: TypeDB, db_factory, tmp_path_factory):
    # the Stage 2 Search (docs/STAGE2.md): the S0 prior (TAM_USERTURN, tests/test_service_prior.py) is pinned off here
    r = start_service(tdb, db_factory("fit"), tmp_path_factory.mktemp("fit"), assembly="fit", userturn=False)
    for b in ADDS:
        assert r.add(b).status_code == 200
    yield r
    stop_service(r)


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    data = _prepared()
    emb = HashEmbedder()
    vecs = emb.embed([m.content for m in data.msgs])
    ix = BackboneIndex(data, vecs, lambda t: emb.embed_queries([t])[0], tmp_dir=tmp_path_factory.mktemp("arm"))
    yield A2Arm(ix, gran="fit", bm25_weight=0.0, tok=TokenCounter())
    ix.close()


QUERIES = [("fit-a", "When is the piano lesson?"), ("fit-a", "What is the cat called?"),
           ("fit-a", "Lisbon trip"), ("fit-b", "kitchen tiles and the garden"), ("fit-b", "wedding"),
           ("fit-gap", "Portuguese verbs"), ("fit-gap", "note 3 of session 0 about the garden"),
           ("fit-gap", "the bicycle"), ("fit-a", "")]


def _search(r, user, query, top_k=100):
    resp = r.search(query, user, top_k=top_k)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _lines(item: dict) -> list[str]:
    """An item's messages: one per line, the date prefix stripped where present."""
    out = []
    for line in item["content"].split("\n"):
        out.append(line[19:] if line.startswith("[") and line[17:19] == "] " else line)
    return out


def _sessions_of(user: str) -> dict:
    """content -> (session_id, position in the session) for this user's messages, in platform order."""
    pos: dict = {}
    for a in ADDS:
        if a["user_id"] != user:
            continue
        for m in a["messages"]:
            n = sum(1 for v in pos.values() if v[0] == a["session_id"])
            pos[m["content"]] = (a["session_id"], n)
    return pos


# ------------------------------------------------------------------------------------------------ startup
def test_startup_checks_the_window_templates(fit):
    info = fit.svc.startup
    assert info["templates"]["analyzed"] == len(Q.LIBRARY)
    assert info["templates"]["dry_run"] >= len(Q.LIBRARY)
    for name in ("fetch_messages_meta", "session_index"):
        assert name in Q.LIBRARY
    assert info["search"] == {"assembly": "fit", "keyword_weight": 0.0, "recall_n": 200, "keyword_n": 200,
                              "rrf_k": 60, "answer_budget": 32_768, "framing_tokens": 4,
                              "fit_ladder": [100, 50, 20, 10, 5, 0]}


@pytest.mark.parametrize("name,broken", [
    ("session_index", "given $u: string, $sk: integer; match $sp isa memory_space, has user_key == $u; "
                      "$se isa session, has session_key == $sk; $_ isa ownership, links (owner: $sp, owned: $se); "
                      "$_ isa containment, links (whole: $se, part: $m); $m isa chat_source, has seq $s, "
                      "has message_id $mid; select $sk, $s, $mid;"),
    ("session_index", "given $u: string, $sk: string; match $sp isa memory_space, has user_key == $u; "
                      "$se isa session, has session_key == $sk; $_ isa ownership, links (owner: $sp, owned: $se); "
                      "$_ isa containment, links (whole: $se, member: $m); $m isa chat_source, has seq $s, "
                      "has message_id $mid; select $sk, $s, $mid;"),
    ("fetch_messages_meta", "given $u: string, $mid: string; match $sp isa memory_space, has user_key == $u; "
                            "$m isa chat_source, has message_id == $mid, has content $c, has seq $s; "
                            "$_ isa containment, links (whole: $se, part: $m); $se has session_key $sk; "
                            "try { $m has said_at $t; }; select $mid, $c, $t, $s, $sk, $x;"),
])
def test_startup_check_names_a_broken_window_template(tdb, fit, name, broken):
    t = Q.LIBRARY[name]
    lib = dict(Q.LIBRARY, **{name: Q.Template(name=name, text=broken, kind="read", params=t.params)})
    with pytest.raises(Q.TemplateError) as e:
        Q.check_library(tdb, fit.db, lib.values())
    assert e.value.name == name


def test_bad_search_configuration_fails_at_start(tdb, fit, tmp_path):
    for kw in ({"assembly": "windows"}, {"recall_n": 5000}, {"keyword_weight": -1.0}, {"answer_budget": 0}):
        cfg = ServiceConfig(database=fit.db, sidecar_dir=tmp_path / "sc", log_dir=tmp_path / "log", **kw)
        s = MemoryService(cfg, embedder=HashEmbedder(), db=TypeDB(timeout=30))
        with pytest.raises(ValueError):
            s.start()
        s.close()


# ------------------------------------------------------------------------------------------------ parity
@pytest.mark.parametrize("budget", [117_760, 1_500, 400, 120, 30])
def test_parity_with_the_offline_fit_arm(fit, arm, budget, monkeypatch):
    monkeypatch.setattr(fit.svc.cfg, "answer_budget", budget)
    replies = [_search(fit, u, q) for u, q in QUERIES]
    rep = check_parity(QUERIES, replies, arm, budget=budget, service_config=fit.svc.cfg.search_config())
    assert rep["summary"]["identical"] == len(QUERIES), [c for c in rep["cases"] if c["status"] != "identical"]
    assert rep["summary"]["content_mismatch"] == 0


@pytest.mark.parametrize("weight", [0.5, 1.0])
def test_parity_with_the_keyword_channel(fit, arm, weight, monkeypatch):
    """TAM_KEYWORD_WEIGHT > 0 fuses the BM25 sidecar into the ranking: the service still equals A2 fit<w> (the arm's
    FTS5 index holds the same users, so IDF matches; equal BM25 scores may be ordered differently: input-ties)."""
    monkeypatch.setattr(fit.svc.cfg, "keyword_weight", weight)
    replies = [_search(fit, u, q) for u, q in QUERIES]
    arm_w = A2Arm(arm.ix, gran="fit", bm25_weight=weight, tok=arm.tok)
    rep = check_parity(QUERIES, replies, arm_w, service_config=fit.svc.cfg.search_config())
    assert rep["summary"]["different"] == 0, [c for c in rep["cases"] if c["status"] == "different"]
    assert rep["summary"]["identical"] + rep["summary"]["input-ties"] == len(QUERIES)


def test_parity_at_every_rung(fit, arm, monkeypatch):
    """Budgets set to each rung's exact list size make the service pick that rung (or another of equal size), so
    parity holds on every granularity the ladder produces, down to single messages. A small top_k makes wider rungs
    cost more (these users are small: at top_k 100 the widest windows cover everything for fewer tokens)."""
    rungs = set()
    for top_k in (3, 6):
        for uid, q in QUERIES[:6]:
            fused = arm.ix.fused(uid, q, 0.0, top_k)
            totals = {n: sum(arm.tok(it.content) + 4 for it in arm._windows(fused, top_k, n))
                      for n in (100, 50, 20, 10, 5, 0)}
            for budget in sorted(set(totals.values())):
                monkeypatch.setattr(fit.svc.cfg, "answer_budget", budget)
                before = fit.svc.metrics.snapshot()
                reply = _search(fit, uid, q, top_k=top_k)
                after = fit.svc.metrics.snapshot()
                rungs |= {k for k in after if after[k] != before.get(k) and k.startswith("search_fit_rung_")}
                rep = check_parity([(uid, q)], [reply], arm, top_k=top_k, budget=budget,
                                   service_config=fit.svc.cfg.search_config())
                assert rep["summary"]["identical"] == 1, (uid, q, budget, rep["cases"])
    assert len(rungs) >= 4, rungs


# ------------------------------------------------------------------------------------------------ properties
@pytest.mark.parametrize("user", ["fit-a", "fit-b", "fit-gap"])
def test_windows_stay_in_session_and_user(fit, user):
    pos = _sessions_of(user)
    for _, q in QUERIES:
        data = _search(fit, user, q)["data"]
        seen = []
        for d in data:
            lines = _lines(d)
            where = [pos.get(line) for line in lines]
            assert None not in where, (user, d["id"])  # every line is one of this user's messages
            assert len({w[0] for w in where}) == 1, d["id"]  # one session
            idx = [w[1] for w in where]
            assert idx == list(range(idx[0], idx[0] + len(idx))), d["id"]  # consecutive, in session order
            assert d["id"].startswith("win_" if len(lines) > 1 else "msg_")
            seen += lines
        assert len(seen) == len(set(seen))  # no message twice
        owners = fit.owners([d["id"] for d in data])
        assert set(owners.values()) <= {user}, owners


def test_interleaved_session_windows_bridge_the_gap(fit):
    """fit-gap's session s0 was written as two Adds around an Add of s1: its seqs are not contiguous, and a window
    around s0's 4th message must still reach s0's 5th, not s1's first."""
    before = fit.svc.metrics.snapshot().get("search_gapped_sessions", 0)
    data = _search(fit, "fit-gap", "note 3 of session 0 about the garden")["data"]
    assert fit.svc.metrics.snapshot().get("search_gapped_sessions", 0) > before
    s0 = [m["content"] for a in ADDS if a["user_id"] == "fit-gap" and a["session_id"] == "s0" for m in a["messages"]]
    bridging = [d for d in data if s0[3] in _lines(d) and s0[4] in _lines(d)]
    assert bridging, [d["id"] for d in data]


def test_top_k(fit):
    for k in (1, 2, 3, 5, 100):
        data = _search(fit, "fit-a", "Lisbon trip", top_k=k)["data"]
        assert 0 < len(data) <= k
        scores = [d["score"] for d in data]
        assert scores == sorted(scores, reverse=True)
        assert all(d["id"] and d["content"] for d in data)
    assert _search(fit, "fit-a", "Lisbon trip", top_k=1)["data"][0]["id"].startswith("win_")


def test_budget_respected(fit, monkeypatch):
    tok = TokenCounter()
    total_messages = sum(len(a["messages"]) for a in ADDS if a["user_id"] == "fit-a")
    for budget in (117_760, 2_000, 700, 250, 100, 40):
        monkeypatch.setattr(fit.svc.cfg, "answer_budget", budget)
        for _, q in QUERIES[:5]:
            data = _search(fit, "fit-a", q)["data"]
            used = sum(tok(d["content"]) + 4 for d in data)
            if used > budget:  # only when even single messages exceed it: then the single-message list, top_k long
                assert all(d["id"].startswith("msg_") for d in data) and len(data) == total_messages, budget
            else:
                assert used <= budget


def test_deterministic_across_calls_and_restarts(tdb, fit, tmp_path):
    first = [_search(fit, u, q) for u, q in QUERIES]
    assert [_search(fit, u, q) for u, q in QUERIES] == first
    other = start_service(tdb, fit.db, tmp_path, assembly="fit", userturn=False)
    try:
        assert [_search(other, u, q) for u, q in QUERIES] == first
    finally:
        stop_service(other)


def test_isolation_near_identical_users(fit):
    for me, other in (("fit-a", "fit-b"), ("fit-b", "fit-a")):
        for _, q in QUERIES:
            data = _search(fit, me, q)["data"]
            assert all("(%s)" % other not in d["content"] for d in data)
            assert set(fit.owners([d["id"] for d in data]).values()) <= {me}


def test_post_filter_drops_foreign_sidecar_rows_with_a_keyword_weight(fit, monkeypatch):
    """With BM25 in the fusion, a forged sidecar row naming another user's message is never fetched or expanded."""
    monkeypatch.setattr(fit.svc.cfg, "keyword_weight", 1.0)
    foreign = message_key("fit-b", "fit-b-s0-c0", 0)
    k = fit.svc.keywords
    text = k.contents("fit-b")[foreign]
    k.delete([foreign])
    assert k.add("fit-a", [(foreign, text)]) == 1  # B's message id and text, indexed under A's user token
    try:
        before = fit.svc.metrics.snapshot().get("search_filtered_ids", 0)
        data = _search(fit, "fit-a", "(fit-b) vegetable garden tomatoes note 0 of session 0")["data"]
        assert fit.svc.metrics.snapshot().get("search_filtered_ids", 0) > before
        assert all(foreign not in item_message_ids(d["id"]) for d in data)
        assert all("(fit-b)" not in d["content"] for d in data)
        assert set(fit.owners([d["id"] for d in data]).values()) == {"fit-a"}
    finally:
        fit.svc.rebuild_keywords("fit-a")
        fit.svc.rebuild_keywords("fit-b")


def test_owner_endpoint_resolves_window_ids(fit):
    data = _search(fit, "fit-a", "Lisbon trip")["data"]
    wins = [d["id"] for d in data if d["id"].startswith("win_")]
    assert wins and set(fit.owners(wins).values()) == {"fit-a"}
    a = message_key("fit-a", "fit-a-s0-c0", 0)
    b = message_key("fit-b", "fit-b-s0-c0", 1)
    forged = "win_%s_%s" % (a, b)
    assert fit.owners([forged, "win_%s_%s" % (a, a), "win_x"]) == {forged: None, "win_%s_%s" % (a, a): "fit-a",
                                                                   "win_x": None}


def test_unknown_user_and_empty_query(fit):
    assert _search(fit, "fit-nobody", "anything") == {"data": []}
    assert _search(fit, "fit-a", "")["data"]


def test_request_log_records_the_assembly(fit):
    _search(fit, "fit-a", "marathon")
    recs = [json.loads(x) for x in open(fit.server.request_log.path)]
    rec = [r for r in recs if r.get("path") == "/search"][-1]
    assert rec["rung"] in (100, 50, 20, 10, 5, 0) and rec["tokens"] > 0 and "windows_ms" in rec


# ------------------------------------------------------------------------------------------------ msg flag
def test_msg_assembly_is_stage1_search(tdb, fit, tmp_path, arm):
    """TAM_ASSEMBLY=msg: single messages, BM25 fused at weight 1.0, as the Stage 1 soak runs; the offline twin is
    A2 msg0 (parity up to ties of the input lists)."""
    s1 = start_service(tdb, fit.db, tmp_path, assembly="msg")
    try:
        assert s1.svc.cfg.search_config()["keyword_weight"] == 1.0
        replies = [_search(s1, u, q) for u, q in QUERIES]
        assert all(d["id"].startswith("msg_") for r in replies for d in r["data"])
        msg0 = A2Arm(arm.ix, gran="msg", seeds=0, bm25_weight=1.0)
        rep = check_parity(QUERIES, replies, msg0, service_config=s1.svc.cfg.search_config())
        assert rep["summary"]["different"] == 0, [c for c in rep["cases"] if c["status"] == "different"]
    finally:
        stop_service(s1)


def test_vectors_only_msg_list_is_the_fit_ladder_floor(fit, monkeypatch):
    """At a budget nothing fits, fit returns rung 0: the vector-only single-message list (A2 msg0w0)."""
    monkeypatch.setattr(fit.svc.cfg, "answer_budget", 1)
    data = _search(fit, "fit-a", "piano", top_k=7)["data"]
    assert len(data) == 7 and all(d["id"].startswith("msg_") for d in data)
    assert np.allclose([d["score"] for d in data], [round(1 / (61 + i), 6) for i in range(7)])
