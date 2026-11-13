"""DR2: version groups (TAM_VERSION_GROUPS = off | on | gated) in the served Search (tam/service/vg.py, docs/DR2.md).

Pure part (no server): the flag, the sentence cache, the blocks against the offline arms they reproduce (tam/vg1/lib.py
groups + tam/vg2/lib.py gate), the item id.
Server part (marked `server`, needs python -m server.ctl start; otherwise skipped): blocks come first and fit the budget,
off is the same Search byte for byte, a repeated Search embeds nothing new, hidden (forgotten) messages never appear in a
block, and the owner endpoint resolves a block's id.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tam.models import HashEmbedder
from tam.service import vg as VG
from tam.service.assemble import OutItem, Row, TokenCounter, item_message_ids
from tam.service.core import ServiceConfig
from tam.tier1.items import Item
from tam.vg1 import lib as V
from tam.vg2 import lib as G

DAY = 86_400_000
T0 = 1_683_554_160_000   # 2023-05-08 13:56 UTC


def _iso(ms):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000000000")


def test_flag_default_off_values_and_errors(monkeypatch):
    monkeypatch.delenv("TAM_VERSION_GROUPS", raising=False)
    c = ServiceConfig()
    assert c.version_groups == "off" and not c.vg_active and c.vg_config() == {"mode": "off", "active": False}
    for v, want in (("on", "on"), ("1", "on"), ("TRUE", "on"), ("gated", "gated"), ("off", "off"), ("0", "off"), ("", "off")):
        monkeypatch.setenv("TAM_VERSION_GROUPS", v)
        assert ServiceConfig().version_groups == want
    monkeypatch.setenv("TAM_VERSION_GROUPS", "gated")
    assert ServiceConfig().vg_active and not ServiceConfig(assembly="msg").vg_active
    monkeypatch.setenv("TAM_VERSION_GROUPS", "sometimes")
    with pytest.raises(ValueError):
        ServiceConfig()


def test_id_round_trip_and_owner_resolution():
    i = VG.vg_id(["a1", "b2", "c3"])
    assert i == "vg_a1+b2+c3" and VG.parse_vg_id(i) == ["a1", "b2", "c3"] and item_message_ids(i) == ["a1", "b2", "c3"]


def test_said_ms():
    assert VG.said_ms("2023-05-08T13:56:00.000000000") == T0
    assert VG.said_ms("2023-05-08T13:56:00.250000000") == T0 + 250
    assert VG.said_ms(None) is None


def test_sentence_cache_embeds_each_sentence_once():
    emb, calls = HashEmbedder(), []

    def embed(texts):
        calls.append(list(texts))
        return emb.embed(texts)
    c = VG.SentenceCache(embed)
    a = c.vectors(["one two three four", "five six seven eight", "one two three four"])
    assert len(calls) == 1 and len(calls[0]) == 2 and np.array_equal(a[0], a[2])
    b = c.vectors(["five six seven eight", "one two three four"])
    assert len(calls) == 1 and np.array_equal(b[0], a[1])           # no new call
    d = c.vectors(["nine ten eleven twelve"])
    assert len(calls) == 2 and np.allclose(d[0], emb.embed(["nine ten eleven twelve"])[0])
    small = VG.SentenceCache(embed, max_entries=1)
    small.vectors(["alpha beta gamma delta", "epsilon zeta eta theta"])
    assert len(small._d) == 1


STMTS = [
    ("I work at Acme Corp as an engineer and I love my job there.", 0),
    ("I no longer work at Acme Corp, I moved to Globex as an engineer there.", 40),
    ("My cat Biscuit hates the vacuum cleaner and hides under the sofa every day.", 41),
    ("My salary at Acme Corp is ninety thousand euros a year for engineering.", 2),
    ("My salary at Globex is one hundred ten thousand euros a year for engineering.", 42),
    ("The marathon training plan has five runs a week and one long weekend run.", 43),
]


def _fixture(sp="Ann"):
    rows, items = {}, []
    for k, (t, d) in enumerate(STMTS):
        mid = "m%02d" % k
        rows[mid] = Row(mid, "%s: %s" % (sp, t), _iso(T0 + d * DAY), k, "s%d" % (k % 3), "user")
        items.append(OutItem("msg_" + mid, "[x] " + rows[mid].content, 1.0 - k / 100, None, (mid,)))
    # one assistant message that must be ignored
    rows["ma"] = Row("ma", "Assistant: I work at Acme Corp as a junior engineer for you, noted.", _iso(T0 + 5 * DAY), 9, "s9", "assistant")
    items.append(OutItem("msg_ma", "[x] " + rows["ma"].content, 0.1, None, ("ma",)))
    return rows, items


@pytest.mark.parametrize("mode,query", [("on", "Where do I work as an engineer, at Acme Corp or Globex?"),
                                        ("gated", "Where do I work as an engineer, at Acme Corp or Globex now?"),
                                        ("gated", "Where did I work as an engineer, at Acme Corp or Globex?"),
                                        ("gated", "What is my salary at Acme Corp and Globex, ninety thousand or one hundred ten thousand euros a year for engineering?"),
                                        ("on", "What is my salary at Acme Corp and Globex, ninety thousand or one hundred ten thousand euros a year for engineering?")])
def test_blocks_equal_the_offline_arm(mode, query):
    rows, items = _fixture()
    emb = HashEmbedder()
    cache = VG.SentenceCache(lambda t: emb.embed(list(t)))
    qv = emb.embed_queries([query])[0]
    mids = lambda it: [it.key[0]]   # noqa: E731
    blocks, st = VG.build_blocks(mode, items, mids, rows.get, query, qv, cache)
    # the offline arm, built directly from the same messages
    msgs = {m: {"text": r.content, "ts": VG.said_ms(r.said_at), "seq": r.seq} for m, r in rows.items()}
    off_items = [Item(it.content, [it.key[0]], None) for it in items]
    ss = V.user_sentences(off_items, msgs)
    gs = V.groups(ss, emb.embed([s.text for s in ss]), qv, G.FLOOR, G.TAU)
    want = G.vg_items(off_items, gs)[:len(gs)] if mode == "on" else G.gated_items(off_items, gs, query)[:len(G.gated_items(off_items, gs, query)) - len(off_items)]
    assert [b.content for b in blocks] == [w.content for w in want]
    assert [VG.parse_vg_id(b.id) for b in blocks] == [sorted(w.message_ids) for w in want]
    assert all(not any(m == "ma" for m in VG.parse_vg_id(b.id)) for b in blocks)      # the assistant's turn is not used
    if query.startswith("Where do I work as") or "now" in query:
        assert blocks and "Statements about this over time:" in blocks[0].content and "(latest)" in blocks[0].content
        assert "These statements differ." not in blocks[0].content


def test_gate_keeps_a_block_by_cue_or_by_difference():
    rows, items = _fixture()
    emb = HashEmbedder()
    cache = VG.SentenceCache(lambda t: emb.embed(list(t)))
    mids = lambda it: [it.key[0]]   # noqa: E731
    q = "Where do I work as an engineer, at Acme Corp or Globex?"          # no cue word
    on, _ = VG.build_blocks("on", items, mids, rows.get, q, emb.embed_queries([q])[0], cache)
    gated, _ = VG.build_blocks("gated", items, mids, rows.get, q, emb.embed_queries([q])[0], cache)
    assert len(gated) <= len(on) and all(any(V.differ(a, b) for a in x.content.split("\n")[1:] for b in x.content.split("\n")[1:])
                                         for x in gated)
    qc = q.replace("Globex?", "Globex now?")
    assert len(VG.build_blocks("gated", items, mids, rows.get, qc, emb.embed_queries([qc])[0], cache)[0]) == len(on)


def test_messages_without_a_time_or_rows_are_skipped_and_nothing_to_group_gives_no_block():
    rows, items = _fixture()
    rows["m00"] = Row("m00", rows["m00"].content, None, 0, "s0", "user")
    emb = HashEmbedder()
    cache = VG.SentenceCache(lambda t: emb.embed(list(t)))
    q = "Where do I work as an engineer, at Acme Corp or Globex?"
    blocks, _ = VG.build_blocks("on", items, lambda it: [it.key[0]], rows.get, q, emb.embed_queries([q])[0], cache)
    assert all("m00" not in VG.parse_vg_id(b.id) for b in blocks)
    assert VG.build_blocks("on", [], lambda it: [], rows.get, q, emb.embed_queries([q])[0], cache) == ([], {"sentences": 0, "blocks": 0})


# ================================================================================================ server part
from test_forget_service import HASH_RULE, T0 as FG_T0, _history  # noqa: E402,I100
from test_service import body, msg, start_service, stop_service  # noqa: E402,I100
from test_service_prior import _served  # noqa: E402,I100
from tam.service.core import message_key  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

U = "vg-user"


def _adds(user):
    out = []
    for k, (t, d) in enumerate(STMTS):
        out.append(body("%s-%d" % (user, k), user, "s%d" % k, [msg("Ann: " + t, T0 + d * DAY),
                                                            msg("Assistant: Noted, thank you for telling me.", T0 + d * DAY + 1000, role="assistant")]))
    return out


@pytest.fixture(scope="module")
def vgs(tdb: TypeDB, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("vg"), tmp_path_factory.mktemp("vg"), assembly="fit", dates=False, tail_pack=False)
    for b in _adds(U):
        assert r.add(b).status_code == 200
    yield r
    stop_service(r)


Q1 = "Where do I work as an engineer, at Acme Corp or Globex?"


@pytest.mark.server
def test_startup_reports_the_flag(vgs):
    assert vgs.svc.startup["version_groups"] == {"mode": "off", "active": False}


@pytest.mark.server
def test_off_is_the_search_without_blocks_byte_for_byte(vgs, monkeypatch):
    monkeypatch.setattr(vgs.svc.cfg, "answer_budget", 8_000)
    a = [_served(vgs, U, q) for q in (Q1, "salary", "cat")]
    before = vgs.svc.metrics.snapshot().get("search_version_groups", 0)
    monkeypatch.setattr(vgs.svc.cfg, "version_groups", "off")
    assert a == [_served(vgs, U, q) for q in (Q1, "salary", "cat")]
    assert vgs.svc.metrics.snapshot().get("search_version_groups", 0) == before
    assert not any(x["id"].startswith("vg_") for r in a for x in r["data"])


@pytest.mark.server
@pytest.mark.parametrize("budget,top_k", [(8_000, 100), (300, 100), (8_000, 4)])
def test_blocks_come_first_fit_the_budget_and_leave_the_folder_alone(vgs, monkeypatch, budget, top_k):
    tok = TokenCounter()
    monkeypatch.setattr(vgs.svc.cfg, "answer_budget", budget)
    monkeypatch.setattr(vgs.svc.cfg, "version_groups", "off")
    plain = _served(vgs, U, Q1, top_k=top_k)["data"]
    monkeypatch.setattr(vgs.svc.cfg, "version_groups", "on")
    res = _served(vgs, U, Q1, top_k=top_k, _debug=True)["data"]
    nb = sum(1 for x in res if x["id"].startswith("vg_"))
    assert nb >= 1 and all(x["id"].startswith("vg_") for x in res[:nb]) and not any(x["id"].startswith("vg_") for x in res[nb:])
    assert len(res) <= top_k
    # the rest of the list is a prefix of the plain list: nothing is reordered or changed, the tail is dropped whole
    rest = [dict((k, v) for k, v in x.items() if k != "_members") for x in res[nb:]]
    assert rest == plain[:len(rest)]
    assert sum(tok.count_text(x["content"]) + vgs.svc.cfg.framing_tokens for x in res) <= max(1, budget) + 0
    assert set(vgs.owners([x["id"] for x in res]).values()) == {U}
    for x in res[:nb]:
        assert x["_members"] == VG.parse_vg_id(x["id"])
        assert x["content"].startswith("Statements about this over time:\n[2023-") and "(latest)" in x["content"]


@pytest.mark.server
def test_gated_and_on_serve_as_the_offline_group_function_does(vgs, monkeypatch):
    monkeypatch.setattr(vgs.svc.cfg, "answer_budget", 8_000)
    for mode in ("on", "gated"):
        monkeypatch.setattr(vgs.svc.cfg, "version_groups", mode)
        for q in (Q1, Q1.replace("Globex?", "Globex now?"), "What is my salary at Acme Corp and Globex, ninety thousand or one hundred ten thousand euros a year for engineering?"):
            data = _served(vgs, U, q)["data"]
            blocks = [x for x in data if x["id"].startswith("vg_")]
            # offline: the same messages from the same stored text
            qv = HashEmbedder().embed_queries([q])[0]
            msgs = {}
            for k, (t, d) in enumerate(STMTS):
                msgs[message_key(U, "%s-%d" % (U, k), 0)] = {"text": "Ann: " + t, "ts": T0 + d * DAY, "seq": 2 * k}
            its = [Item("", [m], None) for m in msgs]
            ss = V.user_sentences(its, msgs)
            gs = V.groups(ss, HashEmbedder().embed([s.text for s in ss]), qv, G.FLOOR, G.TAU)
            if mode == "gated" and not G.question_cue(q):
                gs = [g for g in gs if V.block_differs(g)]
            assert [x["content"] for x in blocks] == [V.render(g, False).content for g in gs], (mode, q)


@pytest.mark.server
def test_a_repeated_search_embeds_no_new_sentence(vgs, monkeypatch):
    monkeypatch.setattr(vgs.svc.cfg, "answer_budget", 8_000)
    monkeypatch.setattr(vgs.svc.cfg, "version_groups", "on")
    _served(vgs, U, Q1)
    c = vgs.svc.vg_cache
    h, m, n = c.hits, c.misses, len(vgs.svc.metrics.snapshot())
    for _ in range(3):
        _served(vgs, U, Q1)
    assert c.misses == m and c.hits > h


@pytest.mark.server
def test_a_failed_embedding_serves_the_list_without_blocks(vgs, monkeypatch):
    monkeypatch.setattr(vgs.svc.cfg, "answer_budget", 8_000)
    monkeypatch.setattr(vgs.svc.cfg, "version_groups", "on")
    monkeypatch.setattr(vgs.svc, "vg_cache", VG.SentenceCache(lambda t: (_ for _ in ()).throw(RuntimeError("down"))))
    data = _served(vgs, U, Q1)["data"]
    assert data and not any(x["id"].startswith("vg_") for x in data)
    assert vgs.svc.metrics.snapshot().get("search_vg_errors", 0) >= 1


@pytest.mark.server
def test_the_msg_assembly_ignores_the_flag(vgs, monkeypatch):
    monkeypatch.setattr(vgs.svc.cfg, "version_groups", "on")
    monkeypatch.setattr(vgs.svc.cfg, "assembly", "msg")
    assert not any(x["id"].startswith("vg_") for x in _served(vgs, U, Q1)["data"])


# --- the forgetting guarantee: a hidden message or span never appears in a block
@pytest.fixture(scope="module")
def vgf(tdb, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("vgfg"), tmp_path_factory.mktemp("vgfg"), forget_rule=HASH_RULE, answer_budget=8192,
                      dates=False, version_groups="on")
    yield r
    stop_service(r)


@pytest.mark.server
def test_hidden_messages_never_appear_in_a_block(vgf):
    r, u = vgf, "vg-fg"
    for a in _history(u):
        assert r.add(a).status_code == 200
    raise_ = body("%s-a2b" % u, u, "s2b", [msg("Ann: My salary is now one hundred ten thousand euros after the raise, review in June.",
                                                  FG_T0 + 2 * DAY)])
    assert r.add(raise_).status_code == 200
    q = "What is my salary, ninety thousand or one hundred ten thousand euros, and when is the salary review in June?"
    res = r.search(q, u, top_k=50, _debug=True).json()
    pre = [x for x in res["data"] if x["id"].startswith("vg_")]
    assert pre and any("ninety" in x["content"] for x in pre), "the scenario must make a block before the retraction"
    forget = body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", FG_T0 + 3 * DAY)])
    assert r.add(forget).status_code == 200
    for mode in ("on", "gated"):
        r.svc.cfg.version_groups = mode
        for qq in (q, "What is my salary?", "salary review in June", "Did my salary change?"):
            res = r.search(qq, u, top_k=50, _debug=True).json()
            hidden = set(res.get("_forget", {}).get("hidden", []))
            assert hidden, "the retraction hides messages"
            for x in res["data"]:
                assert not any(m in hidden for m in x.get("_members", [])), (mode, qq, x["id"])
                assert not any(m in hidden for m in item_message_ids(x["id"])), (mode, qq, x["id"])
                if x["id"].startswith("vg_"):
                    assert "ninety" not in x["content"] and "hundred ten" not in x["content"], (mode, qq, x["content"])
            assert any(x["id"].startswith("ntc_") for x in res["data"])
    r.svc.cfg.version_groups = "on"
