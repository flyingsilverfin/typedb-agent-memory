"""RD1 Part C (read-time selection, diagnostic): the pure rules of tam/rd1/select.py and the driver scripts/rd1_c.py,
including the whole chat path (dev -> choose -> report_fold -> report) against a fake backend. No model, no network."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tam.rd1 import select as SEL

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def drv():
    spec = importlib.util.spec_from_file_location("rd1_c_driver", ROOT / "scripts" / "rd1_c.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rd1_c_driver"] = mod
    spec.loader.exec_module(mod)
    return mod


def mem(mid, date, evidence, slot="s|a", text=None):
    return {"mid": mid, "recorded_at": date + "T00:00:00.000000000", "evidence": evidence, "slot": slot,
            "text": text or f"text of {mid}"}


# ------------------------------------------------------------------------------------------------ latest-of-set rule
def test_latest_of_orders_by_date_then_position_then_mid():
    pos = {"e1": 1, "e2": 2, "e3": 3, "e4": 4, "e5#p1": 5, "e5": 5}
    a = mem("mem0001", "2024-03-01", ["e4"])
    b = mem("mem0002", "2024-03-02", ["e1"])          # later date beats a later position
    assert SEL.latest_of([a, b], pos)["mid"] == "mem0002"
    c = mem("mem0003", "2024-03-02", ["e2"])          # same date: larger max position wins
    assert SEL.latest_of([b, c], pos)["mid"] == "mem0003"
    d = mem("mem0004", "2024-03-02", ["e1", "e3", "e2"])   # max over the cited messages
    assert SEL.latest_of([c, d], pos)["mid"] == "mem0004"
    e = mem("mem0010", "2024-03-02", ["e3"])          # same date and position: the larger mid number wins
    f = mem("mem0009", "2024-03-02", ["e3"])
    assert SEL.latest_of([e, f], pos)["mid"] == "mem0010"
    assert SEL.latest_of([f, e], pos)["mid"] == "mem0010"          # input order does not matter
    g = mem("mem0011", "2024-03-02", ["e5#p1"])       # split part and base id both resolve
    assert SEL.latest_key(g, pos)[1] == 5
    assert SEL.latest_key(mem("mem0012", "2024-03-02", ["e5#p9"]), pos)[1] == 5


def test_latest_key_unknown_evidence_and_ties_impossible():
    pos = {"e1": 1}
    k = SEL.latest_key(mem("mem0007", "2024-01-01", ["nope"]), pos)
    assert k == ("2024-01-01", -1, 7)
    keys = {SEL.latest_key(mem(f"mem{i:04d}", "2024-01-01", ["e1"]), pos) for i in range(1, 30)}
    assert len(keys) == 29                                        # distinct mids -> distinct keys
    with pytest.raises(ValueError):
        SEL.latest_of([], pos)


def test_latest_of_single_and_sensitivity_key():
    pos = {"e1": 1, "e2": 9}
    old_date_late_pos = mem("mem0001", "2024-03-01", ["e2"])
    new_date_early_pos = mem("mem0002", "2024-03-05", ["e1"])
    assert SEL.latest_of([old_date_late_pos], pos)["mid"] == "mem0001"
    assert SEL.latest_of([old_date_late_pos, new_date_early_pos], pos)["mid"] == "mem0002"        # frozen rule
    assert SEL.latest_of([old_date_late_pos, new_date_early_pos], pos, SEL.latest_key_pos_only)["mid"] == "mem0001"


# ------------------------------------------------------------------------------------------------ slot head (B2)
def test_slot_head_skips_superseded_and_other_slots():
    pos = {f"e{i}": i for i in range(10)}
    top1 = mem("mem0002", "2024-03-02", ["e2"], slot="app|deadline")
    older = mem("mem0001", "2024-03-01", ["e1"], slot="app|deadline")
    newest = mem("mem0005", "2024-03-05", ["e5"], slot="app|deadline")
    other = mem("mem0009", "2024-03-09", ["e9"], slot="app|budget")
    allm = [older, top1, newest, other]
    assert SEL.slot_head(top1, allm, set(), pos)["mid"] == "mem0005"                  # latest of the slot
    assert SEL.slot_head(top1, allm, {"mem0005"}, pos)["mid"] == "mem0002"            # the newest is itself superseded
    assert SEL.slot_head(top1, allm, {"mem0005", "mem0002", "mem0001"}, pos)["mid"] == "mem0002"   # none left -> top-1
    assert SEL.slot_head(top1, [top1, other], set(), pos)["mid"] == "mem0002"          # alone in its slot
    d = {"supersessions": [{"superseded": "mem0001", "successor": "mem0002"},
                           {"superseded": "mem0003", "successor": "mem0004", "void": True}]}
    assert SEL.superseded_mids(d) == {"mem0001"}
    assert SEL.superseded_mids({}) == set()


def test_cites_uses_base_ids():
    m = mem("mem0001", "2024-01-01", ["x:b1:m5#p2"])
    assert SEL.cites(m, ["x:b1:m5"]) and SEL.cites(m, ["x:b1:m5#p1"]) and not SEL.cites(m, ["x:b1:m6"])
    assert not SEL.cites(m, [])
    assert SEL.cites(mem("mem0002", "2024-01-01", ["x:b1:m5"]), ["x:b1:m5#p3"])


def test_side_order_labels():
    pos = {"a": 1, "b": 5, "c": 3, "d": 9, "p#p1": 7, "p": 7}
    assert SEL.side_order(["a"], ["b"], pos) == "ok"
    assert SEL.side_order(["a"], [], pos) == "empty_b"
    assert SEL.side_order(["b"], ["b"], pos) == "same_msg"
    assert SEL.side_order(["a"], ["a"], pos) == "same_msg"
    assert SEL.side_order(["b"], ["c"], pos) == "b_earlier"
    assert SEL.side_order(["c"], ["d", "a"], pos) == "ok"           # some side_b message is later


# ------------------------------------------------------------------------------------------------ top-k and prompts
def test_top_k_dedupes_identical_normalised_text_keeping_the_best():
    mems = [mem(f"mem{i:04d}", "2024-01-01", [], text=t) for i, t in enumerate(
        ["Alpha  beta", "gamma", "alpha beta", "delta", "ALPHA BETA ", "epsilon"], 1)]
    scores = [0.5, 0.9, 0.7, 0.1, 0.8, 0.3]
    idx, dups = SEL.top_k(mems, scores, k=4)
    assert [mems[i]["mid"] for i in idx] == ["mem0002", "mem0005", "mem0006", "mem0004"]    # 0.8 beats 0.7 and 0.5 of the same text
    assert dups == 2
    idx, _ = SEL.top_k(mems, [0.5] * 6, k=3)
    assert idx == [0, 1, 3]                                       # ties by position; mem0003 / mem0005 repeat mem0001's text


def test_prompt_is_text_only_numbered_and_task_last():
    texts = ["Craig lives in Rome.\nHe likes tea.", "The API answers in 250ms."]
    for v in SEL.VARIANTS:
        p = SEL.build_prompt("  What is the latency? ", texts, v)
        assert "Question: What is the latency?" in p
        assert "1. Craig lives in Rome. He likes tea.\n2. The API answers in 250ms." in p
        assert p.endswith(SEL.INSTRUCTIONS[v])
        assert '{"memories":[numbers]}' in p
        assert "said" not in p and "score" not in p.lower() and "mem0" not in p
    assert SEL.INSTRUCTIONS["V1"] != SEL.INSTRUCTIONS["V2"]
    assert SEL.INSTRUCTIONS["V1"].startswith("List the numbers of the memories that state a value for what the question asks.")
    assert "same specific thing" in SEL.INSTRUCTIONS["V2"] and "same specific thing" not in SEL.INSTRUCTIONS["V1"]
    assert SEL.CHAT_PARAMS == {"max_tokens": 256, "json_mode": True, "think": False, "temperature": 0.0}


# ------------------------------------------------------------------------------------------------ parser
@pytest.mark.parametrize("text,want", [
    ('{"memories":[1,3,5]}', [1, 3, 5]),
    ('{"memories": []}', []),
    ('  {"memories":[2, 2, 4]}\n', [2, 4]),
    ('```json\n{"memories":[7,1]}\n```', [7, 1]),
    ('```\n[3, 4]\n```', [3, 4]),
    ('Sure! Here is the list: {"memories":[6]} Hope that helps.', [6]),
    ('[1,2]', [1, 2]),
    ('{"memories":["2","3.", 4.0, true, null, 0, 16, -1, 15]}', [2, 3, 4, 15]),
    ('{"selected":[9]}', [9]),
    ('{"a":[1],"b":[2]}', []),
    ('{"memories":"none"}', []),
    ('{"memories":[1,2', []),
    ('I think memories 1 and 2 state a value.', []),
    ('', []),
    ('   ', []),
    ('null', []),
    ('42', []),
])
def test_parse_selection(text, want):
    assert SEL.parse_selection(text, 15) == want


def test_parse_selection_range_follows_n():
    assert SEL.parse_selection('{"memories":[1,2,3]}', 2) == [1, 2]


# ------------------------------------------------------------------------------------------------ the method for one pair
def test_select_returned_and_empty_fallback():
    pos = {f"e{i}": i for i in range(10)}
    top = [mem(f"mem{i:04d}", f"2024-03-0{i}", [f"e{i}"]) for i in (5, 3, 4, 1)]    # rank order 1..4
    r, fb = SEL.select_returned(top, [2, 3], pos)
    assert (r["mid"], fb) == ("mem0004", False)                       # latest of ranks 2 and 3
    r, fb = SEL.select_returned(top, [], pos)
    assert (r["mid"], fb) == ("mem0005", True)                        # empty -> the top-1 by cosine
    r, fb = SEL.select_returned(top, [9, 0], pos)
    assert (r["mid"], fb) == ("mem0005", True)                        # out of range counts as empty
    out = SEL.pair_outcomes(top, top, set(), ["e4"], pos, selected=[2, 3])
    assert out["method"] is True and out["any_selected_cites_b"] is True and out["set_size"] == 2
    assert out["b1"] is False and out["latest15"] is False and out["oracle15"] and out["first_hit_rank"] == 3
    out = SEL.pair_outcomes(top, top, set(), ["e4"], pos, selected=[])
    assert out["method"] is False and out["empty_fallback"] and out["set_size"] == 0
    assert "method" not in SEL.pair_outcomes(top, top, set(), ["e4"], pos)
    assert SEL.pair_outcomes(top, top, set(), ["zz"], pos)["oracle15"] is False


# ------------------------------------------------------------------------------------------------ folds
def test_folds_frozen_disjoint_and_clean():
    f = SEL.make_folds()
    nums = lambda ids: [SEL.conv_no(u) for u in ids]      # noqa: E731
    assert len(f["dev"]) == len(f["report"]) == 10
    assert not set(f["dev"]) & set(f["report"])
    assert set(f["dev"]) | set(f["report"]) == {f"beam_100k:conv-{n}" for n in range(1, 21)}
    assert not set(nums(f["dev"])) & {1, 3, 5, 11, 15, 17, 19}        # E1's development and calibration users
    assert set(nums(f["dev"])) <= set(SEL.CLEAN_USERS) and len(SEL.CLEAN_USERS) == 13
    assert set(f["excluded"]) <= set(f["report"])
    assert len(f["report_clean"]) == 3 and len(f["report_excluded"]) == 7
    assert nums(f["dev"]) == sorted(nums(f["dev"]))
    assert nums(f["dev"]) == [2, 6, 7, 8, 12, 13, 14, 16, 18, 20]    # pre-registered draw, seed 20261107:rd1c
    assert SEL.make_folds() == f                                      # deterministic
    assert SEL.fold_of(f, "beam_100k:conv-2") == "dev" and SEL.fold_of(f, "beam_100k:conv-1") == "report"


def test_folds_give_40_pairs_each():
    pairs = [p for p in json.loads((ROOT / "bench/extraction/relation_pairs.json").read_text())["pairs"]
             if p["dataset"] == "beam_100k"]
    f = SEL.make_folds()
    assert len(pairs) == 80
    assert sum(p["user"] in f["dev"] for p in pairs) == 40 and sum(p["user"] in f["report"] for p in pairs) == 40


# ------------------------------------------------------------------------------------------------ bootstrap, choice
def test_paired_bootstrap_is_deterministic_and_sane():
    a = [1, 1, 1, 0, 1, 1, 0, 1] * 5
    b = [0, 1, 0, 0, 0, 1, 0, 0] * 5
    users = [f"u{i // 4}" for i in range(40)]
    r1 = SEL.paired_bootstrap(a, b, users, "users", 2000)
    assert r1 == SEL.paired_bootstrap(a, b, users, "users", 2000)
    assert r1["diff"] == pytest.approx(np.mean(a) - np.mean(b), abs=1e-4)
    assert r1["ci95"][0] <= r1["diff"] <= r1["ci95"][1]
    rp = SEL.paired_bootstrap(a, b, users, "pairs", 2000)
    assert rp["ci95"][0] <= rp["diff"] <= rp["ci95"][1]
    z = SEL.paired_bootstrap(a, a, users, "users", 500)
    assert z["diff"] == 0 and z["ci95"] == [0, 0]
    assert SEL.paired_bootstrap([], [], [], "users", 10)["diff"] is None
    with pytest.raises(ValueError):
        SEL.paired_bootstrap(a, b, users, "nope", 10)


def test_better_baseline_and_choose_variant():
    rows = [{"b1": True, "b2": False}, {"b1": False, "b2": True}]
    assert SEL.better_baseline(rows) == "b1"                          # tie -> b1
    assert SEL.better_baseline(rows + [{"b1": False, "b2": True}]) == "b2"

    def dev(k1, k2, n=4):
        return ([{"qa_id": f"q{i}", "variant": "V1", "method": i < k1} for i in range(n)]
                + [{"qa_id": f"q{i}", "variant": "V2", "method": i < k2} for i in range(n)])
    assert SEL.choose_variant(dev(2, 2))["variant"] == "V1"           # tie -> V1
    assert SEL.choose_variant(dev(1, 2))["variant"] == "V2"
    assert SEL.choose_variant(dev(3, 2))["variant"] == "V1"
    c = SEL.choose_variant(dev(1, 3))
    assert c["dev_exactly_latest"]["V1"]["k"] == 1 and c["dev_exactly_latest"]["V2"]["k"] == 3 and c["n_dev_pairs"] == 4
    with pytest.raises(SystemExit):
        SEL.choose_variant(dev(1, 1)[:-1])                            # V2 misses a pair
    with pytest.raises(SystemExit):
        SEL.choose_variant([])


def test_require_choice(tmp_path):
    p = tmp_path / "c_choice.json"
    with pytest.raises(SystemExit, match="refusing"):
        SEL.require_choice(p)
    p.write_text("{not json")
    with pytest.raises(SystemExit, match="refusing"):
        SEL.require_choice(p)
    p.write_text(json.dumps({"variant": "V3"}))
    with pytest.raises(SystemExit, match="refusing"):
        SEL.require_choice(p)
    p.write_text(json.dumps({"variant": "V2"}))
    assert SEL.require_choice(p)["variant"] == "V2"


# ------------------------------------------------------------------------------------------------ the driver on a synthetic world
class FakeEmb:
    query_task = "t"
    model = "fake"
    dims = 4
    _cache = None
    calls = 0

    def embed(self, texts):
        FakeEmb.calls += 1
        return np.zeros((len(texts), 4), dtype=np.float32)

    embed_queries = embed


def make_world(drv, n_mem=24):
    """20 users x 4 pairs (2 KU + 2 CR). Per user n_mem memories; the memory citing a pair's side_a says 'OLD for <qa>', the
    one citing side_b 'NEW for <qa>'; the question vector sits between them, so both are in the top-15."""
    rng = np.random.default_rng(7)
    pairs, mems, pos, questions, vecs, qvecs, sup = [], {}, {}, {}, {}, {}, {}
    for n in range(1, 21):
        u = f"beam_100k:conv-{n}"
        V = rng.normal(size=(n_mem, 16))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        pos[u] = {f"{u}:b1:m{i}": i for i in range(n_mem)}
        special, plist = {}, []
        for j, kind in enumerate(("knowledge_update", "knowledge_update", "contradiction", "contradiction")):
            qa = f"{u}:{kind}:{j % 2}"
            special[2 * j], special[2 * j + 1] = f"OLD for {qa}", f"NEW for {qa}"
            plist.append((qa, kind, 2 * j, 2 * j + 1))
        ms = [mem(f"mem{i + 1:04d}", f"2024-03-{1 + i // 2:02d}", [f"{u}:b1:m{i}"], slot=f"s{i // 2}|x",
                  text=special.get(i, f"filler {i} of {u}")) for i in range(n_mem)]
        mems[u], vecs[u], sup[u] = ms, V.astype(np.float32), {"mem0001"}
        for qa, kind, a, b in plist:
            q = V[a] + V[b]
            qvecs[qa] = (q / np.linalg.norm(q)).astype(np.float32)
            questions[qa] = f"question {qa}?"
            pairs.append({"qa_id": qa, "id": qa, "user": u, "kind": kind, "side_a": [f"{u}:b1:m{a}"],
                          "side_b": [f"{u}:b1:m{b}"], "dataset": "beam_100k"})
    world = drv.World(pairs=pairs, questions=questions, mems=mems, superseded=sup, pos=pos)
    return world, vecs, qvecs


class FakeBackend:
    """Answers the listing prompt: v1_wins -> V1 lists the pair's OLD and NEW memories and V2 only the OLD one (so V1 wins
    on exactly-latest); v2_wins the other way round; garbage -> unparsable text. Records every request."""
    api = "fake"
    model = "fake-reader"

    def __init__(self, mode="v1_wins"):
        self.mode = mode
        self.requests = []

    def identity(self):
        return {"api": self.api, "model": self.model, "digest": "x"}

    def request(self, messages, *, max_tokens, json_mode, think, temperature):
        from tam.tier1.backends import Completion
        self.requests.append({"messages": messages, "max_tokens": max_tokens, "json_mode": json_mode, "think": think,
                              "temperature": temperature})
        prompt = messages[0]["content"]
        strict = "same specific thing" in prompt
        qa = prompt.split("Question: question ", 1)[1].split("?", 1)[0]
        lists_new = (not strict) if self.mode == "v1_wins" else strict          # the variant that also lists the NEW memory
        pick = []
        for l in prompt.split("\n"):
            if l[:1].isdigit() and ". " in l and qa in l and ("OLD" in l or lists_new):
                pick.append(int(l.split(". ", 1)[0]))
        if self.mode == "garbage":
            return Completion(text="I cannot tell", prompt_tokens=100, completion_tokens=10, seconds=0.01,
                              finish_reason="stop")
        return Completion(text=json.dumps({"memories": pick}), prompt_tokens=100, completion_tokens=10, seconds=0.01,
                          finish_reason="stop")


@pytest.fixture
def env(drv, tmp_path, monkeypatch):
    world, vecs, qvecs = make_world(drv)
    monkeypatch.setattr(drv, "embed_world", lambda w, emb: (vecs, qvecs))
    ctx = drv.Ctx(runs=tmp_path / "runs", var=tmp_path / "var", world=world)
    drv.cmd_prepare(ctx, emb=object())
    return SimpleNamespace(drv=drv, ctx=ctx, world=world, tmp=tmp_path)


def chat_for(env, backend):
    from tam.tier1.backends import CachedChat, CallCache
    return CachedChat(backend, CallCache(env.ctx.cache))


ARGS = SimpleNamespace(limit=None, concurrency=1, dry_run=False)


def test_prepare_writes_folds_top15_and_prompts(env):
    ctx = env.ctx
    folds = json.loads(ctx.folds.read_text())
    assert folds["pairs_per_fold"] == {"dev": 40, "report": 40} and set(folds["dev"]).isdisjoint(folds["excluded"])
    top15 = json.loads(ctx.top15.read_text())
    assert len(top15) == 80 and all(len(t["mids"]) == 15 and t["cos"] == sorted(t["cos"], reverse=True) for t in top15.values())
    rows = [json.loads(l) for l in ctx.prompts.read_text().splitlines()]
    assert len(rows) == 160 and {r["variant"] for r in rows} == {"V1", "V2"}
    r = rows[0]
    assert r["prompt"].count("\n1. ") == 1 and "\n15. " in r["prompt"] and "\n16. " not in r["prompt"]
    assert {x["fold"] for x in rows} == {"dev", "report"}
    # a memory citing side_b is in every top-15 of this world
    for p in env.world.pairs:
        assert any(SEL.cites(env.world.by_mid[p["user"]][mid], p["side_b"]) for mid in top15[p["qa_id"]]["mids"])
    assert "OLD" not in ctx.folds.read_text() and "filler" not in ctx.folds.read_text()    # runs/ holds ids only


def test_embed_world_stops_when_more_than_50_texts_miss(drv):
    world, _, _ = make_world(drv, n_mem=24)
    FakeEmb.calls = 0
    with pytest.raises(SystemExit, match="miss the embedding cache"):
        drv.embed_world(world, FakeEmb())
    assert FakeEmb.calls == 0                                          # it did not embed


def test_report_fold_and_report_refuse_before_the_choice(env):
    backend = FakeBackend()
    chat = chat_for(env, backend)
    with pytest.raises(SystemExit, match="refusing"):
        env.drv.cmd_report_fold(env.ctx, ARGS, chat=chat)
    with pytest.raises(SystemExit, match="refusing"):
        env.drv.cmd_report(env.ctx, resamples=50)
    assert backend.requests == [] and not env.ctx.rows.exists() and not env.ctx.metrics.exists()
    # the dev step only ever sends DEV prompts
    env.drv.cmd_dev(env.ctx, ARGS, chat=chat)
    sent = {json.loads(l)["fold"] for l in env.ctx.rows.read_text().splitlines()}
    assert sent == {"dev"}
    with pytest.raises(SystemExit, match="refusing"):
        env.drv.cmd_report_fold(env.ctx, ARGS, chat=chat)
    assert len(backend.requests) == 80


def run_protocol(env, mode):
    backend = FakeBackend(mode)
    chat = chat_for(env, backend)
    env.drv.cmd_dev(env.ctx, ARGS, chat=chat)
    choice = env.drv.cmd_choose(env.ctx)
    env.drv.cmd_report_fold(env.ctx, ARGS, chat=chat)
    return backend, chat, choice


def test_chat_path_end_to_end_v1_wins(env):
    backend, chat, choice = run_protocol(env, "v1_wins")
    assert choice["variant"] == "V1"
    assert choice["dev_exactly_latest"] == {"V1": {"k": 40, "n": 40, "rate": 1.0}, "V2": {"k": 0, "n": 40, "rate": 0.0}}
    assert len(backend.requests) == 80 + 40                            # V1 and V2 on DEV, then the chosen variant on REPORT
    assert all(r["max_tokens"] == 256 and r["json_mode"] and r["think"] is False and r["temperature"] == 0.0
               for r in backend.requests)
    assert all(len(r["messages"]) == 1 and r["messages"][0]["role"] == "user" for r in backend.requests)
    rows = [json.loads(l) for l in env.ctx.rows.read_text().splitlines()]
    assert len(rows) == 120
    assert {(r["fold"], r["variant"]) for r in rows} == {("dev", "V1"), ("dev", "V2"), ("report", "V1")}
    # the REPORT prompts were sent exactly as stored by prepare
    stored = {(r["qa_id"], r["variant"]): r["prompt"] for r in map(json.loads, env.ctx.prompts.read_text().splitlines())}
    sent = {r["messages"][0]["content"] for r in backend.requests}
    assert sent <= set(stored.values())
    res = env.drv.cmd_report(env.ctx, resamples=300)
    assert res["variant"] == "V1" and res["chat_calls_at_search_time"] == 1
    rep = res["report"]
    assert rep["n_pairs"] == 40 and rep["n_users"] == 10
    el = rep["exactly_latest"]
    assert el["all"]["method"] == {"k": 40, "n": 40, "rate": 1.0}
    assert el["knowledge_update"]["method"]["n"] == 20 and el["contradiction"]["method"]["n"] == 20
    assert el["all"]["oracle15"]["k"] == 40
    assert el["all"]["latest15"]["k"] <= 40 and set(el["all"]) == {"method", "b1", "b2", "latest15", "top1", "oracle15"}
    assert rep["any_selected_cites_side_b"]["all"]["any_selected_cites_b"]["k"] == 40
    assert rep["selection"]["empty_fallback"] == 0 and rep["selection"]["mean_set_size"] == 2.0
    d = rep["paired_difference_method_minus"]
    assert set(d) == {"better_baseline", "b1", "b2", "latest15"} and set(d["b1"]) == {"users", "pairs"}
    assert d["b1"]["users"]["resamples"] == 300 and d["b1"]["users"]["by"] == "users" and d["b1"]["pairs"]["by"] == "pairs"
    assert rep["bar"]["rule"].startswith("method >= better baseline") and isinstance(rep["bar"]["met"], bool)
    assert set(rep["by_user_group"]) == {"clean", "excluded"}
    assert rep["by_user_group"]["clean"]["n_pairs"] == 12 and rep["by_user_group"]["excluded"]["n_pairs"] == 28
    assert res["dev"]["exactly_latest"]["all"]["method"]["rate"] == 1.0
    assert set(res["dev_both_variants"]) == {"V1", "V2"}
    on_disk = json.loads(env.ctx.metrics.read_text())
    assert on_disk["report"]["n_pairs"] == 40 and len(on_disk["pairs"]) == 80
    # ids and numbers only in runs/
    txt = env.ctx.metrics.read_text() + env.ctx.choice.read_text() + env.ctx.folds.read_text()
    assert "filler" not in txt and "OLD" not in txt and "question" not in txt


def test_chat_path_v2_wins_and_only_v2_runs_on_report(env):
    backend, chat, choice = run_protocol(env, "v2_wins")
    assert choice["variant"] == "V2"
    report_rows = [json.loads(l) for l in env.ctx.rows.read_text().splitlines() if '"fold": "report"' in l]
    assert len(report_rows) == 40 and {r["variant"] for r in report_rows} == {"V2"}
    assert sum("same specific thing" in r["messages"][0]["content"] for r in backend.requests[80:]) == 40


def test_resume_cache_and_dry_run(env):
    backend = FakeBackend()
    chat = chat_for(env, backend)
    out = env.drv.cmd_dev(env.ctx, SimpleNamespace(limit=3, concurrency=1, dry_run=False), chat=chat)
    assert out["done"] == 3 and len(backend.requests) == 3
    out = env.drv.cmd_dev(env.ctx, SimpleNamespace(limit=None, concurrency=1, dry_run=True), chat=chat)
    assert len(backend.requests) == 3 and out["to_do"] == 77          # a dry run calls nothing
    out = env.drv.cmd_dev(env.ctx, ARGS, chat=chat)
    assert len(backend.requests) == 80 and out["done"] == 77          # resumes where it stopped
    assert len(env.ctx.rows.read_text().splitlines()) == 80
    out = env.drv.cmd_dev(env.ctx, ARGS, chat=chat)
    assert len(backend.requests) == 80                                # nothing left to do
    # a second process (new rows file) is served from the call cache: no backend call
    env.ctx.rows.unlink()
    backend2 = FakeBackend()
    chat2 = chat_for(env, backend2)
    out = env.drv.cmd_dev(env.ctx, ARGS, chat=chat2)
    assert backend2.requests == [] and out["cached"] == 80


def test_concurrency_and_choose_is_frozen(env):
    backend = FakeBackend()
    chat = chat_for(env, backend)
    env.drv.cmd_dev(env.ctx, SimpleNamespace(limit=None, concurrency=4, dry_run=False), chat=chat)
    assert len(env.ctx.rows.read_text().splitlines()) == 80
    first = env.drv.cmd_choose(env.ctx)
    assert first["variant"] == "V1"
    with pytest.raises(SystemExit, match="frozen"):
        env.drv.cmd_choose(env.ctx)


def test_choose_needs_every_dev_call(env):
    chat = chat_for(env, FakeBackend())
    env.drv.cmd_dev(env.ctx, SimpleNamespace(limit=10, concurrency=1, dry_run=False), chat=chat)
    with pytest.raises(SystemExit, match="missing dev call"):
        env.drv.cmd_choose(env.ctx)
    assert not env.ctx.choice.exists()


def test_garbage_replies_fall_back_to_top1(env):
    backend, chat, choice = run_protocol(env, "garbage")
    assert choice["variant"] == "V1"                                   # 0 = 0: tie -> V1
    res = env.drv.cmd_report(env.ctx, resamples=100)
    assert res["report"]["selection"]["empty_fallback"] == 40 and res["report"]["selection"]["mean_set_size"] == 0.0
    # the fallback is the top-1 by cosine, so the method equals the top-1 baseline
    el = res["report"]["exactly_latest"]["all"]
    assert el["method"] == el["top1"]


def test_baselines_are_model_free_and_cover_both_folds(env):
    out = env.drv.cmd_baselines(env.ctx)
    assert set(out["dev"]["summary"]["all"]) == {"b1", "b2", "latest15", "top1", "oracle15"}
    assert out["dev"]["summary"]["all"]["oracle15"]["k"] == 40 and out["report"]["summary"]["all"]["oracle15"]["k"] == 40
    assert out["dev"]["summary"]["all"]["b1"]["n"] == 40 and len(out["pairs"]) == 80
    assert set(out["report_by_user_group"]) == {"clean", "excluded"}
    assert out["dev"]["side_order_counts"] == {"ok": 40}
    assert not env.ctx.rows.exists()                                   # no chat artefact


def test_prepare_refuses_to_change_prompts_after_chat_rows(env, monkeypatch):
    chat = chat_for(env, FakeBackend())
    env.drv.cmd_dev(env.ctx, SimpleNamespace(limit=1, concurrency=1, dry_run=False), chat=chat)
    world, vecs, qvecs = make_world(env.drv)
    first = env.world.pairs[0]
    qvecs[first["qa_id"]] = vecs[first["user"]][10]                    # a different top-15 -> a different prompt
    monkeypatch.setattr(env.drv, "embed_world", lambda w, emb: (vecs, qvecs))
    before = env.ctx.prompts.read_text()
    with pytest.raises(SystemExit, match="refusing"):
        env.drv.cmd_prepare(env.ctx, emb=object())
    assert env.ctx.prompts.read_text() == before
    monkeypatch.setattr(env.drv, "embed_world", lambda w, emb: (vecs, make_world(env.drv)[2]))
    env.drv.cmd_prepare(env.ctx, emb=object())                         # identical prompts are fine


# ------------------------------------------------------------------------------------------------ the real backend wiring
def test_make_chat_sends_the_pre_registered_request(drv, tmp_path, monkeypatch):
    import tam.models
    import tam.tier1.backends as B
    monkeypatch.setattr(B, "ollama_tags", lambda *a, **k: {B.full_tag(drv.READER_MODEL): "sha-123"})
    seen = []

    def fake_post(url, body, key, timeout, attempts):
        seen.append((url, body))
        return {"message": {"content": '{"memories":[2,5]}'}, "done_reason": "stop", "prompt_eval_count": 321,
                "eval_count": 9, "total_duration": 2_000_000_000}
    monkeypatch.setattr(tam.models, "_post", fake_post)
    chat = drv.make_chat(tmp_path / "calls.sqlite")
    row = {"qa_id": "q", "variant": "V1", "fold": "dev", "n_memories": 15, "prompt": "Question: x\n\n1. a\n2. b"}
    r = drv.one_call(chat, row)
    assert r["selected"] == [2, 5] and r["prompt_tokens"] == 321 and not r["cached"]
    url, body = seen[0]
    assert url.endswith("/api/chat") and body["model"] == "qwen3:30b-a3b-instruct-2507-q4_K_M"
    assert body["think"] is False and body["format"] == "json" and body["stream"] is False and body["truncate"] is False
    assert body["options"] == {"temperature": 0.0, "num_predict": 256, "num_ctx": 40_960, "num_batch": 2_048}
    assert body["messages"] == [{"role": "user", "content": row["prompt"]}]
    r2 = drv.one_call(chat, row)                                       # the second identical call is a cache hit
    assert r2["cached"] and len(seen) == 1
