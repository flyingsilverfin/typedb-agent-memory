"""RD1 Part B: the link renderings, the sample and order, the static counts, the chunked run (with a fake chat backend,
no model server) and the report. No model, no server, no embedder."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from tam.rd1 import b_design as D
from tam.rd1 import b_run as BR
from tam.rd1 import b_static as BS
from tam.rd1 import render_links as RL
from tam.tier1 import reader as reader_mod
from tam.tier1.backends import CachedChat, CallCache, Completion
from tam.tier1.items import Item

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


# ------------------------------------------------------------------------------------------------ synthetic store
def mem(mid, text, date, n):
    return {"mid": mid, "text": text, "recorded_at": f"{date}T00:00:00.000000000", "evidence": [f"u:b1:m{n}"]}


MEMS = [
    mem("m01", "Budget was $400", "2024-01-01", 1),
    mem("m02", "Budget is $500 -> maybe", "2024-02-01", 2),          # an arrow inside a stored text
    mem("m03", "Budget is $550", "2024-03-01", 3),
    mem("m04", "I like tea", "2024-01-05", 4),
    mem("m05", "Alice lives in Paris", "2024-01-10", 5),
    mem("m06", "Alice lives in Rome", "2024-01-20", 6),
    mem("m07", "Alice moved to Oslo", "2024-02-20", 7),
    mem("m08", "Bob owns a dog", "2024-01-02", 8),
    mem("m09", "Bob has never had a pet", "2024-01-03", 9),
    mem("m10", "budget  was $400", "2024-04-01", 10),                # same normalized text as m01
]
POS = {f"u:b1:m{n}": n for n in range(1, 11)}
SC = {m["mid"]: 1.0 - i / 100 for i, m in enumerate(MEMS)}


def view_t():       # E1: a chain m01 -> m02 -> m03, a conflict m08 / m09
    return RL.build_view(MEMS, [{"superseded": "m01", "successor": "m02"}, {"superseded": "m02", "successor": "m03"}],
                         (), [{"a": "m08", "b": "m09"}], POS)


def view_s():       # E2b: m02 -> m03 retired; m01 -> m02, m05 -> m06 -> m07 weak
    return RL.build_view(MEMS, [{"superseded": "m02", "successor": "m03"}],
                         [{"predecessor": "m01", "follower": "m02"}, {"predecessor": "m05", "follower": "m06"},
                          {"predecessor": "m06", "follower": "m07"}],
                         [{"a": "m08", "b": "m09"}], POS)


def texts(lines):
    return [l.content for l in lines]


# ------------------------------------------------------------------------------------------------ helpers
def test_union_find_and_components():
    r = RL.union_find([("a", "b"), ("c", "b"), ("x", "y")])
    assert r["a"] == r["b"] == r["c"] and r["x"] == r["y"] and r["a"] != r["x"]
    v = view_t()
    assert v.members("m03") == ("m01", "m02", "m03") and v.members("m04") == ("m04",)


def test_top_unique_takes_ten_then_drops_identical_text_keeping_rank_order():
    mems = [mem(f"x{i}", t, "2024-01-01", i) for i, t in enumerate(
        ["A b", "c", "a  B", "d", "e", "f", "g", "h", "i", "j", "k"])]
    order = np.arange(11)
    top, dropped = RL.top_unique(mems, order, np.zeros(11), 10)
    assert top == ["x0", "x1", "x3", "x4", "x5", "x6", "x7", "x8", "x9"] and dropped == 1     # x10 is not pulled in


def test_rank_memories_cosine_and_stable_ties():
    mat = np.array([[1, 0], [0, 1], [0.6, 0.8], [0.6, 0.8]], dtype=np.float32)
    order, scores = RL.rank_memories(mat, np.array([0.0, 1.0], dtype=np.float32))
    assert list(order) == [1, 2, 3, 0] and scores[2] == pytest.approx(0.8)


def test_evidence_position_and_fallback():
    m = {"evidence": ["u:b2:m5#p1", "u:b1:m9"]}
    assert RL.evidence_pos(m, {"u:b2:m5": 40, "u:b1:m9": 7}) == (40, False)
    assert RL.evidence_pos(m, {"u:b1:m9": 7}) == (200_005, True)                     # b2:m5 falls back to id order
    assert RL.evidence_pos({"evidence": []}, {}) == (-1, False)


def test_order_in_a_group_is_date_then_evidence_position():
    ms = [mem("a", "one", "2024-05-01", 1), mem("b", "two", "2024-05-01", 2), mem("c", "three", "2024-04-01", 3)]
    pos = {"u:b1:m1": 50, "u:b1:m2": 10, "u:b1:m3": 99}
    v = RL.build_view(ms, [("a", "b"), ("b", "c")], (), (), pos)
    assert v.members("a") == ("c", "b", "a")             # c is earlier by date; b before a by stream position


# ------------------------------------------------------------------------------------------------ the three renderings
TOP = ["m03", "m04", "m01", "m08", "m09", "m02", "m05", "m06", "m10"]


def test_arm_n_one_line_per_top_memory():
    lines = RL.render_n(RL.build_view(MEMS, (), (), (), POS), ["m02", "m04"], SC)
    assert texts(lines) == ["[Memory] Budget is $500 -> maybe (said 2024-02-01)", "[Memory] I like tea (said 2024-01-05)"]


def test_arm_t_timeline_singleton_conflict_dedupe_and_arrow_text():
    lines = RL.render_t(view_t(), TOP, SC)
    assert texts(lines)[:4] == [
        "[Memory timeline, oldest first] Budget was $400 (said 2024-01-01) -> Budget is $500 -> maybe (said 2024-02-01)"
        " -> Budget is $550 (said 2024-03-01, latest)",
        "[Memory] I like tea (said 2024-01-05)",
        '[Memory, CONTRADICTION: the user said both of these, and they cannot both be true] "Bob owns a dog" '
        '(said 2024-01-02); "Bob has never had a pet" (said 2024-01-03)',
        "[Memory] Alice lives in Paris (said 2024-01-10)"]
    assert len(lines) == 6                  # m01 and m02 share the component's line, m09 the conflict's: not repeated
    assert lines[0].kind == "timeline" and lines[0].mid == "m03" and set(lines[0].covers) == {"m03", "m01", "m02"}
    assert lines[0].links == [("m01", "m02"), ("m02", "m03")]
    assert lines[2].kind == "contradiction" and lines[2].members == ["m08", "m09"]
    assert not any(l.weak for l in lines)   # T has no weak notes


def test_arm_s_chain_weak_notes_both_directions_conflict_and_no_weak_chain():
    lines = RL.render_s(view_s(), TOP, SC)
    t = texts(lines)
    # m02 is retrieved too, and it is the follower of a weak link: its earlier note goes on the chain's line
    assert t[0] == ("[Memory update] was: Budget is $500 -> maybe (said 2024-02-01); now: Budget is $550 (said 2024-03-01) "
                    "Related earlier note, not replaced: Budget was $400 (said 2024-01-01).")
    assert t[1] == "[Memory] I like tea (said 2024-01-05)"
    # m01 is only the predecessor of a weak link and nothing else: its own line with the "later note" appended
    assert t[2] == ("[Memory] Budget was $400 (said 2024-01-01) Related later note, not replaced: "
                    "Budget is $500 -> maybe (said 2024-02-01).")
    assert lines[2].kind == "memory" and lines[2].weak == [("m01", "m02", "later")]
    assert t[3].startswith("[Memory, CONTRADICTION:") and t[3] == texts(RL.render_t(view_t(), TOP, SC))[2]
    # m05 is the predecessor of m06, which is itself the predecessor of m07; m06 has an earlier and a later note
    assert t[4] == ("[Memory] Alice lives in Paris (said 2024-01-10) Related later note, not replaced: "
                    "Alice lives in Rome (said 2024-01-20).")
    assert t[5] == ("[Memory] Alice lives in Rome (said 2024-01-20) Related earlier note, not replaced: "
                    "Alice lives in Paris (said 2024-01-10). Related later note, not replaced: "
                    "Alice moved to Oslo (said 2024-02-20).")
    assert [l.kind for l in lines].count("chain") == 1               # a weak link never makes a chain


def test_weak_note_on_a_retrieved_chain_member_and_at_most_two_notes_nearest_first():
    # m02 is a member of the chain and retrieved: its weak predecessor m01 is appended to the chain's line
    lines = RL.render_s(view_s(), ["m02"], SC)
    assert texts(lines) == ["[Memory update] was: Budget is $500 -> maybe (said 2024-02-01); now: Budget is $550 "
                            "(said 2024-03-01) Related earlier note, not replaced: Budget was $400 (said 2024-01-01)."]
    ms = [mem(f"w{i}", f"fact {i}", f"2024-0{i}-01", i) for i in range(1, 6)]
    pos = {f"u:b1:m{i}": i for i in range(1, 6)}
    v = RL.build_view(ms, (), [("w1", "w3"), ("w2", "w3"), ("w3", "w4"), ("w3", "w5")], (), pos)
    line = RL.render_s(v, ["w3"], {"w3": 1.0})[0]
    assert line.content == ("[Memory] fact 3 (said 2024-03-01) Related earlier note, not replaced: fact 2 "
                            "(said 2024-02-01). Related later note, not replaced: fact 4 (said 2024-04-01).")
    assert [w[1] for w in line.weak] == ["w2", "w4"]                  # w1 and w5 are farther away in time


def test_cap_of_five_says_how_many_earlier_were_left_out():
    ms = [mem(f"n{i}", f"value {i}", f"2024-0{i}-01", i) for i in range(1, 8)]
    pos = {f"u:b1:m{i}": i for i in range(1, 8)}
    sup = [(f"n{i}", f"n{i + 1}") for i in range(1, 7)]
    v = RL.build_view(ms, sup, (), (), pos)
    t = RL.render_t(v, ["n7"], {"n7": 1.0})[0]
    assert t.content.startswith("[Memory timeline, oldest first; 2 earlier left out] value 3 (said 2024-03-01) -> value 4")
    assert t.content.endswith("value 7 (said 2024-07-01, latest)") and t.content.count(" -> ") == 4
    assert t.members == ["n3", "n4", "n5", "n6", "n7"] and len(t.links) == 4
    s = RL.render_s(v, ["n7"], {"n7": 1.0})[0]
    assert s.content == ("[Memory update; 2 earlier left out] was: value 3 (said 2024-03-01); then: value 4 (said 2024-04-01); "
                         "then: value 5 (said 2024-05-01); then: value 6 (said 2024-06-01); now: value 7 (said 2024-07-01)")


def test_links_to_unknown_memories_are_dropped_and_void_ones_skipped():
    v = RL.build_view(MEMS[:3], [{"superseded": "m01", "successor": "zz"}, {"superseded": "m01", "successor": "m02",
                                                                            "void": True}], (), (), POS)
    assert v.dangling == 1 and v.members("m01") == ("m01",)


# ------------------------------------------------------------------------------------------------ static counts
def test_path_and_labelled_links():
    assert BS.has_path([("a", "b"), ("b", "c")], "a", "c") and not BS.has_path([("a", "b"), ("b", "c")], "c", "a")
    pairs = [{"id": "p1", "qa_id": "q1", "kind": "knowledge_update", "side_a": ["u:b1:m1"], "side_b": ["u:b1:m3#p1"]}]
    lab = BS.Labels(MEMS, pairs)
    assert lab.right("m01", "m03") and not lab.right("m03", "m01") and lab.either("m03", "m01")
    assert lab.right("m01", "m03", "q1") and not lab.right("m01", "m03", "q2")
    lines = [l.as_dict() for l in RL.render_t(view_t(), TOP, SC)]
    a = BS.line_assertions(lines, lab, "q1")
    assert a["links"] == 2 and a["links_right"] == 0 and a["links_unlabelled"] == 2    # links m01-m02, m02-m03
    assert a["contradictions"] == 1
    j = BS.joined_in_lines(lines, "m01", "m03")
    assert j["timeline_or_chain"] and j["any"] and j["both_shown"]
    s = [l.as_dict() for l in RL.render_s(view_s(), TOP, SC)]
    assert BS.joined_in_lines(s, "m01", "m02")["weak_note"] and not BS.joined_in_lines(s, "m01", "m03")["timeline_or_chain"]
    assert BS.line_assertions(s, lab, "q1")["weak"] == 5      # on the chain, m01, m05 and (two) m06


def test_pick_pair_memories_takes_the_highest_cosine_on_each_side():
    mems = [mem("a", "t1", "2024-01-01", 1), mem("b", "t2", "2024-01-02", 2), mem("c", "t3", "2024-01-03", 3)]
    mems[2]["evidence"].append("u:b1:m1")                       # c cites both sides' messages
    pair = {"side_a": ["u:b1:m1"], "side_b": ["u:b1:m2", "u:b1:m3"]}
    r = BS.pick_pair_memories(mems, pair, {"a": 0.2, "b": 0.5, "c": 0.9})
    assert r["older"] == "c" and r["newer"] == "c" and r["merged"]
    r = BS.pick_pair_memories(mems, pair, {"a": 0.2, "b": 0.95, "c": 0.9})
    assert r["older"] == "c" and r["newer"] == "b" and not r["merged"]
    assert BS.pick_pair_memories(mems, {"side_a": ["u:b1:m1"], "side_b": []}, {"a": 1, "b": 1, "c": 1})["newer"] is None


# ------------------------------------------------------------------------------------------------ sample and order
def synthetic_questions():
    cats = ["abstention", "contradiction_resolution", "event_ordering", "information_extraction", "instruction_following",
            "knowledge_update", "multi_session_reasoning", "preference_following", "summarization", "temporal_reasoning"]
    return [{"qa_id": f"beam_100k:conv-{i % 3 + 1}:{c}:{i}", "user_id": f"beam_100k:conv-{i % 3 + 1}", "category": c}
            for c in cats for i in range(40)]


def synthetic_pairs(qs, n=20):
    out = []
    for cat, kind in ((D.KU, "knowledge_update"), (D.CR, "contradiction")):
        for q in [q for q in qs if q["category"] == cat][:n]:
            out.append({"id": q["qa_id"], "dataset": "beam_100k", "qa_id": q["qa_id"], "kind": kind})
    return out


def test_sample_is_seeded_and_has_the_specified_shape():
    qs = synthetic_questions()
    pairs = synthetic_pairs(qs)
    s1, s2 = D.sample(qs, pairs), D.sample(qs, pairs)
    assert s1 == s2 and s1["seed"] == 20261107
    assert len(s1["target"][D.KU]) + len(s1["target"][D.CR]) == 40
    assert set(s1["control"]) == set(D.CONTROL_CATEGORIES) and "event_ordering" not in s1["control"]
    assert all(len(v) == 5 for v in s1["control"].values())
    assert not {q for v in s1["control"].values() for q in v} & {p["qa_id"] for p in pairs}
    assert D.sample(qs, pairs, seed=1) != s1
    with pytest.raises(ValueError):
        D.sample(qs, [dict(pairs[0], kind="contradiction")])


def test_run_order_alternates_inserts_controls_and_puts_class_i_last_with_arm_n_only():
    smp = {"target": {D.KU: [f"k{i}" for i in range(9)], D.CR: [f"r{i}" for i in range(6)]},
           "control": {c: [f"{c[:3]}{i}" for i in range(5)] for c in D.CONTROL_CATEGORIES}}
    classes = {q: "D" for q in [f"k{i}" for i in range(9)] + [f"r{i}" for i in range(6)]}
    classes.update({q: "D" for c, ids in smp["control"].items() for q in ids[:2]})
    classes.update({q: "I" for c, ids in smp["control"].items() for q in ids[2:]})
    classes["k8"] = classes["r5"] = "I"
    order = D.run_order(smp, classes)
    ids = [e["qa_id"] for e in order]
    assert len(ids) == len(set(ids)) == 15 + 35 and [e["position"] for e in order] == list(range(1, 51))
    assert ids[:5] == ["k0", "r0", "k1", "r1", "abs0"]                 # 4 targets alternate KU, CR, then a control
    assert ids[5:10] == ["k2", "r2", "k3", "r3", "inf0"]               # categories cycle
    first_i = next(i for i, e in enumerate(order) if e["class"] == "I")
    assert all(e["class"] == "I" for e in order[first_i:]) and all(e["class"] == "D" for e in order[:first_i])
    assert all(e["arms"] == ["N"] for e in order[first_i:]) and order[0]["arms"] == ["N", "T", "S"]
    assert order[0]["kind"] == "ku" and order[1]["kind"] == "cr" and order[4]["kind"] == "control"
    with pytest.raises(ValueError):
        D.run_order(smp, {})


def test_prompt_class():
    assert D.prompt_class({"N": "a", "T": "a", "S": "a"}) == "I"
    assert D.prompt_class({"N": "a", "T": "a", "S": "b"}) == "D"


# ------------------------------------------------------------------------------------------------ the run (fake chat)
class FakeBackend:
    api = "fake"

    def __init__(self, responder, model="fake"):
        self.model, self.responder, self.calls, self.lock = model, responder, 0, threading.Lock()

    def identity(self):
        return {"api": self.api, "model": self.model, "digest": "test"}

    def request(self, messages, *, max_tokens, json_mode, think, temperature):
        with self.lock:
            self.calls += 1
        text = self.responder(messages, {"max_tokens": max_tokens, "json_mode": json_mode, "think": think})
        return Completion(text=text, prompt_tokens=10, completion_tokens=5, seconds=0.01, finish_reason="stop")


def scores_json(m, p):          # the synthetic questions have two rubric items
    return json.dumps({"scores": [{"index": i, "score": 1.0, "reason": "r"} for i in range(2)]})


def make_chats(tmp_path, reader_resp=None, judge_resp=None):
    cache = CallCache(tmp_path / "calls.sqlite")
    rb = FakeBackend(reader_resp or (lambda m, p: "answer " + hashlib.sha1(m[0]["content"].encode()).hexdigest()[:8]),
                     "reader")
    jb = FakeBackend(judge_resp or scores_json, "judge")
    return CachedChat(rb, cache), CachedChat(jb, cache), rb, jb


def question(i, category="knowledge_update"):
    return {"qa_id": f"beam_100k:conv-1:{category}:{i}", "user_id": "beam_100k:conv-1", "query": f"What is the budget {i}?",
            "category": category, "answer": "x", "evidence": [], "governance": None, "_abstention": False,
            "_rubric": ["LLM response should state: A", "LLM response should state: B"]}


def context(q, lines):
    """lines: arm -> list of strings (None: same as arm N)."""
    items = [Item(f"[2024-01-01 00:00] item {j} of {q['qa_id']}", [f"u:b1:m{j}"], 0.5) for j in range(4)]
    ctx = {"qa_id": q["qa_id"], "items": [i.as_dict() for i in items], "lines": {}, "prompt_sha": {}}
    for arm in D.ARMS:
        ls = lines.get(arm) or lines["N"]
        its = [Item(c, [f"mem:x{k}"], 0.1) for k, c in enumerate(ls)]
        ctx["lines"][arm] = [i.as_dict() for i in its]
        p = reader_mod.build_prompt("beam_100k", q, items + its, BR.BUDGET, top_k=BR.TOP_K)
        assert p.n_kept == len(items) + len(its)
        ctx["prompt_sha"][arm] = D.sha(p.prompt)
    return ctx


@pytest.fixture(scope="module")
def _world_once():
    return build_world()


@pytest.fixture
def world(_world_once):
    return copy.deepcopy(_world_once)


def build_world():
    qs = [question(i) for i in range(4)] + [question(9, "contradiction_resolution")]
    ctxs = {
        qs[0]["qa_id"]: context(qs[0], {"N": ["[Memory] a (said 2024-01-01)"], "T": ["[Memory timeline] a -> b"],
                                        "S": ["[Memory update] was: a; now: b"]}),
        qs[1]["qa_id"]: context(qs[1], {"N": ["[Memory] c (said 2024-01-01)"], "T": None,           # T == N
                                        "S": ["[Memory update] was: c; now: d"]}),
        qs[2]["qa_id"]: context(qs[2], {"N": ["[Memory] e (said 2024-01-01)"]}),                    # all identical
        qs[3]["qa_id"]: context(qs[3], {"N": ["[Memory] f"], "T": ["[Memory] g"], "S": ["[Memory] h"]}),
        qs[4]["qa_id"]: context(qs[4], {"N": ["[Memory] i"], "T": ["[Memory] j"], "S": ["[Memory] k"]}),
    }
    classes = {q["qa_id"]: D.prompt_class(ctxs[q["qa_id"]]["prompt_sha"]) for q in qs}
    assert [classes[q["qa_id"]] for q in qs] == ["D", "D", "I", "D", "D"]
    order = [{"qa_id": q["qa_id"], "kind": "ku" if q["category"] == "knowledge_update" else "cr", "category": q["category"],
              "class": classes[q["qa_id"]], "position": n, "arms": ["N", "T", "S"] if classes[q["qa_id"]] == "D" else ["N"]}
             for n, q in enumerate([qs[0], qs[1], qs[3], qs[4], qs[2]], 1)]
    return qs, {q["qa_id"]: q for q in qs}, ctxs, order


def test_run_loop_chunks_reuses_equal_prompts_resumes_and_is_free_on_rerun(tmp_path, world):
    qs, qmap, ctxs, order = world
    rc, jc, rb, jb = make_chats(tmp_path)
    rows_path, err_path = tmp_path / "rows.jsonl", tmp_path / "failed.jsonl"
    res = BR.run_loop(order, ctxs, qmap, rc, jc, rows_path, err_path, chunk=2, concurrency=1)
    assert res == {"chunks": 3, "questions_attempted": 5, "failed_rows": 0, "questions_left": 0}
    # reader calls: q0 N,T,S; q1 N,S (T reuses N); q3 3; q4 3; class-I q2 only N -> 3 + 2 + 3 + 3 + 1
    assert rb.calls == 12 and jb.calls == 12
    rows = BR.read_rows(rows_path)
    assert len(rows) == 3 + 3 + 3 + 3 + 1
    t = rows[(qs[1]["qa_id"], "T")]
    assert t["reused_from"] == "N" and t["answer"] == rows[(qs[1]["qa_id"], "N")]["answer"] and t["t_reader_s"] == 0.0
    assert rows[(qs[1]["qa_id"], "N")]["kind"] == "ku" and rows[(qs[1]["qa_id"], "N")]["cls"] == "D"
    assert (qs[2]["qa_id"], "T") not in rows and rows[(qs[2]["qa_id"], "N")]["position"] == 5
    assert all(r["n_kept"] == r["n_items"] for r in rows.values()) and all(r["context_fallback"] is None for r in rows.values())
    # resume: nothing left, no call
    res = BR.run_loop(order, ctxs, qmap, rc, jc, rows_path, err_path, chunk=2)
    assert res["chunks"] == 0 and rb.calls == 12 and jb.calls == 12
    # a fresh rows file with the same cache costs no model call
    rows2 = tmp_path / "rows2.jsonl"
    BR.run_loop(order, ctxs, qmap, rc, jc, rows2, err_path, chunk=3, concurrency=3)
    assert rb.calls == 12 and jb.calls == 12 and len(BR.read_rows(rows2)) == len(rows)
    assert {k: r["answer"] for k, r in BR.read_rows(rows2).items()} == {k: r["answer"] for k, r in rows.items()}


def test_limit_max_minutes_and_chunk_boundaries(tmp_path, world):
    qs, qmap, ctxs, order = world
    rc, jc, rb, jb = make_chats(tmp_path)
    rows_path, err_path = tmp_path / "rows.jsonl", tmp_path / "failed.jsonl"
    res = BR.run_loop(order, ctxs, qmap, rc, jc, rows_path, err_path, chunk=2, limit=3)
    assert res["chunks"] == 2 and res["questions_attempted"] == 3 and res["questions_left"] == 2
    t = {"v": 0.0}

    def clock():
        t["v"] += 120.0                                   # two minutes pass with every look at the clock
        return t["v"]
    res = BR.run_loop(order, ctxs, qmap, rc, jc, rows_path, err_path, chunk=1, max_minutes=3, clock=clock)
    assert res["chunks"] == 1 and res["questions_left"] == 1             # started one chunk, then stopped at a boundary
    res = BR.run_loop(order, ctxs, qmap, rc, jc, rows_path, err_path, chunk=1)
    assert res["questions_left"] == 0


def test_a_failed_reader_call_is_retried_next_time_and_never_written_as_a_row(tmp_path, world):
    qs, qmap, ctxs, order = world
    bad = {"on": True}

    def reader(m, p):
        if bad["on"] and "What is the budget 1?" in m[0]["content"] and "[Memory] c" in m[0]["content"]:
            raise RuntimeError("timeout")
        return "an answer"
    rc, jc, rb, jb = make_chats(tmp_path, reader_resp=reader)
    rows_path, err_path = tmp_path / "rows.jsonl", tmp_path / "failed.jsonl"
    BR.run_loop(order, ctxs, qmap, rc, jc, rows_path, err_path, chunk=5)
    rows = BR.read_rows(rows_path)
    assert (qs[1]["qa_id"], "N") not in rows and (qs[1]["qa_id"], "T") not in rows and (qs[1]["qa_id"], "S") in rows
    failed = [json.loads(l) for l in err_path.read_text().splitlines()]
    assert {(f["qa_id"], f["arm"]) for f in failed} == {(qs[1]["qa_id"], "N"), (qs[1]["qa_id"], "T")}
    assert any(f["error"].startswith("reader: RuntimeError") for f in failed)
    before = rb.calls
    bad["on"] = False
    res = BR.run_loop(order, ctxs, qmap, rc, jc, rows_path, err_path, chunk=5)
    assert rb.calls == before + 1 and res["questions_left"] == 0           # only q1's N is read again; T reuses it
    rows = BR.read_rows(rows_path)
    assert rows[(qs[1]["qa_id"], "T")]["reused_from"] == "N" and len(rows) == 13


def test_an_unusable_chunk_aborts_and_a_judge_parse_error_is_a_final_zero(tmp_path, world):
    qs, qmap, ctxs, order = world

    def boom(m, p):
        raise RuntimeError("server down")
    rc, jc, *_ = make_chats(tmp_path, reader_resp=boom)
    with pytest.raises(BR.RunAborted):
        BR.run_loop(order, ctxs, qmap, rc, jc, tmp_path / "r.jsonl", tmp_path / "f.jsonl", chunk=2)
    assert not (tmp_path / "r.jsonl").exists()
    rc, jc, rb, jb = make_chats(tmp_path, judge_resp=lambda m, p: "not json")
    BR.run_loop(order, ctxs, qmap, rc, jc, tmp_path / "r2.jsonl", tmp_path / "f2.jsonl", chunk=5)
    rows = BR.read_rows(tmp_path / "r2.jsonl")
    assert len(rows) == 13 and all(r["score"] == 0.0 and r["judge_status"] == "parse_error" for r in rows.values())
    assert BR.run_loop(order, ctxs, qmap, rc, jc, tmp_path / "r2.jsonl", tmp_path / "f2.jsonl")["chunks"] == 0


def test_prompt_drift_is_a_failure_not_a_row(tmp_path, world):
    qs, qmap, ctxs, order = world
    ctxs[qs[0]["qa_id"]]["prompt_sha"]["T"] = "0" * 16
    rc, jc, *_ = make_chats(tmp_path)
    BR.run_loop(order, ctxs, qmap, rc, jc, tmp_path / "r.jsonl", tmp_path / "f.jsonl", chunk=5)
    failed = [json.loads(l) for l in (tmp_path / "f.jsonl").read_text().splitlines()]
    assert [(f["qa_id"], f["arm"]) for f in failed] == [(qs[0]["qa_id"], "T")] and failed[0]["error"].startswith("drift")


def test_reader_and_judge_parameters_are_tier1_s(tmp_path, world):
    qs, qmap, ctxs, order = world
    seen = []

    def reader(m, p):
        seen.append(("reader", p, m[0]["content"]))
        return "an answer " + hashlib.sha1(m[0]["content"].encode()).hexdigest()[:8]

    def judge(m, p):
        seen.append(("judge", p))
        return scores_json(m, p)
    rc, jc, *_ = make_chats(tmp_path, reader_resp=reader, judge_resp=judge)
    BR.run_loop(order[:1], ctxs, qmap, rc, jc, tmp_path / "r.jsonl", tmp_path / "f.jsonl", chunk=1)
    r = [s for s in seen if s[0] == "reader"]
    assert all(s[1] == {"max_tokens": 512, "json_mode": False, "think": False} for s in r)
    assert all(s[1] == {"max_tokens": 1024, "json_mode": True, "think": False} for s in seen if s[0] == "judge")
    assert [s[0] for s in seen] == ["reader"] * 3 + ["judge"] * 3                   # all reads, then all judge calls
    prompt = r[0][2]
    assert prompt.index("item 3 of") < prompt.index("[Memory] a (said 2024-01-01)") < prompt.index("QUESTION:")


def test_script_run_subcommand_end_to_end_with_a_fake_backend(tmp_path, world, monkeypatch):
    import rd1_b as S
    qs, qmap, ctxs, order = world
    (tmp_path / "var").mkdir()
    (tmp_path / "var" / "contexts.jsonl").write_text("".join(json.dumps(c) + "\n" for c in ctxs.values()))
    (tmp_path / "order.json").write_text(json.dumps(order))
    rc, jc, rb, jb = make_chats(tmp_path)
    monkeypatch.setattr(S, "CONTEXTS", tmp_path / "var" / "contexts.jsonl")
    monkeypatch.setattr(S, "ORDER", tmp_path / "order.json")
    monkeypatch.setattr(S, "ROWS", tmp_path / "var" / "rows.jsonl")
    monkeypatch.setattr(S, "ERRORS", tmp_path / "var" / "failed.jsonl")
    monkeypatch.setattr(S, "questions", lambda: list(qmap.values()))
    monkeypatch.setattr(S.BR, "make_chats", lambda path: (rc, jc))
    assert S.main(["run", "--concurrency", "2", "--limit", "4"]) == 0
    assert len(BR.read_rows(tmp_path / "var" / "rows.jsonl")) == 3 + 3 + 3 + 3
    assert S.main(["run"]) == 0 and len(BR.read_rows(tmp_path / "var" / "rows.jsonl")) == 13
    monkeypatch.setattr(S, "METRICS", tmp_path / "m.json")
    monkeypatch.setattr(S, "REPORT", tmp_path / "r.md")
    S.main(["report"])
    m = json.loads((tmp_path / "m.json").read_text())
    assert m["completed_prefix"] == 5 and m["class_D_done"] == 4 and m["complete"]


# ------------------------------------------------------------------------------------------------ the report
def fake_rows(order, scores):
    rows = {}
    for e in order:
        for arm in e["arms"]:
            s = scores[e["qa_id"]][arm]
            rows[(e["qa_id"], arm)] = {"qa_id": e["qa_id"], "arm": arm, "score": s, "answer": f"a{s}",
                                       "judge_status": "ok", "t_reader_s": 1.0, "t_judge_s": 2.0}
    return rows


def test_metrics_prefix_class_i_zero_and_contrasts():
    order = [{"qa_id": f"ku{i}", "kind": "ku", "class": "D", "position": i + 1, "arms": ["N", "T", "S"]} for i in range(4)]
    order += [{"qa_id": f"cr{i}", "kind": "cr", "class": "D", "position": 5 + i, "arms": ["N", "T", "S"]} for i in range(2)]
    order += [{"qa_id": "c0", "kind": "control", "class": "D", "position": 7, "arms": ["N", "T", "S"]},
              {"qa_id": "ku9", "kind": "ku", "class": "I", "position": 8, "arms": ["N"]},
              {"qa_id": "c9", "kind": "control", "class": "I", "position": 9, "arms": ["N"]}]
    sc = {f"ku{i}": {"N": 0.0, "T": 0.5, "S": 1.0} for i in range(4)}
    sc.update({f"cr{i}": {"N": 1.0, "T": 1.0, "S": 0.5} for i in range(2)})
    sc.update({"c0": {"N": 0.5, "T": 0.5, "S": 0.5}, "ku9": {"N": 1.0}, "c9": {"N": 0.0}})
    rows = fake_rows(order, sc)
    m = BR.build_metrics(order, rows)
    assert m["completed_prefix"] == 9 and m["class_D_done"] == 7 and m["complete"] and m["rows"] == {"N": 9, "T": 7, "S": 7}
    ST = m["contrasts_all"]["TARGET"]["S-T"]
    assert ST["n"] == 7 and ST["better"] == 4 and ST["worse"] == 2 and ST["same"] == 1      # 6 class-D + the class-I target
    assert ST["mean_x100"] == pytest.approx(100 * (4 * 0.5 - 2 * 0.5) / 7, abs=0.01)
    assert m["contrasts_class_D_only"]["TARGET"]["S-T"]["n"] == 6
    assert m["contrasts_all"]["KU"]["T-N"]["mean_x100"] == pytest.approx(100 * 4 * 0.5 / 5, abs=0.01)
    assert m["contrasts_all"]["CONTROL"]["S-N"]["n"] == 2 and m["contrasts_all"]["CONTROL"]["S-N"]["same"] == 2
    assert m["answers_differ"] == {"n_class_D_done": 7, "N_vs_T": 4, "T_vs_S": 6, "N_vs_S": 6}
    assert m["levels_x100"]["class_D_run"]["n"] == 7 and m["levels_x100"]["N_all_rows"]["n"] == 9
    lo, hi = ST["ci95_x100"]
    assert lo <= ST["mean_x100"] <= hi
    # an incomplete prefix: the order stops at the first question without all its arms
    del rows[("ku1", "S")]
    m2 = BR.build_metrics(order, rows)
    assert m2["completed_prefix"] == 1 and m2["class_D_done"] == 1 and not m2["complete"]
    text = BR.render_report(m)
    assert "| TARGET | S-T | 7 |" in text and "ku0" in text


def test_report_text_has_no_answer_or_question_text(tmp_path):
    order = [{"qa_id": "ku0", "kind": "ku", "class": "D", "position": 1, "arms": ["N", "T", "S"]}]
    rows = fake_rows(order, {"ku0": {"N": 0.0, "T": 1.0, "S": 1.0}})
    rows[("ku0", "N")]["answer"] = "SECRET ANSWER TEXT"
    rows[("ku0", "N")]["question"] = "SECRET QUESTION TEXT"
    m = BR.build_metrics(order, rows)
    blob = json.dumps(m) + BR.render_report(m)
    assert "SECRET" not in blob
