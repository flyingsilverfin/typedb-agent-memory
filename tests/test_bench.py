"""E0 benchmark: heuristics, metrics on synthetic stores, the protocol scorer and the frozen label files (no model,
no server)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from tam.bench import labels as L
from tam.bench import protocol as PR
from tam.bench import score as SC
from tam.bench import speech as SP
from tam.bench import stores as ST

BENCH = Path(__file__).resolve().parent.parent / "bench/extraction"


# ------------------------------------------------------------------------------------------------ heuristics
@pytest.mark.parametrize("text,act", [
    ("Dana Lee: Do I need to inform the beneficiaries?", "question"),
    ("Dana Lee: Can you help me write a cover letter for the job?", "request"),
    ("Dana Lee: I moved to Munich last week. My new job starts in May.", "assertion"),
    ("Dana Lee: I moved to Munich last week. Can you suggest some cafes?", "mixed"),
    ("User: Here is the transcript of my interview:\n" + "\n".join(
        f"Interviewer: question {i} about the project and the plans?\nGuest: a long answer number {i} about work."
        for i in range(12)), "pasted"),
])
def test_message_act(text, act):
    assert SP.message_act(text) == act


def test_message_act_ignores_code_and_trailer():
    t = "Craig: I'm using Flask 2.3 for my budget tracker. ```python\nprint('x')\n``` ->-> 1,1"
    assert SP.message_act(t) == "assertion"


def test_numbered_names():
    assert SP.numbered_names("The sprint 1 deadline and Sprint-2 review, the first phase, Q3 goals") == {
        ("sprint", 1), ("sprint", 2), ("phase", 1), ("q", 3)}
    assert SP.numbered_names("I spent 3 days on it") == set()


def test_number_drop():
    ev = ["My sprint 1 deadline is April 1 and sprint 2 ends April 20."]
    m = {"text": "The sprint 1 deadline is April 1.", "slot": "sprint|deadline", "subject": "sprint", "tags": None}
    r = SP.number_drop(m, ev)
    assert r and not r["identity_keeps"] and r["text_keeps"]
    m2 = dict(m, slot="sprint_1|deadline", subject="sprint_1")
    assert SP.number_drop(m2, ev)["identity_keeps"]
    m3 = dict(m, slot="user|first_sprint_deadline", subject="user")
    assert SP.number_drop(m3, ev)["identity_keeps"]
    assert SP.number_drop({"text": "Likes tea.", "slot": "user|drink", "subject": "user"}, ev) is None


def test_assistant_sourced():
    assert SP.assistant_sourced("The user wants to visit Kyoto and Osaka.", ["I want to visit Japan."],
                                ["Consider Kyoto, Osaka and Nara."], set()) == ["Kyoto", "Osaka"]
    assert SP.assistant_sourced("The user visits Kyoto.", ["I'm going to Kyoto."], ["Kyoto is lovely."], set()) == []


# ------------------------------------------------------------------------------------------------ metrics
class FakeVec(SC.Vectors):
    def __init__(self, table: dict):
        super().__init__(emb=None)
        self.v = {k: np.asarray(v, dtype=np.float64) / np.linalg.norm(v) for k, v in table.items()}

    def need(self, texts):
        pass


def _mem(mid, text, ev, slot, tags=None):
    return {"mid": mid, "text": text, "evidence": ev, "slot": slot, "key": slot, "subject": slot.split("|")[0],
            "subjects": [], "tags": tags, "kind": "fact", "card": "one", "value": ""}


def test_pair_metrics_slot_and_cosine():
    u = "beam_100k:conv-1"
    mems = [_mem("m1", "deadline april 1", ["beam_100k:conv-1:b1:m0"], "sprint_1|deadline"),
            _mem("m2", "deadline april 5", ["beam_100k:conv-1:b2:m4#p1"], "sprint_1|deadline"),
            _mem("m3", "uses flask", ["beam_100k:conv-1:b1:m2"], "app|framework")]
    vec = FakeVec({"deadline april 1": [1, 0.1, 0], "deadline april 5": [1, 0.2, 0], "uses flask": [0, 0, 1]})
    dumps = {u: {"user_id": u, "memories": mems, "retractions": []}}
    pairs = [{"id": "p1", "user": u, "kind": "knowledge_update", "split": "odd",
              "side_a": ["beam_100k:conv-1:b1:m0"], "side_b": ["beam_100k:conv-1:b2:m4"]},
             {"id": "p2", "user": u, "kind": "contradiction", "split": "odd",
              "side_a": ["beam_100k:conv-1:b9:m9"], "side_b": ["beam_100k:conv-1:b1:m2"]}]
    r = SC.pair_metrics(dumps, vec, pairs, seeds=3)
    assert r["all"]["covered"] == 1
    assert r["all"]["K/slot"]["r@1"] == 0.5 and r["all"]["T"]["mrr"] == 0.5
    assert r["knowledge_update"]["H/pseudo"]["r@1"] == 1.0


def test_slot_agreement(monkeypatch):
    u = "beam_100k:conv-1"
    mems = [_mem("x1", "api time 250", ["e1"], "user|response_time"),
            _mem("x2", "homepage time 150", ["e2"], "user|response_time"),
            _mem("x3", "api time 300", ["e3"], "dashboard_api|response_time"),
            _mem("x4", "unrelated", ["e3"], "user|response_time")]
    vec = FakeVec({"api time 250": [1, 0, 0], "homepage time 150": [0, 1, 0], "api time 300": [1, 0.1, 0],
                   "unrelated": [0, 0, 1], "A": [1, 0, 0], "B": [0, 1, 0], "C": [1, 0.1, 0]})
    anchors = {"a1": "A", "b1": "B", "c1": "C"}
    monkeypatch.setattr(L, "anchor_text", lambda store, user, mid: anchors[mid])
    j = lambda a, b: [{"source": "n2-x", "store": "b1", "a_mid": a, "b_mid": b}]  # noqa: E731
    pairs = [{"id": "s1", "user": u, "a": ["e1"], "b": ["e2"], "label": "different", "judgments": j("a1", "b1")},
             {"id": "s2", "user": u, "a": ["e1"], "b": ["e3"], "label": "same", "judgments": j("a1", "c1")}]
    r = SC.slot_agreement({u: {"memories": mems, "retractions": []}}, vec, pairs, "b1")
    sv = r["same_vs_not"]
    # s1: different things under one generic slot (false merge); s2: aligned to x3 (cosine), a different slot (split)
    assert sv["n"] == 2 and sv["same_slot"] == 1 and sv["precision"] == 0.0 and sv["recall"] == 0.0
    assert r["any_shared_slot_same_vs_not"]["recall"] == 1.0          # x1 and x4 share a slot: "any" is loose


def test_protocol_sampling_and_score():
    mems = [{"mid": f"m{i:02d}", "kind": k} for i, k in enumerate(["fact"] * 12 + ["preference"] * 4 + ["event"])]
    a = PR.sample_user(mems, 5, random.Random(0))
    b = PR.sample_user(list(reversed(mems)), 5, random.Random(0))
    assert [m["mid"] for m in a] == [m["mid"] for m in b] and len(a) == 5
    assert {m["kind"] for m in a} >= {"fact", "preference"}
    key = {"memories": {"M01": {"version": "new"}, "M02": {"version": "new"},
                        "M03": {"version": "control", "earlier_label": "wrong"}}}
    la = {"M01": ["correct", [], False], "M02": ["partly", ["key-too-generic"], False], "M03": ["wrong", [], False]}
    lb = {"M01": ["wrong", ["request-as-fact"], True], "M02": ["partly", [], False], "M03": ["partly", [], False]}
    r = PR.score(key, {"a": la, "b": lb})
    assert r["stricter"]["new"]["wrong"] == 1 and r["stricter"]["new"]["partly"] == 1
    assert r["agreement"] == {"label": 1, "n": 3} and r["gate_wrong_le_10pct"] is False
    assert r["a"]["controls_agree"] == 1 and r["b"]["controls_agree"] == 0


def test_normalise_store_contract():
    d = ST.normalise({"memories": [{"mid": "a", "text": "t", "evidence": ["x:m1"], "key": "proj|deadline#2"}]})
    m = d["memories"][0]
    assert m["slot"] == "proj|deadline" and m["subject"] == "proj" and m["tags"] is None and m["kind"] == "fact"


# ------------------------------------------------------------------------------------------------ frozen label files
needs_labels = pytest.mark.skipif(not (BENCH / "manifest.json").exists(), reason="labels not built")


@needs_labels
def test_label_files_counts_and_no_text():
    rel = L.load("relation_pairs")["pairs"]
    assert sum(p["dataset"] == "beam_100k" for p in rel) == 80
    assert sum(p["dataset"] == "longmemeval_s" for p in rel) == 70
    assert sum(1 for p in rel if not (p["side_a"] and p["side_b"])) <= 1     # one BEAM pair cites no message
    same = L.load("same_thing")["pairs"]
    assert len(same) > 500
    assert all(not ({ST.base_id(x) for x in p["a"]} & {ST.base_id(x) for x in p["b"]}) for p in same)
    allowed = {"id", "dataset", "user", "kind", "qa_id", "side_a", "side_b", "split", "source"}
    assert all(set(p) <= allowed for p in rel)
    assert all(set(p) <= {"id", "user", "a", "b", "label", "n_judgments", "agreement", "judgments"} for p in same)
    def keys(x):
        if isinstance(x, dict):
            for k, v in x.items():
                yield k
                yield from keys(v)
        elif isinstance(x, list):
            for v in x:
                yield from keys(v)
    for name in ("relation_pairs", "same_thing", "speech_acts", "attribution"):
        ks = set(keys(L.load(name)))
        assert not ks & {"text", "content", "question", "reason", "reasons", "query", "answer"}, name
    man = json.loads((BENCH / "manifest.json").read_text())
    assert man["counts"]["relation_pairs"]["beam_100k:contradiction"] == 40
