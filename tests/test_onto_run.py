"""O1 per-user pipeline end to end with a stub model, a stub menu and the hash embedder: three keyings of one
pass, known-fact lines with inline tags, and a replay that reproduces the stores without model calls."""
from __future__ import annotations

import json

import pytest

from tam.models import ChatResult, HashEmbedder
from tam.onto import extract as ox
from tam.onto import run as orun
from tam.onto.store import Ontology
from tests.test_onto import ROWS

T0 = 1710460800000          # 2024-03-15 UTC


def add(i, texts):
    return {"request_id": f"r{i}", "user_id": "beam_100k:conv-99", "session_id": "s",
            "messages": [{"role": r, "content": c, "timestamp": T0 + i * 86_400_000} for r, c in texts],
            "_message_ids": [f"beam_100k:conv-99:b1:m{i * 10 + j}" for j in range(len(texts))]}


ADDS = [
    add(0, [("user", "Dana Lee: The first sprint ends on April 1. I live in Lisbon."),
            ("assistant", "Assistant: Noted.")]),
    add(1, [("user", "Dana Lee: The first sprint deadline moved to April 5. Our Flask app runs version 2.3.")]),
    add(2, [("assistant", "Assistant: a long answer with no user message")]),
]


def st(text, key, value, subject, prop, cls=None, ev=(0,), updates=False):
    return {"kind": "fact", "text": text, "key": key, "value": value, "card": "one", "neg": False,
            "tense": "current", "time": None, "correction": False, "targets": [], "ev": list(ev), "subjects": [],
            "updates": updates, "subject": subject, "subject_class": cls, "property": prop}


class StubChat:
    model = "stub"

    def __init__(self):
        self.calls = []

    def chat(self, messages, **kw):
        self.calls.append(messages[-1]["content"])
        n = len(self.calls)
        if n == 1:
            rows = [st("Dana's first sprint ends on 2024-04-01.", "sprint_1|deadline", "2024-04-01", "first sprint",
                       "p1", "c1"),
                    st("Dana lives in Lisbon.", "user|home_city", "Lisbon", "Dana Lee", "p2")]
        else:
            rows = [st("Dana's first sprint deadline moved to 2024-04-05.", "first_sprint|due_date", "2024-04-05",
                       "The first sprint", "p3", "c1", updates=True),
                    st("Dana's Flask app runs version 2.3.", "flask_app|version", "2.3", "Flask app", None)]
        return ChatResult(json.dumps({"statements": rows}), 1000 + n, 100, 0.01)


class StubRetriever:
    def menu(self, msgs):
        if "moved" in msgs[0].content:          # the second Add does not retrieve end date: the known fact adds it
            return ox.Menu(props=["wd:P551", "schema:softwareVersion"], classes=["schema:Event"])
        return ox.Menu(props=["schema:endDate", "wd:P551"], classes=["schema:Event"])


@pytest.fixture()
def patched(monkeypatch, tmp_path):
    monkeypatch.setattr(orun, "load_adds", lambda uid: [json.loads(json.dumps(a)) for a in ADDS])
    return tmp_path


def run_once(out, chat=None, live=True):
    onto = Ontology.from_rows(ROWS)
    ex = ox.OntoExtractor(chat) if chat else None
    r = orun.UserRun("beam_100k:conv-99", onto, out, HashEmbedder(), StubRetriever() if live else None, ex)
    stats = r.run(log=lambda *_: None)
    return r, stats


def test_three_keyings_and_known_tags(patched):
    chat = StubChat()
    r, stats = run_once(patched, chat)
    assert stats["calls"] == 2 and stats["skipped"] == 1
    # the second prompt shows the first sprint's end date as a known fact, with an inline tag after the menu
    assert "first sprint [c1 Event] | p3 end date = 2024-04-01" in chat.calls[1]
    assert "user [c2 Person] | p1 residence = Lisbon" in chat.calls[1]   # c2: a known class, tagged inline
    d = patched / "beam_100k_conv-99"
    sts = [json.loads(l) for l in (d / "statements.jsonl").read_text().splitlines()]
    assert [s["property"] for s in sts] == ["schema:endDate", "wd:P551", "schema:endDate", None]
    k = [s["keys"] for s in sts]
    assert k[0]["o1b"] == k[2]["o1b"] == f"{sts[0]['sid']}|schema:endDate"     # "first sprint" = "The first sprint"
    assert k[0]["o1a"] == k[2]["o1a"] == "first_sprint|schema:endDate"
    assert k[0]["free"] != k[2]["free"]                                         # the free keys drifted
    assert k[1]["o1a"] == "user|wd:P551" and sts[1]["how"] == "user"
    assert k[3]["o1a"] == k[3]["o1b"] == "flask_app|version"                     # coverage gap: free key
    assert sts[2]["prop_from_known"] and sts[2]["prop_rank"] is None
    b = json.loads((d / "store_o1b.json").read_text())
    slots = {m["slot"] for m in b["memories"]}
    assert f"{sts[0]['sid']}|schema_enddate" in slots
    assert b["slot_labels"][f"{sts[0]['sid']}|schema_enddate"] == "first sprint|end date"
    # both deadlines sit in one O1b slot (whether linked depends on the "same thing?" cosine of the stub embedder)
    assert sum(m["slot"] == f"{sts[0]['sid']}|schema_enddate" for m in b["memories"]) == 2
    free = json.loads((d / "store_free.json").read_text())
    assert len({m["slot"] for m in free["memories"] if "sprint" in m["slot"]}) == 2


def test_replay_is_identical_without_calls(patched):
    run_once(patched, StubChat())
    d = patched / "beam_100k_conv-99"
    before = {v: json.loads((d / f"store_{v}.json").read_text())["memories"] for v in orun.VARIANTS}
    r, stats = run_once(patched, None, live=False)
    assert stats["calls"] == 0 and stats["replayed"] == 3
    after = {v: json.loads((d / f"store_{v}.json").read_text())["memories"] for v in orun.VARIANTS}
    assert before == after


def test_readable_dump_groups_by_slot(patched):
    run_once(patched, StubChat())
    b = json.loads((patched / "beam_100k_conv-99" / "store_o1b.json").read_text())
    rd = orun.readable_dump(b)
    labels = {m["slot"] for m in rd["memories"]}
    assert "first sprint|end date" in labels
    assert all(m["key"] == m["slot"] for m in rd["memories"] if m["card"] == "one")
