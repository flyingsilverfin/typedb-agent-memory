"""Current-state lines and the extractor's validation, without a model server."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np

from tam.models import ChatResult
from tam.tier1.items import Item
from tam.typed.extract import ChunkMessage, Extractor, validate
from tam.typed.render import StoreView, current_state_lines, prepend, render_memory
from tam.typed.resolve import MessageRef, Statement, TypedStore


def _store() -> TypedStore:
    s = TypedStore("u1")
    t1 = dt.datetime(2026, 3, 3, tzinfo=dt.timezone.utc)
    t2 = dt.datetime(2026, 6, 9, tzinfo=dt.timezone.utc)
    s.apply([Statement("fact", "The user lives in Berlin.", "user|home_city", "Berlin", evidence=[0]),
             Statement("fact", "The user implemented a Flask homepage route.", "user|flask_routes", "yes",
                       evidence=[0])], [MessageRef("m0", t1, 0)])
    s.apply([Statement("fact", "The user lives in Munich.", "user|home_city", "Munich", time_expr="last week",
                       start="2026-06-01", precision="week", evidence=[0]),
             Statement("fact", "The user has never written Flask routes.", "user|flask_routes", "never",
                       tense="ever", evidence=[0])], [MessageRef("m1", t2, 1)])
    return s


def test_render_supersession_and_conflict_lines():
    view = StoreView(_store().dump())
    by_value = {m["value"]: m for m in view.current()}
    assert set(by_value) == {"Munich", "yes", "never"}
    line = render_memory(view, by_value["Munich"])
    assert line == ("[Memory, current since week of 2026-06-01] The user lives in Munich. Stated 2026-06-09. "
                    "Earlier: The user lives in Berlin (stated 2026-03-03; replaced week of 2026-06-01).")
    line = render_memory(view, by_value["never"], conflict_style="versus")
    assert line.startswith("[Memory, CONFLICT")
    assert "Versus: The user implemented a Flask homepage route (stated 2026-03-03)." in line
    line = render_memory(view, by_value["never"])
    assert line == ("[Memory, CONTRADICTION: the user said both of these, and they cannot both be true] "
                    'The user said: "The user implemented a Flask homepage route" (stated 2026-03-03). '
                    'The user also said: "The user has never written Flask routes" (stated 2026-06-09).')


def test_lines_rank_by_cosine_and_fold_conflicts():
    view = StoreView(_store().dump())
    mids = [m["mid"] for m in view.current()]
    vecs = {mid: np.eye(4, dtype=np.float32)[i] for i, mid in enumerate(mids)}
    q = np.array([0.1, 0.9, 0.5, 0.0], dtype=np.float32)
    lines = current_state_lines(view, q, vecs, n=10)
    assert len(lines) == 2                     # the conflict pair is one line
    assert lines[0].score >= lines[1].score


def test_prepend_takes_budget_from_the_end_and_drops_suppressed():
    lines = current_state_lines(StoreView(_store().dump()), np.ones(4, dtype=np.float32) / 2,
                                {m["mid"]: np.ones(4, dtype=np.float32) / 2 for m in _store().dump()["memories"]},
                                n=1)
    items = [Item("x " * 10, ["a"]), Item("y " * 10, ["b"]), Item("z " * 10, ["c"])]
    count = lambda text: len(text.split())   # noqa: E731
    full = prepend([], items, budget=100, count=count)
    assert [i.message_ids for i in full] == [["a"], ["b"], ["c"]]
    out = prepend(lines, items, budget=count(lines[0].content) + 4 + 2 * 14, count=count)
    assert [i.message_ids[0][:4] for i in out] == ["mem:", "a", "b"]
    out = prepend(lines, items, budget=None, suppressed={"b"}, count=count)
    assert [i.message_ids for i in out][1:] == [["a"], ["c"]]
    assert len(prepend(lines, [Item("w", [str(k)]) for k in range(120)], count=count)) == 100


def test_validate_fixes_and_drops():
    doc = {"statements": [
        {"kind": "fact", "text": "The user lives in Lisbon.", "key": "user|home_city", "value": "Lisbon",
         "card": "one", "neg": False, "tense": "current", "time": {"expr": None, "start": "2026-01-10",
                                                                    "end": None, "prec": "day"},
         "correction": False, "targets": [], "ev": [0, 7], "subjects": ["Lisbon"]},
        {"kind": "opinion", "text": "x", "key": "k", "value": "v"},
        {"kind": "retraction", "text": "Forget my address.", "key": "user|address", "value": "", "card": "one",
         "neg": False, "tense": "current", "time": None, "correction": False, "targets": [], "ev": [1],
         "subjects": []},
    ]}
    stmts, issues = validate(doc, n_msgs=2)
    assert [s.kind for s in stmts] == ["fact", "retraction"]
    assert stmts[0].start is None and stmts[0].evidence == [0]      # a date without a phrase is not kept
    assert stmts[1].targets == ["user|address"]
    assert any("dropped" in i for i in issues)


class FakeChat:
    model = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.seen = None

    def chat(self, messages, **kw):
        self.seen = (messages, kw)
        return ChatResult(json.dumps(self.reply), 100, 20, 0.01)


def test_extractor_prompt_carries_keys_dates_and_caps():
    fake = FakeChat({"statements": []})
    msgs = [ChunkMessage("Dana Lee: I moved. ->-> 1,4", "user", "2024-03-15"),
            ChunkMessage("Assistant: " + "a" * 900, "assistant", "2024-03-15")]
    ex = Extractor(chat=fake).extract(msgs, ["user|home_city = Lisbon"], "Dana Lee")
    assert ex.statements == []
    prompt = fake.seen[0][-1]["content"]
    assert "USER NAME: Dana Lee" in prompt and "user|home_city = Lisbon" in prompt
    assert "[0] (2024-03-15) Dana Lee: I moved." in prompt and "->->" not in prompt
    assert "...[cut]" in prompt
    assert fake.seen[1]["json_schema"]["required"] == ["statements"]


def test_echoes_of_the_key_list_are_dropped_unless_the_message_says_it():
    from tam.typed.extract import drop_echoes
    from tam.typed.resolve import statement_key
    msgs = [ChunkMessage("Craig Baker: I'm debugging the CSS box model in Chrome DevTools v112.", "user", "2024-03-15"),
            ChunkMessage("Craig Baker: The meeting is still at 9 in CET, and the first sprint has 3 tasks left.",
                         "user", "2024-03-15")]
    echo = Statement("fact", "Craig Baker's meeting timezone is CET.", "user|meeting_timezone", "CET", evidence=[0])
    said = Statement("fact", "Craig Baker's meeting timezone is CET.", "user|meeting_timezone", "CET", evidence=[1])
    num = Statement("fact", "Craig Baker's project has 3 sprints.", "user|project_sprint_count", "3", evidence=[0])
    new = Statement("fact", "Craig Baker uses Chrome DevTools v112.", "user|devtools_version", "v112", evidence=[0])
    known = {statement_key(s)[1:] for s in (echo, num)}
    stmts = [echo, said, num, new]
    notes = drop_echoes(stmts, msgs, known)
    assert stmts == [said, new] and len(notes) == 2


def test_ordering_questions_get_lines_in_date_order():
    from tam.typed.render import is_ordering
    view = StoreView(_store().dump())
    vecs = {m["mid"]: np.eye(4, dtype=np.float32)[i] for i, m in enumerate(view.current())}
    q = np.array([0.0, 1.0, 0.5, 0.0], dtype=np.float32)       # Munich (2026-06-09) ranks first
    by_score = current_state_lines(view, q, vecs, n=10)
    by_date = current_state_lines(view, q, vecs, n=10, order="date")
    assert by_score[0].content.startswith("[Memory, current since week of 2026-06-01] The user lives in Munich")
    assert by_date[0].content.startswith("[Memory, CONTRADICTION")         # dated by its 2026-03-03 side
    assert [l.mid for l in by_date] == [l.mid for l in reversed(by_score)]
    assert current_state_lines(view, q, vecs, order="omit") == []
    assert is_ordering("Can you list the order in which I brought up the features?")
    assert not is_ordering("What is my sprint deadline?")


def test_timeline_lines_list_values_in_the_order_said():
    from tam.typed.render import timeline_lines
    view = StoreView(_store().dump())
    vecs = {m["mid"]: np.ones(4, dtype=np.float32) / 2 for m in view.dump["memories"]}
    lines = timeline_lines(view, np.ones(4, dtype=np.float32) / 2, vecs, n=10)
    text = {l.content.split(":")[0] + ":" + l.content.split(":")[1] for l in lines}
    city = next(l.content for l in lines if "home city" in l.content)
    assert city == ("[Memory timeline] user: home city: Berlin (said 2026-03-03) → "
                    "Munich (from week of 2026-06-01; said 2026-06-09, latest)")
    flask = next(l.content for l in lines if "flask routes" in l.content)
    assert "The user has never written Flask routes (said 2026-06-09, latest)" in flask and text
