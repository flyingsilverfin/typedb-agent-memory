"""SH1: the tail pack (TAM_TAIL_PACK) and resolved dates (TAM_DATES) in the served Search (docs/SH1.md).

Pure part (no server): the flags, the packed item id, the pack against the offline arm it reproduces
(tam/r2/arms.py `pack_tail`), the annotator against DT1's `annotate_item`, anchors, the annotated token counter, the
whole pipeline against the offline arms (tam/sh1/arms.py) on random datasets, and the budget guarantee.

Server part (marked `server`, needs python -m server.ctl start; otherwise skipped): served = offline for all four flag
combinations, flags off is the S0 Search, packed items are the user's own (owner check, hidden messages), the date
anchor (UTC, and the shifted one of date-only sources, learnt from Adds and from a scan), D1 forgetting on top of both.
"""
from __future__ import annotations

import dataclasses
import json
import random
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from tam import config, tier0v2
from tam.arms.backbone import A2Arm, BackboneIndex
from tam.dt1 import resolver as RS
from tam.graph.expand import Params
from tam.r2.arms import pack_tail as offline_pack_tail
from tam.service import dates as DT
from tam.service import prior as P
from tam.service.assemble import (OutItem, PACK_PREFIX, Row, SessionLayout, TokenCounter, assemble_fit,
                                  item_message_ids, pack_id, parse_pack, render_time, window_item)
from tam.service.core import ServiceConfig, timestamp_to_datetime
from tam.sh1.arms import Sh1Expander, annotate_text

from test_assemble import _random_dataset  # noqa: I100 (tests/ is on sys.path)
from test_service_prior import _Ctx, _item_mids, _view, _with_speakers  # noqa: I100


@pytest.fixture(scope="module")
def tok():
    return TokenCounter()


PHRASES = ["yesterday", "two weeks ago", "last Saturday", "next month", "3 days ago", "last year", "last night",
           "the day before yesterday", "a few weeks ago", "this weekend", "last week", "last March", "5 years ago",
           "tomorrow", "last weekend", "several months ago"]


# ------------------------------------------------------------------------------------------------ flags
def test_flags_default_off_and_env_on(monkeypatch):
    monkeypatch.delenv("TAM_TAIL_PACK", raising=False)
    monkeypatch.delenv("TAM_DATES", raising=False)
    monkeypatch.delenv("TAM_USERTURN", raising=False)
    cfg = ServiceConfig()
    # TAM_DATES is on by default since DT3 (docs/DT3.md); the tail pack stays off
    assert not cfg.tail_pack and not cfg.tail_pack_active
    assert cfg.dates and cfg.dates_active
    assert cfg.tail_pack_config() == {"enabled": False, "active": False}
    assert cfg.dates_config()["enabled"] and cfg.dates_config()["active"]
    for v in ("1", "on", "true", "yes"):
        monkeypatch.setenv("TAM_TAIL_PACK", v)
        monkeypatch.setenv("TAM_DATES", v)
        c = ServiceConfig()
        assert c.tail_pack and c.dates and c.tail_pack_active and c.dates_active
        assert c.dates_config() == {"enabled": True, "active": True, "rules": "relative", "kinds": 21}
    for v in ("0", "off", "false", "no"):
        monkeypatch.setenv("TAM_TAIL_PACK", v)
        monkeypatch.setenv("TAM_DATES", v)
        c = ServiceConfig()
        assert not c.tail_pack and not c.dates
    monkeypatch.setenv("TAM_TAIL_PACK", "maybe")
    with pytest.raises(ValueError):
        ServiceConfig()
    monkeypatch.setenv("TAM_TAIL_PACK", "1")
    monkeypatch.setenv("TAM_DATES", "perhaps")
    with pytest.raises(ValueError):
        ServiceConfig()


def test_the_flags_are_active_only_where_they_were_measured(monkeypatch):
    monkeypatch.delenv("TAM_USERTURN", raising=False)
    # the pack is the R2 arm on top of the prior's path
    assert ServiceConfig(tail_pack=True).tail_pack_active
    assert not ServiceConfig(tail_pack=True, userturn=False).tail_pack_active
    assert not ServiceConfig(tail_pack=True, assembly="msg").tail_pack_active
    assert not ServiceConfig(tail_pack=True, keyword_weight=0.5).tail_pack_active
    # the annotation is counted by the fit assembler's rungs; the single-message assembly ignores it
    assert ServiceConfig(dates=True).dates_active
    assert ServiceConfig(dates=True, userturn=False).dates_active
    assert ServiceConfig(dates=True, keyword_weight=0.5).dates_active
    assert not ServiceConfig(dates=True, assembly="msg").dates_active


def test_relative_kinds_are_the_dt1_answer_run_set():
    import importlib.util
    spec = importlib.util.spec_from_file_location("dt1_answers_for_test", config.REPO_ROOT / "scripts" / "dt1_answers.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:   # pragma: no cover - the script's own imports are not needed here
        pytest.skip("scripts/dt1_answers.py does not import")
    assert set(DT.RELATIVE_KINDS) == set(mod.RELATIVE_KINDS) and len(DT.RELATIVE_KINDS) == 21
    # relative rules only: the completion rule (a bare "May 3" gets a year) stays off
    assert "completion" not in DT.RELATIVE_KINDS
    assert DT.Annotator(False)("[2023-05-20 10:00] See you on May 3 and the 4th of June") == \
        "[2023-05-20 10:00] See you on May 3 and the 4th of June"
    # every rule fires through the service's annotator on an example
    examples = ["yesterday", "tomorrow", "last night", "the day before yesterday", "the day after tomorrow",
                "last Monday", "last weekend", "this weekend", "last week", "next week", "last month", "next month",
                "last year", "next year", "last March", "last summer", "a few days ago", "3 days ago", "2 weeks ago",
                "4 months ago", "5 years ago"]
    fired = set()
    for ex in examples:
        for r in RS.resolve("It was " + ex + ".", date(2023, 5, 20)):
            fired.add(r.kind)
        assert "[=" in DT.Annotator(False)("[2023-05-20 10:00] It was " + ex + "."), ex
    assert fired == set(DT.RELATIVE_KINDS)


# ------------------------------------------------------------------------------------------------ the packed id
def test_pack_ids_name_every_message_and_round_trip():
    a, b, e1, e2 = "a" * 32, "b" * 32, "c" * 32, "d" * 32
    one = pack_id("msg_" + a, [e1, e2])
    win = pack_id("win_%s_%s" % (a, b), [e1, e2])
    assert one == "pack_%s+%s+%s" % (a, e1, e2) and win == "pack_%s_%s+%s+%s" % (a, b, e1, e2)
    assert parse_pack(one) == ([a], [e1, e2]) and parse_pack(win) == ([a, b], [e1, e2])
    assert item_message_ids(one) == [a, e1, e2] and item_message_ids(win) == [a, b, e1, e2]
    assert item_message_ids("msg_" + a) == [a] and item_message_ids("win_%s_%s" % (a, b)) == [a, b]
    assert PACK_PREFIX == "pack_"
    with pytest.raises(ValueError):
        pack_id("ntc_x", [e1])
    with pytest.raises(ValueError):
        parse_pack("msg_" + a)


# ------------------------------------------------------------------------------------------------ the annotator
def _stamp(d: date, hh="10", mm="00") -> str:
    return "[%s %s:%s] " % (d.isoformat(), hh, mm)


def _random_text(rng, n_lines=None):
    lines = []
    for _ in range(n_lines or rng.randint(1, 8)):
        body = " ".join(rng.choice(["we", "met", "at", "the", "park", "I", "saw", "Anna", "May 3", "in", "2022",
                                    "ago", "last", "next", "this", "past", "and", "Friday", "week"])
                        for _ in range(rng.randint(0, 12)))
        if rng.random() < 0.6:
            body += " " + rng.choice(PHRASES)
        if rng.random() < 0.15:
            body = "[" + body
        head = _stamp(date(2024, 1, 1) + timedelta(days=rng.randint(0, 600)), "%02d" % rng.randint(0, 23)) \
            if rng.random() < 0.7 else ""
        lines.append(head + body)
    return "\n".join(lines)


def test_annotator_equals_dt1_annotate_item_on_random_text():
    rng = random.Random(3)
    ann = DT.Annotator(False)
    changed = 0
    for _ in range(600):
        text = _random_text(rng)
        want = RS.annotate_item(text, kinds=set(DT.RELATIVE_KINDS))[0]
        assert ann(text) == want
        assert ann(text) == annotate_text(text)
        changed += want != text
    assert changed > 300     # not vacuous: most of the texts were annotated


def test_annotator_on_real_messages_when_the_data_is_there():
    """The trigger test never hides a phrase the resolver would have found: every message of the first Adds of two
    datasets, alone and as a window."""
    seen = 0
    for ds in ("locomo_refined", "beam_100k"):
        path = config.DATA_DIR / "prepared" / ds / "adds.jsonl"
        if not path.exists():
            continue
        ann = DT.Annotator(False)
        block = []
        with open(path) as f:
            for i, line in enumerate(f):
                if i >= 150:
                    break
                a = json.loads(line)
                for m in a["messages"]:
                    ts = m.get("timestamp")
                    pre = render_time(timestamp_to_datetime(ts, "m")[0])[0] if ts is not None else ""
                    text = pre + m["content"]
                    assert ann(text) == RS.annotate_item(text, kinds=set(DT.RELATIVE_KINDS))[0]
                    block.append(text)
                    seen += 1
                    if len(block) == 6:
                        joined = "\n".join(block)
                        assert ann(joined) == RS.annotate_item(joined, kinds=set(DT.RELATIVE_KINDS))[0]
                        block = []
    if not seen:
        pytest.skip("prepared datasets are not present")


def test_annotation_text_and_anchor():
    ann = DT.Annotator(False)
    t = "[2023-05-20 10:00] I went hiking yesterday and again two weeks ago.\nSee you next month!"
    assert ann(t) == ("[2023-05-20 10:00] I went hiking yesterday [= 19 May 2023] and again two weeks ago "
                      "[= 2 weeks before 20 May 2023, the week of 1 May 2023 to 7 May 2023].\n"
                      "See you next month [= June 2023]!")
    assert ann("I went hiking yesterday") == "I went hiking yesterday"        # no anchor, no annotation
    assert ann("[2023-02-30 10:00] yesterday") == "[2023-02-30 10:00] yesterday"   # an impossible date is not an anchor
    assert ann("today and this morning, bare Friday") == "today and this morning, bare Friday"
    assert ann("[2023-05-20 10:00] yesterday") == ann(ann("[2023-05-20 10:00] yesterday"))   # idempotent


def test_shifted_anchor_is_the_next_day_and_equals_dt1_on_shifted_prefixes():
    ann_s, ann_u = DT.Annotator(True), DT.Annotator(False)
    t = "[2024-03-04 16:00] We met yesterday.\n[2024-03-05 16:00] The party was last Saturday."
    shifted_prefix = "[2024-03-05 16:00] We met yesterday.\n[2024-03-06 16:00] The party was last Saturday."
    got = ann_s(t)
    assert "yesterday [= 4 March 2024]" in got and "yesterday [= 3 March 2024]" in ann_u(t)
    # the same annotations as DT1 gives for the wall-clock dates
    want = RS.annotate_item(shifted_prefix, kinds=set(DT.RELATIVE_KINDS))[0]
    assert got.replace("[2024-03-04 16:00]", "[2024-03-05 16:00]").replace("[2024-03-05 16:00] The",
                                                                           "[2024-03-06 16:00] The") == want
    # an hour before 16:00 does not cross midnight
    assert ann_s("[2024-03-04 15:59] yesterday") == ann_u("[2024-03-04 15:59] yesterday")


def test_annotation_is_line_local_so_a_packed_item_can_be_counted_as_it_grows():
    rng = random.Random(9)
    for shifted in (False, True):
        ann = DT.Annotator(shifted)
        for _ in range(100):
            a, b = _random_text(rng), _random_text(rng, 1)
            whole = ann(a + "\n" + b)
            first, anchor = ann.run(a)
            second, _ = ann.run(b, anchor)
            assert whole == first + "\n" + second


def test_annotate_items_keeps_everything_but_the_content(tok):
    it = OutItem("msg_x", "[2024-03-04 10:00] See you tomorrow", 0.5, "2024-03-04T10:00:00Z", ("x",))
    ntc = OutItem("ntc_r", "yesterday you asked me to forget", 0.5, None, ("ntc", "r", "t"))
    plain = OutItem("msg_y", "nothing here", 0.1, None, ("y",))
    out = DT.annotate_items([it, ntc, plain], DT.Annotator(False))
    assert out[0].content.endswith("tomorrow [= 5 March 2024]") and out[0].id == "msg_x" and out[0].key == ("x",)
    assert out[1] is ntc and out[2] is plain          # notices are service text; unchanged items are the same object
    assert it.content == "[2024-03-04 10:00] See you tomorrow"   # the input is not modified


# ------------------------------------------------------------------------------------------------ token counting
def test_annotated_counter_counts_the_annotated_text_and_caches_by_shift(tok):
    store: dict = {}
    ann = DT.Annotator(False)
    c = DT.AnnotatedCounter(tok, ann, store)
    it = OutItem("msg_x", "[2024-03-04 10:00] See you tomorrow, and next week too", 1.0, None, ("x",))
    n = c(it)
    assert n == tok.count_text(ann(it.content)) and n > tok.count_text(it.content)
    assert c(it) == n and c.hits == 1 and c.misses == 1
    assert store == {(False, "x"): n}
    other = DT.AnnotatedCounter(tok, DT.Annotator(True), store)
    m = other(it)
    assert (True, "x") in store and m == tok.count_text(DT.Annotator(True)(it.content))
    assert c.count_text("a b c") == tok.count_text("a b c")      # text is counted as given (already annotated)
    bounded = DT.AnnotatedCounter(tok, ann, {}, max_entries=2)
    for k in range(5):
        bounded(OutItem("msg_%d" % k, "plain %d" % k, 1.0, None, (str(k),)))
    assert len(bounded.store) <= 2


def _rows_for(n, phrase_every=3):
    out = {}
    for i in range(n):
        body = "note %d about the garden and the tomatoes" % i
        if i % phrase_every == 0:
            body += " from last week and again two days ago"
        out[("s", i)] = Row("m%02d" % i, body, "2024-03-%02dT09:01:00.000000000" % (1 + i % 25), i, "s", "user")
    return out


def test_the_assembler_picks_its_rung_by_the_annotated_tokens(tok):
    """DT1 recommendation 1: a budget that the plain list fits but the annotated list does not gives a lower rung."""
    rows = _rows_for(120)
    layouts = {"s": SessionLayout(0, 120)}
    fused = [(rows[("s", (i * 7) % 120)], 1 - i / 200) for i in range(120)]
    member = lambda s, q: rows[(s, q)]    # noqa: E731
    ann = DT.Annotator(False)
    counter = DT.AnnotatedCounter(tok, ann, {})
    differed = 0
    for budget in range(1_500, 12_000, 150):
        plain = assemble_fit(fused, fused[:100], layouts, member, 100, budget, tok, framing=4)
        dated = assemble_fit(fused, fused[:100], layouts, member, 100, budget, counter, framing=4)
        assert dated.seeds <= plain.seeds
        if dated.fits:
            assert sum(tok.count_text(ann(it.content)) + 4 for it in dated.items) <= budget
        differed += dated.seeds < plain.seeds
    assert differed > 0


# ------------------------------------------------------------------------------------------------ anchors per user
def _ms(d: datetime) -> int:
    return int(d.replace(tzinfo=timezone.utc).timestamp() * 1000)


def test_the_anchor_tracker_equals_dt1_date_only_shifted():
    rng = random.Random(5)
    base = datetime(2024, 1, 1)
    for trial in range(300):
        kind = rng.choice(["all16", "mixed", "none", "one"])
        n = 0 if kind == "none" else 1 if kind == "one" else rng.randint(1, 30)
        ts = [_ms(base + timedelta(days=rng.randint(0, 400), hours=16)) for _ in range(n)]
        if kind == "mixed" and ts:
            ts[rng.randrange(len(ts))] += rng.choice([60_000, 3_600_000, 1])
        texts = [timestamp_to_datetime(t, "x")[0] for t in ts]
        tr = DT.AnchorTracker()
        counts: dict = {}
        for s in texts:
            counts[s] = counts.get(s, 0) + 1
        g = tr.generation("u")
        assert tr.shifted("u") is None
        assert tr.learn("u", list(counts.items()), g)
        assert tr.shifted("u") == RS.date_only_shifted(ts), (trial, kind)
        # incrementally: the same answer however the timestamps arrive
        tr2 = DT.AnchorTracker()
        tr2.note_add("u", texts[:1], fresh=True)
        for s in texts[1:]:
            tr2.note_add("u", [s])
        assert tr2.shifted("u") == (RS.date_only_shifted(ts) if texts else False), (trial, kind)
        assert DT.at_16_utc(texts[0]) == RS.date_only_shifted(ts[:1]) if texts else True


def test_the_anchor_tracker_refuses_a_scan_that_an_add_overtook_and_ignores_unknown_users():
    tr = DT.AnchorTracker()
    t16, t10 = "2024-03-04T16:00:00.000000", "2024-03-04T10:00:00.000000"
    g = tr.generation("u")
    tr.note_add("u", [t10])                              # an Add lands while the scan runs
    assert not tr.learn("u", [(t16, 3)], g) and tr.shifted("u") is None
    tr.note_add("v", [t16])                              # an Add for a user we know nothing about: still unknown
    assert tr.shifted("v") is None
    tr.note_add("w", [t16, t16], fresh=True)
    assert tr.shifted("w") is True
    tr.note_add("w", [None])                             # a message without a timestamp changes nothing
    assert tr.shifted("w") is True
    tr.note_add("w", [t10])
    assert tr.shifted("w") is False
    tr.note_add("w", [t16])                              # once a user has a clock time, it stays unshifted
    assert tr.shifted("w") is False
    tr.note_add("x", [], fresh=True)
    assert tr.shifted("x") is False                      # no timestamps: nothing to shift
    assert DT.at_16_utc("2024-03-04T16:00:00") and DT.at_16_utc("2024-03-04T16:00:00.000000000")
    assert not DT.at_16_utc("2024-03-04T16:00:00.001") and not DT.at_16_utc("2024-03-04T15:59:59.999")
    assert DT.read_times([{"t": "x", "n": 2}, {"n": 3}]) == [("x", 2)]


# ------------------------------------------------------------------------------------------------ the pack
class WordTok:
    """Token counter over words: callable on an OutItem, count_text on text."""

    def count_text(self, t):
        return len(t.split())

    def __call__(self, it):
        return self.count_text(it.content)


class FakeMsg:
    def __init__(self, base, text, stamp="[2024-03-01 10:00] "):
        self.base, self.content, self.rendered = base, text, stamp + text


def _case(rng, n_items, n_cand, phrases=False):
    def words(k):
        ws = ["w%d" % rng.randrange(1000) for _ in range(k)]
        if phrases and rng.random() < 0.5:
            ws.insert(rng.randrange(len(ws) + 1), rng.choice(PHRASES))
        return " ".join(ws)
    offline, served, cand_rows, cand_msgs = [], [], [], []
    for i in range(n_items):
        t = words(rng.randrange(3, 30))
        offline.append(tier0v2.Item(t, frozenset(["m%d" % i]), 1.0, (("m%d" % i, len(t)),), item_id="msg_m%d" % i))
        served.append(OutItem("msg_m%d" % i, t, 1.0, "2024-03-01T10:00:00Z", ("m%d" % i,)))
    order = list(range(n_items + n_cand))
    rng.shuffle(order)
    for j in order:
        t = words(rng.randrange(2, 40))
        cand_msgs.append((FakeMsg("m%d" % j, t), 0.5))
        cand_rows.append((Row("m%d" % j, t, "2024-03-01T10:00:00.000000000", j, "s"), 0.5))
    return offline, served, cand_msgs, cand_rows


def test_served_pack_equals_the_offline_pack_on_random_inputs():
    rng = random.Random(7)
    tk = WordTok()
    acted = 0
    for _ in range(300):
        n_items = rng.randrange(2, 8)
        offline, served, cm, cr = _case(rng, n_items, rng.randrange(0, 15))
        total = sum(tk.count_text(i.content) + 4 for i in offline)
        budget = total + rng.randrange(-5, 80)
        a = offline_pack_tail(offline, cm, budget, n_items, tk.count_text, tk.count_text, framing=4)
        b, added, tokens = P.pack_tail(served, cr, budget, n_items, tk, 4, lambda it: [it.key[0]])
        assert [i.content for i in a] == [i.content for i in b]
        assert [i.id for i in b][:-1] == [i.id for i in served][:-1]
        if added:
            acted += 1
            assert b[-1].id.startswith("pack_m%d+" % (n_items - 1)) and b[-1].id == pack_id(
                served[-1].id, item_message_ids(b[-1].id)[1:])
            assert b[-1].score == served[-1].score and b[-1].created_at == served[-1].created_at
            assert b[-1].n_messages == 1 + added
            extras = item_message_ids(b[-1].id)[1:]
            assert extras == [r.mid for r, _ in cr if r.mid in set(extras)]      # appended in candidate order
            assert tokens == sum(tk(i) + 4 for i in b[:-1]) + tk.count_text(b[-1].content) + 4 <= budget
        else:
            assert b == served and tokens is None
    assert acted > 40


def test_pack_does_nothing_without_a_full_list_or_when_the_list_is_over_budget():
    tk = WordTok()
    items = [OutItem("msg_m%d" % i, "a b c", 1.0, None, ("m%d" % i,)) for i in range(3)]
    cand = [(Row("x%d" % i, "d e f", "2024-03-01T10:00:00", 9 + i, "s"), 0.1) for i in range(5)]
    assert P.pack_tail(items, cand, 1000, 4, tk, 4, lambda it: [it.key[0]]) == (items, 0, None)    # 3 of 4 items
    assert P.pack_tail([], cand, 1000, 0, tk, 4, lambda it: [it.key[0]]) == ([], 0, None)
    assert P.pack_tail(items, cand, 10, 3, tk, 4, lambda it: [it.key[0]]) == (items, 0, None)       # over budget
    out, added, _ = P.pack_tail(items, cand, 1000, 3, tk, 4, lambda it: [it.key[0]])
    assert added == 5 and len(out) == 3 and out[-1].id.startswith("pack_m2+x0+x1")
    # a candidate an item already holds is skipped
    cand2 = [(Row("m1", "a b c", "2024-03-01T10:00:00", 1, "s"), 0.1)] + cand[:1]
    out, added, _ = P.pack_tail(items, cand2, 1000, 3, tk, 4, lambda it: [it.key[0]])
    assert added == 1 and item_message_ids(out[-1].id) == ["m2", "x0"]


def test_pack_with_annotation_counts_what_the_reader_gets_and_stays_in_budget(tok):
    rng = random.Random(11)
    acted = annotated_last = 0
    for _ in range(150):
        n_items = rng.randrange(2, 7)
        offline, served, cm, cr = _case(rng, n_items, rng.randrange(1, 15), phrases=True)
        shifted = rng.random() < 0.3
        ann = DT.Annotator(shifted)
        counter = DT.AnnotatedCounter(tok, ann, {})
        total = sum(counter(i) + 4 for i in served)
        budget = total + rng.randrange(-5, 400)
        b, added, tokens = P.pack_tail(served, cr, budget, n_items, counter, 4, lambda it: [it.key[0]], annotate=ann)
        final = DT.annotate_items(b, ann)
        if not added:
            assert b == served
            continue
        acted += 1
        # the last item as the reader gets it is what the pack counted: the whole list fits the budget
        assert tokens == sum(tok.count_text(i.content) + 4 for i in final)
        assert tokens <= budget
        assert final[-1].content == ann(b[-1].content)
        annotated_last += final[-1].content != b[-1].content
        # and the offline arm (DT1's annotate_item on whole texts) makes the same choices
        at = lambda s: tok.count_text(annotate_text(s))    # noqa: E731
        if not shifted:
            a = offline_pack_tail(offline, cm, budget, n_items, at, at, framing=4)
            assert [annotate_text(i.content) for i in a] == [i.content for i in final]
    assert acted > 40 and annotated_last > 5


# ------------------------------------------------------------------------------------------------ the whole pipeline
def _with_phrases(data, seed):
    rng = random.Random(seed * 7 + 1)
    for m in data.msgs:
        if rng.random() < 0.4:
            m.content = m.content + " " + rng.choice(PHRASES)
    return data


def _serve(cands, p, top_k, budget, plain, store, layouts, rows, *, pack, dates):
    """What MemoryService._search_fit_userturn does after the fetches, on prepared rows."""
    ann = DT.Annotator(False) if dates else None
    tk = DT.AnnotatedCounter(plain, ann, store) if dates else plain
    item_mids = _item_mids(layouts, rows)
    out = P.rank_with_prior(cands, p, rrf_k=60, top_k=top_k, budget=budget, tok=tk, framing=4,
                            prepare=lambda *a: None, layouts=layouts, member=lambda s, q: rows[(s, q)],
                            item_mids=item_mids)
    items, added = out.fit.items, 0
    if pack:
        items, added, _ = P.pack_tail(items, out.ranked, budget, top_k, tk, 4, item_mids, annotate=ann)
    if dates:
        items = DT.annotate_items(items, ann)
    return items, added, out


@pytest.mark.parametrize("seed", range(10))
def test_pipeline_equals_the_offline_arms(seed, tok, tmp_path):
    data = _with_phrases(_with_speakers(_random_dataset(seed, interleave=seed % 2 == 1), seed), seed)
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((len(data.msgs), 8)).astype(np.float32)
    qv = [vecs[0]]
    ix = BackboneIndex(data, vecs, lambda q: qv[0], tmp_dir=tmp_path)
    try:
        a2 = A2Arm(ix, gran="fit", bm25_weight=0.0, tok=tier0v2.TokenCounter())
        ctx = _Ctx(ix, a2, tier0v2.TokenCounter())
        arms = {"off": (False, False), "tail": (True, False), "dates": (False, True), "both": (True, True)}
        exps = {a: Sh1Expander(ctx, pack=t, dates=d) for a, (t, d) in arms.items()}
        trng = random.Random(seed)
        store: dict = {}
        compared = packed = dated = moved = 0
        for uid in data.by_user:
            rows, by_msg, layouts = _view(data, uid)
            to_base = {r.mid: m.base for m in data.by_user[uid] for r in [by_msg[id(m)]]}
            for trial in range(10):
                qv[0] = rng.standard_normal(8).astype(np.float32)
                ix._fused.clear()
                exps = {a: Sh1Expander(ctx, pack=t, dates=d) for a, (t, d) in arms.items()}   # fresh caches per query
                top_k = trng.choice([3, 5, 12, 20])
                budget = trng.choice([trng.randint(60, 1500), 3000, 6000, 117_760])
                w, cap = trng.choice([(1.0, 100), (0.5, 100), (0.25, 20), (2.0, 3), (0.5, 7)])
                p = P.UserTurnParams(w, cap)
                cands = [(by_msg[id(m)], s) for m, s in ix.fused(uid, "q", 0.0, top_k)]
                for a, (t, d) in arms.items():
                    want = exps[a].search(uid, "q", Params("userturn", w=w, cap=cap), top_k, budget=budget)
                    items, added, out = _serve(cands, p, top_k, budget, tok, store, layouts, rows, pack=t, dates=d)
                    norm = [(parse_pack_base(it.id), it.content, it.score) for it in items]
                    assert [(it.item_id, it.content, it.score) for it in want] == norm, (seed, uid, trial, a, top_k,
                                                                                         budget, w, cap)
                    if added:
                        packed += 1
                        members = {to_base[m] for m in _members(items[-1], layouts, rows)}
                        assert members == set(want[-1].message_ids)
                        assert sum(tok.count_text(i.content) + 4 for i in items) <= budget
                    compared += 1
                    if a == "dates":
                        dated += any(" [= " in i.content for i in items)
                    if a == "off":
                        moved += [i.id for i in out.fit.items] != [i.id for i in out.base.items]
        assert compared == 4 * 10 * len(data.by_user)
        if seed == 0:
            assert dated > 0 and packed > 0     # the comparison is not vacuous
    finally:
        ix.close()


def _members(it: OutItem, layouts, rows) -> list:
    """The messages a packed item holds: its base item's (a window: every member between its ends), then the appended."""
    mids = _item_mids(layouts, rows)
    base, extras = parse_pack(it.id)
    stand_in = OutItem(it.id, "", 0.0, None, (base[0], base[-1]), len(base))
    return mids(stand_in) + extras


def parse_pack_base(pid: str) -> str:
    if not pid.startswith(PACK_PREFIX):
        return pid
    base, _ = parse_pack(pid)
    return ("msg_" + base[0]) if len(base) == 1 else "win_%s_%s" % tuple(base)


def test_flags_off_assemble_exactly_what_the_s0_pipeline_assembles(tok, tmp_path):
    """No pack and no annotator: the lists, and every token count the assembler used, are the S0 ones."""
    data = _with_phrases(_with_speakers(_random_dataset(1, interleave=False), 1), 1)
    vecs = np.random.default_rng(1).standard_normal((len(data.msgs), 8)).astype(np.float32)
    ix = BackboneIndex(data, vecs, lambda q: vecs[3], tmp_dir=tmp_path)
    try:
        for uid in data.by_user:
            rows, by_msg, layouts = _view(data, uid)
            cands = [(by_msg[id(m)], s) for m, s in ix.fused(uid, "q", 0.0, 20)]
            p = P.UserTurnParams(0.5, 100)
            a = P.rank_with_prior(cands, p, rrf_k=60, top_k=20, budget=3000, tok=tok, framing=4,
                                  prepare=lambda *x: None, layouts=layouts, member=lambda s, q: rows[(s, q)],
                                  item_mids=_item_mids(layouts, rows))
            b, added, _ = _serve(cands, p, 20, 3000, tok, {}, layouts, rows, pack=False, dates=False)
            assert added == 0 and [dataclasses.astuple(i) for i in b] == [dataclasses.astuple(i) for i in a.fit.items]
            assert a.ranked is not None and len(a.ranked) == len(cands)
    finally:
        ix.close()


# ================================================================================================ server part
from test_forget_service import HASH_RULE, T0 as FG_T0, _history  # noqa: E402,I100
from test_service import body, msg, start_service, stop_service  # noqa: E402,I100
from test_service_prior import DAY, T0, UT_ADDS, UT_QUERIES, _forget_search, _served  # noqa: E402,I100
from tam.arms import data as arms_data  # noqa: E402
from tam.arms.parity import compare_lists  # noqa: E402
from tam.models import HashEmbedder  # noqa: E402
from tam.service import queries as Q  # noqa: E402
from tam.service.core import message_key  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

ARMS = {"off": (False, False), "tail": (True, False), "dates": (False, True), "both": (True, True)}


@pytest.fixture(scope="module")
def sh(tdb: TypeDB, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("sh1"), tmp_path_factory.mktemp("sh1"), assembly="fit", dates=False,
                      tail_pack=False)
    for b in UT_ADDS:
        assert r.add(b).status_code == 200
    yield r
    stop_service(r)


@pytest.fixture(scope="module")
def sh_offline(tmp_path_factory):
    raw = [dict(a, _message_ids=["%s:%d" % (a["request_id"], i) for i in range(len(a["messages"]))]) for a in UT_ADDS]
    data = arms_data.build("ut-test", raw, [], {})
    emb = HashEmbedder()
    vecs = emb.embed([m.content for m in data.msgs])
    ix = BackboneIndex(data, vecs, lambda t: emb.embed_queries([t])[0], tmp_dir=tmp_path_factory.mktemp("shoff"))
    a2 = A2Arm(ix, gran="fit", bm25_weight=0.0, tok=tier0v2.TokenCounter())
    ctx = _Ctx(ix, a2, tier0v2.TokenCounter())
    yield {a: Sh1Expander(ctx, pack=t, dates=d) for a, (t, d) in ARMS.items()}
    ix.close()


@pytest.mark.server
def test_startup_reports_both_flags(sh, monkeypatch):
    info = sh.svc.startup
    assert info["tail_pack"] == {"enabled": False, "active": False} and info["dates"] == {"enabled": False,
                                                                                             "active": False}
    assert info["templates"]["analyzed"] == len(Q.LIBRARY) and "user_said_at" in Q.LIBRARY


@pytest.mark.server
@pytest.mark.parametrize("budget", [117_760, 8_000, 2_500])
@pytest.mark.parametrize("top_k", [100, 3, 2])
def test_served_equals_offline_for_all_four_configurations(sh, sh_offline, budget, top_k, monkeypatch):
    monkeypatch.setattr(sh.svc.cfg, "answer_budget", budget)
    p = P.params_for_budget(budget)
    packed_ids = 0
    for arm, (t, d) in ARMS.items():
        monkeypatch.setattr(sh.svc.cfg, "tail_pack", t)
        monkeypatch.setattr(sh.svc.cfg, "dates", d)
        for uid, q in UT_QUERIES:
            data = _served(sh, uid, q, top_k=top_k)["data"]
            want = sh_offline[arm].search(uid, q, Params("userturn", w=p.w, cap=p.cap), top_k, budget=budget)
            norm = [dict(x, id=parse_pack_base(x["id"])) for x in data]
            r = compare_lists(want, norm, top_k=top_k)
            assert r["status"] == "identical" and r["score_mismatch"] == 0 and r["content_mismatch"] == 0, \
                (arm, budget, top_k, uid, q, r)
            packed_ids += sum(1 for x in data if x["id"].startswith("pack_"))
            if not t:
                assert not any(x["id"].startswith("pack_") for x in data)
    if top_k <= 3 and budget >= 8_000:
        assert packed_ids > 0       # the pack acts here: the comparison above is not vacuous


@pytest.mark.server
def test_flags_off_is_the_s0_search_byte_for_byte(sh, monkeypatch):
    """With both flags off the Search code path is S0's: the same reply as with the flags on a service whose features
    cannot act (no relative phrase, a budget the list overflows), and no new counters move."""
    monkeypatch.setattr(sh.svc.cfg, "answer_budget", 1_500)
    before = sh.svc.metrics.snapshot()
    off = [_served(sh, u, q) for u, q in UT_QUERIES]
    after = sh.svc.metrics.snapshot()
    for k in ("search_tail_pack", "search_dates", "search_anchor_scans"):
        assert after.get(k, 0) == before.get(k, 0)
    monkeypatch.setattr(sh.svc.cfg, "dates", True)       # no phrases in this data: the replies stay the same
    assert off == [_served(sh, u, q) for u, q in UT_QUERIES]


@pytest.mark.server
def test_packed_items_are_the_users_own_and_name_their_members(sh, monkeypatch):
    monkeypatch.setattr(sh.svc.cfg, "answer_budget", 8_000)
    monkeypatch.setattr(sh.svc.cfg, "tail_pack", True)
    seen = 0
    for uid, q in UT_QUERIES[:6]:
        reply = _served(sh, uid, q, top_k=3, _debug=True)
        data = reply["data"]
        ids = [x["id"] for x in data]
        assert set(sh.owners(ids).values()) == {uid}
        for x in data:
            if x["id"].startswith("pack_"):
                seen += 1
                assert x["_members"] == item_message_ids(x["id"]) or set(item_message_ids(x["id"])) <= set(x["_members"])
                assert len(set(x["_members"])) == len(x["_members"])      # no message twice inside the item
        flat = [m for x in data for m in x["_members"]]
        assert len(flat) == len(set(flat))                                # and none in two items
    assert seen > 0


@pytest.mark.server
def test_pack_needs_the_prior_and_the_fit_assembly(sh, monkeypatch):
    monkeypatch.setattr(sh.svc.cfg, "answer_budget", 8_000)
    monkeypatch.setattr(sh.svc.cfg, "tail_pack", True)
    for field, value in (("userturn", False), ("keyword_weight", 0.5), ("assembly", "msg")):
        monkeypatch.setattr(sh.svc.cfg, field, value)
        before = sh.svc.metrics.snapshot().get("search_tail_pack", 0)
        for u, q in UT_QUERIES[:4]:
            assert not any(x["id"].startswith("pack_") for x in _served(sh, u, q, top_k=3)["data"]), field
        assert sh.svc.metrics.snapshot().get("search_tail_pack", 0) == before
        monkeypatch.setattr(sh.svc.cfg, field, {"userturn": True, "keyword_weight": None, "assembly": "fit"}[field])


# --- dates against the service: the anchor, annotations, the shifted source, learning the anchor
D_ADDS = []
for _u, _hh in (("dt-utc", 10), ("dt-shift", 16)):
    _base = _ms(datetime(2024, 3, 4, _hh, 0))
    for _s, _c in enumerate((
            ["Anna: We went hiking yesterday and baked bread.", "Bob: Nice, I stayed in two weeks ago and hated it."],
            ["Anna: The concert is next month, tickets came last week.", "Bob: Let us meet this weekend."],
            ["Anna: I saw the doctor last Friday.", "Bob: Fine."])):
        # a date-only source stamps every message of a day with the same instant; a clock-time source does not
        D_ADDS.append(body("%s-%d" % (_u, _s), _u, "s%d" % _s,
                           [msg(t, _base + _s * DAY + (0 if _hh == 16 else i * 60_000), role="user")
                            for i, t in enumerate(_c)]))


@pytest.fixture(scope="module")
def dt(tdb: TypeDB, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("sh1dt"), tmp_path_factory.mktemp("sh1dt"), assembly="fit", dates=True)
    for b in D_ADDS:
        assert r.add(b).status_code == 200
    yield r
    stop_service(r)


def _text(r, user, query, **kw):
    return "\n".join(x["content"] for x in _served(r, user, query, **kw)["data"])


@pytest.mark.server
def test_dates_annotate_with_the_utc_date_and_the_shifted_anchor_for_date_only_sources(dt):
    assert dt.svc.anchors.shifted("dt-utc") is False and dt.svc.anchors.shifted("dt-shift") is True   # learnt at Add
    assert dt.svc.metrics.snapshot().get("search_anchor_scans", 0) == 0
    utc = _text(dt, "dt-utc", "hiking yesterday")
    assert "yesterday [= 3 March 2024]" in utc and "two weeks ago [= 2 weeks before 4 March 2024" in utc
    assert "[2024-03-04 10:00]" in utc and "last Friday [= Friday 1 March 2024]" in utc
    sh_ = _text(dt, "dt-shift", "hiking yesterday")
    assert "[2024-03-04 16:00]" in sh_                                    # the prefix is what is stored (UTC)
    assert "yesterday [= 4 March 2024]" in sh_ and "two weeks ago [= 2 weeks before 5 March 2024" in sh_
    assert "last Friday [= Friday 1 March 2024]" in sh_                   # same Friday: the 7th is a Thursday
    # an annotation never changes ids or scores
    a = _served(dt, "dt-utc", "hiking yesterday")["data"]
    assert all(set(x) <= {"id", "content", "score", "created_at"} for x in a)


@pytest.mark.server
def test_the_anchor_is_scanned_from_typedb_when_this_process_did_not_see_the_adds(dt):
    from tam.service.dates import AnchorTracker
    want = {u: _text(dt, u, "hiking yesterday") for u in ("dt-utc", "dt-shift")}
    dt.svc.anchors = AnchorTracker()                       # as after a restart
    before = dt.svc.metrics.snapshot().get("search_anchor_scans", 0)
    got = {u: _text(dt, u, "hiking yesterday") for u in ("dt-utc", "dt-shift")}
    assert got == want
    assert dt.svc.metrics.snapshot().get("search_anchor_scans", 0) == before + 2
    assert dt.svc.anchors.shifted("dt-shift") is True and dt.svc.anchors.shifted("dt-utc") is False
    _text(dt, "dt-shift", "hiking yesterday")              # learnt: no second scan
    assert dt.svc.metrics.snapshot().get("search_anchor_scans", 0) == before + 2


@pytest.mark.server
def test_a_clock_time_turns_the_shifted_anchor_off(dt):
    u = "dt-flip"
    base = _ms(datetime(2024, 5, 6, 16, 0))
    assert dt.add(body("flip-0", u, "s0", [msg("Anna: We swam yesterday.", base)])).status_code == 200
    assert dt.svc.anchors.shifted(u) is True
    assert "yesterday [= 6 May 2024]" in _text(dt, u, "swam yesterday")
    assert dt.add(body("flip-1", u, "s0", [msg("Anna: Then it rained.", base + 3_600_000 * 2)])).status_code == 200
    assert dt.svc.anchors.shifted(u) is False
    assert "yesterday [= 5 May 2024]" in _text(dt, u, "swam yesterday")


@pytest.mark.server
def test_dates_off_leaves_the_text_alone(dt, monkeypatch):
    monkeypatch.setattr(dt.svc.cfg, "dates", False)
    assert "[=" not in _text(dt, "dt-utc", "hiking yesterday")
    monkeypatch.setattr(dt.svc.cfg, "dates", True)
    monkeypatch.setattr(dt.svc.cfg, "assembly", "msg")    # the single-message assembly ignores the flag
    assert "[=" not in _text(dt, "dt-utc", "hiking yesterday")


@pytest.mark.server
def test_the_budget_counts_the_annotation(dt, tok, monkeypatch):
    """A reader budget the plain list fits but the annotated one does not is not filled by the annotated list: the
    assembler takes a narrower rung, or, when nothing narrower fits, reports the list as over budget."""
    monkeypatch.setattr(dt.svc.cfg, "answer_budget", 117_760)
    count = lambda reply: sum(tok.count_text(x["content"]) + 4 for x in reply)   # noqa: E731
    monkeypatch.setattr(dt.svc.cfg, "dates", False)
    n_plain = count(_served(dt, "dt-utc", "hiking yesterday")["data"])
    monkeypatch.setattr(dt.svc.cfg, "dates", True)
    n_dated = count(_served(dt, "dt-utc", "hiking yesterday")["data"])
    assert n_dated > n_plain
    over = dt.svc.metrics.snapshot().get("search_over_budget", 0)
    monkeypatch.setattr(dt.svc.cfg, "answer_budget", n_dated - 1)       # the plain list fits, the annotated one does not
    n_tight = count(_served(dt, "dt-utc", "hiking yesterday")["data"])
    assert n_tight <= n_dated - 1 or dt.svc.metrics.snapshot().get("search_over_budget", 0) == over + 1
    monkeypatch.setattr(dt.svc.cfg, "answer_budget", n_dated + 5)
    assert count(_served(dt, "dt-utc", "hiking yesterday")["data"]) <= n_dated + 5


# --- D1 forgetting on top of both flags
@pytest.fixture(scope="module")
def sh_forget(tdb, db_factory, tmp_path_factory):
    r = start_service(tdb, db_factory("sh1fg"), tmp_path_factory.mktemp("sh1fg"), forget_rule=HASH_RULE,
                      answer_budget=8192, tail_pack=True, dates=True)
    yield r
    stop_service(r)


@pytest.mark.server
def test_forgetting_works_with_the_pack_and_the_annotation(sh_forget):
    """The salary scenario of the S0 tests with both flags on: hidden messages never reach an item (packed ones
    included), the notice is there, and the same messages are hidden as with the flags off."""
    r, u = sh_forget, "sh-fg"
    for a in _history(u):
        assert r.add(a).status_code == 200
    salary = {message_key(u, "%s-a1" % u, 8), message_key(u, "%s-a1" % u, 9), message_key(u, "%s-a2" % u, 8)}
    for tail, dates in ((True, True), (False, False)):
        r.svc.cfg.tail_pack, r.svc.cfg.dates = tail, dates
        _, members, _ = _forget_search(r, "What is my salary?", u, top_k=3)
        assert salary <= members
    req = body("%s-a3" % u, u, "s3", [msg("Ann: Please forget what I told you about my salary.", FG_T0 + 2 * DAY)])
    assert r.add(req).status_code == 200
    hidden = {}
    packed = 0
    for tail, dates in ((True, True), (False, False)):
        r.svc.cfg.tail_pack, r.svc.cfg.dates = tail, dates
        for q in ("What is my salary?", "salary review in June", "What does my cat hate?"):
            data, members, dbg = _forget_search(r, q, u, top_k=3)
            assert not salary & members, (tail, q)
            assert not any("ninety" in it["content"] for it in data), (tail, q)
            hidden.setdefault(q, []).append(sorted(dbg["hidden"]))
            packed += sum(1 for it in data if it["id"].startswith("pack_"))
            assert set(r.owners([it["id"] for it in data if not it["id"].startswith("ntc_")]).values()) <= {u}
        data, _, _ = _forget_search(r, "What is my salary?", u, top_k=3)
        assert any(it["id"].startswith("ntc_") for it in data)
    assert all(h[0] == h[1] for h in hidden.values()), hidden
    assert packed > 0                                    # the pack acted while the retraction was active
    r.svc.cfg.tail_pack = r.svc.cfg.dates = False
