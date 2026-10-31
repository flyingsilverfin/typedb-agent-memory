"""The service's Search assembler (tam/service/assemble.py) on hand-built cases, and cross-checked against the offline
arm it must reproduce (tam/arms/backbone.py A2 `fit`) on random datasets, interleaved sessions included."""
from __future__ import annotations

import random

import numpy as np
import pytest

from tam import tier0v2
from tam.arms import backbone
from tam.arms import data as arms_data
from tam.arms.backbone import A2Arm, BackboneIndex
from tam.service import assemble as A
from tam.service.assemble import (Row, SessionLayout, Span, TokenCounter, assemble_fit, build_spans, item_message_ids,
                                  render_block, window_id, window_item)
from tam.service.core import internal_id, session_key, timestamp_to_datetime

T1 = "2024-03-03T09:01:00.000000000"
T2 = "2024-03-04T10:15:00.000000000"


def row(i, sess="s", t=T1, content=None, seq=None):
    return Row("m%02d" % i, content or "msg %d" % i, t, i if seq is None else seq, sess)


@pytest.fixture(scope="module")
def tok():
    return TokenCounter()


# ------------------------------------------------------------------------------------------------ constants
def test_constants_match_the_offline_arm_and_tier0():
    assert A.FIT_LADDER == backbone.FIT_LADDER
    assert A.FRAMING_TOKENS == tier0v2.FRAMING_TOKENS
    assert A.AML_ANSWER_BUDGET == tier0v2.AML_BUDGET == 117_760


# ------------------------------------------------------------------------------------------------ ids, rendering
def test_ids_round_trip():
    assert item_message_ids("msg_abc") == ["abc"]
    assert item_message_ids(window_id("a1", "b2")) == ["a1", "b2"]
    assert item_message_ids("win_bad") == ["win_bad"] and item_message_ids("plain") == ["plain"]
    assert window_item([row(1)], 0.5).id == "msg_m01"  # a one-message window is a message item
    it = window_item([row(1), row(2), row(3)], 0.5)
    assert it.id == "win_m01_m03" and it.n_messages == 3 and it.key == ("m01", "m03")


def test_render_block_dates_first_line_and_day_changes():
    rows = [row(1, t=T1), row(2, t=T1), row(3, t=T2), row(4, t=None), row(5, t=None)]
    assert render_block(rows).split("\n") == ["[2024-03-03 09:01] msg 1", "msg 2", "[2024-03-04 10:15] msg 3",
                                              "msg 4", "msg 5"]
    it = window_item(rows[:3], 0.25)
    assert it.created_at == "2024-03-03T09:01:00Z" and it.reply()["score"] == 0.25
    assert window_item([row(1, t=None), row(2, t=None)], 0.1).reply().get("created_at") is None


def test_session_layout_contiguous_and_gapped():
    c = SessionLayout(10, 4)
    assert [c.pos(s) for s in (10, 13)] == [0, 3] and c.seq_range(1, 2) == (11, 12)
    with pytest.raises(KeyError):
        c.pos(14)
    g = SessionLayout.from_seqs([20, 3, 4, 9])
    assert g.seqs == [3, 4, 9, 20] and g.pos(9) == 2 and g.seq(3) == 20 and g.seq_range(1, 3) == (4, 20)
    with pytest.raises(KeyError):
        g.pos(5)
    assert SessionLayout.from_seqs([7, 5, 6]).seqs is None  # contiguous: (lo, n) only


# ------------------------------------------------------------------------------------------------ spans
def test_spans_merge_touch_fold_and_cap():
    lay = {"a": SessionLayout(0, 20), "b": SessionLayout(100, 3)}
    # 5 and 7 touch (4-6, 6-8) -> one span; 12 alone; b:0 clipped at the session start
    spans = build_spans([("a", 5, 0.9), ("a", 7, 0.8), ("a", 12, 0.7), ("b", 0, 0.6)], lay, top_k=10)
    assert [(s.session, s.lo, s.hi, s.score) for s in spans] == [("a", 4, 8, 0.9), ("a", 11, 13, 0.7),
                                                                  ("b", 0, 1, 0.6)]
    # adjacent windows (4-6 and 7-9) touch and merge; a seed bridging two spans folds the later one in
    spans = build_spans([("a", 5, 0.9), ("a", 8, 0.8)], lay, top_k=10)
    assert [(s.lo, s.hi) for s in spans] == [(4, 9)]
    spans = build_spans([("a", 2, 0.9), ("a", 8, 0.8), ("a", 5, 0.7)], lay, top_k=10)  # 1-3 + 4-6 + 7-9
    assert [(s.lo, s.hi, s.score) for s in spans] == [(1, 9, 0.9)]
    spans = build_spans([("a", 2, 0.9), ("a", 10, 0.8), ("a", 6, 0.7)], lay, top_k=10)  # 5-7 touches neither
    assert [(s.lo, s.hi) for s in spans] == [(1, 3), (9, 11), (5, 7)]
    # top_k caps new spans, but a seed that touches an existing span still grows it
    spans = build_spans([("a", 5, 0.9), ("b", 1, 0.8), ("a", 7, 0.7)], lay, top_k=1)
    assert [(s.session, s.lo, s.hi) for s in spans] == [("a", 4, 8)]
    # the last message of a session
    assert [(s.lo, s.hi) for s in build_spans([("b", 2, 1.0)], lay, top_k=5)] == [(1, 2)]


# ------------------------------------------------------------------------------------------------ fit
def _setup(n_sessions=3, per=6, long_every=0):
    rows, layouts = [], {}
    seq = 0
    for s in range(n_sessions):
        sess = "s%d" % s
        for i in range(per):
            content = "session %d message %d about topic %d" % (s, i, (s * per + i) % 5)
            if long_every and i % long_every == 0:
                content += " " + "word " * 400
            rows.append(Row("m%03d" % seq, content, T1 if s % 2 == 0 else T2, seq, sess))
            seq += 1
        layouts[sess] = SessionLayout(seq - per, per)
    by = {(r.session, r.seq): r for r in rows}
    return rows, layouts, by


def _fused(rows, order):
    return [(rows[i], 1.0 / (60 + k + 1)) for k, i in enumerate(order)]


def test_fit_picks_the_widest_rung_that_fits(tok):
    rows, layouts, by = _setup(n_sessions=4, per=10, long_every=3)
    rng = random.Random(1)
    fused = _fused(rows, rng.sample(range(len(rows)), len(rows)))
    member = lambda s, q: by[(s, q)]  # noqa: E731
    wide = assemble_fit(fused, fused[:100], layouts, member, 20, 10 ** 9, tok)
    assert wide.seeds == 100 and wide.fits and wide.tried == 1
    single = assemble_fit(fused, fused[:100], layouts, member, 20, 1, tok)
    assert single.seeds == 0 and not single.fits and [it.id for it in single.items] == \
        ["msg_" + r.mid for r, _ in fused[:20]]
    seen = set()
    for budget in range(50, wide.tokens + 200, 97):  # every rung is the widest that fits
        res = assemble_fit(fused, fused[:100], layouts, member, 20, budget, tok)
        assert len(res.items) <= 20
        total = sum(tok(it) + A.FRAMING_TOKENS for it in res.items)
        assert total == res.tokens and (total <= budget or res.seeds == 0)
        k = A.FIT_LADDER.index(res.seeds)
        for wider in A.FIT_LADDER[:k]:  # every wider rung's whole list exceeds the budget
            alt = assemble_fit(fused, fused[:100], layouts, member, 20, 10 ** 9, tok, ladder=(wider,))
            assert alt.tokens > budget
        seen.add(res.seeds)
        ids = [m for it in res.items for m in _members(it, by)]
        assert len(ids) == len(set(ids))  # no message twice
    assert len(seen) >= 3


def _members(it, by):
    """mids of an item (windows expanded through the session layout of the hand-built rows)."""
    ends = item_message_ids(it.id)
    if len(ends) == 1:
        return ends
    rows = sorted(by.values(), key=lambda r: r.seq)
    a = next(r for r in rows if r.mid == ends[0])
    b = next(r for r in rows if r.mid == ends[1])
    assert a.session == b.session  # a window never leaves its session
    return [r.mid for r in rows if r.session == a.session and a.seq <= r.seq <= b.seq]


def test_fit_fills_after_windows_and_respects_top_k(tok):
    rows, layouts, by = _setup(n_sessions=2, per=30)
    fused = _fused(rows, [5, 6, 7, 40, 41, 0, 59, 20, 33, 12, 50, 9])
    member = lambda s, q: by[(s, q)]  # noqa: E731
    res = assemble_fit(fused, fused, layouts, member, 4, 10 ** 9, tok)
    # seeds 5,6,7 merge (4-8); 40,41 merge (39-42); 0 -> 0-1; 59 -> 58-59; then top_k 4 spans exist: 20, 33, 12, 50
    # open nothing, but 9 still grows the first span to 4-10
    assert [it.id for it in res.items] == ["win_m004_m010", "win_m039_m042", "win_m000_m001", "win_m058_m059"]
    res = assemble_fit(fused, fused, layouts, member, 8, 10 ** 9, tok)
    # with room for 8 spans, 9 bridges 4-8 and 11-13 (seed 12): one span 4-13; every candidate is then covered
    assert [it.id for it in res.items] == ["win_m004_m013", "win_m039_m042", "win_m000_m001", "win_m058_m059",
                                           "win_m019_m021", "win_m032_m034", "win_m049_m051"]
    res = assemble_fit(fused, fused, layouts, member, 5, 10 ** 9, tok, ladder=(2,))
    # two seeds -> one span (4-7); then filled with single messages in fused order, skipping covered ones
    assert [it.id for it in res.items] == ["win_m004_m007", "msg_m040", "msg_m041", "msg_m000", "msg_m059"]
    assert [it.reply()["score"] for it in res.items] == [round(1 / 61, 6), round(1 / 64, 6), round(1 / 65, 6),
                                                         round(1 / 66, 6), round(1 / 67, 6)]


def test_token_counter_counts_special_tokens_as_text(tok):
    it = window_item([row(1, content="<|endoftext|> and <|fim_prefix|>")], 1.0)
    assert tok(it) == len(tok.enc.encode(it.content, disallowed_special=())) > 3


# ------------------------------------------------------------------------------------------------ the offline arm
class _Emb:
    def embed(self, texts):
        rng = np.random.default_rng(0)
        return rng.standard_normal((len(texts), 8)).astype(np.float32)


def _random_dataset(seed: int, interleave: bool):
    rng = random.Random(seed)
    adds, n = [], 0
    words = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu <|endoftext|> \n\n trailing  "
             .split(" "))
    for u in range(2):
        sessions = ["d%d:u%d:s%d" % (seed, u, s) for s in range(rng.randint(1, 5))]
        chunks = []
        for s in sessions:
            for c in range(rng.randint(1, 3)):
                chunks.append((s, c))
        if interleave:
            rng.shuffle(chunks)
        else:
            chunks.sort(key=lambda x: sessions.index(x[0]))
        for s, c in chunks:
            k = rng.randint(1, 6)
            msgs, ids = [], []
            day = 1709456460000 + 86_400_000 * rng.randint(0, 2)
            for _ in range(k):
                text = "Speaker: " + " ".join(rng.choice(words) for _ in range(rng.randint(1, 60)))
                if rng.random() < 0.2:
                    text += " " + "long " * rng.randint(50, 300)
                ts = None if rng.random() < 0.1 else day + rng.randint(0, 3_600_000)
                m = {"role": "user", "content": text}
                if ts is not None:
                    m["timestamp"] = ts
                msgs.append(m)
                ids.append("d%d:%d" % (seed, n))
                n += 1
            adds.append({"request_id": "d%d:r%d" % (seed, len(adds)), "user_id": "d%d:u%d" % (seed, u),
                         "session_id": s, "messages": msgs, "_message_ids": ids})
    return arms_data.build("rnd%d" % seed, adds, [], {})


def _service_view(data, uid):
    """The user's messages as the service stores them: seq = order within the user, session = scoped key."""
    rows, by_msg = {}, {}
    for m in data.by_user[uid]:
        said = timestamp_to_datetime(m.timestamp, "x")[0] if m.timestamp is not None else None
        r = Row(internal_id(m.service_id), m.content, said, m.upos, session_key(uid, m.session_id))
        rows[(r.session, r.seq)] = r
        by_msg[id(m)] = r
    layouts = {session_key(uid, sid): SessionLayout.from_seqs(m.upos for m in sl)
               for sid, sl in data.sessions[uid].items()}
    return rows, by_msg, layouts


@pytest.mark.parametrize("seed", range(12))
def test_service_assembler_equals_the_offline_fit_arm(seed, tok, tmp_path):
    data = _random_dataset(seed, interleave=seed % 2 == 1)
    vecs = _Emb().embed([m.content for m in data.msgs])
    ix = BackboneIndex(data, vecs, lambda q: vecs[0], tmp_dir=tmp_path)
    try:
        arm = A2Arm(ix, gran="fit", bm25_weight=0.0, tok=tier0v2.TokenCounter())
        rng = random.Random(seed)
        for uid in data.by_user:
            rows, by_msg, layouts = _service_view(data, uid)
            msgs = data.by_user[uid]
            for trial in range(6):
                order = rng.sample(msgs, rng.randint(1, len(msgs)))
                fused = [(m, 1.0 / (61 + k)) for k, m in enumerate(order)]
                top_k = rng.choice([1, 3, 10, 100])
                full = sum(tok(window_item([by_msg[id(m)]], 0)) + 4 for m in msgs)
                for budget in (rng.randint(1, max(2, full)), full * 3, 117_760, 40):
                    want = arm._fit(fused, top_k, budget)
                    sfused = [(by_msg[id(m)], s) for m, s in fused]
                    got = assemble_fit(sfused, sfused[:100], layouts, lambda s, q: rows[(s, q)], top_k, budget,
                                       tok).items
                    assert [(it.item_id, it.content, it.score) for it in want] == \
                        [(it.id, it.content, it.score) for it in got], (seed, uid, trial, top_k, budget)
    finally:
        ix.close()


def test_random_interleaved_datasets_exercise_gapped_sessions():
    gapped = 0
    for seed in range(1, 12, 2):
        data = _random_dataset(seed, interleave=True)
        for uid in data.by_user:
            gapped += sum(lay.seqs is not None for lay in _service_view(data, uid)[2].values())
    assert gapped >= 5
