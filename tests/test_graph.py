"""N3 graph expansion: store graph, strategies, merge with a displacement cap (no model, no server)."""
from __future__ import annotations

import numpy as np
import pytest

from tam.arms.backbone import A2Arm, BackboneIndex
from tam.arms.data import build
from tam.graph.expand import Expander, Params
from tam.graph.store import build_graph, canon_subject
from tam.tier0v2 import FRAMING_TOKENS, TokenCounter

DIM = 16


def unit(rng):
    v = rng.normal(size=DIM)
    return (v / np.linalg.norm(v)).astype(np.float32)


class FakeCtx:
    """The parts of tam.graph.runner.Context the expander uses, over a synthetic two-session user."""

    def __init__(self, tmp_path):
        rng = np.random.default_rng(0)
        uid = "ds:u1"
        adds = []
        for s in range(2):
            msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": "s%d message %d " % (s, i) + "x" * (40 * i),
                     "timestamp": 1_700_000_000_000 + s * 86_400_000} for i in range(10)]
            adds.append({"request_id": "r%d" % s, "user_id": uid, "session_id": "ds:u1:s%d" % s, "messages": msgs,
                         "_message_ids": ["ds:u1:s%d:m%d" % (s, i) for i in range(10)]})
        self.data = build("ds", adds, [], {})
        self.vecs = np.stack([unit(rng) for _ in self.data.msgs])
        self.q = unit(rng)
        self.qtext = "what happened?"
        self.ix = BackboneIndex(self.data, self.vecs, lambda t: self.q, tmp_dir=tmp_path)
        self.tok = TokenCounter()
        self.a2 = A2Arm(self.ix, gran="fit", seeds=0, bm25_weight=0.0, tok=self.tok, framing=FRAMING_TOKENS)
        texts = {}
        mems = []
        for k in range(6):  # memory k cites the user message 2k of session k % 2, and subject "budget" on 0, 2, 4
            s = k % 2
            mems.append({"mid": "mem%d" % k, "text": "memory %d" % k, "slot": "user|thing_%d" % k,
                         "evidence": ["ds:u1:s%d:m%d" % (s, (2 * k) % 10)], "subjects": ["Budget"] if k % 2 == 0
                         else ["Craig"], "tags": ["t%d" % k], "stated": ["2024-01-0%d" % (k + 1)], "upos": k})
            texts["memory %d" % k] = unit(rng)
        self.dump = {"user_id": uid, "user_name": "Craig", "memories": mems, "retractions": []}
        self.g = build_graph(self.dump, lambda ts: np.stack([texts[t] for t in ts]), "test", self.data.owner)

    def graph(self, uid):
        return self.g

    def qvec(self, text):
        return self.q


@pytest.fixture
def ctx(tmp_path):
    c = FakeCtx(tmp_path)
    yield c
    c.ix.close()


def test_canon_subject():
    assert canon_subject("The Flask apps") == "flask app"
    assert canon_subject("my  budget-tracker!") == "budget-tracker"
    assert canon_subject("the") is None


def test_graph_drops_user_name_and_folds_subjects(ctx):
    g = ctx.g
    assert g.n == 6
    assert set(g.subj_mems) == {"budget"}                  # "Craig" is the user
    assert g.subj_mems["budget"] == [0, 2, 4]
    assert g.subj_alias["budget"] == ["Budget"]
    assert g.msg_mems["ds:u1:s0:m0"] == [0]
    assert np.allclose(np.linalg.norm(g.X, axis=1), 1.0)


def test_base_equals_a2_fit(ctx):
    ex = Expander(ctx)
    for b in (300, 2000, 117_760):
        got = ex.search("ds:u1", ctx.qtext, Params("base"), 100, budget=b)
        ref = ctx.a2.search("ds:u1", ctx.qtext, None, 100, budget=b)
        assert [i.content for i in got] == [i.content for i in ref]


def test_memhop_order_and_evidence(ctx):
    ex = Expander(ctx)
    V = ctx.ix.fused("ds:u1", ctx.qtext, 0.0, 100)
    x = ex.memhop("ds:u1", ctx.qtext, V, Params("memhop", k_mem=3))
    sims = ctx.g.X @ ctx.q.astype(np.float64)
    top = list(np.argsort(-sims, kind="stable")[:3])
    assert [m.base for m, _ in x] == [ctx.g.mems[i].evidence[0] for i in top]


@pytest.mark.parametrize("cap", [0, 1, 2, 5])
def test_cap_bounds_displacement(ctx, cap):
    ex = Expander(ctx)
    for b in (200, 400, 800):
        base = ex.search("ds:u1", ctx.qtext, Params("base"), 100, budget=b)
        got = ex.search("ds:u1", ctx.qtext, Params("subject", seeds="mem", k_mem=6, w=5.0, cap=cap), 100, budget=b)
        new = ex.prefix_set(got, b) - ex.prefix_set(base, b)
        assert len(new) <= cap


def test_nbrhop_two_hops_reach_further(ctx):
    ex = Expander(ctx)
    V = ctx.ix.fused("ds:u1", ctx.qtext, 0.0, 100)
    p1 = Params("nbrhop", seeds="mem", k_mem=1, hops=1, edges="s", subj_df=8)
    one = {m.base for m, _ in ex.nbrhop("ds:u1", ctx.qtext, V, p1)}
    seed = ex.top_memories("ds:u1", ctx.qtext, 1)[0][0]
    if "budget" in ctx.g.mems[seed].subjects:
        assert one == {ctx.g.mems[j].evidence[0] for j in (0, 2, 4) if j != seed}
    else:
        assert one == set()


def test_block_front_is_chronological(ctx):
    ex = Expander(ctx)
    p = Params("subject", seeds="mem", k_mem=6, n_subj=1, as_block=True, cap=10, cap_frac=0.5)
    items = ex.search("ds:u1", ctx.qtext, p, 100, budget=2000)
    first = items[0]
    lines = first.content.split("\n")
    assert len(lines) >= 2
    order = [s for s, _ in first.spans]
    msgs = {m.base: m for m in ctx.data.msgs}
    keys = [(msgs[b].timestamp, msgs[b].upos) for b in order]
    assert keys == sorted(keys)
    rest = set().union(*[it.message_ids for it in items[1:]])
    assert not (first.message_ids & rest) or all(len(it.message_ids) > 1 for it in items[1:]
                                                 if it.message_ids & first.message_ids)
