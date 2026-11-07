"""R2 arms on a synthetic dataset (no model server, no embedding cache, no TypeDB)."""
import numpy as np
import pytest

from tam.arms import data as arms_data
from tam.arms.backbone import A2Arm, BackboneIndex, parse_variant
from tam.graph.expand import Params
from tam.r1.arms import BASELINE, ArmExpander
from tam.r1.ctx import NoKeywords
from tam.r2 import choose, grids
from tam.r2.arms import R2Expander, Shared, hybrid_fuse, pack_tail, t0_params, t0w1_params
from tam.tier0v2 import FRAMING_TOKENS, Item, TokenCounter, assert_isolated

DIM = 16
TS = 1709456460000


def _synthetic(seed=0, users=3, sessions=4, per_session=14):
    rng = np.random.default_rng(seed)
    topics = rng.normal(size=(6, DIM))
    adds, vecs = [], []
    k = 0
    for u in range(users):
        uid = "syn:conv-%d" % (u + 1)
        for s in range(sessions):
            msgs, ids = [], []
            t, left = None, 0
            for j in range(per_session):
                if left == 0:
                    t = int(rng.integers(0, len(topics)))
                    left = int(rng.integers(3, 6))
                left -= 1
                v = topics[t] + 0.35 * rng.normal(size=DIM)
                vecs.append(v / np.linalg.norm(v))
                role = "user" if j % 2 == 0 else "assistant"
                msgs.append({"role": role, "content": "%s msg %d %s" % (role, k, "word " * int(rng.integers(1, 60))),
                             "timestamp": TS + 86_400_000 * s})
                ids.append("%s:S%d:%d" % (uid, s, j))
                k += 1
            adds.append({"request_id": "%s:s%d" % (uid, s), "user_id": uid, "session_id": "%s:s%d" % (uid, s),
                         "messages": msgs, "_message_ids": ids})
    questions = [{"qa_id": "q%d" % i, "user_id": "syn:conv-%d" % (i % users + 1), "query": "question %d" % i,
                  "evidence": ["syn:conv-%d:S%d:%d" % (i % users + 1, i % sessions, (3 * i) % per_session)],
                  "category": "c", "governance": None} for i in range(12)]
    data = arms_data.build("syn", adds, questions, {})
    return data, np.asarray(vecs, dtype=np.float32), rng


class Ctx:
    def __init__(self, tmp_path):
        data, vecs, rng = _synthetic()
        self.data, self.vecs = data, vecs
        self.row = {id(m): i for i, m in enumerate(data.msgs)}
        self.qv = {}
        for q in data.questions:
            v = rng.normal(size=DIM)
            self.qv[q["query"]] = (v / np.linalg.norm(v)).astype(np.float32)
        self.ix = BackboneIndex(data, vecs, lambda t: self.qv[t], tmp_dir=tmp_path, recall_n=50, bm25_n=50,
                                keyword_index=NoKeywords())
        self.tok = TokenCounter()
        self.a2 = A2Arm(self.ix, **parse_variant("fitw0"), tok=self.tok, framing=FRAMING_TOKENS)
        self.bm25 = {}
        for q in data.questions:    # fake BM25 hits: a fixed shuffle of the user's messages
            ms = self.ix.users[q["user_id"]][0]
            order = np.random.default_rng(len(q["query"]) + 7).permutation(len(ms))
            self.bm25[(q["user_id"], q["query"])] = [(ms[int(i)].mid, 1.0 / (1 + r)) for r, i in enumerate(order)]

    def vec_of(self, m):
        return self.vecs[self.row[id(m)]]


@pytest.fixture
def ctx(tmp_path):
    return Ctx(tmp_path)


def _contents(items):
    return [(it.content, tuple(sorted(it.message_ids))) for it in items]


BUDGETS = (400, 1500, 6000, 8192, 32768, 117_760)


class FakeMsg:
    def __init__(self, base, role="user", text=None, date="[2024-03-01 10:00] "):
        self.base, self.role = base, role
        self.content = text or ("text of %s" % base)
        self.rendered = date + self.content


# ------------------------------------------------------------------------------------------------ parameters
def test_t0_params_follow_the_service_table():
    assert (t0_params(8192).w, t0_params(8192).cap) == (1.0, 100)
    assert (t0_params(32768).w, t0_params(32768).cap) == (0.5, 100)
    assert (t0w1_params(32768).w, t0w1_params(32768).cap) == (1.0, 100)
    assert t0_params(32768).strategy == "userturn"


# ------------------------------------------------------------------------------------------------ equivalences
def test_default_expander_is_the_shipped_arm(ctx):
    a, b = ArmExpander(ctx), R2Expander(ctx)
    for q in ctx.data.questions:
        for B in BUDGETS:
            p = t0_params(B)
            assert _contents(a.search(q["user_id"], q["query"], p, 100, budget=B)) == \
                _contents(b.search(q["user_id"], q["query"], p, 100, budget=B))


def test_pool_limits_the_candidates(ctx):
    for n in (5, 12, 30):
        ex = R2Expander(ctx, pool=n)
        for q in ctx.data.questions:
            V = ex.vlist(q["user_id"], q["query"])
            assert len(V) == min(n, len(ctx.ix.users[q["user_id"]][0]))
            top = ctx.ix.vector_ranked(q["user_id"], q["query"], 100, n=n)
            assert [id(m) for m, _ in V] == [id(m) for m, _ in top]


def test_larger_pool_extends_the_candidate_order(ctx):
    q = ctx.data.questions[0]
    small = R2Expander(ctx, pool=10).vlist(q["user_id"], q["query"])
    large = R2Expander(ctx, pool=30).vlist(q["user_id"], q["query"])
    assert [id(m) for m, _ in large[:10]] == [id(m) for m, _ in small]


# ------------------------------------------------------------------------------------------------ hybrid
def test_hybrid_fuse_order_and_ties():
    a, b, c, d = (FakeMsg(x) for x in "abcd")
    out = hybrid_fuse([a, b, c], [c, d], 1.0, 10)
    assert [m.base for m, _ in out] == ["c", "a", "b", "d"]    # c in both lists; b ties d, dense first
    out = hybrid_fuse([a, b, c], [c, d], 0.01, 10)      # a tiny BM25 weight leaves the dense order
    assert [m.base for m, _ in out][:3] == ["a", "b", "c"]
    assert len(hybrid_fuse([a, b, c], [c, d], 1.0, 2)) == 2    # cut to n


def test_hybrid_scope_user_drops_assistant_hits():
    a = FakeMsg("a")
    u, s = FakeMsg("u", "user"), FakeMsg("s", "assistant")
    allv = [m.base for m, _ in hybrid_fuse([a], [s, u], 1.0, 10, "all")]
    usr = [m.base for m, _ in hybrid_fuse([a], [s, u], 1.0, 10, "user")]
    assert "s" in allv and "s" not in usr and "u" in usr
    with pytest.raises(ValueError):
        hybrid_fuse([a], [u], 1.0, 10, "nope")


def test_hybrid_expander_end_to_end(ctx):
    for scope in ("all", "user"):
        ex = R2Expander(ctx, pool=30, bm25=ctx.bm25, wb=0.5, scope=scope)
        for q in ctx.data.questions:
            V = ex.vlist(q["user_id"], q["query"])
            assert len(V) <= 30
            assert len({id(m) for m, _ in V}) == len(V)
            for B in (1500, 32768):
                items = ex.search(q["user_id"], q["query"], t0_params(B), 100, budget=B)
                assert_isolated(items, q["user_id"], ctx.data.owner)
                assert len(items) <= 100


def test_hybrid_needs_the_hits(ctx):
    with pytest.raises(ValueError):
        R2Expander(ctx, pool=30, wb=0.5)


# ------------------------------------------------------------------------------------------------ tail pack
def _words(t):
    return len(t.split())


def _mk_items(n, words=10):
    return [Item(" ".join(["w%d" % i] * words), frozenset(["b%d" % i]), 1.0 - i / 100, (("b%d" % i, 5),))
            for i in range(n)]


def test_pack_tail_fills_the_budget_without_touching_earlier_items():
    items = _mk_items(3)                          # 3 items x (10 + 4 framing)
    R = [(FakeMsg("b0", text="x " * 5), 1.0), (FakeMsg("n1", text="y " * 5), 0.5), (FakeMsg("n2", text="z " * 5), 0.4),
         (FakeMsg("n3", text="q " * 5), 0.3)]
    budget = 3 * 14 + 14                          # room for about 14 more words
    out = pack_tail(items, R, budget, 3, _words, _words, framing=4)
    assert len(out) == 3 and out[:2] == items[:2]
    assert out[2].message_ids >= items[2].message_ids and "b0" not in (out[2].message_ids - items[2].message_ids)
    added = out[2].message_ids - items[2].message_ids
    assert added and added <= {"n1", "n2", "n3"}
    assert sum(_words(it.content) + 4 for it in out) <= budget
    assert out[2].content.startswith(items[2].content)
    assert out[2].spans[-1][1] == len(out[2].content)


def test_pack_tail_skips_what_does_not_fit_and_continues():
    items = _mk_items(2, words=10)
    big = FakeMsg("big", text="w " * 60)
    small = FakeMsg("small", text="s " * 3)
    out = pack_tail(items, [(big, 1.0), (small, 0.9)], 2 * 14 + 12, 2, _words, _words, framing=4)
    added = out[1].message_ids - items[1].message_ids
    assert added == {"small"}


def test_pack_tail_leaves_other_lists_alone():
    items = _mk_items(3)
    R = [(FakeMsg("n1"), 1.0)]
    assert pack_tail(items, R, 10, 3, _words, _words) is not items and pack_tail(items, R, 10, 3, _words, _words) == items
    assert pack_tail(items, R, 10_000, 5, _words, _words) == items          # fewer than top_k items
    assert pack_tail([], R, 10_000, 3, _words, _words) == []


def test_pack_expander_keeps_the_head_and_the_budget(ctx):
    """top_k 8 and a pool of 56 (every message of a user): the 8 items leave candidates uncovered, so the pack acts."""
    base, packed = R2Expander(ctx, pool=56), R2Expander(ctx, pool=56, pack=True)
    tok = ctx.tok
    changed = 0
    for q in ctx.data.questions:
        for B in (500, 800, 1200, 2000, 32768):
            a = base.search(q["user_id"], q["query"], t0_params(B), 8, budget=B)
            b = packed.search(q["user_id"], q["query"], t0_params(B), 8, budget=B)
            assert_isolated(b, q["user_id"], ctx.data.owner)
            assert len(a) == len(b) <= 8
            assert _contents(a[:-1]) == _contents(b[:-1])
            assert a[-1].message_ids <= b[-1].message_ids
            ta = sum(tok(it.content) + FRAMING_TOKENS for it in a)
            tb = sum(tok(it.content) + FRAMING_TOKENS for it in b)
            if len(a) == 8 and ta <= B:
                assert tb <= B
            else:
                assert _contents(a) == _contents(b)
            changed += int(_contents(a) != _contents(b))
    assert changed > 0


# ------------------------------------------------------------------------------------------------ A2-confirm, grids
def test_a2c_spec_builds_and_runs(ctx):
    spec = dict(grids.configs("pk")[1], arm="a2c", tau=0.3, rmax=3)
    ex = Shared(ctx).expander(spec)
    assert ex.pack and ex.pool == 200
    for q in ctx.data.questions:
        items = ex.search(q["user_id"], q["query"], t0_params(32768), 100, budget=32768)
        assert_isolated(items, q["user_id"], ctx.data.owner)
        assert len(items) <= 100


def test_grids_are_registered_as_documented():
    assert [c["label"] for c in grids.configs("p")] == ["p100", "p300", "p500"]      # p200 is T0
    assert grids.grid_labels("P") == ["p100", "p200", "p300", "p500"]
    assert [c["pool"] for c in grids.configs("pk")] == [100, 200, 300, 500]
    assert len(grids.configs("h")) == 6 and len(grids.configs("ph", "p")) == 18 and len(grids.configs("e1")) == 4
    assert [c["pool"] for c in grids.configs("desc")] == [400, 1000, 400, 1000]
    assert len(grids.a2_labels(0)) == 12
    labels = [c["label"] for a in ("t0", "t0w1", "p", "pk", "desc", "h") for c in grids.configs(a)]
    labels += [c["label"] for f in "pk" for c in grids.configs("ph", f)]
    assert len(labels) == len(set(labels))
    for lab in labels + ["p200"]:
        assert grids.spec_of(lab)["label"] in (lab, "t0")
    assert all(c["wb"] > 0 for c in grids.configs("h"))


# ------------------------------------------------------------------------------------------------ cross-fit
def test_crossfit_chooses_on_the_other_fold():
    meta = {"a": {"user_id": "d:u-1"}, "b": {"user_id": "d:u-2"}, "c": {"user_id": "d:u-3"}, "d": {"user_id": "d:u-4"}}

    def row(x):
        return {"budget32768": x}
    rows = {"x": {"a": row(0.9), "b": row(0.1), "c": row(0.9), "d": row(0.1)},
            "y": {"a": row(0.2), "b": row(0.8), "c": row(0.2), "d": row(0.8)}}
    # fold 1 = odd users (a, c); fold 0 = even users (b, d). Fold 0 reports with the config best on fold 1: x.
    out, chosen = choose.crossfit(["x", "y"], rows, meta, ["a", "b", "c", "d"], 32768)
    assert chosen[0]["label"] == "x" and chosen[1]["label"] == "y"
    assert out["b"] == rows["x"]["b"] and out["a"] == rows["y"]["a"]
    # ties go to the first label in grid order
    rows2 = {"x": {q: row(0.5) for q in meta}, "y": {q: row(0.5) for q in meta}}
    _, chosen = choose.crossfit(["x", "y"], rows2, meta, list(meta), 32768)
    assert chosen[0]["label"] == "x" and chosen[1]["label"] == "x"
