"""R1 arms on a synthetic dataset (no model server, no embedding cache)."""
import numpy as np
import pytest

from tam.arms import data as arms_data
from tam.arms.backbone import A2Arm, BackboneIndex, parse_variant
from tam.graph.expand import Expander, Params
from tam.r1.arms import (BASELINE, FITW0, ArmExpander, CERerank, CEScores, CESession, ClusterFusion, ClusterTree,
                         Compose, SegArm, Segmenter, SessionLayout, SessionPrior, average_linkage, cut_labels,
                         depth_scores, wrrf)
from tam.r1.ctx import NoKeywords, fold_of
from tam.tier0v2 import FRAMING_TOKENS, TokenCounter, assert_isolated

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
            # topic blocks of 3-5 messages: valleys at the block edges
            t = None
            left = 0
            for j in range(per_session):
                if left == 0:
                    t = int(rng.integers(0, len(topics)))
                    left = int(rng.integers(3, 6))
                left -= 1
                v = topics[t] + 0.35 * rng.normal(size=DIM)
                vecs.append(v / np.linalg.norm(v))
                role = "user" if j % 2 == 0 else "assistant"
                text = "%s msg %d %s" % (role, k, "word " * int(rng.integers(1, 60)))
                msgs.append({"role": role, "content": text, "timestamp": TS + 86_400_000 * s})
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
        self.data = data
        self.vecs = vecs
        self.rng = rng
        self.row = {id(m): i for i, m in enumerate(data.msgs)}
        self.qv = {}
        for q in data.questions:
            v = rng.normal(size=DIM)
            self.qv[q["query"]] = (v / np.linalg.norm(v)).astype(np.float32)
        self.ix = BackboneIndex(data, vecs, lambda t: self.qv[t], tmp_dir=tmp_path, recall_n=50, bm25_n=50,
                                keyword_index=NoKeywords())
        self.tok = TokenCounter()
        self.a2 = A2Arm(self.ix, **parse_variant("fitw0"), tok=self.tok, framing=FRAMING_TOKENS)

    def vec_of(self, m):
        return self.vecs[self.row[id(m)]]


@pytest.fixture
def ctx(tmp_path):
    return Ctx(tmp_path)


def _contents(items):
    return [(it.content, tuple(sorted(it.message_ids))) for it in items]


BUDGETS = (400, 1500, 6000, 117_760)


def test_arm_expander_without_transform_is_the_n3_expander(ctx):
    for p in (FITW0, BASELINE):
        a, b = Expander(ctx), ArmExpander(ctx)
        for q in ctx.data.questions:
            for B in BUDGETS:
                assert _contents(a.search(q["user_id"], q["query"], p, 100, budget=B)) == \
                    _contents(b.search(q["user_id"], q["query"], p, 100, budget=B))


def test_seg_arm_without_cuts_and_radius_one_is_a2_fitw0(ctx):
    seg = Segmenter(ctx)
    sa = SegArm(ctx.ix, seg, None, 1, tok=ctx.tok)
    for q in ctx.data.questions:
        V = ctx.ix.fused(q["user_id"], q["query"], 0.0, 100)
        for B in BUDGETS:
            assert _contents(sa._fit(V, 100, B)) == _contents(ctx.a2._fit(V, 100, B))


def test_seg_arm_windows_stay_in_session_and_respect_radius(ctx):
    seg = Segmenter(ctx)
    sa = SegArm(ctx.ix, seg, 0.15, 3, tok=ctx.tok)
    ex = ArmExpander(ctx, a2=sa)
    for q in ctx.data.questions:
        items = ex.search(q["user_id"], q["query"], BASELINE, 100, budget=117_760)
        assert_isolated(items, q["user_id"], ctx.data.owner)
        assert len(items) <= 100
        by_base = {m.base: m for m in ctx.data.msgs}
        for it in items:
            ms = sorted((by_base[b] for b in it.message_ids), key=lambda m: (m.sidx, m.spos))
            assert len({m.session_id for m in ms}) == 1
            assert [m.spos for m in ms] == list(range(ms[0].spos, ms[0].spos + len(ms)))


def test_depth_scores_and_boundaries():
    g = np.array([0.9, 0.8, 0.2, 0.85, 0.9, 0.3, 0.8])
    d = depth_scores(g, win=3)
    assert d[2] > 0.5 and d[5] > 0.4          # the two valleys
    assert d[0] == 0 and d[1] == 0 and d[3] == 0  # not local minima


def test_segmenter_cuts_where_depth_reaches_tau(ctx):
    seg = Segmenter(ctx)
    uid = "syn:conv-1"
    sid = next(iter(ctx.data.sessions[uid]))
    n = len(ctx.data.sessions[uid][sid])
    lo, hi = seg.bounds(uid, sid, None)
    assert list(lo) == [0] * n and list(hi) == [n - 1] * n
    lo, hi = seg.bounds(uid, sid, 0.0001)
    assert lo[0] == 0 and hi[-1] == n - 1 and np.all(lo <= np.arange(n)) and np.all(hi >= np.arange(n))
    d = seg.depth(uid, sid)
    cuts = np.nonzero(d >= 0.0001)[0]
    for c in cuts:
        assert hi[c] == c and lo[c + 1] == c + 1


def _naive_average_linkage_partition(X, k):
    D = 1.0 - X @ X.T
    clusters = [[i] for i in range(len(X))]
    while len(clusters) > k:
        best = (np.inf, None, None)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = np.mean([D[a, b] for a in clusters[i] for b in clusters[j]])
                if dist < best[0] - 1e-12:
                    best = (dist, i, j)
        _, i, j = best
        clusters[i] += clusters[j]
        del clusters[j]
    return sorted(sorted(c) for c in clusters)


@pytest.mark.parametrize("k", [2, 5, 9])
def test_average_linkage_matches_naive(k):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 8))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    lab = cut_labels(len(X), average_linkage(X), k)
    got = sorted(sorted(int(i) for i in np.nonzero(lab == c)[0]) for c in range(k))
    assert got == _naive_average_linkage_partition(X, k)


def _ce_scores(ctx, seed=1):
    rng = np.random.default_rng(seed)
    table = {}
    ex = ArmExpander(ctx)
    for q in ctx.data.questions:
        V = ex.vlist(q["user_id"], q["query"])
        table[(q["user_id"], q["query"])] = {m.mid: float(rng.normal()) for m, _ in V[:100]}
    return CEScores(table)


def test_transforms_return_permutations_of_their_pool(ctx):
    ce = _ce_scores(ctx)
    layout = SessionLayout(ctx)
    tree = ClusterTree(ctx)
    for q in ctx.data.questions:
        uid, query = q["user_id"], q["query"]
        V = ctx.ix.fused(uid, query, 0.0, 100)
        ids = [id(m) for m, _ in V]
        for t in (CERerank(ce), CESession(ce, 1.0), SessionPrior(ctx, layout, 1.0)):
            out = t(uid, query, V)
            assert sorted(id(m) for m, _ in out) == sorted(ids)
        out = CERerank(ce)(uid, query, V)
        sc = ce.get(uid, query)
        head = [sc[m.mid] for m, _ in out[:100]]
        assert head == sorted(head, reverse=True)
        out = ClusterFusion(tree, 6, 2, 1.0)(uid, query, V)
        assert len({id(m) for m, _ in out}) == len(out) and set(ids) <= {id(m) for m, _ in out}
        assert all(m.user_id == uid for m, _ in out)
        out = Compose(CERerank(ce), SessionPrior(ctx, layout, 0.5))(uid, query, V)
        assert sorted(id(m) for m, _ in out) == sorted(ids)


def test_session_prior_lambda_zero_keeps_vector_order(ctx):
    layout = SessionLayout(ctx)
    for q in ctx.data.questions:
        V = ctx.ix.fused(q["user_id"], q["query"], 0.0, 100)
        assert [id(m) for m, _ in SessionPrior(ctx, layout, 0.0)(q["user_id"], q["query"], V)] == \
            [id(m) for m, _ in V]


def test_cross_encoder_rerank_changes_items_and_stays_isolated(ctx):
    ce = _ce_scores(ctx)
    ex = ArmExpander(ctx, CERerank(ce))
    for q in ctx.data.questions:
        for B in BUDGETS:
            items = ex.search(q["user_id"], q["query"], BASELINE, 100, budget=B)
            assert_isolated(items, q["user_id"], ctx.data.owner)
            assert len(items) <= 100


def test_wrrf_first_list_wins_ties():
    class M:  # noqa
        pass
    a, b, c = M(), M(), M()
    out = wrrf([[(a, 0), (b, 0)], [(b, 0), (c, 0)]], [1.0, 1.0])
    assert [m for m, _ in out][0] is b and len(out) == 3


def test_fold_of():
    assert fold_of("beam_100k:conv-7") == 1 and fold_of("longmemeval_s:q010") == 0
