"""R1 arms. Each arm changes the vector ranking `V` (the user's messages by cosine to the question, top 200) before
the unchanged `userturn` merge and `fit` assembly of the baseline, or (A2) the unit the assembler builds.

Baseline `fitw0+userturn` = tam.graph.expand.Expander with Params("userturn", w=1, cap=100): the vector list
restricted to the user's own turns is fused with the vector list by reciprocal-rank fusion and A2's `fit` assembler
builds the items. (Both folds of the earlier N3 cross-fit chose w=1, cap=100; it is fixed here.)

  Identity      V unchanged                                              (the baseline)
  CERerank      the top-100 of V reordered by a cross-encoder score      (arm C)
  CESession     C plus a session prior built from the cross-encoder      (arm C+S, lambda)
  SessionPrior  RRF of message rank with the rank of the message's session, session score = sum of the top-3
                message cosines of the session over all of the user's messages   (arm A1, lambda)
  SegArm        A2's `fit` assembler, but the seed's window is its segment (valleys of adjacent-message cosine),
                at most rmax messages either side                         (arm A2, tau, rmax)
  ClusterTree   per-user average-linkage clusters of the message vectors; the question picks the top clusters by
                centroid cosine, their members join V by RRF               (arm A3, size, ntop, w)

Nothing here embeds or calls a model. Vectors are the cached message vectors.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np

from tam.arms.backbone import A2Arm, parse_variant
from tam.graph.expand import Expander, Params
from tam.service.core import truncate_tokens
from tam.tier0v2 import FRAMING_TOKENS, Item, TokenCounter

RRF_K = 60
CE_DEPTH = 100
MEMBER_CAP = 100                                  # A3: at most this many members per selected cluster
BASELINE = Params("userturn", w=1.0, cap=100)    # fitw0 + userturn
FITW0 = Params("base")                           # fitw0 alone (reference)


# ------------------------------------------------------------------------------------------------ expander
class ArmExpander(Expander):
    """The N3 expander with the vector list replaced by an arm's list (and optionally the assembler by an arm's).

    With no transform and no assembler it is exactly tam.graph.expand.Expander (tested)."""

    def __init__(self, ctx, transform: Optional[Callable] = None, a2: Optional[A2Arm] = None):
        super().__init__(ctx)
        self.transform = transform
        if a2 is not None:
            self.a2 = a2
        self._tv: dict = {}

    def vlist(self, uid: str, query: str, top_k: int = 100) -> list:
        V = self.ix.fused(uid, query, 0.0, top_k)
        if self.transform is None:
            return V
        key = (uid, query, top_k)
        hit = self._tv.get(key)
        if hit is None:
            hit = self.transform(uid, query, V)
            if len(self._tv) > 20000:
                self._tv.clear()
            self._tv[key] = hit
        return hit

    def base_for(self, uid: str, query: str, budget: int, top_k: int = 100):
        key = (uid, query, budget, top_k)
        hit = self._base.get(key)
        if hit is None:
            V = self.vlist(uid, query, top_k)
            base = self.a2._fit(V, top_k, budget)
            cum = n = 0
            bp: set = set()
            for it in base:
                t = self.tok(it.content) + FRAMING_TOKENS
                if cum + t > budget:
                    break
                cum += t
                n += 1
                bp |= it.message_ids
            blocking = frozenset(base[n].message_ids) if n < len(base) else frozenset()
            hit = (V, base, frozenset(bp), blocking)
            if len(self._base) > 20000:
                self._base.clear()
            self._base[key] = hit
        return hit


def wrrf(lists: Sequence[Sequence], weights: Sequence[float], k: int = RRF_K) -> list:
    """Weighted reciprocal-rank fusion of lists of (Msg, score); ties keep first appearance (first list first)."""
    score: dict = {}
    order: dict = {}
    obj: dict = {}
    for lst, wt in zip(lists, weights):
        seen = set()
        r = 0
        for m, _ in lst:
            if id(m) in seen:
                continue
            seen.add(id(m))
            r += 1
            score[id(m)] = score.get(id(m), 0.0) + wt / (k + r)
            order.setdefault(id(m), len(order))
            obj[id(m)] = m
    return [(obj[i], s) for i, s in sorted(score.items(), key=lambda kv: (-kv[1], order[kv[0]]))]


def _dedupe(lst: Sequence) -> list:
    seen, out = set(), []
    for m, s in lst:
        if id(m) not in seen:
            seen.add(id(m))
            out.append((m, s))
    return out


# ------------------------------------------------------------------------------------------------ C: cross-encoder
class CEScores:
    """Cross-encoder scores for the top-100 candidates of each (user, question): (uid, query) -> {message id: score}."""

    def __init__(self, table: dict):
        self.table = table

    def has(self, uid: str, query: str) -> bool:
        return (uid, query) in self.table

    def get(self, uid: str, query: str) -> dict:
        return self.table[(uid, query)]


class CERerank:
    """Arm C: reorder V[:100] by cross-encoder score (higher first, ties by vector rank); V[100:] keep their order.
    Messages whose id has no score (should not happen) keep their vector order behind the scored ones."""

    def __init__(self, ce: CEScores, depth: int = CE_DEPTH):
        self.ce, self.depth = ce, depth

    def __call__(self, uid: str, query: str, V: Sequence) -> list:
        sc = self.ce.get(uid, query)
        head, tail = list(V[:self.depth]), list(V[self.depth:])
        missing = [m.mid for m, _ in head if m.mid not in sc]
        if missing:
            raise KeyError("cross-encoder score missing for %d candidates of %s" % (len(missing), query[:50]))
        order = sorted(range(len(head)), key=lambda i: (-sc[head[i][0].mid], i))
        return [head[i] for i in order] + tail


class SessionLayout:
    """Per user: the session index of each message row (Add order = ix.users order)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self._u: dict = {}

    def user(self, uid: str):
        d = self._u.get(uid)
        if d is None:
            ms = self.ctx.ix.users[uid][0]
            ids: dict = {}
            sidx = np.fromiter((ids.setdefault(m.session_id, len(ids)) for m in ms), dtype=np.int64, count=len(ms))
            order = np.argsort(sidx, kind="stable")
            bounds = np.concatenate([[0], np.cumsum(np.bincount(sidx, minlength=len(ids)))])
            d = (sidx, order, bounds)
            self._u[uid] = d
        return d


def _rank_desc(scores: np.ndarray) -> np.ndarray:
    """1-based rank of each entry by score descending, ties by index."""
    idx = np.lexsort((np.arange(len(scores)), -scores))
    r = np.empty(len(scores), dtype=np.int64)
    r[idx] = np.arange(1, len(scores) + 1)
    return r


class CESession:
    """Arm C+S: the cross-encoder rerank plus a session prior from the cross-encoder. Session score = sum of the
    top-3 sigmoid(cross-encoder score) among the session's candidates (top-100 of V); a message scores
    1/(60 + its cross-encoder rank) + lam/(60 + its session's rank among the candidate sessions)."""

    def __init__(self, ce: CEScores, lam: float, depth: int = CE_DEPTH):
        self.ce, self.lam, self.depth = ce, lam, depth

    def __call__(self, uid: str, query: str, V: Sequence) -> list:
        sc = self.ce.get(uid, query)
        head, tail = list(V[:self.depth]), list(V[self.depth:])
        base = sorted(range(len(head)), key=lambda i: (-sc[head[i][0].mid], i))
        rank = {i: r + 1 for r, i in enumerate(base)}
        per: dict = {}
        for i, (m, _) in enumerate(head):
            per.setdefault(m.session_id, []).append(1.0 / (1.0 + math.exp(-sc[m.mid])))
        ssc = {s: sum(sorted(v, reverse=True)[:3]) for s, v in per.items()}
        sids = list(ssc)
        srank = dict(zip(sids, _rank_desc(np.array([ssc[s] for s in sids]))))
        key = [(-(1.0 / (RRF_K + rank[i]) + self.lam / (RRF_K + srank[head[i][0].session_id])), i)
               for i in range(len(head))]
        order = [i for _, i in sorted(key)]
        return [head[i] for i in order] + tail


# ------------------------------------------------------------------------------------------------ A1: session prior
class SessionPrior:
    """Arm A1: score(m) = 1/(60 + position of m in the input list) + lam/(60 + rank of m's session), where a
    session's score is the sum of the top-3 cosines of its messages to the question over ALL of the user's messages.
    The input list is V (or, in a combination, the cross-encoder's list); the pool is that list."""

    def __init__(self, ctx, layout: SessionLayout, lam: float, cache: Optional[dict] = None):
        self.ctx, self.layout, self.lam = ctx, layout, lam
        self._srank = cache if cache is not None else {}

    def session_ranks(self, uid: str, query: str) -> np.ndarray:
        key = (uid, query)
        r = self._srank.get(key)
        if r is None:
            ix = self.ctx.ix
            _, mat, _ = ix.users[uid]
            qv = np.asarray(ix.query_vec(truncate_tokens(query, ix.max_query_tokens) or " "), dtype=np.float32)
            sims = mat @ qv
            sidx, order, bounds = self.layout.user(uid)
            srt = sims[order]
            tot = np.empty(len(bounds) - 1)
            for s in range(len(tot)):
                seg = srt[bounds[s]:bounds[s + 1]]
                tot[s] = float(np.sort(seg)[-3:].sum()) if len(seg) > 3 else float(seg.sum())
            r = _rank_desc(tot)
            if len(self._srank) > 50000:
                self._srank.clear()
            self._srank[key] = r
        return r

    def __call__(self, uid: str, query: str, V: Sequence) -> list:
        r = self.session_ranks(uid, query)
        sidx = self.layout.user(uid)[0]
        key = [(-(1.0 / (RRF_K + p + 1) + self.lam / (RRF_K + r[sidx[m.upos]])), p) for p, (m, _) in enumerate(V)]
        order = [p for _, p in sorted(key)]
        return [V[p] for p in order]


# ------------------------------------------------------------------------------------------------ A2: segments
def depth_scores(g: np.ndarray, win: int = 3) -> np.ndarray:
    """Valley depth of each gap similarity g[i] (cosine of message i and i+1): (max of the up to `win` gaps to the
    left - g[i]) + (max of the up to `win` gaps to the right - g[i]); a side with no gap adds 0. Zero unless g[i] is a
    local minimum (g[i] <= both neighbours; the ends count as satisfied)."""
    n = len(g)
    d = np.zeros(n)
    for i in range(n):
        if (i > 0 and g[i] > g[i - 1]) or (i < n - 1 and g[i] > g[i + 1]):
            continue
        left = g[max(0, i - win):i]
        right = g[i + 1:i + 1 + win]
        d[i] = (float(left.max() - g[i]) if len(left) else 0.0) + (float(right.max() - g[i]) if len(right) else 0.0)
    return d


class Segmenter:
    """Segments of every session from the valleys of adjacent-message cosine. Boundary after message i iff
    depth[i] >= tau (tau None: no boundary). `bounds(uid, session_id, tau)` -> (lo, hi) arrays by session position."""

    def __init__(self, ctx, win: int = 3):
        self.ctx, self.win = ctx, win
        self._depth: dict = {}
        self._seg: dict = {}

    def depth(self, uid: str, session_id: str) -> np.ndarray:
        key = (uid, session_id)
        d = self._depth.get(key)
        if d is None:
            sl = self.ctx.data.sessions[uid][session_id]
            if len(sl) < 2:
                d = np.zeros(0)
            else:
                V = np.stack([self.ctx.vec_of(m) for m in sl]).astype(np.float64)
                V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
                d = depth_scores((V[:-1] * V[1:]).sum(axis=1), self.win)
            self._depth[key] = d
        return d

    def bounds(self, uid: str, session_id: str, tau: Optional[float]):
        key = (uid, session_id, tau)
        hit = self._seg.get(key)
        if hit is None:
            n = len(self.ctx.data.sessions[uid][session_id])
            lo = np.zeros(n, dtype=np.int64)
            hi = np.full(n, n - 1, dtype=np.int64)
            if tau is not None and n > 1:
                cut = np.nonzero(self.depth(uid, session_id) >= tau)[0]    # boundary after position i
                start = 0
                for c in list(cut) + [n - 1]:
                    lo[start:c + 1] = start
                    hi[start:c + 1] = c
                    start = c + 1
            hit = (lo, hi)
            self._seg[key] = hit
        return hit


class SegArm(A2Arm):
    """A2 `fit` (vectors only) whose window around a seed is the seed's segment, at most `rmax` messages either side.
    tau None and rmax 1 is exactly the ±1 window of A2 `fitw0` (tested)."""

    def __init__(self, ix, seg: Segmenter, tau: Optional[float], rmax: int, tok: Optional[TokenCounter] = None,
                 framing: int = FRAMING_TOKENS):
        super().__init__(ix, **parse_variant("fitw0"), tok=tok, framing=framing)
        self.seg, self.tau, self.rmax = seg, tau, rmax
        self.label = "A2seg:tau%s_r%d" % ("inf" if tau is None else "%g" % tau, rmax)

    def _span(self, m):
        lo, hi = self.seg.bounds(m.user_id, m.session_id, self.tau)
        return max(int(lo[m.spos]), m.spos - self.rmax), min(int(hi[m.spos]), m.spos + self.rmax)

    def _windows(self, fused, top_k, seeds):
        spans: list = []  # [session list, lo, hi, score]; positions are spos
        for m, s in fused[:seeds]:
            sl = self.ix.session_msgs(m)
            lo, hi = self._span(m)
            target = None
            for sp in spans:
                if sp[0] is sl and lo <= sp[2] + 1 and hi >= sp[1] - 1:
                    target = sp
                    break
            if target is None:
                if len(spans) >= top_k:
                    continue
                spans.append([sl, lo, hi, s])
                continue
            target[1], target[2] = min(target[1], lo), max(target[2], hi)
            changed = True
            while changed:
                changed = False
                for sp in spans:
                    if sp is not target and sp[0] is sl and sp[1] <= target[2] + 1 and sp[2] >= target[1] - 1:
                        target[1], target[2] = min(target[1], sp[1]), max(target[2], sp[2])
                        spans.remove(sp)
                        changed = True
                        break
        out = [self._block(sp[0][sp[1]:sp[2] + 1], sp[3]) for sp in spans]
        covered = {id(m) for sp in spans for m in sp[0][sp[1]:sp[2] + 1]}
        for m, s in fused:
            if len(out) >= top_k:
                break
            if id(m) not in covered:
                covered.add(id(m))
                out.append(self._single(m, s))
        return out


# ------------------------------------------------------------------------------------------------ A3: cluster tree
def average_linkage(X: np.ndarray) -> np.ndarray:
    """Average-linkage agglomerative clustering on cosine distance (1 - cosine) of unit rows, by the nearest-neighbour
    chain. Returns the merges (n-1, 3): slot a, slot b, height; sorted by height. Slots are original row indices (a
    cluster lives in the slot of one of its rows), so applying the first n-k merges by union-find gives k clusters."""
    n = len(X)
    if n < 2:
        return np.zeros((0, 3))
    D = 1.0 - (X.astype(np.float64) @ X.astype(np.float64).T)
    np.fill_diagonal(D, np.inf)
    active = np.ones(n, dtype=bool)
    size = np.ones(n)
    merges = []
    chain: list = []
    while len(merges) < n - 1:
        if not chain:
            chain.append(int(np.argmax(active)))
        while True:
            a = chain[-1]
            row = np.where(active, D[a], np.inf)
            row[a] = np.inf
            b = int(np.argmin(row))
            if len(chain) > 1 and row[chain[-2]] <= row[b]:
                b = chain[-2]
            if len(chain) > 1 and b == chain[-2]:
                break
            chain.append(b)
        a = chain.pop()
        b = chain.pop()
        h = float(D[a, b])
        new = (size[a] * D[a] + size[b] * D[b]) / (size[a] + size[b])
        D[b, :] = new
        D[:, b] = new
        D[b, b] = np.inf
        D[a, :] = np.inf
        D[:, a] = np.inf
        active[a] = False
        size[b] += size[a]
        merges.append((a, b, h))
    m = np.array(merges)
    return m[np.argsort(m[:, 2], kind="stable")]


def cut_labels(n: int, merges: np.ndarray, k: int) -> np.ndarray:
    """Cluster label (0..k-1) of each row after the first n-k merges."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in merges[:max(0, n - k)]:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots: dict = {}
    return np.array([roots.setdefault(find(i), len(roots)) for i in range(n)])


class ClusterTree:
    """Arm A3. Per user, an average-linkage dendrogram of the message vectors, cut into about n/size clusters. A
    question picks the `ntop` clusters whose centroids are most similar to it; their members (each cluster's members
    by cosine to the question) form a second list that joins the input list by weighted RRF (weight w)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self._dendro: dict = {}
        self._cut: dict = {}

    def dendrogram(self, uid: str) -> np.ndarray:
        d = self._dendro.get(uid)
        if d is None:
            ms, mat, _ = self.ctx.ix.users[uid]
            d = self._dendro[uid] = average_linkage(mat)
        return d

    def clusters(self, uid: str, size: int):
        key = (uid, size)
        hit = self._cut.get(key)
        if hit is None:
            ms, mat, _ = self.ctx.ix.users[uid]
            n = len(ms)
            k = max(1, int(round(n / size)))
            lab = cut_labels(n, self.dendrogram(uid), k)
            members = [np.nonzero(lab == c)[0] for c in range(lab.max() + 1)]
            cen = np.stack([mat[ix_].mean(axis=0) for ix_ in members])
            cen /= np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-12)
            hit = (members, cen.astype(np.float32))
            self._cut[key] = hit
        return hit

    def member_list(self, uid: str, query: str, size: int, ntop: int) -> list:
        ix = self.ctx.ix
        ms, mat, _ = ix.users[uid]
        qv = np.asarray(ix.query_vec(truncate_tokens(query, ix.max_query_tokens) or " "), dtype=np.float32)
        members, cen = self.clusters(uid, size)
        top = np.argsort(-(cen @ qv), kind="stable")[:ntop]
        sims = mat @ qv
        out = []
        for c in top:
            idx = members[c]
            for j in idx[np.argsort(-sims[idx], kind="stable")][:MEMBER_CAP]:
                out.append((ms[int(j)], float(sims[j])))
        return out


class ClusterFusion:
    def __init__(self, tree: ClusterTree, size: int, ntop: int, w: float):
        self.tree, self.size, self.ntop, self.w = tree, size, ntop, w

    def __call__(self, uid: str, query: str, V: Sequence) -> list:
        L = self.tree.member_list(uid, query, self.size, self.ntop)
        return wrrf([V, L], [1.0, self.w])


class Compose:
    """Apply transforms in order (a combination arm: the cross-encoder list first, then an A transform)."""

    def __init__(self, *steps):
        self.steps = steps

    def __call__(self, uid: str, query: str, V: Sequence) -> list:
        for s in self.steps:
            V = s(uid, query, V)
        return V
