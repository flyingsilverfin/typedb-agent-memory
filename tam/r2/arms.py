"""R2 arms. Each arm changes the candidate list `V` of `T0` (pool size, hybrid BM25 fusion), the last assembly step (the
tail pack), the unit of the windows (R1's segments, post hoc) or adds a third fused list (E1 memory keys, diagnostic).
The user-turn merge, cap and `fit` assembler are those of `T0` = `fitw0 + userturn` at the service's per-budget
parameters (tam/service/prior.py `USERTURN_BY_BUDGET`).

  T0       the service as it ships: pool 200, w 1.0 cap 100 at 8k, w 0.5 cap 100 at 32k
  T0W1     R1's baseline: w 1.0 cap 100 at both budgets (reproduction gate)
  pool n   V = the user's messages by cosine, top n
  hybrid   V = weighted RRF (k 60; 1, wb) of the dense top n and the BM25 top n (scope all, or user turns only), cut to n
  pack     after `fit`, the last item is extended with the next-ranked uncovered candidates up to the budget

Nothing here embeds or calls a model. Vectors are the cached message vectors.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from tam.graph.expand import Params
from tam.r1.arms import RRF_K, ArmExpander, SegArm, Segmenter, wrrf
from tam.service.core import truncate_tokens
from tam.service.prior import params_for_budget
from tam.tier0v2 import FRAMING_TOKENS, Item

USER = "user"


# ------------------------------------------------------------------------------------------------ parameters
def t0_params(budget: int) -> Params:
    """The service's user-turn parameters for the reader's budget (8k: w 1.0 cap 100; 32k: w 0.5 cap 100)."""
    p = params_for_budget(budget)
    return Params("userturn", w=p.w, cap=p.cap)


def t0w1_params(budget: int) -> Params:
    return Params("userturn", w=1.0, cap=100)


# ------------------------------------------------------------------------------------------------ hybrid candidates
def hybrid_fuse(dense: Sequence, bm25: Sequence, wb: float, n: int, scope: str = "all") -> list:
    """V of the hybrid arm. dense: Msg in cosine order (the top n); bm25: Msg in BM25 order (the top n hits); scope
    'user' keeps only user turns of the BM25 list. Weighted RRF (k 60, weights 1 and wb, ties: first appearance, dense
    first), cut to the top n. Returns [(Msg, fused score)]."""
    if scope not in ("all", "user"):
        raise ValueError(scope)
    bm = [m for m in bm25 if scope == "all" or m.role == USER]
    return wrrf([[(m, 0.0) for m in dense], [(m, 0.0) for m in bm]], [1.0, wb])[:n]


# ------------------------------------------------------------------------------------------------ tail pack
def pack_tail(items: Sequence[Item], R: Sequence, budget: int, top_k: int, tok: Callable[[str], int],
              encode: Callable[[str], int], framing: int = FRAMING_TOKENS) -> list:
    """The P-pack top-up. If the list has `top_k` items and its whole token count (with framing) is within `budget`,
    the last item is extended with the next-ranked messages of R (the capped fused list) that no item holds yet (an
    evidence id already inside an item is skipped), each as '[date] content' on its own line, greedily in R order, a
    message being skipped when it does not fit, until the budget is used. The item count and the 99 earlier items are
    unchanged; the whole list stays within the budget (the last item's tokens are counted exactly, `encode` returns the
    token count of a text without caching it). Otherwise the list is returned as is."""
    items = list(items)
    if len(items) < top_k or not items:
        return items
    sizes = [tok(it.content) + framing for it in items]
    total = sum(sizes)
    if total > budget:
        return items
    last = items[-1]
    rest_total = total - sizes[-1]
    covered = set()
    for it in items:
        covered |= it.message_ids
    content = last.content
    spans = list(last.spans)
    ids = set(last.message_ids)
    slack = budget - total
    added = 0
    for m, _ in R:
        if slack <= 2:
            break
        if m.base in covered:
            continue
        line = m.rendered
        if tok(line) > slack + 3:            # cannot fit even if the join saves a token or two
            continue
        cand = content + "\n" + line
        n_cand = encode(cand)
        if rest_total + n_cand + framing > budget:
            continue
        content = cand
        slack = budget - (rest_total + n_cand + framing)
        spans.append((m.base, len(content)))
        ids.add(m.base)
        covered.add(m.base)
        added += 1
    if not added:
        return items
    items[-1] = Item(content, frozenset(ids), last.score, tuple(spans), last.time, last.item_id, last.order)
    return items


# ------------------------------------------------------------------------------------------------ E1 memory keys
class MemKeys:
    """Diagnostic (BEAM 100K): E1's extracted memories as keys that point to their evidence messages. Per user:
    the memories' cached text vectors; a question ranks the memories by cosine, and the evidence messages of the top
    `km` memories (each once, in memory order, every part of a split turn) form the list E."""

    def __init__(self, ctx, memories: dict, km: int):
        """memories: user id -> (matrix of unit memory vectors, [evidence base ids per memory])."""
        self.ctx, self.mem, self.km = ctx, memories, km
        self._parts: dict = {}

    def parts(self, uid: str) -> dict:
        d = self._parts.get(uid)
        if d is None:
            d = {}
            for m in self.ctx.ix.users[uid][0]:
                d.setdefault(m.base, []).append(m)
            self._parts[uid] = d
        return d

    def list(self, uid: str, query: str, V) -> list:
        mm = self.mem.get(uid)
        if mm is None or not len(mm[0]):
            return []
        ix = self.ctx.ix
        qv = np.asarray(ix.query_vec(truncate_tokens(query, ix.max_query_tokens) or " "), dtype=np.float32)
        X, ev = mm
        sims = X @ qv
        order = np.argsort(-sims, kind="stable")[:self.km]
        P = self.parts(uid)
        out, seen = [], set()
        for i in order:
            for b in ev[int(i)]:
                if b in seen:
                    continue
                seen.add(b)
                for m in P.get(b, []):
                    out.append((m, float(sims[int(i)])))
        return out


# ------------------------------------------------------------------------------------------------ the expander
class R2Expander(ArmExpander):
    """`T0`'s expander with an R2 candidate list (pool, hybrid), optionally R1's segment unit (`a2`), the tail pack and
    a third fused list (E1 memory keys). With the defaults it is exactly `ArmExpander` / `Expander` (tested)."""

    def __init__(self, ctx, *, pool: int = 200, bm25: Optional[dict] = None, wb: float = 0.0, scope: str = "all",
                 a2=None, pack: bool = False, memkeys: Optional[MemKeys] = None, we: float = 0.0):
        super().__init__(ctx, None, a2)
        self.pool, self.bm25, self.wb, self.scope = pool, bm25, wb, scope
        self.pack, self.memkeys, self.we = pack, memkeys, we
        if wb > 0 and bm25 is None:
            raise ValueError("a hybrid arm needs the BM25 hits")

    # candidate list V: [(Msg, score)] in rank order, the same shape `ix.fused(uid, q, 0.0)` returns
    def vlist(self, uid: str, query: str, top_k: int = 100) -> list:
        key = (uid, query)
        hit = self._tv.get(key)
        if hit is None:
            vec = self.ix.vector_ranked(uid, query, top_k, n=self.pool)
            if self.wb > 0:
                by_mid = self.ix.users[uid][2]
                hits = self.bm25.get(key, [])[:self.pool]
                hit = hybrid_fuse([m for m, _ in vec], [by_mid[mid] for mid, _ in hits], self.wb, self.pool,
                                  self.scope)
            else:
                hit = [(m, 1.0 / (RRF_K + i + 1)) for i, (m, _) in enumerate(vec)]
            if len(self._tv) > 20000:
                self._tv.clear()
            self._tv[key] = hit
        return hit

    def expansion(self, uid: str, query: str, V, p: Params) -> list:
        X = super().expansion(uid, query, V, p)
        if self.memkeys is not None:
            X = X + [self.memkeys.list(uid, query, V)]
        return X

    def assemble_with(self, uid: str, query: str, p: Params, budget: int, X, top_k: int = 100) -> list:
        if p.strategy != "userturn":
            raise ValueError("R2 arms run the user-turn strategy only")
        V, base, bp, blocking = self.base_for(uid, query, budget, top_k)
        ws = [p.w] + ([self.we] if self.memkeys is not None else [])
        R = self.capped(self.fused(V, X, ws), bp, p, budget, blocking)
        items = self.a2._fit(R, top_k, budget)
        if self.pack:
            items = pack_tail(items, R, budget, top_k, self.tok,
                              lambda s: len(self.tok.enc.encode(s, disallowed_special=())))
        return items


# ------------------------------------------------------------------------------------------------ specs -> expanders
class Shared:
    """Objects shared (by fork) between configurations of one dataset."""

    def __init__(self, ctx, memkeys: Optional[dict] = None):
        self.ctx = ctx
        self.seg = Segmenter(ctx)
        self.memkeys = memkeys or {}      # km -> MemKeys

    def params(self, spec: dict, budget: int) -> Params:
        return t0w1_params(budget) if spec["arm"] == "t0w1" else t0_params(budget)

    def expander(self, spec: dict) -> R2Expander:
        ctx = self.ctx
        a2 = None
        if spec["arm"] == "a2c":
            a2 = SegArm(ctx.ix, self.seg, spec["tau"], spec["rmax"], tok=ctx.tok)
        mk = self.memkeys[spec["km"]] if spec["arm"] == "e1" else None
        return R2Expander(ctx, pool=spec.get("pool", 200), bm25=ctx.bm25 if spec.get("wb", 0) > 0 else None,
                          wb=spec.get("wb", 0.0), scope=spec.get("scope", "all"), a2=a2,
                          pack=bool(spec.get("pack", False)), memkeys=mk, we=spec.get("we", 0.0))
