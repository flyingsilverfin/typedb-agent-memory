"""N3 expansion strategies (Python reference). Each is budget-aware and returns Tier 0 v2 items.

The baseline is A2 `fitw0` (tam/arms/backbone.py): the user's messages ranked by cosine to the question (top 200),
then the fit assembler (the widest +-1 window expansion whose whole list fits the reader's budget). Every strategy
here produces an **expansion list** of messages from the memory graph and merges it into the vector ranking before
the same assembler builds the items, so windows, dating and the 100-item cap are A2's own:

* `memhop`  question -> top memories by cosine (memory text vectors) -> their evidence messages, in memory order;
* `nbrhop`  seed memories (the memories citing the top vector messages, or the top memories by cosine) -> 1 or 2
            hops along precomputed edges: H neighbours (0.5 tag Dice + 0.5 text cosine, top k above a floor),
            shared rare subjects (subject on at most `subj_df` memories), shared rare tags (per-user IDF at least
            `tag_idf`) -> the reached memories' evidence messages, ordered by hop then path score;
* `subject` subject timeline: subjects of the seed memories voted by seed rank, the top `n_subj` subjects -> every
            evidence message of their memories. Merged like the others (`order=rank`) or, with `as_block`, emitted as
            ONE chronological item in front of the list (its tokens capped), the rest of the list A2's own;
* `fuse`    memhop and nbrhop together (three-list RRF);
* `window`  control without the graph: the session neighbours of the top vector messages, merged the same way;
* `userturn` control without the graph: the vector list restricted to user turns (what memories cite), merged the
            same way;
* `ut_memhop`, `ut_nbrhop`: the user-turn list (weight w) AND a graph list (weight w2), to test whether the graph
            adds anything once the user-turn prior is in.

**Merge** (`merge`): weighted reciprocal-rank fusion of [vector list, expansion list] with k = 60 (vector list first
on ties, as the service's rrf), then a **cap on new messages**: in the fused order, at most `cap` messages that are
not in the baseline's own budget prefix may stay where RRF put them (and only while their tokens stay within
`cap_frac` of the budget); the others move behind the last baseline-prefix message, and the baseline's first item
that did not fit stays right after the prefix block. So at 8k (single-message lists) at most `cap` new messages enter
the reader's prefix; the cap bounds entries, not tokens, so long new messages can push out more than `cap` baseline
messages. At 32k the merged list may take another window rung, so the cap is loose there, and at 117,760 (where the
whole baseline list fits, so there is no blocking item) it does not bind.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from tam.arms.backbone import block_item
from tam.tier0v2 import AML_BUDGET, FRAMING_TOKENS, Item

RRF_K = 60


@dataclass(frozen=True)
class Params:
    strategy: str = "base"          # base | memhop | nbrhop | subject | fuse
    k_mem: int = 10                 # memhop: memories taken; nbrhop/subject with seeds=mem: seed memories
    seeds: str = "msg"              # nbrhop/subject seeds: msg (memories of the top vector messages) | mem
    n_seeds: int = 10               # top vector messages whose memories seed nbrhop/subject
    hops: int = 1
    edges: str = "h"                # any of h, s (subject), t (tag): "h", "hs", "hst", "s", "t"
    k_nbr: int = 3
    floor: float = 0.55
    subj_df: int = 8
    tag_idf: float = 3.0
    n_subj: int = 1
    as_block: bool = False          # subject: one chronological item in front
    w: float = 1.0                  # RRF weight of the expansion list
    cap: int = 10                   # displacement cap (messages)
    cap_frac: float = 1.0           # displacement cap (share of the budget's tokens)
    mem_floor: float = -1.0         # memhop: skip memories below this cosine (abstention guard)
    win: int = 0                    # evidence windows: 0 none, 1 + the next message of the session, 2 +-1
    w2: float = 0.0                 # ut_*: RRF weight of the graph list next to the user-turn list (weight w)

    def label(self) -> str:
        s = self.strategy
        if s == "base":
            return "A2fitw0"
        parts = [s]
        if s in ("memhop", "fuse", "ut_memhop"):
            parts.append("k%d" % self.k_mem)
            if self.mem_floor > -1:
                parts.append("mf%g" % self.mem_floor)
        if s in ("nbrhop", "fuse", "subject", "ut_nbrhop"):
            parts.append("%s%d" % (self.seeds, self.n_seeds if self.seeds == "msg" else self.k_mem))
        if s == "window":
            parts.append("n%d" % self.n_seeds)
        if s in ("nbrhop", "fuse", "ut_nbrhop"):
            parts.append("h%d%s" % (self.hops, self.edges))
            if "h" in self.edges:
                parts.append("n%df%g" % (self.k_nbr, self.floor))
            if "s" in self.edges:
                parts.append("sd%d" % self.subj_df)
            if "t" in self.edges:
                parts.append("ti%g" % self.tag_idf)
        if s == "subject":
            parts.append("ns%d" % self.n_subj)
            if self.as_block:
                parts.append("block")
        if self.win:
            parts.append("win%d" % self.win)
        if s.startswith("ut_"):
            parts.append("g%g" % self.w2)
        parts.append("w%g" % self.w)
        parts.append("c%d" % self.cap)
        if self.cap_frac < 1:
            parts.append("cf%g" % self.cap_frac)
        return "_".join(parts)


class Expander:
    """Python reference of the traversals over one dataset's graphs (`ctx`: tam.graph.runner.Context)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.ix = ctx.ix
        self.a2 = ctx.a2
        self.tok = ctx.tok
        self._parts: dict = {}
        self._msim: dict = {}
        self._base: dict = {}
        self._exp: dict = {}

    # ------------------------------------------------------------------------------------------ helpers
    def parts(self, uid: str) -> dict:
        """base message id -> the user's Msg units with that base id (split parts in order)."""
        d = self._parts.get(uid)
        if d is None:
            d = {}
            for m in self.ix.users[uid][0]:
                d.setdefault(m.base, []).append(m)
            self._parts[uid] = d
        return d

    def mem_sims(self, uid: str, query: str) -> np.ndarray:
        key = (uid, query)
        s = self._msim.get(key)
        if s is None:
            g = self.ctx.graph(uid)
            s = g.X @ np.asarray(self.ctx.qvec(query), dtype=np.float64) if g.n else np.zeros(0)
            if len(self._msim) > 20000:
                self._msim.clear()
            self._msim[key] = s
        return s

    def msgs_of(self, uid: str, mem_order: Sequence[tuple[int, float]], win: int = 0) -> list[tuple]:
        """Evidence messages of memories in order, each base id once, all its parts: [(Msg, score)]. win 1 adds the
        message after each evidence message in its session (the reply), win 2 also the one before."""
        g = self.ctx.graph(uid)
        P = self.parts(uid)
        sess = self.ix.data.sessions[uid]
        out, seen = [], set()

        def add(b, sc):
            if b in seen:
                return
            seen.add(b)
            for m in P.get(b, []):
                out.append((m, sc))
        for i, sc in mem_order:
            for b in g.mems[i].evidence:
                ms = P.get(b)
                if not ms:
                    continue
                sl = sess[ms[0].session_id]
                if win >= 2 and ms[0].spos > 0:
                    add(sl[ms[0].spos - 1].base, sc)
                add(b, sc)
                if win >= 1 and ms[-1].spos + 1 < len(sl):
                    add(sl[ms[-1].spos + 1].base, sc)
        return out

    # ------------------------------------------------------------------------------------------ expansions
    def top_memories(self, uid: str, query: str, k: int, floor: float = -1.0) -> list[tuple[int, float]]:
        s = self.mem_sims(uid, query)
        if not len(s):
            return []
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] >= floor]

    def seed_memories(self, uid: str, query: str, V, p: Params) -> list[tuple[int, float]]:
        g = self.ctx.graph(uid)
        if p.seeds == "mem":
            return self.top_memories(uid, query, p.k_mem, p.mem_floor)
        out, seen = [], set()
        for r, (m, _) in enumerate(V[:p.n_seeds]):
            for i in g.msg_mems.get(m.base, []):
                if i not in seen:
                    seen.add(i)
                    out.append((i, 1.0 / (r + 1)))
        return out

    def memhop(self, uid: str, query: str, V, p: Params) -> list[tuple]:
        return self.msgs_of(uid, self.top_memories(uid, query, p.k_mem, p.mem_floor), p.win)

    def edges_of(self, uid: str, i: int, p: Params) -> list[tuple[int, float]]:
        g = self.ctx.graph(uid)
        out: dict = {}
        if "h" in p.edges:
            for j, sc in g.neighbours(i, p.k_nbr, p.floor):
                out[j] = max(out.get(j, 0.0), sc)
        if "s" in p.edges:
            for s in g.mems[i].subjects:
                ms = g.subj_mems.get(s, [])
                if 1 < len(ms) <= p.subj_df:
                    w = 1.0 / len(ms) ** 0.5
                    for j in ms:
                        if j != i:
                            out[j] = max(out.get(j, 0.0), w)
        if "t" in p.edges:
            for t in g.mems[i].tags:
                if g.idf.get(t, 0.0) >= p.tag_idf:
                    ms = g.tag_mems.get(t, [])
                    w = g.idf[t] / max(g.idf.values())
                    for j in ms:
                        if j != i:
                            out[j] = max(out.get(j, 0.0), w)
        return sorted(out.items(), key=lambda x: (-x[1], x[0]))

    def nbrhop(self, uid: str, query: str, V, p: Params) -> list[tuple]:
        seeds = self.seed_memories(uid, query, V, p)
        best: dict = {}           # memory -> (hop, -score)
        for i, sc in seeds:
            best[i] = min(best.get(i, (9, 0.0)), (0, -sc))
        frontier = list(seeds)
        for h in range(1, p.hops + 1):
            nxt: dict = {}
            for i, sc in frontier:
                for j, w in self.edges_of(uid, i, p):
                    v = sc * w
                    if v > nxt.get(j, 0.0):
                        nxt[j] = v
            frontier = []
            for j, v in nxt.items():
                if j not in best:
                    best[j] = (h, -v)
                    frontier.append((j, v))
        reached = sorted(((i, hv) for i, hv in best.items() if hv[0] > 0), key=lambda x: (x[1], x[0]))
        return self.msgs_of(uid, [(i, -hv[1]) for i, hv in reached], p.win)

    def subject_mems(self, uid: str, query: str, V, p: Params) -> list[int]:
        g = self.ctx.graph(uid)
        seeds = self.seed_memories(uid, query, V, p)
        votes: dict = {}
        for r, (i, sc) in enumerate(seeds):
            for s in g.mems[i].subjects:
                votes[s] = votes.get(s, 0.0) + 1.0 / (r + 1)
        top = sorted(votes.items(), key=lambda x: (-x[1], x[0]))[:p.n_subj]
        out = []
        for s, _ in top:
            for j in g.subj_mems.get(s, []):
                if j not in out:
                    out.append(j)
        return out

    def subject(self, uid: str, query: str, V, p: Params) -> list[tuple]:
        """Subject memories' evidence, ranked by the memory's cosine to the question (the timeline's members)."""
        sims = self.mem_sims(uid, query)
        mems = self.subject_mems(uid, query, V, p)
        mems.sort(key=lambda j: (-sims[j], j))
        return self.msgs_of(uid, [(j, float(sims[j])) for j in mems], p.win)

    def window(self, uid: str, query: str, V, p: Params) -> list[tuple]:
        """Control without the graph: the session neighbours of the top n vector messages (the next one; with
        win 2 also the previous), in seed order."""
        sess = self.ix.data.sessions[uid]
        out, seen = [], {id(m) for m, _ in V[:p.n_seeds]}
        for r, (m, _) in enumerate(V[:p.n_seeds]):
            sl = sess[m.session_id]
            nb = []
            if p.win >= 2 and m.spos > 0:
                nb.append(sl[m.spos - 1])
            if m.spos + 1 < len(sl):
                nb.append(sl[m.spos + 1])
            for x in nb:
                if id(x) not in seen:
                    seen.add(id(x))
                    out.append((x, 1.0 / (r + 1)))
        return out

    def userturn(self, uid: str, query: str, V, p: Params) -> list[tuple]:
        """Control without the graph: the vector list restricted to the user's own turns (memories cite only user
        turns, which are also short), in vector order."""
        return [(m, s) for m, s in V if m.role == "user"]

    def expansion(self, uid: str, query: str, V, p: Params) -> list[list]:
        if p.strategy == "userturn":
            return [self.userturn(uid, query, V, p)]
        if p.strategy == "ut_memhop":
            return [self.userturn(uid, query, V, p), self.memhop(uid, query, V, p)]
        if p.strategy == "ut_nbrhop":
            return [self.userturn(uid, query, V, p), self.nbrhop(uid, query, V, p)]
        if p.strategy == "window":
            return [self.window(uid, query, V, p)]
        if p.strategy == "memhop":
            return [self.memhop(uid, query, V, p)]
        if p.strategy == "nbrhop":
            return [self.nbrhop(uid, query, V, p)]
        if p.strategy == "subject":
            return [self.subject(uid, query, V, p)]
        if p.strategy == "fuse":
            return [self.memhop(uid, query, V, p), self.nbrhop(uid, query, V, p)]
        raise ValueError(p.strategy)

    # ------------------------------------------------------------------------------------------ merge + assemble
    def prefix_set(self, items: Sequence[Item], budget: int) -> set:
        cum = 0
        out: set = set()
        for it in items:
            t = self.tok(it.content) + FRAMING_TOKENS
            if cum + t > budget:
                break
            cum += t
            out |= it.message_ids
        return out

    def fused(self, V, X: Sequence[list], w) -> list[tuple]:
        """Weighted RRF of [V] + X; w is one weight for every expansion list or a list of weights."""
        ws = list(w) if isinstance(w, (list, tuple)) else [w] * len(X)
        score: dict = {}
        order: dict = {}
        obj: dict = {}
        for lst, wt in [(V, 1.0)] + list(zip(X, ws)):
            seen = set()
            r = 0
            for m, _ in lst:
                if id(m) in seen:
                    continue
                seen.add(id(m))
                r += 1
                score[id(m)] = score.get(id(m), 0.0) + wt / (RRF_K + r)
                order.setdefault(id(m), len(order))
                obj[id(m)] = m
        return [(obj[k], s) for k, s in sorted(score.items(), key=lambda kv: (-kv[1], order[kv[0]]))]

    def capped(self, R, base_prefix: set, p: Params, budget: int, blocking: frozenset = frozenset()) -> list[tuple]:
        """Keep at most p.cap messages outside the baseline prefix in their fused place (and within cap_frac of
        the budget); move the rest behind the last baseline-prefix message. `blocking` is the baseline's first item
        after its prefix (the one that did not fit): it goes right after the prefix block, so the merged prefix
        cannot use the baseline's leftover budget for extra messages (with cap 0 the prefix is the baseline's)."""
        keep, moved = [], []
        n_new = 0
        tok_new = 0
        last_base = max((r for r, (m, _) in enumerate(R) if m.base in base_prefix), default=-1)
        for r, (m, s) in enumerate(R):
            if m.base in base_prefix or r > last_base:
                keep.append((m, s))
                continue
            t = self.tok(m.rendered) + FRAMING_TOKENS
            if m.base not in blocking and n_new < p.cap and tok_new + t <= p.cap_frac * budget:
                n_new += 1
                tok_new += t
                keep.append((m, s))
            else:
                moved.append((m, s))
        idx = max((i for i, (m, _) in enumerate(keep) if m.base in base_prefix), default=-1)
        head, tail = keep[:idx + 1], keep[idx + 1:]
        if not moved and not any(m.base in blocking for m, _ in tail):
            return keep
        blk = [x for x in moved + tail if x[0].base in blocking]
        return (head + blk + [x for x in moved if x[0].base not in blocking]
                + [x for x in tail if x[0].base not in blocking])

    def base_for(self, uid: str, query: str, budget: int, top_k: int = 100):
        """(V, the baseline items, the baseline prefix's message ids, the blocking item's ids), cached."""
        key = (uid, query, budget, top_k)
        hit = self._base.get(key)
        if hit is None:
            V = self.ix.fused(uid, query, 0.0, top_k)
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

    def expansion_cached(self, uid: str, query: str, V, p: Params) -> list[list]:
        key = (uid, query, replace(p, w=0.0, cap=0, cap_frac=0.0, as_block=False))
        hit = self._exp.get(key)
        if hit is None:
            hit = self.expansion(uid, query, V, p)
            if len(self._exp) > 50000:
                self._exp.clear()
            self._exp[key] = hit
        return hit

    def search(self, uid: str, query: str, p: Params, top_k: int = 100, budget: Optional[int] = None,
               trace: Optional[dict] = None) -> list[Item]:
        budget = AML_BUDGET if budget is None else budget
        V, base, bp, blocking = self.base_for(uid, query, budget, top_k)
        if p.strategy == "base":
            return base
        X = self.expansion_cached(uid, query, V, p)
        if trace is not None:
            trace["expansion"] = [[m.base for m, _ in x] for x in X]
        return self.assemble_with(uid, query, p, budget, X, top_k)

    def assemble_with(self, uid: str, query: str, p: Params, budget: int, X: Sequence[list],
                      top_k: int = 100) -> list[Item]:
        """The merge and assembly for given expansion lists (also used on TypeDB's lists for parity)."""
        V, base, bp, blocking = self.base_for(uid, query, budget, top_k)
        if p.strategy == "subject" and p.as_block:
            return self.block_front(X[0], base, budget, p, top_k)
        R = self.capped(self.fused(V, X, [p.w, p.w2] if p.strategy.startswith("ut_") else p.w), bp, p, budget,
                        blocking)
        return self.a2._fit(R, top_k, budget)

    def block_front(self, X, base: list[Item], budget: int, p: Params, top_k: int) -> list[Item]:
        """One chronological item with the expansion's messages (most relevant first until cap_frac of the budget
        or cap messages), then the baseline items without those messages."""
        chosen, used = [], 0
        for m, s in X:
            t = self.tok(m.rendered) + 1
            if len(chosen) >= p.cap or used + t > p.cap_frac * budget:
                continue
            chosen.append(m)
            used += t
        if not chosen:
            return base
        chosen.sort(key=lambda m: (m.timestamp if m.timestamp is not None else 0, m.upos))
        blk = block_item(chosen, 1.0)
        ids = {m.base for m in chosen}
        rest = [it for it in base if not it.message_ids <= ids]
        return [blk] + rest[:top_k - 1]
