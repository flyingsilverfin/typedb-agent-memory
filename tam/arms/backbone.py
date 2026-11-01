"""Arms A0, A2 and A3: the TypeDB backbone's ranking, computed offline, plus the Stage 2 assembler.

`BackboneIndex` reproduces how the live service ranks (tam/service/core.py `MemoryService._search`):
  1. vector recall: exact cosine over this user's messages, top `recall_n` (200; the per-user bound shape),
     query embedded with the query instruction after `truncate_tokens(query, 8192)`;
  2. keyword recall: the service's own FTS5 sidecar class (`tam.service.keywords.KeywordIndex`) over every message of
     the loaded users (IDF is global across users, as in the service), top `bm25_n` (200) for this user;
  3. reciprocal-rank fusion, k = 60 (`tam.service.core.rrf`: ties keep first appearance, vector list first);
  4. content "[YYYY-MM-DD HH:MM] <verbatim content>" (`Msg.rendered`, built with the service's render_time).
The vector part is numpy here; Stage 0 showed TypeDB's per-user cosine ranking equals numpy's up to tied scores.

Arms:
  A0  BM25 only: the sidecar's ranking, single messages.
  A2  the fused ranking plus the assembler, at one of three item granularities:
        msg   single messages (the service today when seeds = 0). With seeds = N, each of the top-N fused seeds
              brings its +-radius same-session neighbours, emitted as separate items in session order; then the
              list is filled from fused rank. Every message appears at most once.
        win   the same windows, but each window is ONE item ("[date] line\\nline..."); windows that overlap or touch
              in a session merge into one span; then filled with single messages from fused rank.
        sess  whole sessions as items, ranked by their best fused message.
        fit   budget-aware (the plan's "token budget" assembler step): the widest `win` expansion, seeds from
              FIT_LADDER (100, 50, 20, 10, 5, 0), whose whole list fits the reader's budget (AML: 117,760).
      A `w<weight>` suffix scales the BM25 list in the fusion (service 1.0; InvMem 0.5; 0 = vectors only).
      Multi-message items carry the date and time on their first line and again whenever the day changes, so
      every item is dated. Neighbours never cross a session, so they never cross a user.
  A3  A2 plus a rule-only router (tam.arms.router) and chronological windows. A3 is budget-aware: given the
      reader's budget B, it returns the user's whole history as chronological session items when it fits in B
      (all questions, or only routed temporal ones with history="temporal"); otherwise A2's items, with the
      prefix that fits B re-ordered by time for temporal questions (same items, so Tier 0 recall within B equals
      A2's there; the order is for the reader).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from tam.arms.data import Msg, Prepared
from tam.arms.router import is_temporal
from tam.service.assemble import window_id
from tam.service.core import internal_id, rrf, truncate_tokens
from tam.service.keywords import KeywordIndex
from tam.service.queries import RECALL_LIMITS, TOP_K_RECALL_CAP
from tam.tier0v2 import AML_BUDGET, FRAMING_TOKENS, Item, TokenCounter


# ------------------------------------------------------------------------------------------------ rendering
def render_block(msgs: Sequence[Msg]) -> tuple[str, tuple]:
    """Several messages as one item: one line per message; the "[YYYY-MM-DD HH:MM] " prefix on the first line and
    again whenever the day changes (in these datasets every message of a session carries the session's time).
    Returns (content, spans) with spans = ((base id, end char), ...)."""
    parts, spans = [], []
    prev = None
    pos = 0
    for i, m in enumerate(msgs):
        pre = m.date_prefix
        day = pre[:11]
        line = (pre if day != prev else "") + m.content
        prev = day
        if i:
            pos += 1  # the "\n"
        pos += len(line)
        parts.append(line)
        spans.append((m.base, pos))
    return "\n".join(parts), tuple(spans)


def block_item(msgs: Sequence[Msg], score: float) -> Item:
    if len(msgs) == 1:
        return single_item(msgs[0], score)
    content, spans = render_block(msgs)
    times = [m.timestamp for m in msgs if m.timestamp is not None]
    wid = window_id(internal_id(msgs[0].service_id), internal_id(msgs[-1].service_id))  # the service's window id
    return Item(content, frozenset(m.base for m in msgs), score, spans, min(times) if times else None,
                wid, (msgs[0].sidx, msgs[0].spos))


def single_item(m: Msg, score: float) -> Item:
    return Item.single(m.rendered, m.mid, score, m.timestamp, m.service_id, (m.sidx, m.spos))


def weighted_rrf(lists: Sequence[Sequence[str]], weights: Sequence[float], k: int = 60) -> list[tuple[str, float]]:
    """tam.service.core.rrf with a weight per list (same tie rule: first appearance, vector list first)."""
    score: dict[str, float] = {}
    order: dict[str, int] = {}
    for lst, w in zip(lists, weights):
        for rank, mid in enumerate(lst, start=1):
            score[mid] = score.get(mid, 0.0) + w / (k + rank)
            order.setdefault(mid, len(order))
    return sorted(score.items(), key=lambda kv: (-kv[1], order[kv[0]]))


def chron_key(it: Item):
    return (it.time if it.time is not None else float("inf"), it.order)


# ------------------------------------------------------------------------------------------------ the ranking
class BackboneIndex:
    """Per-dataset state shared by A0, A2 and A3 (build once, query many times)."""

    def __init__(self, data: Prepared, vecs: np.ndarray, query_vec: Callable[[str], np.ndarray], *,
                 tmp_dir: Path, recall_n: int = 200, bm25_n: int = 200, rrf_k: int = 60,
                 max_query_tokens: int = 8192, keyword_index: Optional[KeywordIndex] = None):
        if len(vecs) != len(data.msgs):
            raise ValueError("one vector per message expected")
        self.data = data
        self.query_vec = query_vec
        self.recall_n, self.bm25_n, self.rrf_k = recall_n, bm25_n, rrf_k
        self.max_query_tokens = max_query_tokens
        row = {id(m): i for i, m in enumerate(data.msgs)}
        self.users: dict[str, tuple[list, np.ndarray, dict]] = {}
        for uid, ms in data.by_user.items():
            idx = [row[id(m)] for m in ms]
            self.users[uid] = (ms, np.ascontiguousarray(vecs[idx], dtype=np.float32), {m.mid: m for m in ms})
        self._own_kw = keyword_index is None
        if keyword_index is None:
            tmp_dir = Path(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", data.dataset)
            self.kw_path = tmp_dir / ("kw_%s_%d_%d.sqlite" % (safe, os.getpid(), id(self)))
            keyword_index = KeywordIndex(self.kw_path)
            keyword_index.replace_all((uid, [(m.mid, m.content) for m in ms]) for uid, ms in data.by_user.items())
        self.kw = keyword_index
        self._fused: dict = {}

    def close(self) -> None:
        if self._own_kw:
            self.kw.close()
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(self.kw_path) + suffix)
                if p.exists():
                    p.unlink()

    def vector_n(self, top_k: int = 100) -> int:
        """How many vector candidates the service gets: max(recall_n, min(top_k, 400)) rounded up to the smallest
        registered recall template limit (core.py _search, queries.recall_template)."""
        want = max(self.recall_n, min(top_k, TOP_K_RECALL_CAP))
        return next((lim for lim in RECALL_LIMITS if lim >= want), want)

    def vector_ranked(self, user_id: str, query: str, top_k: int = 100,
                      n: Optional[int] = None) -> list[tuple[Msg, float]]:
        u = self.users.get(user_id)
        if u is None:
            return []
        ms, mat, _ = u
        qv = np.asarray(self.query_vec(truncate_tokens(query, self.max_query_tokens) or " "), dtype=np.float32)
        sims = mat @ qv
        top = np.argsort(-sims, kind="stable")[:n or self.vector_n(top_k)]
        return [(ms[i], float(sims[i])) for i in top]

    def keyword_ranked(self, user_id: str, query: str, n: Optional[int] = None) -> list[tuple[Msg, float]]:
        u = self.users.get(user_id)
        if u is None:
            return []
        by_mid = u[2]
        out = []
        for mid, s in self.kw.search(user_id, query, n or self.bm25_n):
            m = by_mid.get(mid)
            if m is None:  # the service's isolation post-filter: never return a row the user does not own
                raise AssertionError("keyword sidecar returned message %r outside user %r" % (mid, user_id))
            out.append((m, s))
        return out

    def fused(self, user_id: str, query: str, bm25_weight: float = 1.0, top_k: int = 100) -> list[tuple[Msg, float]]:
        """The service's fusion (bm25_weight 1.0 uses tam.service.core.rrf itself); other weights scale the BM25
        list's reciprocal ranks (InvMem uses 0.5; 0 is vectors only)."""
        key = (user_id, query, bm25_weight, self.vector_n(top_k))
        hit = self._fused.get(key)
        if hit is not None:
            return hit
        u = self.users.get(user_id)
        if u is None:
            return []
        vec = self.vector_ranked(user_id, query, top_k)
        kw = self.keyword_ranked(user_id, query) if bm25_weight > 0 else []
        by_mid = u[2]
        lists = [[m.mid for m, _ in vec], [m.mid for m, _ in kw]]
        fused = rrf(lists, self.rrf_k) if bm25_weight == 1.0 else weighted_rrf(lists, (1.0, bm25_weight), self.rrf_k)
        out = [(by_mid[mid], s) for mid, s in fused]
        if len(self._fused) > 50_000:
            self._fused.clear()
        self._fused[key] = out
        return out

    def window(self, m: Msg, radius: int) -> list[Msg]:
        """m and its +-radius neighbours in the same session (never another session, so never another user)."""
        sl = self.data.sessions[m.user_id][m.session_id]
        return sl[max(0, m.spos - radius): m.spos + radius + 1]

    def session_msgs(self, m: Msg) -> list[Msg]:
        return self.data.sessions[m.user_id][m.session_id]


# ------------------------------------------------------------------------------------------------ arms
class A0Arm:
    """BM25 only, with the service's FTS5 sidecar and tokenisation."""
    name = "A0"
    budget_aware = False

    def __init__(self, ix: BackboneIndex):
        self.ix = ix
        self.label = "A0"

    def search(self, user_id: str, query: str, options=None, top_k: int = 100) -> list[Item]:
        return [single_item(m, s) for m, s in self.ix.keyword_ranked(user_id, query)[:top_k]]


_VARIANT_RE = re.compile(r"^(msg|win|sess|fit)(\d+)?(?:r(\d+))?(?:w(\d+(?:\.\d+)?))?$")


def parse_variant(v: str) -> dict:
    """A2 variant name -> keyword arguments: <gran>[<seeds>][r<radius>][w<bm25 weight>].
    'msg0' is the service today; 'msg20', 'win20', 'win100', 'win20r2', 'sess', 'fit' (budget-aware windows);
    'w0.5' weights BM25 by 0.5 in the fusion (InvMem's weight), 'w0' is vectors only."""
    m = _VARIANT_RE.match(v)
    if not m:
        raise ValueError("bad A2 variant %r (want msg<N>, win<N>[r<R>], sess or fit, each with optional w<weight>)"
                         % v)
    gran, n, r, w = m.group(1), m.group(2), m.group(3), m.group(4)
    seeds = int(n) if n is not None else (0 if gran == "msg" else 20)
    return {"gran": gran, "seeds": seeds, "radius": int(r) if r is not None else 1,
            "bm25_weight": float(w) if w is not None else 1.0}


FIT_LADDER = (100, 50, 20, 10, 5, 0)


class A2Arm:
    """The service's fused ranking plus the Stage 2 assembler."""
    name = "A2"
    # item builders for one ranked unit and for a window of consecutive units (tam.arms.chunked swaps them)
    _single = staticmethod(single_item)
    _block = staticmethod(block_item)

    def __init__(self, ix: BackboneIndex, gran: str = "msg", seeds: int = 20, radius: int = 1,
                 bm25_weight: float = 1.0, tok: Optional[TokenCounter] = None, framing: int = FRAMING_TOKENS):
        if gran not in ("msg", "win", "sess", "fit"):
            raise ValueError("gran must be msg, win, sess or fit")
        self.ix, self.gran, self.seeds, self.radius, self.bm25_weight = ix, gran, seeds, radius, bm25_weight
        self.budget_aware = gran == "fit"
        self.tok = tok or TokenCounter()
        self.framing = framing
        v = gran if gran in ("sess", "fit") else "%s%d" % (gran, seeds)
        v += "" if radius == 1 or gran == "sess" else "r%d" % radius
        self.variant = v + ("" if bm25_weight == 1.0 else "w%g" % bm25_weight)
        self.label = "A2:" + self.variant

    def search(self, user_id: str, query: str, options=None, top_k: int = 100,
               budget: Optional[int] = None) -> list[Item]:
        fused = self.ix.fused(user_id, query, self.bm25_weight, top_k)
        if self.gran == "fit":
            return self._fit(fused, top_k, AML_BUDGET if budget is None else budget)
        return self.assemble(fused, top_k)

    def assemble(self, fused: Sequence[tuple[Msg, float]], top_k: int) -> list[Item]:
        if self.gran == "sess":
            return self._sessions(fused, top_k)
        if self.gran == "win":
            return self._windows(fused, top_k, self.seeds)
        return self._messages(fused, top_k)

    def _fit(self, fused, top_k, budget):
        """Token-budget assembly: the widest window expansion (seed count from FIT_LADDER) whose whole list fits the
        reader's budget; single messages (seeds 0) when nothing fits, so the reader's prefix keeps the best ones."""
        items: list[Item] = []
        for n in FIT_LADDER:
            items = self._windows(fused, top_k, n)
            if sum(self.tok(it.content) + self.framing for it in items) <= budget:
                return items
        return items

    def _messages(self, fused, top_k):
        out: list[Item] = []
        seen: set = set()

        def add(m: Msg, s: float) -> None:
            if id(m) not in seen and len(out) < top_k:
                seen.add(id(m))
                out.append(self._single(m, s))

        for m, s in fused[:self.seeds]:
            for n in self.ix.window(m, self.radius):  # session order: previous, seed, next
                add(n, s)
        for m, s in fused:
            if len(out) >= top_k:
                break
            add(m, s)
        return out

    def _windows(self, fused, top_k, seeds):
        spans: list[list] = []  # [session list, lo, hi, score] ; positions are spos
        for m, s in fused[:seeds]:
            sl = self.ix.session_msgs(m)
            lo, hi = max(0, m.spos - self.radius), min(len(sl) - 1, m.spos + self.radius)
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
            # the grown span may now touch a later span of the same session: fold it in (keeps the earlier rank)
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

    def _sessions(self, fused, top_k):
        out: list[Item] = []
        seen: set = set()
        for m, s in fused:
            key = (m.user_id, m.session_id)
            if key in seen:
                continue
            seen.add(key)
            out.append(block_item(self.ix.session_msgs(m), s))
            if len(out) >= top_k:
                break
        return out


class A3Arm:
    """A2 + rule-only router + chronological windows + the whole history when it fits the reader's budget."""
    name = "A3"
    budget_aware = True

    def __init__(self, base: A2Arm, tok: Optional[TokenCounter] = None, framing: int = FRAMING_TOKENS,
                 history: str = "all"):
        if history not in ("all", "temporal", "off"):
            raise ValueError("history must be all, temporal or off")
        self.base, self.ix = base, base.ix
        self.tok = tok or TokenCounter()
        self.framing = framing
        self.history = history
        self.label = "A3:" + base.variant + ("" if history == "all" else "+hist_" + history)
        self._hist: dict = {}

    def history_items(self, user_id: str, top_k: int) -> tuple[list[Item], int]:
        """The user's whole history as session items in chronological order (sessions merged into groups when
        there are more sessions than top_k), and its token cost with framing."""
        key = (user_id, top_k)
        hit = self._hist.get(key)
        if hit is not None:
            return hit
        sess = list(self.ix.data.sessions.get(user_id, {}).values())
        sess.sort(key=lambda sl: (min((m.timestamp for m in sl if m.timestamp is not None), default=float("inf")),
                                  sl[0].sidx))
        if len(sess) > top_k:
            per = -(-len(sess) // top_k)
            sess = [[m for sl in sess[i:i + per] for m in sl] for i in range(0, len(sess), per)]
        items = [block_item(sl, 0.0) for sl in sess]
        total = sum(self.tok(it.content) + self.framing for it in items)
        self._hist[key] = (items, total)
        return items, total

    def fit_count(self, items: Sequence[Item], budget: int) -> int:
        cum = 0
        for i, it in enumerate(items):
            cum += self.tok(it.content) + self.framing
            if cum > budget:
                return i
        return len(items)

    def search(self, user_id: str, query: str, options=None, top_k: int = 100,
               budget: Optional[int] = None) -> list[Item]:
        budget = AML_BUDGET if budget is None else budget
        temporal = is_temporal(query)
        if self.history == "all" or (self.history == "temporal" and temporal):
            hist, total = self.history_items(user_id, top_k)
            if hist and total <= budget:
                return list(hist)
        items = (self.base.search(user_id, query, options, top_k, budget=budget) if self.base.budget_aware
                 else self.base.search(user_id, query, options, top_k))
        if temporal:
            k = self.fit_count(items, budget)
            items = sorted(items[:k], key=chron_key) + items[k:]
        return items
