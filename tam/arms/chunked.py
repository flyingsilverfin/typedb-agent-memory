"""A2 chunk variants: InvMem's item granularity on our vector ranking and the Stage 2 assembler.

Question (docs/STAGE2.md "Granularity"): A2 `fitw0` beats A1 (InvMem) on evidence recall at 8,192 tokens, but the
local reader scores them the same. InvMem splits long messages into 320-token chunks with 40 overlap, so a tight
budget holds many short, distinct snippets; A2 returns whole messages and neighbour windows. These variants keep
everything of A2 `w0` except the unit being ranked and assembled:

  units   every message whose text has more than `chunk_tokens` InvMem tokens is split into chunks exactly as InvMem's
          `split_memory_text` does (memory_store.py:157-176: tokens are chunking.TOKEN_PATTERN matches, i.e. ASCII
          words, single CJK characters and single punctuation marks, not o200k tokens; windows of 320 tokens moved
          by 280; a chunk is the original text from its first token's start to its last token's end). Shorter
          messages stay one unit with their verbatim content, so a dataset without long messages (LoCoMo-Refined)
          gives exactly A2's items.
  vectors a whole message keeps its cached vector; a chunk is embedded as its own text (document, no instruction,
          as InvMem embeds chunks), through the shared cache.
  ranking vectors only (w0): exact cosine over the user's units, top `vector_n` (200, as the backbone), scored
          1/(60 + rank) as A2 `w0`'s fusion does.
  items   A2's assembler over units: `fit` (the widest +-1 window expansion from FIT_LADDER whose whole list fits the
          reader's budget, then single units in rank order) or `msg<N>`. Neighbours are adjacent units of the same
          session: the next chunk of the same message, or the previous / next message. Consecutive chunks of one
          message in a window are printed once, as the message text they span (no repeated 40-token overlap).
          Every line keeps its date prefix as A2 does, and a line that starts inside a message (chunk 2 onwards)
          gets the message's speaker prefix ("Assistant: ", "Craig Baker: ") back, so every snippet says who spoke.
  evidence a chunk counts as its message (as A1 maps InvMem's rows), so a chunk "holds" a labelled message even
          when the labelled fact sits in another chunk of it; A1 is scored the same way.

Variant names: the A2 name with a `c<chunk tokens>` suffix, e.g. `fitw0c320`, `msg0w0c320`; `w0` is required.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from tam.arms.backbone import A2Arm, block_item, parse_variant, single_item, weighted_rrf
from tam.arms.data import Msg, Prepared
from tam.service.assemble import window_id
from tam.service.core import internal_id, truncate_tokens
from tam.service.queries import RECALL_LIMITS, TOP_K_RECALL_CAP
from tam.tier0v2 import FRAMING_TOKENS, Item, TokenCounter

# InvMem chunking.py:8 (commit 31ab7bf), the token InvMem's chunk sizes count.
TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\w\s]", re.UNICODE)
INVMEM_CHUNK_TOKENS = 320
INVMEM_OVERLAP_TOKENS = 40
SPEAKER = re.compile(r"^([^:\n]{1,80}): ")  # every prepared message starts "<speaker>: " (docs/DATA_FORMAT.md)


def chunk_spans(text: str, chunk_tokens: int = INVMEM_CHUNK_TOKENS,
                overlap_tokens: int = INVMEM_OVERLAP_TOKENS) -> list[tuple[int, int]]:
    """Character spans (start, end) of InvMem's chunks of `text`: [text[s:e] for s, e in spans] equals
    vanilla_rag.memory_store.split_memory_text(text, chunk_tokens, overlap_tokens) (their .strip() included)."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be >= 0 and smaller than chunk_tokens")
    matches = list(TOKEN_PATTERN.finditer(text))
    spans: list[tuple[int, int]] = []
    start, step = 0, chunk_tokens - overlap_tokens
    while start < len(matches):
        end = min(start + chunk_tokens, len(matches))
        s, e = matches[start].start(), matches[end - 1].end()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
        if end == len(matches):
            break
        start += step
    return spans


def split_text(text: str, chunk_tokens: int = INVMEM_CHUNK_TOKENS,
               overlap_tokens: int = INVMEM_OVERLAP_TOKENS) -> list[str]:
    return [text[s:e] for s, e in chunk_spans(text, chunk_tokens, overlap_tokens)]


def speaker_prefix(content: str) -> str:
    m = SPEAKER.match(content)
    return m.group(0) if m else ""


@dataclass(eq=False)
class Unit:
    """One rankable unit: a whole message (n == 1) or chunk k of n of a long message."""
    msg: Msg
    k: int
    n: int
    start: int
    end: int
    spos: int = 0  # position among its session's units

    @property
    def text(self) -> str:
        """The text that is embedded: the whole content, or the chunk exactly as InvMem stores it."""
        return self.msg.content if self.n == 1 else self.msg.content[self.start:self.end]

    @property
    def whole(self) -> bool:
        return self.n == 1


def _line(m: Msg, start: int, end: int, whole: bool) -> str:
    """A message's text from start to end, with the speaker prefix when the span starts inside the message."""
    if whole:
        return m.content
    sp = speaker_prefix(m.content)
    body = m.content[start:end]
    return (sp + body) if sp and start >= len(sp) else body


def unit_item(u: Unit, score: float) -> Item:
    if u.whole:
        return single_item(u.msg, score)  # identical to A2's single-message item
    m = u.msg
    content = m.date_prefix + _line(m, u.start, u.end, False)
    return Item.single(content, m.mid, score, m.timestamp, "%s:c%d" % (m.service_id, u.k), (m.sidx, m.spos, u.k))


def units_item(units: Sequence[Unit], score: float) -> Item:
    """Several consecutive units of one session as one item: one line per message, the chunks of a message merged
    into the text they span; date prefix on the first line and again whenever the day changes (as render_block)."""
    if len(units) == 1:
        return unit_item(units[0], score)
    if all(u.whole for u in units):
        return block_item([u.msg for u in units], score)  # identical to A2's window item
    groups: list[list] = []  # [msg, start, end, whole]
    for u in units:
        if groups and groups[-1][0] is u.msg:
            groups[-1][2] = max(groups[-1][2], u.end)
        else:
            groups.append([u.msg, u.start, u.end, u.whole])
    parts, spans = [], []
    prev = None
    pos = 0
    for i, (m, s, e, whole) in enumerate(groups):
        pre = m.date_prefix
        day = pre[:11]
        line = (pre if day != prev else "") + _line(m, s, e, whole)
        prev = day
        if i:
            pos += 1
        pos += len(line)
        parts.append(line)
        spans.append((m.base, pos))
    msgs = [g[0] for g in groups]
    times = [m.timestamp for m in msgs if m.timestamp is not None]
    first, last = units[0], units[-1]
    wid = window_id(internal_id(first.msg.service_id), internal_id(last.msg.service_id)) + ":c%d-%d" % (first.k,
                                                                                                         last.k)
    return Item("\n".join(parts), frozenset(m.base for m in msgs), score, tuple(spans), min(times) if times else None,
                wid, (first.msg.sidx, first.msg.spos, first.k))


class ChunkIndex:
    """Per-dataset units and vectors (the BackboneIndex interface the A2 assembler uses: fused, window,
    session_msgs), vectors only."""

    def __init__(self, data: Prepared, msg_vecs: np.ndarray, embed_docs: Callable[[list], np.ndarray],
                 query_vec: Callable[[str], np.ndarray], *, chunk_tokens: int = INVMEM_CHUNK_TOKENS,
                 overlap_tokens: int = INVMEM_OVERLAP_TOKENS, recall_n: int = 200, rrf_k: int = 60,
                 max_query_tokens: int = 8192):
        if len(msg_vecs) != len(data.msgs):
            raise ValueError("one vector per message expected")
        self.data = data
        self.chunk_tokens, self.overlap_tokens = chunk_tokens, overlap_tokens
        self.query_vec = query_vec
        self.recall_n, self.rrf_k, self.max_query_tokens = recall_n, rrf_k, max_query_tokens
        self.bm25_n = 0
        row = {id(m): i for i, m in enumerate(data.msgs)}
        self.sessions: dict = {}  # (user, session) -> [Unit] in session order
        self.split_messages = 0
        units_of: dict[int, list[Unit]] = {}
        for uid, sess in data.sessions.items():
            for sid, ms in sess.items():
                units: list[Unit] = []
                for m in ms:
                    spans = chunk_spans(m.content, chunk_tokens, overlap_tokens)
                    if len(spans) <= 1:
                        mine = [Unit(m, 0, 1, 0, len(m.content))]
                    else:
                        self.split_messages += 1
                        mine = [Unit(m, k, len(spans), s, e) for k, (s, e) in enumerate(spans)]
                    units_of[id(m)] = mine
                    units.extend(mine)
                for i, u in enumerate(units):
                    u.spos = i
                self.sessions[(uid, sid)] = units
        # each user's units in the user's message order (Add order), a message's chunks in order
        by_user = {uid: [u for m in ms for u in units_of[id(m)]] for uid, ms in data.by_user.items()}
        chunks = [u for lst in by_user.values() for u in lst if not u.whole]
        self.chunk_count = len(chunks)
        cvecs = embed_docs([u.text for u in chunks]) if chunks else np.zeros((0, msg_vecs.shape[1]), np.float32)
        cvec = {id(u): v for u, v in zip(chunks, cvecs)}
        self.users: dict[str, tuple[list, np.ndarray]] = {}
        for uid, lst in by_user.items():
            mat = np.stack([cvec[id(u)] if not u.whole else msg_vecs[row[id(u.msg)]] for u in lst]) if lst else \
                np.zeros((0, msg_vecs.shape[1]), np.float32)
            self.users[uid] = (lst, np.ascontiguousarray(mat, dtype=np.float32))
        self.unit_count = sum(len(lst) for lst in by_user.values())
        self._fused: dict = {}

    def stats(self) -> dict:
        return {"chunk_tokens": self.chunk_tokens, "overlap_tokens": self.overlap_tokens,
                "messages": len(self.data.msgs), "split_messages": self.split_messages, "chunks": self.chunk_count,
                "units": self.unit_count, "recall_n": self.recall_n, "token": "InvMem TOKEN_PATTERN"}

    def close(self) -> None:
        pass

    def vector_n(self, top_k: int = 100) -> int:
        want = max(self.recall_n, min(top_k, TOP_K_RECALL_CAP))
        return next((lim for lim in RECALL_LIMITS if lim >= want), want)

    def vector_ranked(self, user_id: str, query: str, top_k: int = 100) -> list[tuple[Unit, float]]:
        u = self.users.get(user_id)
        if u is None:
            return []
        lst, mat = u
        qv = np.asarray(self.query_vec(truncate_tokens(query, self.max_query_tokens) or " "), dtype=np.float32)
        sims = mat @ qv
        top = np.argsort(-sims, kind="stable")[:self.vector_n(top_k)]
        return [(lst[i], float(sims[i])) for i in top]

    def fused(self, user_id: str, query: str, bm25_weight: float = 0.0, top_k: int = 100) -> list[tuple[Unit, float]]:
        """Vectors only, scored as A2 `w0` scores its fusion (1 / (k + rank))."""
        if bm25_weight != 0:
            raise ValueError("chunk variants rank by vectors only (w0)")
        key = (user_id, query, self.vector_n(top_k))
        hit = self._fused.get(key)
        if hit is not None:
            return hit
        vec = self.vector_ranked(user_id, query, top_k)
        by_id = {id(x): x for x, _ in vec}
        out = [(by_id[i], s) for i, s in weighted_rrf([[id(x) for x, _ in vec]], (1.0,), self.rrf_k)]
        if len(self._fused) > 50_000:
            self._fused.clear()
        self._fused[key] = out
        return out

    def window(self, u: Unit, radius: int) -> list[Unit]:
        sl = self.sessions[(u.msg.user_id, u.msg.session_id)]
        return sl[max(0, u.spos - radius): u.spos + radius + 1]

    def session_msgs(self, u: Unit) -> list[Unit]:
        return self.sessions[(u.msg.user_id, u.msg.session_id)]


_CHUNK_RE = re.compile(r"^(.*)c(\d+)$")


def parse_chunk_variant(v: str) -> dict:
    """'fitw0c320' -> {'gran': 'fit', 'seeds': 20, 'radius': 1, 'bm25_weight': 0.0, 'chunk_tokens': 320}."""
    m = _CHUNK_RE.match(v)
    if not m:
        raise ValueError("bad chunk variant %r (want an A2 variant with w0 and a c<tokens> suffix, e.g. fitw0c320)"
                         % v)
    kw = parse_variant(m.group(1))
    if kw["bm25_weight"] != 0 or kw["gran"] not in ("fit", "msg"):
        raise ValueError("chunk variants are fit or msg<N> with vectors only (w0): %r" % v)
    kw["chunk_tokens"] = int(m.group(2))
    return kw


class ChunkArm(A2Arm):
    """A2's assembler over a ChunkIndex's units (vectors only)."""

    def __init__(self, ix: ChunkIndex, gran: str = "fit", seeds: int = 20, radius: int = 1, bm25_weight: float = 0.0,
                 chunk_tokens: Optional[int] = None, tok: Optional[TokenCounter] = None,
                 framing: int = FRAMING_TOKENS):
        if gran not in ("fit", "msg"):
            raise ValueError("chunk variants support fit and msg<N>")
        if chunk_tokens is not None and chunk_tokens != ix.chunk_tokens:
            raise ValueError("variant asks for %d-token chunks, the index has %d" % (chunk_tokens, ix.chunk_tokens))
        super().__init__(ix, gran=gran, seeds=seeds, radius=radius, bm25_weight=bm25_weight, tok=tok,
                         framing=framing)
        self.variant += "c%d" % ix.chunk_tokens + ("" if ix.overlap_tokens == INVMEM_OVERLAP_TOKENS
                                                    else "o%d" % ix.overlap_tokens)
        self.label = "A2:" + self.variant

    _single = staticmethod(unit_item)
    _block = staticmethod(units_item)
