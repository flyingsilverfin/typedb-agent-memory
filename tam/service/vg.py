"""Version groups in the served Search (TAM_VERSION_GROUPS = off | on | gated; docs/DR2.md, offline arms tam/vg1, tam/vg2).

After assembly and date annotation, the user's sentences in the first 30 items are grouped across dates (VG1's rule: floor
0.55 on the query cosine, tau 0.30 on H, at most 3 blocks of 6 sentences, at least two distinct dates) and each group is
returned as an item "Statements about this over time: [date] ... (latest)" in front of the list. Nothing is removed from
the folder; the tail items that no longer fit the budget are dropped whole. `gated` (VG2): a block is kept only if the
query has a cue word (tam.vg2.lib.CUE) or the block's statements differ (negation or numbers/months).

Only messages the Search already holds are used (the rows of the items it is about to return, which are already cut of
retracted spans, and from which hidden messages are excluded), so a block never holds hidden text. The group definition is
imported from the offline arms (tam.vg1.lib, tam.vg2.lib), so there is one implementation."""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

import numpy as np

from tam.service.assemble import OutItem, Row
from tam.vg1 import lib as V
from tam.vg2 import lib as G

MODES = ("off", "on", "gated")
VG_PREFIX = "vg_"
VG_SEP = "+"


def mode_from_env(value: str) -> str:
    v = value.strip().lower()
    if not v:
        return "off"
    if v in ("0", "false", "no"):
        return "off"
    if v in ("1", "true", "yes"):
        return "on"
    if v in MODES:
        return v
    raise ValueError("TAM_VERSION_GROUPS must be off, on or gated, not %r" % value)


def vg_id(mids: Sequence[str]) -> str:
    return VG_PREFIX + VG_SEP.join(mids)


def parse_vg_id(pid: str) -> list[str]:
    return [m for m in pid[len(VG_PREFIX):].split(VG_SEP) if m]


def said_ms(said_at: Optional[str]) -> Optional[int]:
    """TypeDB datetime text ('2023-05-20T16:00:00.000000000', UTC) -> epoch milliseconds."""
    if not said_at:
        return None
    t = datetime.strptime(said_at[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return int(t.timestamp() * 1000) + (int(said_at[20:23].ljust(3, "0")) if len(said_at) > 20 else 0)


class _Msg:
    __slots__ = ("message_ids",)

    def __init__(self, ids):
        self.message_ids = ids


class SentenceCache:
    """Sentence text -> unit vector (the embedding of a sentence does not depend on its message), bounded LRU. A repeated
    Search, and any Search whose items share sentences with an earlier one, embeds nothing."""

    def __init__(self, embed: Callable[[list], np.ndarray], max_entries: int = 200_000):
        self._embed, self._max = embed, max_entries
        self._d: OrderedDict = OrderedDict()
        self._mu = threading.Lock()
        self.hits = self.misses = 0

    def vectors(self, texts: list) -> np.ndarray:
        keys = [hashlib.sha1(t.encode("utf-8")).digest() for t in texts]
        out: list = [None] * len(texts)
        need: dict = {}
        with self._mu:
            for i, k in enumerate(keys):
                v = self._d.get(k)
                if v is not None:
                    self._d.move_to_end(k)
                    out[i] = v
                    self.hits += 1
                else:
                    need.setdefault(k, []).append(i)
        if need:
            first = [idx[0] for idx in need.values()]
            vecs = self._embed([texts[i] for i in first])
            with self._mu:
                for (k, idx), v in zip(need.items(), vecs):
                    for i in idx:
                        out[i] = v
                    self._d[k] = v
                    self.misses += 1
                while len(self._d) > self._max:
                    self._d.popitem(last=False)
        return np.asarray(out) if out else np.zeros((0, 0))


def build_blocks(mode: str, items: Sequence[OutItem], item_mids: Callable[[OutItem], list], row_of: Callable[[str], Optional[Row]],
                 query: str, qvec: np.ndarray, cache: SentenceCache) -> tuple[list, dict]:
    """(block items, stats). `items`: the list about to be returned (notices excluded), `item_mids(it)`: the internal
    message ids an item holds, `row_of(mid)`: the Row the Search fetched for it (None: skip the message)."""
    top = [it for it in items if not it.id.startswith("ntc_")][:V.TOP]
    msgs: dict = {}
    wrapped = []
    for it in top:
        ids = []
        for mid in item_mids(it):
            r = row_of(mid)
            ts = said_ms(r.said_at) if r is not None else None
            if r is None or ts is None:
                continue
            msgs[mid] = {"text": r.content, "ts": ts, "seq": r.seq}   # V.user_sentences skips the assistant's label itself
            ids.append(mid)
        wrapped.append(_Msg(ids))
    ss = V.user_sentences(wrapped, msgs)
    stats = {"sentences": len(ss), "blocks": 0}
    if not ss:
        return [], stats
    vec = cache.vectors([s.text for s in ss])
    gs = V.groups(ss, vec, np.asarray(qvec), G.FLOOR, G.TAU)
    if mode == "gated" and not G.question_cue(query):
        gs = [g for g in gs if V.block_differs(g)]
    stats["blocks"] = len(gs)
    blocks = []
    for g in gs:
        it = V.render(g, False)
        blocks.append(OutItem(vg_id(it.message_ids), it.content, top[0].score if top else 0.0, None,
                              ("vg",) + tuple(it.message_ids), 1))
    return blocks, stats
