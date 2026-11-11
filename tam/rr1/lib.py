"""RR1: near-duplicate clustering over a served list (item level), arms a (drop), b (drop + note), c (MMR)."""
from __future__ import annotations

import re
import numpy as np
import tiktoken
from tam.night4 import common as C
from tam.tier1.items import Item

_enc = tiktoken.get_encoding("o200k_base")
_t = {}


def ntok(s: str) -> int:
    n = _t.get(s)
    if n is None:
        n = _t[s] = len(_enc.encode(s, disallowed_special=()))
    return n


def item_vectors(qs: dict, items: dict) -> dict:
    """qid -> (n_items, dims) normalised document embeddings (cached by text in the shared embedding cache)."""
    e = C.embedder()
    out = {}
    for q, its in items.items():
        if q in qs:
            out[q] = e.embed([C.strip_item(i.content) for i in its])
    return out


def cluster(v: np.ndarray, thr: float):
    """Greedy in rank order: an item whose cosine to an earlier representative is >= thr joins the best such representative.
    Returns (reps, rep_of) with rep_of[i] = index of i's representative (itself if it is one)."""
    reps, rep_of = [], []
    for i in range(len(v)):
        best, bs = None, thr
        if reps:
            s = v[reps] @ v[i]
            j = int(np.argmax(s))
            if s[j] >= thr:
                best = reps[j]
        if best is None:
            reps.append(i); rep_of.append(i)
        else:
            rep_of.append(best)
    return reps, rep_of


def arm_a(items: list, v, thr: float) -> list:
    reps, rep_of = cluster(v, thr)
    return [items[i] for i in reps]


def _dates(it: Item) -> str:
    m = C.PREFIX.match(it.content)
    return m.group(1) if m else "undated"


def arm_b(items: list, v, thr: float) -> list:
    reps, rep_of = cluster(v, thr)
    members = {r: [] for r in reps}
    for i, r in enumerate(rep_of):
        if i != r:
            members[r].append(i)
    out = []
    for r in reps:
        it = items[r]
        if members[r]:
            ds = sorted({_dates(items[i]) for i in members[r]})
            note = "\n(restated %d more time%s: dates %s)" % (len(members[r]), "" if len(members[r]) == 1 else "s", ", ".join(ds[:6]))
            it = Item(it.content + note, it.message_ids, it.score)
        out.append(it)
    return out


def arm_c(items: list, v, lam: float = 0.7) -> list:
    n = len(items)
    rel = 1.0 - np.arange(n) / n
    sel, left = [], list(range(n))
    maxsim = np.zeros(n)
    while left:
        sc = [lam * rel[i] - (1 - lam) * (maxsim[i] if sel else 0.0) for i in left]
        j = left[int(np.argmax(sc))]
        sel.append(j); left.remove(j)
        maxsim = np.maximum(maxsim, v @ v[j])
    return [items[i] for i in sel]
