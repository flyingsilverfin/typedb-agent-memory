"""P2: the extractor's real tags (prompt v4) as neighbour scores between one user's memories.

A memory's real tag set is each tag the model wrote, normalised the way tam/tags/derive.py normalises keys (lower
case, a light singular, stopwords dropped, the user's name mapped to "user"): the tag as one phrase when it has two
or more words (numbers kept: "sprint 1", "response time") plus its single words ("sprint", "response", "time"; bare
numbers dropped). Variants:

* **real**: the model's tags alone;
* **real+key**: real + the key's words (T1's "key" variant);
* **real+text**: real + key words + content nouns of the text (T1's "text" variant);
* **pseudo**: T1's "text" variant alone (no model tags), the T1 recipe on this extraction.

Scores as T1 (tam/tags/score.py): E = weighted Dice with per-user IDF, T = cosine of the memory texts, and
H = 0.5 E + 0.5 T. tam/tags is used read-only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from tam.tags import derive as D
from tam.tags import score as S

VARIANTS = ("real", "real+key", "real+text", "pseudo")


def real_tags(tags, ut: set) -> list[str]:
    out: list[str] = []

    def add(x):
        if x and x not in out:
            out.append(x)
    for t in tags or []:
        add(D.phrase(t, ut, camel=False))
        for w in D.words(t, ut, camel=False):
            add(w)
    return out


def live_memories(dump: dict) -> list[dict]:
    dead = {x for r in dump.get("retractions", []) for x in r["memories"]}
    return [m for m in dump["memories"] if m["mid"] not in dead]


def tag_sets(dump: dict, variant: str = "real") -> dict[str, list[str]]:
    """mid -> tags for every live memory of a store dump."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    mems = live_memories(dump)
    ut = D.user_tokens(dump.get("user_name"))
    vocab = D.key_vocabulary(mems, ut) if variant in ("real+text", "pseudo") else None
    out = {}
    for m in mems:
        tags: list[str] = []
        if variant != "pseudo":
            tags += real_tags(m.get("tags"), ut)
        if variant == "real+key":
            tags += [t for t in D.tag_set(m, "key", ut) if t not in tags]
        elif variant in ("real+text", "pseudo"):
            tags += [t for t in D.tag_set(m, "text", ut, vocab) if t not in tags]
        out[m["mid"]] = tags
    return out


class Neighbourhood:
    """One user's E, T and H matrices over the live memories (rows in `mids` order)."""

    def __init__(self, dump: dict, text_vecs: dict[str, np.ndarray], variant: str = "real", beta: float = 0.5):
        self.mems = live_memories(dump)
        self.mids = [m["mid"] for m in self.mems]
        self.index = {m: i for i, m in enumerate(self.mids)}
        self.tags = tag_sets(dump, variant)
        tl = [self.tags[m] for m in self.mids]
        ut = S.UserTags(dump.get("user_id", ""), self.mids, tl, S.idf(tl))
        self.E = S.exact(ut) if self.mids else np.zeros((0, 0))
        X = np.stack([text_vecs[m["text"]] for m in self.mems]).astype(np.float64) if self.mems else np.zeros((0, 1))
        self.T = X @ X.T
        self.H = beta * self.E + (1.0 - beta) * self.T
        self.idf = ut.weights

    def neighbours(self, mid: str, k: int = 3, floor: float = 0.0, exclude: Optional[set] = None) -> list[str]:
        """Top-k other memories by H at or above floor (index order breaks ties)."""
        i = self.index[mid]
        row = self.H[i]
        order = np.lexsort((np.arange(len(row)), -row))
        out = []
        for j in order:
            if j == i:
                continue
            if row[j] < floor:
                break
            if exclude and self.mids[j] in exclude:
                continue
            out.append(self.mids[j])
            if len(out) >= k:
                break
        return out
