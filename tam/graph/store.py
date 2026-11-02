"""One user's knowledge graph, read from a Stage 3 store dump (read-only input).

Nodes and edges (the same shape the TypeDB loader writes, `tam/graph/graph.tql`):

* **memory**: text, kind, key, dates said, current flag, text embedding (cached document vector);
* **sourcing**: memory -> each evidence message it cites (base ids; `#pN` parts fold to their message);
* **subject**: a canonical name per thing the extractor named (lower case, articles dropped, last word singular),
  with every surface form as an alias; the user's own name is not a subject (it is on everything);
* **tag**: shared tag values. `real` = the extractor's tags (P2, prompt v4) normalised as tam/typed/tagged.py;
  `pseudo` = T1's key words + text nouns (tam/tags/derive.py). Per-user IDF weights;
* **neighbour**: H = 0.5 E + 0.5 T between two memories (E = IDF-weighted Dice over tags, T = text cosine), the
  top `k` per memory above a floor, precomputed as weighted edges (docs/STAGE3_TAGS.md);
* **co-occurrence**: two subjects (or two tags) on one memory, with a count.

Everything here is derived from the store dump and cached vectors only (no model call).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from tam import config
from tam.tags import derive as D
from tam.tags import score as S
from tam.tier0 import base_id
from tam.typed.tagged import real_tags

STORE_DIRS = {"p2": config.RUNS_DIR / "typed" / "p2" / "stores",
              "b1": config.RUNS_DIR / "typed" / "b1" / "sample"}


def store_path(source: str, user_id: str) -> Path:
    return STORE_DIRS[source] / user_id.replace(":", "_") / "store.json"


def users_with_store(source: str) -> list[str]:
    root = STORE_DIRS[source]
    out = []
    for p in sorted(root.glob("*/store.json")):
        d = json.loads(p.read_text())
        out.append(d["user_id"])
    return out


_ARTICLES = {"the", "a", "an", "my", "his", "her", "their", "our", "user", "user's"}


def canon_subject(name: str) -> Optional[str]:
    """A subject's canonical form: lower case, punctuation other than . + # - folded to spaces, leading articles
    dropped, the last word singular (tam.tags.derive.lemma). None when nothing is left."""
    s = re.sub(r"[^\w.+#\- ]+", " ", (name or "").lower()).strip()
    ws = [w for w in s.split() if w]
    while ws and ws[0] in _ARTICLES:
        ws = ws[1:]
    if not ws:
        return None
    ws[-1] = D.lemma(ws[-1]) or ws[-1]
    return " ".join(ws)


@dataclass
class Mem:
    idx: int
    mid: str
    text: str
    kind: str
    key: str
    current: bool
    stated: list
    upos: int
    evidence: list            # base message ids, in citation order, no duplicates
    subjects: list            # canonical subject names
    tags: list                # tags of the chosen variant (the ones the neighbour edges use)
    real: list                # the extractor's own tags, normalised (empty for B1)


@dataclass
class UserGraph:
    user_id: str
    source: str
    variant: str
    mems: list
    X: np.ndarray                       # memory text vectors, rows in mems order (unit length)
    msg_mems: dict                      # base message id -> [memory idx]
    subj_mems: dict                     # subject -> [memory idx]
    subj_alias: dict                    # subject -> sorted surface forms
    tag_mems: dict                      # tag -> [memory idx]
    idf: dict                           # tag -> per-user IDF
    H: np.ndarray                       # memory x memory neighbour score (0.5 E + 0.5 T)
    E: np.ndarray
    dropped_evidence: int = 0           # cited ids that are not this user's messages (none expected)
    nbr: dict = field(default_factory=dict)   # (k, floor) -> list of [(j, score)] per memory

    @property
    def n(self) -> int:
        return len(self.mems)

    def neighbours(self, i: int, k: int = 3, floor: float = 0.55) -> list:
        """Top-k other memories of memory i by H at or above floor, (j, score), index order breaks ties."""
        key = (k, floor)
        lst = self.nbr.get(key)
        if lst is None:
            lst = self.nbr[key] = [self._nbrs(r, k, floor) for r in range(self.n)]
        return lst[i]

    def _nbrs(self, i: int, k: int, floor: float) -> list:
        row = self.H[i]
        order = np.lexsort((np.arange(len(row)), -row))
        out = []
        for j in order:
            if j == i:
                continue
            if row[j] < floor:
                break
            out.append((int(j), float(row[j])))
            if len(out) >= k:
                break
        return out

    def subject_cooccurrence(self) -> dict:
        c: dict = defaultdict(int)
        for m in self.mems:
            ss = sorted(set(m.subjects))
            for a in range(len(ss)):
                for b in range(a + 1, len(ss)):
                    c[(ss[a], ss[b])] += 1
        return dict(c)

    def tag_cooccurrence(self, min_count: int = 2) -> dict:
        c: dict = defaultdict(int)
        for m in self.mems:
            ts = sorted(set(m.tags))
            for a in range(len(ts)):
                for b in range(a + 1, len(ts)):
                    c[(ts[a], ts[b])] += 1
        return {k: v for k, v in c.items() if v >= min_count}


def load_dump(source: str, user_id: str) -> Optional[dict]:
    p = store_path(source, user_id)
    return json.loads(p.read_text()) if p.exists() else None


def build_graph(dump: dict, text_vec, source: str, owner: Optional[dict] = None, variant: str = "pseudo",
                beta: float = 0.5) -> UserGraph:
    """`text_vec(list of texts) -> array` gives the memory text vectors (documents, cached embedder).
    `owner` (base id -> user) drops any cited id that is not one of this user's messages."""
    uid = dump["user_id"]
    dead = {x for r in dump.get("retractions", []) for x in r["memories"]}
    raw = [m for m in dump["memories"] if m["mid"] not in dead]
    ut = D.user_tokens(dump.get("user_name"))
    vocab = D.key_vocabulary(raw, ut)
    mems: list[Mem] = []
    dropped = 0
    for i, m in enumerate(raw):
        ev = []
        for e in m.get("evidence") or []:
            b = base_id(e)
            if owner is not None and owner.get(b) != uid:
                dropped += 1
                continue
            if b not in ev:
                ev.append(b)
        subj = []
        for s in m.get("subjects") or []:
            if D._is_user_name(s, ut):
                continue
            c = canon_subject(s)
            if c and c not in subj:
                subj.append(c)
        real = real_tags(m.get("tags"), ut)
        pseudo = D.tag_set(m, "text", ut, vocab)
        if variant == "pseudo":
            tags = pseudo
        elif variant == "real":
            tags = real
        elif variant == "real+text":
            tags = real + [t for t in pseudo if t not in real]
        else:
            raise ValueError(variant)
        mems.append(Mem(i, m["mid"], m["text"], m.get("kind", "fact"), m.get("slot") or m.get("key") or "",
                        bool(m.get("current")), list(m.get("stated") or []), int(m.get("upos", 0)), ev, subj, tags,
                        real))
    msg_mems: dict = defaultdict(list)
    subj_mems: dict = defaultdict(list)
    alias: dict = defaultdict(set)
    tag_mems: dict = defaultdict(list)
    for mm, m in zip(mems, raw):
        for b in mm.evidence:
            msg_mems[b].append(mm.idx)
        for s in m.get("subjects") or []:
            c = canon_subject(s) if not D._is_user_name(s, ut) else None
            if c:
                alias[c].add(s)
        for c in mm.subjects:
            subj_mems[c].append(mm.idx)
        for t in mm.tags:
            tag_mems[t].append(mm.idx)
    if mems:
        X = np.asarray(text_vec([m.text for m in mems]), dtype=np.float64)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        tl = [m.tags for m in mems]
        w = S.idf(tl)
        ut_ = S.UserTags(uid, [m.mid for m in mems], tl, w)
        E = S.exact(ut_)
        T = X @ X.T
        H = beta * E + (1 - beta) * T
    else:
        X = np.zeros((0, 1024))
        E = H = np.zeros((0, 0))
        w = {}
    return UserGraph(uid, source, variant, mems, X, dict(msg_mems), dict(subj_mems),
                     {k: sorted(v) for k, v in alias.items()}, dict(tag_mems), w, H, E, dropped)
