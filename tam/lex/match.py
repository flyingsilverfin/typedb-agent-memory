"""Tag-to-tag similarity from lexical knowledge (N1 matching variants), as a V x V matrix G over one user's tag
vocabulary (diagonal 1), for T1's soft weighted Dice (tam.tags.score.soft) or as an equivalence for exact overlap.

Senses of a tag: the WordNet synsets of its lemma (the tag must already be a lemma: tam.lex.normalize "lemma"), in
sense order, capped at ``max_senses`` per tag, restricted to ``pos``; or the one sense chosen for it (``chosen``:
first sense, per-occurrence or per-user disambiguation by cosine between the memory text and the glosses).

Relations (each gives a value; G is the max over what applies, 0 otherwise):

* ``syn``: the two tags share a synset (WordNet synonyms): w_syn (1.0).
* ``hyp``: a sense of one is a hypernym (or instance hypernym) of a sense of the other within k steps: lam ** d.
* ``mero``: part / member / substance meronymy or holonymy, one step: w_mero.
* ``deriv``: derivationally related lemmas (sense-level derivation, pertainym, participle), one step: w_deriv.
* ``sim``: adjective similar / also, one step: w_sim.
* ``gloss``: cosine of the two senses' gloss embeddings ("head lemma: gloss"), max over sense pairs.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from tam.lex import wordnet as W
from tam.lex.wordnet import Lexicon


@dataclass(frozen=True)
class RelSpec:
    syn: float = 1.0
    hyp_k: int = 0
    lam: float = 0.8
    mero: float = 0.0
    deriv: float = 0.0
    sim: float = 0.0

    def name(self) -> str:
        parts = ["syn"] if self.syn else []
        if self.hyp_k:
            parts.append(f"hyp{self.hyp_k}@{self.lam}")
        if self.mero:
            parts.append(f"mero{self.mero}")
        if self.deriv:
            parts.append(f"der{self.deriv}")
        if self.sim:
            parts.append(f"sim{self.sim}")
        return "+".join(parts) or "none"


def gloss_text(lex: Lexicon, sid: str) -> str:
    s = lex.synsets[sid]
    head = s.lemmas[0] if s.lemmas else ""
    return f"{head}: {s.gloss}"


class SenseIndex:
    """Senses per tag (lemma strings; "syn:<sid>" tags are their own single sense)."""

    def __init__(self, lex: Lexicon, max_senses: Optional[int] = 3, pos: Sequence[str] = ("n", "v", "a", "r")):
        self.lex = lex
        self.max_senses = max_senses
        self.pos = tuple(pos)

    def senses(self, tag: str) -> list[str]:
        if tag.startswith("syn:"):
            return [tag[4:]]
        if tag.startswith("acr:"):
            return []
        out = self.lex.synsets_of(tag, self.pos)
        return out[: self.max_senses] if self.max_senses else out


class NounSenseIndex(SenseIndex):
    """Post-hoc (after seeing per-occurrence WSD pick verb senses for noun tags, e.g. "project" -> "communicate
    vividly"): a tag's candidates are its first `max_senses` NOUN senses when it has any, else as SenseIndex."""

    def senses(self, tag: str) -> list[str]:
        if tag.startswith("syn:"):
            return [tag[4:]]
        if tag.startswith("acr:"):
            return []
        out = self.lex.synsets_of(tag, ("n",))
        if not out:
            out = self.lex.synsets_of(tag, self.pos)
        return out[: self.max_senses] if self.max_senses else out


def relation_G(lex: Lexicon, vocab: list[str], senses: Callable[[str], list[str]], spec: RelSpec) -> np.ndarray:
    """G over the vocabulary from WordNet relations (see the module doc)."""
    V = len(vocab)
    G = np.zeros((V, V), dtype=np.float64)
    np.fill_diagonal(G, 1.0)
    S = [senses(t) for t in vocab]
    by_sense: dict[str, list[int]] = defaultdict(list)
    for i, ss in enumerate(S):
        for s in ss:
            by_sense[s].append(i)

    def put(i, j, v):
        if i != j and v > G[i, j]:
            G[i, j] = G[j, i] = v
    # synonyms
    if spec.syn:
        for s, idx in by_sense.items():
            for a in idx:
                for b in idx:
                    put(a, b, spec.syn)
    # hypernymy within k: ancestors of i's senses that are senses of j
    if spec.hyp_k:
        for i, ss in enumerate(S):
            for s in ss:
                for anc, d in lex.hypernym_closure(s, spec.hyp_k).items():
                    for j in by_sense.get(anc, ()):
                        put(i, j, spec.lam ** d)
    if spec.mero:
        for i, ss in enumerate(S):
            for s in ss:
                for t in lex.related(s, W.PART_OF + W.HAS_PART):
                    for j in by_sense.get(t, ()):
                        put(i, j, spec.mero)
    if spec.sim:
        for i, ss in enumerate(S):
            for s in ss:
                for t in lex.related(s, W.SIMILAR):
                    for j in by_sense.get(t, ()):
                        put(i, j, spec.sim)
    if spec.deriv:
        lemma_ix: dict[str, list[int]] = defaultdict(list)
        for i, t in enumerate(vocab):
            lemma_ix[t].append(i)
        sset = [set(ss) for ss in S]
        for i, t in enumerate(vocab):
            if t.startswith(("syn:", "acr:")):
                continue
            for lem, sid in lex.derivations(t):
                if sset[i] and not any(sid2 in sset[i] for sid2 in _src_senses(lex, t, lem, sid)):
                    continue
                for j in lemma_ix.get(lem, ()):
                    put(i, j, spec.deriv)
                for j in by_sense.get(sid, ()):
                    put(i, j, spec.deriv)
    return G


def _src_senses(lex: Lexicon, lemma: str, tgt_lemma: str, tgt_sid: str) -> list[str]:
    """The senses of `lemma` whose derivation links reach (tgt_lemma, tgt_sid)."""
    out = []
    for p, sid, sense_id in lex.entries.get(lemma, ()):
        for rt, tgt in lex.sense_rels.get(sense_id, ()):
            if rt in ("derivation", "pertainym", "participle") and lex.sense_of.get(tgt) == (tgt_lemma, tgt_sid):
                out.append(sid)
    return out


def gloss_G(vocab: list[str], senses: Callable[[str], list[str]], gvec: dict[str, np.ndarray],
            extra: Optional[dict[str, np.ndarray]] = None) -> np.ndarray:
    """G = max over sense pairs of the gloss-embedding cosine; tags without a sense use `extra[tag]` (a definition
    embedding) when given, else match only themselves."""
    V = len(vocab)
    rows, owner = [], []
    for i, t in enumerate(vocab):
        ss = [s for s in senses(t) if s in gvec]
        if ss:
            for s in ss:
                rows.append(gvec[s])
                owner.append(i)
        elif extra is not None and t in extra:
            rows.append(extra[t])
            owner.append(i)
    G = np.zeros((V, V), dtype=np.float64)
    if rows:
        X = np.stack(rows).astype(np.float32)
        C = X @ X.T
        owner = np.asarray(owner)
        # max over sense pairs: reduce rows then columns by owner
        order = np.argsort(owner, kind="stable")
        o_sorted = owner[order]
        starts = np.flatnonzero(np.r_[True, o_sorted[1:] != o_sorted[:-1]])
        R = np.maximum.reduceat(C[order], starts, axis=0)             # (tags with senses) x (all sense rows)
        R = np.maximum.reduceat(R[:, order], starts, axis=1)          # tags x tags
        tags_with = o_sorted[starts]
        G[np.ix_(tags_with, tags_with)] = R
    np.fill_diagonal(G, 1.0)
    return G


# ------------------------------------------------------------------------------------------------ disambiguation
def choose_senses(text_vec: np.ndarray, tags: Iterable[str], senses: Callable[[str], list[str]],
                  gvec: dict[str, np.ndarray], first_bonus: float = 0.0) -> dict[str, Optional[str]]:
    """Per occurrence: the sense of each tag whose gloss embedding is closest to the memory text (the first sense
    gets `first_bonus`)."""
    out = {}
    for t in tags:
        ss = [s for s in senses(t) if s in gvec]
        if not ss:
            out[t] = None
            continue
        sc = [float(gvec[s] @ text_vec) + (first_bonus if k == 0 else 0.0) for k, s in enumerate(ss)]
        out[t] = ss[int(np.argmax(sc))]
    return out


def user_senses(mem_tags: dict[str, list[str]], text_vecs: dict[str, np.ndarray],
                senses: Callable[[str], list[str]], gvec: dict[str, np.ndarray]) -> dict[str, Optional[str]]:
    """One sense per tag per user ("one sense per discourse"): argmax over senses of the summed cosine between the
    gloss and the texts of the user's memories carrying the tag."""
    acc: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for mid, ts in mem_tags.items():
        tv = text_vecs[mid]
        for t in ts:
            for s in senses(t):
                if s in gvec:
                    acc[t][s] += float(gvec[s] @ tv)
    return {t: (max(d, key=d.get) if d else None) for t, d in acc.items()}
