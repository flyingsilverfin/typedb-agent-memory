"""N1 configurations: a tag normalisation, optional additions and a matcher, turned into one user's n x n score.

A configuration name reads ``<form>/<norm>[+colloc][+acr][/<matcher>]``:

* form ``E`` (exact weighted Dice over the normalised tags), ``S`` (soft weighted Dice with a lexical G), each also
  blended with text cosine as ``H`` (beta E-or-S + (1 - beta) T, beta = 0.5 as T1);
* norm ``base | fold | porter | snowball | lemma`` (tam.lex.normalize) or a sense canonicalisation of the lemma:
  ``first`` (a WordNet tag becomes its first-sense synset id), ``wsd`` (the sense whose gloss is closest to this
  memory's text), ``usense`` (the user's dominant sense: one sense per discourse); ``lemma+first`` /
  ``lemma+usense`` keep the lemma and add the synset tag;
* matcher (S only, over lemma tags): ``rel:<RelSpec>@<sense mode>`` (WordNet relations; sense mode cap3 | first |
  usense) or ``gloss@<tau>:<sense mode>`` (gloss-embedding cosine) or ``tagemb@<tau>`` (T1's S: cosine of the tag
  strings) or ``defn@<tau>`` (gloss for WordNet tags, a local-LLM definition for the others) or ``llmdef@<tau>``
  (the local-LLM definition for every tag that has one; tags without one match only themselves).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from tam.lex import match as MT
from tam.lex.normalize import Acronyms, Collocations, Normaliser, normalise_sets
from tam.lex.wordnet import Lexicon
from tam.tags import score as S

SENSE_CANON = ("first", "wsd", "usense", "lemma+first", "lemma+usense", "wsdn", "usensen")


@dataclass
class UserData:
    uid: str
    mids: list[str]
    texts: list[str]
    tags: dict[str, list[str]]                 # mid -> base tags
    tvec: dict[str, np.ndarray]                # mid -> text embedding
    T: np.ndarray = field(init=False)

    def __post_init__(self):
        X = np.stack([self.tvec[m] for m in self.mids]).astype(np.float64)
        self.T = X @ X.T
        self.index = {m: i for i, m in enumerate(self.mids)}


class Kit:
    """The shared resources: lexicon, normaliser, collocations, acronym table, gloss vectors, tag vectors,
    definition vectors."""

    def __init__(self, lex: Lexicon, gvec: dict[str, np.ndarray], tag_vecs: Optional[dict] = None,
                 acronyms: Optional[Acronyms] = None, defn_vecs: Optional[dict] = None, max_senses: int = 3):
        self.lex = lex
        self.norm = Normaliser(lex)
        self.colloc = Collocations(lex)
        self.acr = acronyms
        self.gvec = gvec
        self.tag_vecs = tag_vecs or {}
        self.defn_vecs = defn_vecs or {}
        self.si = MT.SenseIndex(lex, max_senses)
        self.si1 = MT.SenseIndex(lex, 1)
        self.sin = MT.NounSenseIndex(lex, max_senses)


def tag_lists(u: UserData, kit: Kit, norm: str, colloc: bool = False, acr: bool = False) -> dict[str, list[str]]:
    base = norm.split("+")[0] if norm in SENSE_CANON else norm
    lemma_based = norm in SENSE_CANON
    out = normalise_sets(u.tags, "lemma" if lemma_based else base, kit.norm)
    if colloc:
        for mid, text in zip(u.mids, u.texts):
            for c in kit.colloc.find(text):
                if c not in out[mid]:
                    out[mid].append(c)
    if acr and kit.acr is not None:
        for mid, text in zip(u.mids, u.texts):
            for c in kit.acr.canon(u.tags[mid] + out[mid], text):
                if c not in out[mid]:
                    out[mid].append(c)
    if lemma_based:
        out = sense_canon(u, kit, out, norm)
    return out


def sense_canon(u: UserData, kit: Kit, lem: dict[str, list[str]], mode: str) -> dict[str, list[str]]:
    keep = mode.startswith("lemma+")
    kind = mode.split("+")[-1]
    si = kit.sin if kind in ("wsdn", "usensen") else kit.si
    kind = {"wsdn": "wsd", "usensen": "usense"}.get(kind, kind)
    us = MT.user_senses(lem, u.tvec, si.senses, kit.gvec) if kind == "usense" else None
    out = {}
    for mid, ts in lem.items():
        if kind == "wsd":
            ch = MT.choose_senses(u.tvec[mid], ts, si.senses, kit.gvec)
        xs: list[str] = []
        for t in ts:
            if kind == "first":
                ss = kit.si1.senses(t)
                sid = ss[0] if ss else None
            elif kind == "wsd":
                sid = ch.get(t)
            else:
                sid = us.get(t)
            new = [t] if (keep or sid is None) else []
            if sid is not None:
                new.append("syn:" + sid)
            for x in new:
                if x not in xs:
                    xs.append(x)
        out[mid] = xs
    return out


def sense_fn(u: UserData, kit: Kit, lem: dict[str, list[str]], mode: str):
    if mode == "cap3":
        return kit.si.senses
    if mode == "first":
        return kit.si1.senses
    if mode == "usense":
        us = MT.user_senses(lem, u.tvec, kit.si.senses, kit.gvec)
        return lambda t: [us[t]] if us.get(t) else ([t[4:]] if t.startswith("syn:") else [])
    raise ValueError(mode)


def matrices(u: UserData, kit: Kit, tl: dict[str, list[str]], matchers: dict[str, tuple]) -> dict[str, np.ndarray]:
    """E for the tag lists, and S for each matcher: name -> (kind, params)."""
    lists = [tl[m] for m in u.mids]
    w = S.idf(lists)
    ut = S.UserTags(u.uid, u.mids, lists, w)
    out = {"E": S.exact(ut)}
    for name, (kind, p) in matchers.items():
        if kind == "rel":
            spec, mode = p
            G = MT.relation_G(kit.lex, ut.vocab, sense_fn(u, kit, tl, mode), spec)
            out[name] = S.soft(ut, G, 0.01)
        elif kind == "gloss":
            mode, taus = p
            G = MT.gloss_G(ut.vocab, sense_fn(u, kit, tl, mode), kit.gvec)
            for tau in taus:
                out[f"{name}@{tau}"] = S.soft(ut, G, tau)
        elif kind == "defn":
            mode, taus = p
            G = MT.gloss_G(ut.vocab, sense_fn(u, kit, tl, mode), kit.gvec, extra=kit.defn_vecs)
            for tau in taus:
                out[f"{name}@{tau}"] = S.soft(ut, G, tau)
        elif kind == "llmdef":
            taus = p
            G = MT.gloss_G(ut.vocab, lambda t: [], {}, extra=kit.defn_vecs)
            for tau in taus:
                out[f"{name}@{tau}"] = S.soft(ut, G, tau)
        elif kind == "tagemb":
            taus = p
            if not all(t in kit.tag_vecs for t in ut.vocab):
                continue
            G = S.tag_similarity(ut, kit.tag_vecs)
            for tau in taus:
                out[f"{name}@{tau}"] = S.soft(ut, G, tau)
        else:
            raise ValueError(kind)
    return out
