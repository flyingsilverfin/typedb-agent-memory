"""Tag normalisation variants (N1). A tag is a lower-cased word or phrase as tam/tags/derive.py or tam/typed/tagged.py
produce it ("deadline", "response time", "budget tracker"); a normaliser maps it to the form two tags must share to
count as the same tag.

* ``base``: the tag as it is (T1's light singular already applied).
* ``fold``: case and punctuation folded and a phrase written without spaces or hyphens, so "home page",
  "home-page" and "homepage" coincide (single words unchanged).
* ``porter`` / ``snowball``: every word stemmed (NLTK's Porter and Snowball English stemmers).
* ``lemma``: WordNet base form (morphy over noun, verb, adjective, adverb, nouns first: "deploying" -> "deploy",
  "mentees" -> "mentee"); a phrase that is a WordNet lemma ("due dates" -> "due date") stays one lemma, other
  phrases are lemmatised word by word.

Additions (extra tags a memory gains, not a change of its tags):

* **collocations**: WordNet multi-word lemmas (nouns) formed by adjacent words of the memory text ("response time",
  "cover letter", "due date"), last word lemmatised.
* **acronyms**: an acronym table (acronym -> expansions); a memory whose tags or text contain the acronym or an
  expansion gains one canonical tag "acr:<acronym>" ("2fa" and "two-factor authentication" meet).
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, Optional

from tam.lex.wordnet import Lexicon

NORMALISERS = ("base", "fold", "porter", "snowball", "lemma")
_TOK = re.compile(r"[a-z0-9]+")

_porter = None
_snow = None


def _stemmers():
    global _porter, _snow
    if _porter is None:
        from nltk.stem import PorterStemmer, SnowballStemmer
        _porter, _snow = PorterStemmer(), SnowballStemmer("english")
    return _porter, _snow


def fold(tag: str) -> str:
    toks = _TOK.findall(tag.lower())
    return "".join(toks)


class Normaliser:
    def __init__(self, lex: Optional[Lexicon] = None):
        self.lex = lex

    @lru_cache(maxsize=None)
    def word_lemma(self, w: str) -> str:
        if not self.lex or not w.isalpha() or len(w) <= 3:       # "js", "css", "ios": no morphy on short tokens
            return w
        b = self.lex.lemmatise(w)
        return b[0] if b else w

    @lru_cache(maxsize=None)
    def phrase_lemma(self, tag: str) -> str:
        """The tag's WordNet lemma: the whole phrase when WordNet has it (morphy on the phrase), else word by word."""
        if not self.lex:
            return tag
        if " " in tag or "-" in tag:
            cand = tag.replace("-", " ")
            for p in ("n", "v", "a", "r"):
                b = self.lex.morphy(cand, p)
                if b:
                    return b[0]
            hy = tag.replace(" ", "-")
            for p in ("n", "a"):
                b = self.lex.morphy(hy, p)
                if b:
                    return b[0]
            return " ".join(self.word_lemma(w) for w in _TOK.findall(tag))
        return self.word_lemma(tag)

    def __call__(self, tag: str, kind: str) -> str:
        if kind == "base":
            return tag
        if kind == "fold":
            return fold(tag)
        if kind in ("porter", "snowball"):
            p, s = _stemmers()
            st = p if kind == "porter" else s
            return " ".join(st.stem(w) for w in _TOK.findall(tag))
        if kind == "lemma":
            return self.phrase_lemma(tag)
        raise ValueError(kind)


def normalise_sets(tag_lists: dict[str, list[str]], kind: str, norm: Normaliser) -> dict[str, list[str]]:
    out = {}
    for mid, ts in tag_lists.items():
        xs: list[str] = []
        for t in ts:
            n = norm(t, kind)
            if n and n not in xs:
                xs.append(n)
        out[mid] = xs
    return out


# ------------------------------------------------------------------------------------------------ collocations
class Collocations:
    """WordNet noun collocations (2-3 words) found in a text."""

    def __init__(self, lex: Lexicon):
        self.lex = lex
        self.multi = {k for k, v in lex.entries.items() if " " in k and len(k.split()) <= 3
                      and any(p == "n" for p, _, _ in v)}

    def find(self, text: str) -> list[str]:
        toks = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
        out = []
        for n in (3, 2):
            for i in range(len(toks) - n + 1):
                gram = toks[i:i + n]
                cand = " ".join(gram)
                hits = [cand] if cand in self.multi else []
                if not hits:
                    for b in self.lex.morphy(gram[-1], "n"):
                        c2 = " ".join(gram[:-1] + [b])
                        if c2 in self.multi:
                            hits.append(c2)
                            break
                for h in hits:
                    if h not in out:
                        out.append(h)
        return out


# ------------------------------------------------------------------------------------------------ acronyms
def acronyms_from_wordnet(lex: Lexicon, upper_forms: Iterable[str]) -> dict[str, list[str]]:
    """Acronym -> expansions, from WordNet itself: a synset holding an all-capitals lemma of 2-6 letters (digits
    allowed) and a multi-word lemma whose initials spell it ("CPU" / "central processing unit")."""
    upper = {u.lower() for u in upper_forms}
    out: dict[str, list[str]] = {}
    for s in lex.synsets.values():
        acr = [l for l in s.lemmas if l in upper and 2 <= len(l) <= 6]
        if not acr:
            continue
        exp = [l for l in s.lemmas if " " in l or "-" in l]
        for a in acr:
            for e in exp:
                ws = re.findall(r"[a-z0-9]+", e)
                ini = "".join(w[0] for w in ws)
                if ini == re.sub(r"[^a-z0-9]", "", a) or (len(ws) >= 2 and ini.startswith(a[:2]) and len(a) >= 2
                                                              and _initials_match(a, ws)):
                    out.setdefault(a, [])
                    if e not in out[a]:
                        out[a].append(e)
    return out


def _initials_match(acr: str, words: list[str]) -> bool:
    """Loose: every letter of the acronym starts a word or a word part, in order ("tv" / "television")."""
    j = 0
    for w in words:
        if j < len(acr) and w[0] == acr[j]:
            j += 1
    return j == len(acr)


class Acronyms:
    def __init__(self, table: dict[str, list[str]], lex: Optional[Lexicon] = None):
        self.table = {a.lower(): [e.lower() for e in es] for a, es in table.items() if es}
        # an acronym that is also an ordinary lower-case word ("pin", "bar", "it", "ram") is recognised in the text only
        # when written in capitals, never from a (lower-cased) tag
        self.ambiguous = set()
        if lex is not None:
            for a in self.table:
                if any(lex.case_rank.get(k, 0) == 0 for _, _, k in lex.entries.get(a, ())):
                    self.ambiguous.add(a)
        self.by_exp: dict[str, str] = {}
        for a, es in self.table.items():
            for e in es:
                self.by_exp[_norm_phrase(e)] = a

    def canon(self, tags: Iterable[str], text: str = "") -> list[str]:
        """Canonical acronym tags of a memory: an acronym tag, an expansion tag, an expansion in the text
        (case-insensitive, word-bounded) or the acronym in the text written in capitals ("2FA", "API")."""
        out = []
        for t in tags:
            nt = _norm_phrase(t)
            a = nt if (nt in self.table and nt not in self.ambiguous) else self.by_exp.get(nt)
            if a and "acr:" + a not in out:
                out.append("acr:" + a)
        if text:
            low = " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "
            caps = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", text) if any(c.isupper() for c in w)
                    and w.upper() == w}
            for a, es in self.table.items():
                if "acr:" + a in out:
                    continue
                if a in caps or any(f" {_norm_phrase(e)} " in low for e in es):
                    out.append("acr:" + a)
        return out


def _norm_phrase(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))
