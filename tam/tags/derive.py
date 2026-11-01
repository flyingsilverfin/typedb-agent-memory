"""Pseudo-tags derived from the existing extraction (no model).

A memory's tags are words, not one key: the key's subject part and attribute part and the memory's subject names
(the extractor's `subjects` field), split on `|`, `_`, `-`, spaces and camelCase, lowercased, plurals singularised
(a light rule-based lemma), stopwords, single letters and pure numbers (also versions such as "v5") dropped. The
user's own name maps to "user".

Variants (`tag_set(..., variant=...)`):

* **key**: the words above.
* **phrase**: key + the subject part, the attribute part and each subject name as one multi-word tag when it has
  two or more words ("response time ms", "sprint 1", "contact form"); numbers are kept inside phrases, so "sprint 1"
  and "sprint 2" stay different while the word tag "sprint" is shared.
* **text**: key + content nouns of the memory text, by a heuristic without a tagger: a word of the text is kept
  when it is a word the same user's keys use somewhere (the extractor's own attribute and thing vocabulary) or a
  capitalised word that does not start the sentence (a proper noun: Flask, Bootstrap, Render), and is not a
  stopword, a generic verb, a number or the user's name.
* **all**: phrase + text.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

VARIANTS = ("key", "phrase", "text", "all")

# A general English stopword list (function words) plus a few generic verbs of the "Craig wants / plans / is using"
# template that carry no topic. Nothing here is taken from the benchmark's topics.
STOP = set("""
a about above after again against all also am an and any are aren as at be because been before being below between
both but by can cannot could did didn do does doesn doing don down during each etc even ever every few for from
further had has hasn have haven having he her here hers herself him himself his how however i if in into is isn it
its itself just less let ll may me might more most much must my myself no nor not now of off often on once only or
other otherwise our ours ourselves out over own per quite rather re really same shall she should so some such than
that the their theirs them themselves then there these they this those though through thus to too toward towards
under until up upon us very via was wasn we were weren what when where whether which while who whom whose why will
with within without would yet you your yours yourself yourselves s t d m ve y o
want wish need like think believe feel know use try make get go say consider keep seem plan_to
""".split())
_GENERIC_VERB_FORMS = {"wants", "wanted", "wanting", "needs", "needed", "likes", "liked", "thinks", "thought",
                       "believes", "believed", "feels", "felt", "knows", "knew", "uses", "used", "using", "tries",
                       "tried", "trying", "makes", "made", "making", "gets", "got", "getting", "goes", "going",
                       "went", "says", "said", "considers", "considered", "considering", "keeps", "kept", "seems",
                       "seemed", "is", "was"}
STOP |= _GENERIC_VERB_FORMS

_IRREGULAR = {"people": "person", "children": "child", "men": "man", "women": "woman", "feet": "foot",
              "teeth": "tooth", "mice": "mouse", "data": "data", "media": "media", "criteria": "criterion"}
_KEEP_SUFFIX = ("ss", "us", "is", "ous")                     # class, status, analysis, famous
_KEEP_WORDS = {"news", "series", "species", "always", "perhaps", "whereas", "yes", "has", "was", "does", "this",
               "its", "his", "hers", "ours", "yours", "theirs", "less", "gas", "bus", "plus", "canvas", "atlas",
               "alias", "bias", "lens", "chaos", "ethos", "pathos", "logos", "physics", "mathematics", "economics",
               "analytics", "statistics", "ethics", "politics", "graphics", "logistics", "electronics",
               "linguistics", "genetics", "athletics", "aesthetics", "dynamics", "mechanics", "kudos"}

_CAMEL1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_WORD = re.compile(r"[A-Za-z0-9]+")
_NUM = re.compile(r"^v?[0-9]+(?:st|nd|rd|th|x)?$")              # 12, 1st, v5, 2x: numbers and versions


def lemma(w: str) -> str:
    """Light rule-based singular: stories -> story, boxes -> box, matches -> match, deadlines -> deadline;
    status, analysis, physics, class stay."""
    w = w.lower()
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) <= 3 or not w.endswith("s") or w.endswith(_KEEP_SUFFIX) or w in _KEEP_WORDS:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "xes", "ches", "shes", "zzes")):
        return w[:-2]
    return w[:-1]


def split_words(s: str, camel: bool = True) -> list[str]:
    """`dashboard_api|responseTimeMs` -> ['dashboard', 'api', 'response', 'time', 'ms'] (case kept). camelCase is
    split in keys only (camel=True); in names and texts it is a brand ("GitHub", "JavaScript") and stays whole."""
    s = s or ""
    if camel:
        s = _CAMEL2.sub(r"\1 \2", _CAMEL1.sub(r"\1 \2", s))
    return _WORD.findall(s)


def _ok(w: str) -> bool:
    return len(w) >= 2 and w not in STOP and not _NUM.match(w)


def words(s: str, user_tokens: Iterable[str] = (), camel: bool = True) -> list[str]:
    """Normalised word tags of a string, in order, without duplicates; the user's name words become "user"."""
    ut = set(user_tokens)
    out: list[str] = []
    for w in split_words(s, camel):
        lw = w.lower()
        t = "user" if lw in ut else lemma(lw)
        if _ok(t) and t not in out:
            out.append(t)
    return out


def phrase(s: str, user_tokens: Iterable[str] = (), camel: bool = True) -> Optional[str]:
    """The whole part as one tag when it has two or more words (numbers kept): 'sprint_1' -> 'sprint 1',
    'response_time_ms' -> 'response time ms'; one word -> None (it is already a word tag)."""
    ut = set(user_tokens)
    toks = []
    for w in split_words(s, camel):
        lw = w.lower()
        if lw in ut:
            lw = "user"
        if lw in STOP and not _NUM.match(lw):
            continue
        toks.append(lemma(lw))
    toks = [t for t in toks if t]
    if len(toks) < 2:
        return None
    return " ".join(toks)


def user_tokens(user_name: Optional[str]) -> set[str]:
    return {w.lower() for w in split_words(user_name or "", camel=False)} | {"user"}


def _is_user_name(name: str, ut: set[str]) -> bool:
    ws = [w.lower() for w in split_words(name, camel=False)]
    return bool(ws) and all(w in ut or w in {"i", "me", "my", "myself"} for w in ws)


def key_vocabulary(mems: Iterable[dict], ut: set[str]) -> set[str]:
    """Every word any key of these memories uses (subject and attribute parts): the extractor's own vocabulary of
    things and attributes, used to pick content nouns out of memory texts."""
    out: set[str] = set()
    for m in mems:
        out.update(words(m["slot"].replace("|", " "), ut))
    return out


def text_nouns(text: str, vocab: set[str], ut: set[str]) -> list[str]:
    """Content nouns of a memory text without a tagger (see the module doc)."""
    out: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", text or ""):
        toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9'.\-]*", sent)
        for i, tok in enumerate(toks):
            proper = i > 0 and tok[:1].isupper()
            for w in split_words(tok.replace("'s", ""), camel=False):
                lw = w.lower()
                if lw in ut:
                    continue
                t = lemma(lw)
                if not _ok(t):
                    continue
                if (t in vocab or proper) and t not in out:
                    out.append(t)
    return out


def tag_set(m: dict, variant: str = "key", ut: Optional[set[str]] = None,
            vocab: Optional[set[str]] = None) -> list[str]:
    """Tags of one memory (a TypedStore dump row: slot, subjects, text) under a variant; ordered, no duplicates."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    ut = ut or {"user"}
    subj, _, attr = m["slot"].partition("|")
    names = [n for n in (m.get("subjects") or []) if n and not _is_user_name(n, ut)]
    tags: list[str] = []

    def add(xs):
        for x in xs:
            if x and x not in tags:
                tags.append(x)
    add(words(subj, ut))
    add(words(attr, ut))
    for n in names:
        add(words(n, ut, camel=False))
    if variant in ("phrase", "all"):
        add([phrase(subj, ut), phrase(attr, ut)] + [phrase(n, ut, camel=False) for n in names])
    if variant in ("text", "all"):
        add(text_nouns(m.get("text", ""), vocab or set(), ut))
    return tags


def user_tag_sets(dump: dict, variant: str = "key") -> dict[str, list[str]]:
    """mid -> tags for every live memory of a store dump (retracted ones left out)."""
    dead = {x for r in dump.get("retractions", []) for x in r["memories"]}
    mems = [m for m in dump["memories"] if m["mid"] not in dead]
    ut = user_tokens(dump.get("user_name"))
    vocab = key_vocabulary(mems, ut) if variant in ("text", "all") else None
    return {m["mid"]: tag_set(m, variant, ut, vocab) for m in mems}
