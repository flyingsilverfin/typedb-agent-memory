"""Open English WordNet (OEWN, CC BY 4.0) as an in-memory lexicon: synsets with gloss and lemmas, synset relations
(hypernym / hyponym incl. instance, meronym / holonym part / member / substance, similar, also), sense relations
(derivation, pertainym, antonym, participle), irregular forms, and WordNet's morphy lemmatiser.

    lex = Lexicon.load()            # parses data/lexicon/english-wordnet-2025-plus.xml.gz once, then a pickle cache

Everything is keyed by lower-cased written form with spaces ("due date"); WordNet's own underscores are spaces.
"""
from __future__ import annotations

import gzip
import pickle
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[2]
LEX_DIR = ROOT / "data/lexicon"
XML = LEX_DIR / "english-wordnet-2025-plus.xml.gz"
CACHE = LEX_DIR / "oewn-2025-plus.pkl"
SOURCE = {"name": "Open English WordNet", "version": "2025+ (2025-edition, plus)", "license": "CC BY 4.0",
          "url": "https://github.com/globalwordnet/english-wordnet/releases/download/2025-edition/"
                 "english-wordnet-2025-plus.xml.gz",
          "sha256": "31f4af16c54b532fd5484d4cc33aee588a31bb5b70683ae8197842fde5b586bc"}

# synset relation families used for matching (instance links folded into hypernymy)
UP = ("hypernym", "instance_hypernym")
DOWN = ("hyponym", "instance_hyponym")
PART_OF = ("holo_part", "holo_member", "holo_substance")     # X holo_part Y: Y is a whole X is part of
HAS_PART = ("mero_part", "mero_member", "mero_substance")
SIMILAR = ("similar", "also")
POS_ORDER = ("n", "v", "a", "s", "r")

# WordNet morphy detachment rules (Princeton morphy.c)
_RULES = {
    "n": [("s", ""), ("ses", "s"), ("xes", "x"), ("zes", "z"), ("ches", "ch"), ("shes", "sh"), ("men", "man"),
          ("ies", "y")],
    "v": [("s", ""), ("ies", "y"), ("es", "e"), ("es", ""), ("ed", "e"), ("ed", ""), ("ing", "e"), ("ing", "")],
    "a": [("er", ""), ("est", ""), ("er", "e"), ("est", "e")],
}


@dataclass
class Synset:
    sid: str
    pos: str
    gloss: str
    lemmas: list[str] = field(default_factory=list)       # lower-cased written forms, member order
    rels: dict[str, list[str]] = field(default_factory=dict)


class Lexicon:
    def __init__(self):
        self.synsets: dict[str, Synset] = {}
        self.entries: dict[str, list[tuple[str, str, str]]] = defaultdict(list)   # lemma -> [(pos, sid, sense_id)] in sense order
        self.forms: dict[str, set[tuple[str, str]]] = defaultdict(set)            # irregular form -> {(lemma, pos)}
        self.sense_of: dict[str, tuple[str, str]] = {}                             # sense_id -> (lemma, sid)
        self.sense_rels: dict[str, list[tuple[str, str]]] = defaultdict(list)     # sense_id -> [(relType, target sense)]
        self.upper: set[str] = set()                                               # lemmas written in capitals (CPU, 3D)
        self.case_rank: dict[str, int] = {}                                         # sense_id -> 0 lower, 1 Title, 2 other
        self.source = dict(SOURCE)

    # ------------------------------------------------------------------------------------------------ load
    @classmethod
    def load(cls, xml: Path = XML, cache: Path = CACHE) -> "Lexicon":
        if cache.exists() and cache.stat().st_mtime >= xml.stat().st_mtime:
            with cache.open("rb") as f:
                return pickle.load(f)
        lex = cls.parse(xml)
        with cache.open("wb") as f:
            pickle.dump(lex, f, protocol=pickle.HIGHEST_PROTOCOL)
        return lex

    @classmethod
    def parse(cls, xml: Path = XML) -> "Lexicon":
        lex = cls()
        entry_lemma: Optional[str] = None
        entry_pos: Optional[str] = None
        with gzip.open(xml, "rb") as f:
            for ev, el in ET.iterparse(f, events=("start", "end")):
                tag = el.tag
                if ev == "start":
                    if tag == "Lexicon":
                        lex.source["xml_version"] = el.get("version")
                        lex.source["xml_license"] = el.get("license")
                    continue
                if tag == "Lemma":
                    wf = el.get("writtenForm")
                    entry_case = 0 if wf == wf.lower() else (1 if wf[:1].isupper() and wf[1:] == wf[1:].lower() else 2)
                    entry_lemma = wf.lower().replace("_", " ")
                    if wf.isupper() and " " not in wf:
                        lex.upper.add(entry_lemma)
                    entry_pos = el.get("partOfSpeech")
                elif tag == "Form":
                    lex.forms[el.get("writtenForm").lower()].add((entry_lemma, entry_pos))
                elif tag == "Sense":
                    sense_id, sid = el.get("id"), el.get("synset")
                    lex.entries[entry_lemma].append((entry_pos, sid, sense_id))
                    lex.sense_of[sense_id] = (entry_lemma, sid)
                    lex.case_rank[sense_id] = entry_case
                    for r in el.findall("SenseRelation"):
                        lex.sense_rels[sense_id].append((r.get("relType"), r.get("target")))
                elif tag == "LexicalEntry":
                    el.clear()
                elif tag == "Synset":
                    d = el.find("Definition")
                    s = Synset(el.get("id"), el.get("partOfSpeech"), (d.text or "").strip() if d is not None else "")
                    for r in el.findall("SynsetRelation"):
                        s.rels.setdefault(r.get("relType"), []).append(r.get("target"))
                    lex.synsets[s.sid] = s
                    el.clear()
        # synset members in order: from the senses (entries) pointing at them
        for lemma, senses in lex.entries.items():
            for pos, sid, _ in senses:
                s = lex.synsets.get(sid)
                if s is not None and lemma not in s.lemmas:
                    s.lemmas.append(lemma)
        lex.entries = dict(lex.entries)
        lex.forms = dict(lex.forms)
        lex.sense_rels = dict(lex.sense_rels)
        return lex

    # ------------------------------------------------------------------------------------------------ lookup
    def has(self, lemma: str, pos: Optional[str] = None) -> bool:
        e = self.entries.get(lemma)
        return bool(e) and (pos is None or any(p == pos or (pos == "a" and p == "s") for p, _, _ in e))

    def synsets_of(self, lemma: str, pos: Optional[Iterable[str]] = None) -> list[str]:
        """Synset ids of a lemma in sense order (most frequent first), optionally restricted to parts of speech."""
        out = []
        ps = set(pos) if pos is not None else None
        if ps is not None and "a" in ps:
            ps.add("s")
        for p, sid, _ in self.ordered_entries(lemma):
            if (ps is None or p in ps) and sid not in out:
                out.append(sid)
        return out

    def ordered_entries(self, lemma: str) -> list[tuple[str, str, str]]:
        """A lemma's senses in a usable order. The XML lists entries by id, so parts of speech come out alphabetically
        (adjective before noun) and capitalised forms before lower case ("Turkey" before "turkey"); only the order
        within one entry is WordNet's frequency order. Sorted (stably) by part of speech, nouns first (tags name
        things), then lower case before Title case before other capitalisations."""
        es = self.entries.get(lemma, ())
        order = {p: i for i, p in enumerate(POS_ORDER)}
        return sorted(es, key=lambda e: (order.get(e[0], 9), self.case_rank.get(e[2], 0)))

    def morphy(self, form: str, pos: str) -> list[str]:
        """WordNet base forms of `form` for one part of speech (n, v, a, r): the form itself if it is a lemma, the
        irregular forms (exception lists), then the detachment rules; only forms that are lemmas of `pos`."""
        form = form.lower()
        out: list[str] = []

        def add(x):
            if x not in out and self.has(x, pos):
                out.append(x)
        add(form)
        for lemma, p in sorted(self.forms.get(form, ())):          # sorted: a set's order varies by process
            if p == pos or (pos == "a" and p == "s"):
                add(lemma)
        if pos in _RULES:
            for suf, rep in _RULES[pos]:
                if form.endswith(suf) and len(form) > len(suf):
                    add(form[: len(form) - len(suf)] + rep)
        # multi-word: morph the last word ("due dates" -> "due date")
        if " " in form and not out:
            head, _, last = form.rpartition(" ")
            for b in self.morphy(last, pos) if last != form else ():
                add(head + " " + b)
        return out

    def lemmatise(self, form: str, pos_order: Iterable[str] = ("n", "v", "a", "r")) -> Optional[tuple[str, str]]:
        """First (base form, pos) over parts of speech in order; nouns first (tags name things)."""
        for p in pos_order:
            b = self.morphy(form, p)
            if b:
                return b[0], p
        return None

    def base_forms(self, form: str) -> list[tuple[str, str]]:
        out = []
        for p in ("n", "v", "a", "r"):
            for b in self.morphy(form, p):
                if (b, p) not in out:
                    out.append((b, p))
        return out

    # ------------------------------------------------------------------------------------------------ relations
    def related(self, sid: str, kinds: Iterable[str]) -> list[str]:
        s = self.synsets.get(sid)
        if s is None:
            return []
        out = []
        for k in kinds:
            out += s.rels.get(k, [])
        return out

    def hypernym_closure(self, sid: str, max_depth: int = 99) -> dict[str, int]:
        """Every ancestor (hypernym or instance hypernym, transitively) with its shortest distance."""
        dist = {sid: 0}
        frontier = [sid]
        d = 0
        while frontier and d < max_depth:
            d += 1
            nxt = []
            for x in frontier:
                for y in self.related(x, UP):
                    if y not in dist:
                        dist[y] = d
                        nxt.append(y)
            frontier = nxt
        dist.pop(sid)
        return dist

    def derivations(self, lemma: str, sid: Optional[str] = None) -> list[tuple[str, str]]:
        """(lemma, synset) pairs linked to this lemma's senses by derivation, pertainym or participle."""
        out = []
        for p, s, sense_id in self.entries.get(lemma, ()):
            if sid is not None and s != sid:
                continue
            for rt, tgt in self.sense_rels.get(sense_id, ()):
                if rt in ("derivation", "pertainym", "participle") and tgt in self.sense_of:
                    x = self.sense_of[tgt]
                    if x not in out:
                        out.append(x)
        return out

    def stats(self) -> dict:
        n_rel = defaultdict(int)
        for s in self.synsets.values():
            for k, v in s.rels.items():
                n_rel[k] += len(v)
        n_srel = defaultdict(int)
        for v in self.sense_rels.values():
            for k, _ in v:
                n_srel[k] += 1
        return {"synsets": len(self.synsets), "lemmas": len(self.entries),
                "senses": sum(len(v) for v in self.entries.values()), "irregular_forms": len(self.forms),
                "multiword_lemmas": sum(1 for k in self.entries if " " in k),
                "synset_relations": dict(sorted(n_rel.items(), key=lambda kv: -kv[1])),
                "sense_relations": dict(sorted(n_srel.items(), key=lambda kv: -kv[1])), "source": self.source}
