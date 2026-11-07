"""RD1 Part A: MemoryAgentBench FactConsolidation with exact keys.

Parses the benchmark's numbered fact lists into (subject, relation, value, serial), builds the exact supersession
links (adjacent versions of one subject+relation key), injects wrong links at a chosen precision, renders the
retrieved facts three ways (raw with serials / timelines / resolved-only) and scores answers by entity match.

Pure functions only: no model call, no file access. The driver is scripts/rd1_a.py; the design is docs/RD1.md.
"""
from __future__ import annotations

import random
import re
import string
from collections import defaultdict
from dataclasses import dataclass

SEED = 20261107

# Sentence frames of the benchmark's facts (MQuAKE-style templates, typos of the source kept). Order matters only
# where two frames could match one sentence; none do in the two smallest single-hop contexts (checked by a test).
FRAMES: list[tuple[str, str]] = [
    ("{S} was born in the city of {V}.", "born_in"),
    ("The chairperson of {S} is {V}.", "chairperson"),
    ("{S} died in the city of {V}.", "died_in"),
    ("{S} plays the position of {V}.", "position"),
    ("{S} is located in the continent of {V}.", "continent"),
    ("The director of {S} is {V}.", "director"),
    ("{S} is married to {V}.", "spouse"),
    ("The headquarters of {S} is located in the city of {V}.", "hq"),
    ("The author of {S} is {V}.", "author"),
    ("The chief executive officer of {S} is {V}.", "ceo"),
    ("The univeristy where {S} was educated is {V}.", "educated"),
    ("{S} was founded by {V}.", "founded_by"),
    ("{S} is associated with the sport of {V}.", "sport"),
    ("The capital of {S} is {V}.", "capital"),
    ("{S} is a citizen of {V}.", "citizen"),
    ("{S} was performed by {V}.", "performer"),
    ("{S} was created by {V}.", "creator"),
    ("{S} was created in the country of {V}.", "country_origin"),
    ("{S} worked in the city of {V}.", "worked_in"),
    ("{S} is affiliated with the religion of {V}.", "religion"),
    ("The name of the current head of the {S} government is {V}.", "head_gov"),
    ("The name of the current head of state in {S} is {V}.", "head_state"),
    ("The origianl broadcaster of {S} is {V}.", "broadcaster"),
    ("The company that produced {S} is {V}.", "producer"),
    ("The type of music that {S} plays is {V}.", "music_type"),
    ("{S} is employed by {V}.", "employer"),
    ("{S} was founded in the city of {V}.", "founded_in"),
    ("{S} speaks the language of {V}.", "speaks"),
    ("{S} is famous for {V}.", "famous_for"),
    ("{S}'s child is {V}.", "child"),
    ("The Prime Minister of {S} is {V}.", "pm"),
    ("{S} works in the field of {V}.", "field"),
    ("The official language of {S} is {V}.", "language"),
    ("{S} was written in the language of {V}.", "written_lang"),
    ("{S} was developed by {V}.", "developer"),
    ("The original language of {S} is {V}.", "orig_lang"),
    ("The head coach of {S} is {V}.", "coach"),
    ("The President of {S} is {V}.", "president"),
    ("The Mayor of {S} is {V}.", "mayor"),
    ("The Governor of {S} is {V}.", "governor"),
]


def _compile(template: str) -> re.Pattern:
    pre, rest = template.split("{S}")
    mid, post = rest.split("{V}")
    return re.compile("^" + re.escape(pre) + "(.+?)" + re.escape(mid) + "(.+?)" + re.escape(post) + "$")


_PATTERNS = [(_compile(t), rel, t) for t, rel in FRAMES]
FRAME_OF = {rel: t for t, rel in FRAMES}
_FACT_LINE = re.compile(r"^(\d+)\. (.*)$")


@dataclass(frozen=True)
class Fact:
    serial: int
    text: str
    subject: str
    rel: str
    value: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.subject, self.rel)


def parse_facts(context: str) -> list[Fact]:
    """The benchmark's 'N. sentence' lines -> Facts. Raises on a sentence no frame matches."""
    out = []
    for line in context.split("\n"):
        m = _FACT_LINE.match(line)
        if not m:
            continue
        serial, text = int(m.group(1)), m.group(2)
        for pat, rel, _ in _PATTERNS:
            mm = pat.match(text)
            if mm:
                out.append(Fact(serial, text, mm.group(1), rel, mm.group(2)))
                break
        else:
            raise ValueError(f"no frame matches fact {serial}: {text[:80]!r}")
    return out


def chains(facts: list[Fact]) -> dict[tuple[str, str], list[Fact]]:
    """key -> versions sorted by serial (oldest first)."""
    d: dict[tuple[str, str], list[Fact]] = defaultdict(list)
    for f in facts:
        d[f.key].append(f)
    for v in d.values():
        v.sort(key=lambda f: f.serial)
    return dict(d)


def true_links(facts: list[Fact]) -> list[tuple[int, int]]:
    """(older serial, newer serial) for adjacent versions of one key: the exact supersession links."""
    out = []
    for v in chains(facts).values():
        out.extend((a.serial, b.serial) for a, b in zip(v, v[1:]))
    return sorted(out)


def wrong_link_candidates(facts: list[Fact], links: list[tuple[int, int]], seed_key: str) -> list[tuple[int, int]]:
    """A fixed, ordered list of wrong links (older, newer) between facts of DIFFERENT keys that share a relation:
    a newer fact wrongly taken to replace an older, still-current fact. Each older end is used once and is a
    current head (no true link leaves it); the newer end is drawn uniformly from the later facts of the same
    relation and another key. Levels of noise take prefixes of this list, so a lower precision contains the wrong
    links of every higher one."""
    rng = random.Random(f"{SEED}:rd1a:{seed_key}:wrong")
    by_serial = {f.serial: f for f in facts}
    has_successor = {a for a, _ in links}
    by_rel: dict[str, list[Fact]] = defaultdict(list)
    for f in facts:
        by_rel[f.rel].append(f)
    heads = sorted(f.serial for f in facts if f.serial not in has_successor)
    rng.shuffle(heads)
    out = []
    for s in heads:
        f = by_serial[s]
        later = [g for g in by_rel[f.rel] if g.serial > f.serial and g.key != f.key]
        if not later:
            continue
        g = later[rng.randrange(len(later))]
        out.append((f.serial, g.serial))
    return out


def wrong_count(n_true: int, precision: float) -> int:
    """Wrong links so that right / (right + wrong) = precision."""
    if precision >= 1.0:
        return 0
    return round(n_true * (1.0 / precision - 1.0))


class LinkGraph:
    """Supersession links over serials: older -> newer. Components are undirected; a head follows the newest
    successor until none is left."""

    def __init__(self, links: list[tuple[int, int]]):
        self.links = sorted(set(links))
        self.succ: dict[int, list[int]] = defaultdict(list)
        self.adj: dict[int, set[int]] = defaultdict(set)
        for a, b in self.links:
            self.succ[a].append(b)
            self.adj[a].add(b)
            self.adj[b].add(a)

    def head(self, s: int) -> int:
        seen = {s}
        while self.succ.get(s):
            s = max(self.succ[s])
            if s in seen:
                break
            seen.add(s)
        return s

    def component(self, s: int) -> list[int]:
        seen, todo = {s}, [s]
        while todo:
            cur = todo.pop()
            for n in self.adj.get(cur, ()):
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
        return sorted(seen)


# ------------------------------------------------------------------------------------------------ renderings
HEADER_A = "Each memory below starts with its serial number in brackets; a larger serial number means a newer fact."
HEADER_B = (HEADER_A + " Where several versions of one fact are listed together, they are shown oldest first and "
            "the newest is marked.")
HEADER_C = HEADER_A + " Only the newest known version of each fact is listed."
MAX_VERSIONS = 5


def line(f: Fact) -> str:
    return f"[#{f.serial}] {f.text}"


def render_a(retrieved: list[Fact]) -> list[str]:
    """(a) the retrieved facts as they came, with serials."""
    return [HEADER_A] + [line(f) for f in retrieved]


def render_b(retrieved: list[Fact], graph: LinkGraph, by_serial: dict[int, Fact]) -> list[str]:
    """(b) timelines: one line per link component holding a retrieved fact, every version shown oldest first, the
    newest marked; nothing hidden. A component of one fact is a plain line."""
    out, done = [HEADER_B], set()
    for f in retrieved:
        if f.serial in done:
            continue
        comp = graph.component(f.serial)
        done.update(comp)
        if len(comp) == 1:
            out.append(line(f))
            continue
        shown = comp[-MAX_VERSIONS:]
        parts = [line(by_serial[s]) for s in shown]
        parts[-1] += " (newest)"
        omitted = len(comp) - len(shown)
        pre = f"({omitted} older versions not shown) " if omitted else ""
        out.append("Versions of one fact, oldest first: " + pre + " -> ".join(parts))
    return out


def render_c(retrieved: list[Fact], graph: LinkGraph, by_serial: dict[int, Fact]) -> list[str]:
    """(c) resolved-only: each retrieved fact is replaced by the head of its supersession chain; a fact that a link
    supersedes is never shown."""
    out, done = [HEADER_C], set()
    for f in retrieved:
        h = graph.head(f.serial)
        if h in done:
            continue
        done.add(h)
        out.append(line(by_serial[h]))
    return out


def retrieved_facts(order: list[int], facts: list[Fact], k: int) -> list[Fact]:
    return [facts[i] for i in order[:k]]


# ------------------------------------------------------------------------------------------------ scoring
_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    """MemoryAgentBench's normalisation: lower case, no punctuation, no articles, single spaces."""
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains(answer: str, value: str) -> bool:
    """The value occurs in the answer as a whole token sequence after normalisation."""
    v = normalize_answer(value)
    if not v:
        return False
    return f" {v} " in f" {normalize_answer(answer)} "


def score_answer(answer: str, gold: list[str], other: list[str]) -> dict:
    """lenient: a gold value occurs. strict: lenient and no OTHER version's value occurs (a value that contains, or is
    contained in, a gold value is not counted as another value). An answer naming two versions is not a clear answer."""
    lenient = any(contains(answer, g) for g in gold)
    clash = False
    for o in other:
        no = normalize_answer(o)
        if not no or any(no in normalize_answer(g) or normalize_answer(g) in no for g in gold):
            continue
        if contains(answer, o):
            clash = True
    return {"lenient": lenient, "strict": lenient and not clash, "clash": clash}


# ------------------------------------------------------------------------------------------------ questions
def cloze(f: Fact) -> str:
    """The fact's sentence with the value blanked."""
    return FRAME_OF[f.rel].replace("{S}", f.subject).replace("{V}", "___")


def historical_question(f_new: Fact) -> str:
    return f'What was the value before the most recent update of this fact: "{cloze(f_new)}"?'


def _subj_norm(x: str) -> str:
    return normalize_answer(x.replace("'s", ""))


def map_question(question: str, gold: list[str], ch: dict[tuple[str, str], list[Fact]]):
    """The key a dataset question asks about: the keys whose newest value is a gold answer and whose subject occurs
    in the question (possessive 's ignored on both sides); the longest subject wins; ties or none -> None."""
    ng = {normalize_answer(g) for g in gold}
    nq = f" {_subj_norm(question)} "
    cands = []
    for k, v in ch.items():
        if normalize_answer(v[-1].value) in ng and f" {_subj_norm(k[0])} " in nq:
            cands.append((len(k[0]), k))
    if not cands:
        return None
    cands.sort(reverse=True)
    if len(cands) > 1 and cands[0][0] == cands[1][0]:
        return None
    return cands[0][1]
