"""O1: the menu-constrained extractor. Prompt v3's structure, but the attribute of a fact comes from a fixed ontology.

Per Add:

1. **Retrieve a menu.** The user messages are cut into short segments (sentences, long ones cut at clause
   boundaries, grouped up to ~160 characters; code dropped; at most 8 per message and 48 per Add); each segment is embedded as a query (QUERY_TASK) and looked up in
   TypeDB (`OntoDB.search`, the global two-stage HNSW lookup) for its top properties and classes. The per-segment
   lists are merged round-robin (every segment's best hit first, then every second-best, ...) and capped at
   MAX_PROPS properties and MAX_CLASSES classes. Properties already used by the known facts shown get their own
   tags inline (p31, p32, ...), so the model can reuse them even when this chunk did not retrieve them.
2. **Prompt.** CHUNK (as v3), then PROPERTIES and CLASSES as numbered menus (tag, label, short description), then
   KNOWN SUBJECTS / FACTS (subject, class, property, value, latest text; the O1b store's current memories), then
   the reminder. Per statement the model returns v3's fields plus `subject` (a short name), `subject_class` (a
   class tag or null) and `property` (a property tag or null). It still writes a free `key` ("thing|attribute"),
   which is the key when no property fits (a coverage gap) and a same-pass control.
3. **Validate.** Tags are checked against the menu shown (the JSON schema also restricts them to the menu's tags);
   an unknown tag becomes null and is recorded. Everything else is v3's validation, evidence and echo handling.

Keys (tam/onto/run.py): O1a = (normalised subject name, property id); O1b = (subject instance, property id); with
no property both keep the free key.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import numpy as np

from tam.onto.extract_common import (CLASSES_HEADER, KNOWN_HEADER, PROPS_HEADER, REMINDER,  # noqa: F401
                                     render_menu_lines)
from tam.typed import extract as v3
from tam.typed.extract import ASSISTANT_CAP, USER_CAP, ChunkMessage, Extraction
from tam.typed.resolve import Statement

PROMPT_VERSION = "o1v2"   # o1v1: runs/onto/pilot_v0 (first 10 Adds of conv-3, stopped)
MAX_PROPS = 30
MAX_CLASSES = 15
PER_SEGMENT_PROPS = 8
PER_SEGMENT_CLASSES = 4
SEGMENT_CHARS = 160
SEGMENTS_PER_MESSAGE = 8
MAX_SEGMENTS = 48
MAX_KNOWN = 60
_BEAM_MARKER = re.compile(r"\s*->->\s*\d+\s*,\s*\d+\s*$")
_CODE = re.compile(r"```.*?(```|$)", re.DOTALL)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_LABEL = re.compile(r"^(?:[A-Z][\w.'-]*)(?: [A-Z][\w.'-]*){0,3}: ")
_CLAUSE = re.compile(r"(?<=[,;])\s+|\s+(?=(?:and|but|so|because|while|which)\s)")
_NULLABLE = {"type": ["string", "null"]}



# ------------------------------------------------------------------------------------------------ segments
def _pieces(sentence: str, size: int) -> list[str]:
    """A long sentence cut at clause boundaries (", ", "; ", " and ", " but ", " so ") into pieces of about `size`
    characters, so one segment carries one or two facts rather than a whole run-on sentence."""
    if len(sentence) <= size:
        return [sentence]
    parts = [p for p in _CLAUSE.split(sentence) if p and p.strip()]
    out, cur = [], ""
    for p in parts:
        p = p.strip()
        if cur and len(cur) + 1 + len(p) > size:
            out.append(cur)
            cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        out.append(cur)
    return out


def segments(msgs: Sequence[ChunkMessage], per_message: int = SEGMENTS_PER_MESSAGE,
             size: int = SEGMENT_CHARS, max_total: int = MAX_SEGMENTS) -> list[tuple[int, str]]:
    """(message index, text) query segments from the user messages: speaker label and code dropped, sentences
    (long ones cut at clause boundaries) grouped up to `size` characters, at most `per_message` per message (more
    text per segment for a long message) and `max_total` per Add (the first ones of each message are kept)."""
    per_msg = []
    for i, m in enumerate(msgs):
        if m.role == "assistant":
            continue
        text = _LABEL.sub("", _BEAM_MARKER.sub("", m.content), count=1)   # the speaker label ("Craig Baker: ")
        text = _CODE.sub(" ", text)[:USER_CAP]
        sents = [p for s in _SENT.split(text) if len(s.strip()) >= 3 for p in _pieces(s.strip(), size)]
        if not sents:
            continue
        cap = max(size, sum(len(s) for s in sents) // per_message + 1)
        cur = ""
        segs = []
        for s in sents:
            if cur and len(cur) + 1 + len(s) > cap:
                segs.append(cur)
                cur = s
            else:
                cur = (cur + " " + s).strip()
        if cur:
            segs.append(cur)
        per_msg.append([(i, j, s[: cap + 200]) for j, s in enumerate(segs[:per_message]) if len(s) >= 15])
    out: list[tuple[int, int, str]] = []
    depth = 0
    while len(out) < max_total and any(depth < len(x) for x in per_msg):
        for x in per_msg:
            if depth < len(x) and len(out) < max_total:
                out.append(x[depth])
        depth += 1
    return [(i, s) for i, _, s in sorted(out)]


# ------------------------------------------------------------------------------------------------ menu
@dataclass
class Menu:
    """What one Add's prompt offers. props / classes are concept ids in menu order (tags p1.., c1..);
    known_props are extra property tags defined inline by the known-fact lines (p31..)."""
    props: list = field(default_factory=list)
    classes: list = field(default_factory=list)
    known_props: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)          # concept id -> best cosine over the segments
    n_segments: int = 0
    seconds: float = 0.0
    known_classes: list = field(default_factory=list)   # classes of known subjects, tagged inline (c16..)

    def prop_tags(self) -> dict[str, str]:
        tags = {f"p{i + 1}": cid for i, cid in enumerate(self.props)}
        for j, cid in enumerate(self.known_props):
            tags[f"p{len(self.props) + j + 1}"] = cid
        return tags

    def class_tags(self) -> dict[str, str]:
        tags = {f"c{i + 1}": cid for i, cid in enumerate(self.classes)}
        for j, cid in enumerate(self.known_classes):
            tags[f"c{len(self.classes) + j + 1}"] = cid
        return tags

    def tag_of(self, cid: str, kind: str = "property") -> Optional[str]:
        for t, c in (self.prop_tags() if kind == "property" else self.class_tags()).items():
            if c == cid:
                return t
        return None

    def rank(self, cid: str) -> Optional[int]:
        """1-based position in the retrieved menu (None: not retrieved, e.g. a known-fact property)."""
        if cid in self.props:
            return self.props.index(cid) + 1
        if cid in self.classes:
            return self.classes.index(cid) + 1
        return None

    def as_dict(self) -> dict:
        return {"props": self.props, "classes": self.classes, "known_props": self.known_props,
                "known_classes": self.known_classes,
                "scores": {k: round(v, 4) for k, v in self.scores.items()}, "n_segments": self.n_segments,
                "seconds": round(self.seconds, 3)}

    @classmethod
    def from_dict(cls, d: dict) -> "Menu":
        return cls(list(d.get("props") or []), list(d.get("classes") or []), list(d.get("known_props") or []),
                   dict(d.get("scores") or {}), int(d.get("n_segments") or 0), float(d.get("seconds") or 0.0),
                   list(d.get("known_classes") or []))


def fuse(per_segment: list[list[tuple[str, float]]], cap: int) -> tuple[list[str], dict[str, float]]:
    """Round-robin merge of ranked lists: every list's 1st hit (best score first), then every 2nd, ... to cap."""
    best: dict[str, float] = {}
    for hits in per_segment:
        for cid, s in hits:
            best[cid] = max(best.get(cid, -1.0), s)
    out: list[str] = []
    depth = max((len(h) for h in per_segment), default=0)
    for r in range(depth):
        layer = sorted((h[r] for h in per_segment if len(h) > r), key=lambda x: -x[1])
        for cid, _ in layer:
            if cid not in out:
                out.append(cid)
                if len(out) >= cap:
                    return out, {c: best[c] for c in out}
    return out, {c: best[c] for c in out}


class Retriever:
    """Menu retrieval. search(qvec, kind, k) is OntoDB.search (TypeDB, the production path) or LocalIndex.search
    (numpy brute force: tests and the HNSW recall check). embed_queries(texts) embeds with the query task."""

    def __init__(self, search: Callable, embed_queries: Callable, onto=None, max_props: int = MAX_PROPS,
                 max_classes: int = MAX_CLASSES, per_props: int = PER_SEGMENT_PROPS,
                 per_classes: int = PER_SEGMENT_CLASSES, workers: int = 8):
        self.workers = workers
        self.search = search
        self.embed_queries = embed_queries
        self.onto = onto
        self.max_props, self.max_classes = max_props, max_classes
        self.per_props, self.per_classes = per_props, per_classes

    def _hits(self, v, kind: str, k: int) -> list[tuple[str, float]]:
        """Top-k of a kind for one segment, each hit mapped to its equivalence group's canonical concept and
        generic properties dropped (over-fetched by 6 to keep k after that)."""
        if self.onto is None:
            return self.search(v, kind, k)
        out: dict[str, float] = {}
        for cid, s in self.search(v, kind, k + 6):
            c = self.onto.canonical(cid)
            if self.onto.menu_ok(c) and c not in out:
                out[c] = s
        return list(out.items())[:k]

    def menu(self, msgs: Sequence[ChunkMessage]) -> Menu:
        t0 = time.time()
        segs = segments(msgs)
        if not segs:
            return Menu(seconds=time.time() - t0)
        vecs = self.embed_queries([s for _, s in segs])
        jobs = [(v, "property", self.per_props) for v in vecs] + [(v, "class", self.per_classes) for v in vecs]
        if self.workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(self.workers) as ex:
                hits = list(ex.map(lambda j: self._hits(*j), jobs))
        else:
            hits = [self._hits(*j) for j in jobs]
        props, classes = hits[: len(vecs)], hits[len(vecs):]
        p, ps = fuse(props, self.max_props)
        c, cs = fuse(classes, self.max_classes)
        return Menu(p, c, [], {**ps, **cs}, len(segs), time.time() - t0)


class LocalIndex:
    """Brute-force cosine over the concept vectors (exact). Same interface as OntoDB.search."""

    def __init__(self, onto, vectors: dict[str, np.ndarray]):
        self.ids = {k: [i for i in onto.ids(k) if i in vectors] for k in ("class", "property")}
        self.ids["concept"] = self.ids["class"] + self.ids["property"]
        self.mat = {k: (np.stack([vectors[i] for i in ids]) if ids else np.zeros((0, 1)))
                    for k, ids in self.ids.items()}

    def search(self, qvec, kind: str = "concept", k: int = 10, threshold: float = -1.0, fetch: int = 0):
        m = self.mat[kind]
        if not len(m):
            return []
        s = m @ np.asarray(qvec, dtype=np.float32)
        top = np.argsort(-s)[:k]
        return [(self.ids[kind][j], float(s[j])) for j in top if s[j] >= threshold]


# ------------------------------------------------------------------------------------------------ prompt
SYSTEM = """You read one chunk of a chat between a user and an assistant and extract what a personal memory should keep about the user. Answer with JSON only.

Make one statement for each fact, preference or event that the USER states about themself, the people they know, or their projects and things. Only the user's own words count: never take a fact, name, number or suggestion from an Assistant message, even if the user then says "sounds good". A question or request is not a fact: never write "the user asks/wants to know/needs help/is looking for recommendations"; write only a fact the question reveals ("How do I speed up my Flask 2.3 app?" -> the user's app uses Flask 2.3). KNOWN FACTS lists what earlier chunks said; it is only there so you reuse the same subject names and properties. Never output a statement because it is in KNOWN FACTS; output it only if a CHUNK message says it. At most 10 statements: keep what the user could later ask about (names, places, dates, numbers, counts, scores, versions, deadlines, choices, plans, and changes to any of these).

Every statement is "subject - property - value": the subject is the thing the value belongs to, the property is the attribute, chosen from the PROPERTIES menu.

Fields:
- kind: fact (a state that holds over time, including plans, deadlines and counts), preference (likes, dislikes, wants), event (a one-off thing that happened), retraction (the user asks to forget or not keep something).
- text: one self-contained sentence in the third person ("The user ..."), naming the specific thing and keeping exact names, numbers and dates.
- subject: a short name for the thing the value belongs to: a project or a part of it, a person, a place, a pet, an organisation, a piece of software ("budget app", "dashboard API", "sprint 1", "contact form", "Rachel"); "user" only for the person themself (home city, job, hobbies, allergies). Use the same name as a KNOWN FACT's subject when it is the same thing; never put the value in the subject.
- subject_class: the CLASSES tag (c1, c2, ...) of the kind of thing the subject is; for a KNOWN FACT's subject, the tag shown in its brackets; null for "user" or if no class fits.
- property: the PROPERTIES tag (p1, p2, ...) whose label and description name the attribute the value fills, so that "the <property> of <subject> is <value>" says what the user said. Choose by meaning, not by shared words: the description must fit both this kind of subject and this kind of value. Reuse the property of a KNOWN FACT about the same attribute, also when the value changed or contradicts it. Two different attributes of one subject (a response time and a query time; a start date and a deadline) never get the same property. null when no listed property fits closely, which is common for project-specific details (settings, sizes, goals, issues); a wrong property is worse than null.
- key: "thing|attribute" in snake_case, naming the same subject and attribute in your own words ("dashboard_api|response_time_ms", "sprint_1|deadline", "user|home_city"); the attribute names the slot, never the value. Always given, also when a property is chosen.
- value: the shortest value: "Munich", "250", "165", "2024-04-05" (dates as YYYY-MM-DD). A known fact gets a new value only when the user says it changed or gives a different value for the same thing (now, updated, moved, new, instead, no longer); the same value in other words, or with more detail, keeps the known value.
- card: "one" if the slot holds one value at a time (home city, employer, a deadline, a count, a score, a status, the version in use, the preferred X); "many" if it holds several at once (hobbies, allergies, pets, tools used, places visited).
- neg: true when a many-valued item does not or no longer hold ("no longer plays tennis").
- tense: current (true as of the message), past (was true and has ended: "used to", "before I moved", "previously"), ever (a claim about the whole past: "I have never ...", "I have always ..."). For "I have never done X", use the subject and property a statement that the user did X would use, with value "never".
- time: null unless the text says when the fact became true (or the event happened) or stopped being true. A date that is itself the value (a deadline, a due date, the day something is scheduled for) goes in value, and time stays null. Otherwise expr = the exact time phrase, start/end = the resolved date (YYYY, YYYY-MM or YYYY-MM-DD) from the message date in parentheses; prec = its precision. Only for a real time phrase ("in 2019", "last week", "on March 3", "since January"); for now, currently, recently, just, today, time is null (the message date is used). Never guess a date.
- correction: true only when the user says an earlier statement was wrong, a mistake rather than a change ("sorry, I meant 40, not 30", "I never actually moved").
- targets: for a retraction, the KNOWN FACTS to forget, written "subject | property label" ("subject | *" forgets everything about a subject); for a correction of a many-valued fact, the wrong "subject | property label = value"; otherwise [].
- ev: the [index] numbers of the USER messages that state it.
- subjects: names of the people, places, organisations or things it is about; [] if none.
- updates: true only when the user says this value changed or replaces a KNOWN FACT with the same subject and property (now, moved, updated, new, instead, no longer, increased to, switched to, started); otherwise false (a first mention, a restatement, more detail on the same value, a correction of a mistake, or a different thing)."""


def render_menu(menu: Menu, short: Callable[[str], str]) -> list[str]:
    return render_menu_lines(menu.props, menu.classes, short)


def render_chunk(msgs: Sequence[ChunkMessage], menu: Menu, known_lines: list[str], user_name: Optional[str],
                 short: Callable[[str], str]) -> str:
    lines = [f"USER NAME: {user_name or 'unknown'}", "CHUNK:"]
    for i, m in enumerate(msgs):
        text = _BEAM_MARKER.sub("", m.content)
        cap = ASSISTANT_CAP if m.role == "assistant" else USER_CAP
        if len(text) > cap:
            text = text[:cap].rstrip() + " ...[cut]"
        lines.append(f"[{i}] ({m.date}) {text}")
    lines += [""] + render_menu(menu, short)
    lines += ["", KNOWN_HEADER]
    lines += known_lines or ["(none yet)"]
    lines += ["", REMINDER]
    return "\n".join(lines)


def schema_for(menu: Optional[Menu] = None) -> dict:
    """v3's schema plus subject / subject_class / property; with a menu, the tags are enums of that menu."""
    ptags = list(menu.prop_tags()) if menu else []
    ctags = list(menu.class_tags()) if menu else []
    tag = (lambda tags: {"anyOf": [{"type": "null"}, {"type": "string", "enum": tags}]} if tags
           else {"type": "null"})
    item = json.loads(json.dumps(v3.SCHEMA["properties"]["statements"]["items"]))
    item["properties"]["updates"] = {"type": "boolean"}
    item["properties"]["subject"] = {"type": "string"}
    item["properties"]["subject_class"] = tag(ctags) if menu else _NULLABLE
    item["properties"]["property"] = tag(ptags) if menu else _NULLABLE
    item["required"] = item["required"] + ["subject", "subject_class", "property"]
    return {"type": "object", "properties": {"statements": {"type": "array", "items": item}},
            "required": ["statements"]}


# ------------------------------------------------------------------------------------------------ validation
@dataclass
class O1Fields:
    subject: str
    subject_class: Optional[str]          # concept id (validated) or None
    property: Optional[str]               # concept id (validated) or None
    class_tag: Optional[str] = None       # the tag the model wrote
    prop_tag: Optional[str] = None
    flag: bool = False                    # the model's `updates` (boolean in O1)


def _tag(x) -> Optional[str]:
    if x is None:
        return None
    x = str(x).strip().lower()
    return x if x and x not in ("null", "none", "n/a") else None


def validate(doc, n_msgs: int, menu: Menu) -> tuple[list[Statement], list[str]]:
    """Model JSON -> Statements, each carrying `.o1` (O1Fields). v3's validation per row; tags checked against
    the menu shown (an unknown tag becomes null and is recorded)."""
    rows = doc.get("statements") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        return [], ["no statements list"]
    ptags, ctags = menu.prop_tags(), menu.class_tags()
    out, issues = [], []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            issues.append(f"{i}: not an object")
            continue
        r = dict(r)
        flag = r.get("updates") is True or (isinstance(r.get("updates"), str) and r["updates"].lower() == "true")
        r["updates"] = None
        st, iss = v3.validate({"statements": [r]}, n_msgs)
        issues += [f"{i}: " + x.split(": ", 1)[-1] for x in iss]
        if not st:
            continue
        s = st[0]
        pt, ct = _tag(r.get("property")), _tag(r.get("subject_class"))
        pid = ptags.get(pt) if pt else None
        cid = ctags.get(ct) if ct else None
        if pt and pid is None:
            issues.append(f"{i}: property tag {pt!r} not in the menu, null")
        if ct and cid is None:
            issues.append(f"{i}: class tag {ct!r} not in the menu, null")
        subj = str(r.get("subject") or "").strip()
        if not subj:
            subj = s.key.split("|", 1)[0] if "|" in s.key else "user"
            issues.append(f"{i}: empty subject, from key ({subj!r})")
        s.o1 = O1Fields(subj, cid, pid, ct, pt, flag)
        out.append(s)
    return out, issues


def postprocess(reply, msgs: Sequence[ChunkMessage], menu: Menu) -> tuple[list[Statement], list[str]]:
    """Reply -> statements with `.o1`: parse (salvaging a cut reply), validate against the menu, evidence
    fallback, user-only attribution (B0). Keys and the echo guard are per variant (tam/onto/run.py)."""
    pre: list[str] = []
    doc = reply
    if isinstance(reply, str):
        doc, pre = v3.parse_reply(reply)
    stmts, issues = validate(doc, len(msgs), menu)
    issues = pre + issues
    issues += v3.fallback_evidence(stmts, list(msgs))
    issues += v3.attribute(stmts, list(msgs))
    return stmts, issues


def copy_statement(s: Statement, **kw) -> Statement:
    c = replace(s, **kw)
    c.o1 = getattr(s, "o1", None)
    return c


# ------------------------------------------------------------------------------------------------ examples
# Three synthetic worked examples (the v3 ones, re-keyed), with menus of real concepts: the examples carry their
# menus as text, so the prompt does not change when the menu code does. Built by tam/onto/examples.py.
from tam.onto.examples import EXAMPLES  # noqa: E402


def build_messages(chunk_text: str) -> list[dict]:
    out = [{"role": "system", "content": SYSTEM}]
    for ex_in, ex_out in EXAMPLES:
        out.append({"role": "user", "content": ex_in})
        out.append({"role": "assistant", "content": json.dumps(ex_out, ensure_ascii=False, sort_keys=True)})
    out.append({"role": "user", "content": chunk_text})
    return out


class OntoExtractor:
    def __init__(self, chat=None, max_tokens: int = 3000):
        if chat is None:
            from tam.models import ChatModel
            chat = ChatModel()
        self.chat = chat
        self.max_tokens = max_tokens

    def prompt(self, msgs, menu: Menu, known_lines: list[str], user_name: Optional[str], short) -> str:
        return render_chunk(msgs, menu, known_lines, user_name, short)

    def extract(self, msgs: Sequence[ChunkMessage], menu: Menu, known_lines: list[str], user_name: Optional[str],
                short: Callable[[str], str]) -> Extraction:
        prompt = render_chunk(msgs, menu, known_lines, user_name, short)
        t0 = time.time()
        res = self.chat.chat(build_messages(prompt), temperature=0.0, max_tokens=self.max_tokens,
                             json_schema=schema_for(menu), schema_name="statements")
        stmts, issues = postprocess(res.text, msgs, menu)
        return Extraction(stmts, issues, res.text, res.prompt_tokens, res.completion_tokens, time.time() - t0)
