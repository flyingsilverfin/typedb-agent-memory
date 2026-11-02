"""E1 subject registry in TypeDB (schema/registry.tql): the user's people, projects, components, places,
organisations, things and event series, with aliases, a class, part-of nesting and a name embedding.

Every query is a pre-registered template below, with `given` parameters (no text is spliced into TypeQL). Look-ups
are per user: the memory_space is bound by user_key, then its subjects, then the name embeddings, so the vector
search scores exactly that user's vectors (per-user bound cosine, server/README.md), never an HNSW search across
users.

Resolution of a subject the extractor names (`Registry.resolve`):

1. a menu id ("S3") -> that subject;
2. the user themself ("user", "I", "me", the user's name) -> the user's own subject;
3. an exact alias: the name normalised (`norm_name`: lower case, articles and possessives dropped, number words and
   ordinals as digits, "first sprint" = "sprint 1", plurals singular) equals an alias of one of the user's subjects;
4. a near name: the per-user cosine of the name embeddings >= NAME_TAU, **and the same numbers** ("sprint 1" never
   matches "sprint 2" or "sprint"), and compatible classes -> that subject, and the name becomes an alias;
5. else a new subject (the model's class; its parent resolved the same way, created if needed).

Writes go through one lock (repro/I9: concurrent first inserts of equal strings > 16 bytes, and equal vectors on
this build, conflict), and a conflicting commit is retried.
"""
from __future__ import annotations

import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from tam.norm.values import numbered_mentions
from tam.tags.derive import lemma
from tam.typedb import TypeDB, TypeDBError, vector_given

CLASSES = ("person", "project", "component", "place", "organisation", "thing", "event_series")
NAME_TAU = 0.90          # name-to-name cosine for "the same subject" (with equal numbers); docs/E1.md
MENU_SIZE = 15
WRITE_LOCK = threading.Lock()


def sv(v: str) -> dict:
    return {"kind": "value", "valueType": "string", "value": v}


def iv(v: int) -> dict:
    return {"kind": "value", "valueType": "integer", "value": int(v)}


def dv(v: float) -> dict:
    return {"kind": "value", "valueType": "double", "value": float(v)}


def tv(iso: str) -> dict:
    return {"kind": "value", "valueType": "datetime", "value": iso}


# ------------------------------------------------------------------------------------------------ templates
Q_SPACE = 'given $u: string; match $sp isa memory_space, has user_key == $u; select $sp;'
T_SPACE = 'given $u: string; insert $sp isa memory_space, has user_key == $u;'
T_SUBJECT = ('given $u: string, $id: string, $name: string, $cls: string, $e: vector(1024, "float32"), '
             '$pos: integer; '
             'match $sp isa memory_space, has user_key == $u; '
             'insert $s isa subject, has subject_id == $id, has name == $name, has subject_class == $cls, '
             'has name_embedding == $e, has last_used == $pos; '
             '$o isa ownership, links (owner: $sp, owned: $s);')
T_ALIAS = ('given $id: string, $a: string; match $s isa subject, has subject_id == $id; '
           'insert $s has subject_alias == $a;')
T_PART = ('given $p: string, $w: string; '
          'match $a isa subject, has subject_id == $p; $b isa subject, has subject_id == $w; '
          'insert $r isa part_of, links (part: $a, whole: $b);')
T_TOUCH = ('given $id: string, $pos: integer; match $s isa subject, has subject_id == $id, has last_used $old; '
           'delete has $old of $s; insert $s has last_used == $pos;')
Q_ALIAS = ('given $u: string, $a: string; '
           'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $s); '
           '$s isa subject, has subject_alias == $a, has subject_id $id; select $id;')
# per-user bound cosine: the second match receives $e already bound to this user's subjects (exact, no HNSW)
Q_NEAREST = ('given $u: string, $q: vector(1024, "float32"), $qi: integer; '
             'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $s); '
             '$s isa subject, has name_embedding $e, has subject_id $id; '
             'match let $e, $sim in cosine_similarity_search(name_embedding, $q, -1.0); '
             'select $qi, $id, $sim;')
Q_PARTS = ('given $id: string; match $s isa subject, has subject_id == $id; let $p in subject_parts($s); '
           '$p has subject_id $pid; select $pid;')
Q_WHOLES = ('given $id: string; match $s isa subject, has subject_id == $id; let $w in subject_wholes($s); '
            '$w has subject_id $wid; select $wid;')
Q_SUBJECTS = ('given $u: string; '
              'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $s); '
              '$s isa subject, has subject_id $id, has name $n, has subject_class $c, has last_used $lu; '
              'select $id, $n, $c, $lu;')
Q_ALIASES = ('given $u: string; '
             'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $s); '
             '$s isa subject, has subject_id $id, has subject_alias $a; select $id, $a;')
Q_SCOPE_MEMORIES = ('given $id: string; match $s isa subject, has subject_id == $id; let $m in subject_memories($s); '
                    '$m has memory_id $mid; select $mid;')
Q_PARENTS = ('given $u: string; '
             'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $s); '
             '$s isa subject, has subject_id $id; $r isa part_of, links (part: $s, whole: $w); '
             '$w has subject_id $wid; select $id, $wid;')

TEMPLATES = {k: v for k, v in globals().items() if k.startswith(("Q_", "T_")) and isinstance(v, str)}


# ------------------------------------------------------------------------------------------------ names
_ART = re.compile(r"^(?:the|a|an|my|our|his|her|their|user's|the user's)\s+", re.I)
_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
        "ninth": 9, "tenth": 10, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6, "7th": 7, "8th": 8,
        "9th": 9, "10th": 10}
SELF_NAMES = {"user", "the user", "i", "me", "myself", "self", "the user themself", "user themself"}


def norm_name(name: str, user_names=()) -> str:
    """'The First Sprint' -> 'sprint 1'; 'Sprint #2' -> 'sprint 2'; 'Craig's budget trackers' -> 'budget tracker'."""
    s = (name or "").strip().lower()
    for un in user_names:
        if un:
            s = re.sub(r"^" + re.escape(un.lower()) + r"(?:'s)?\s+", "", s)
            s = re.sub(r"^" + re.escape(un.lower().split()[0]) + r"'s\s+", "", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[\"“”'`(),:;!?]+", " ", s.replace("'s ", " "))
    s = re.sub(r"\s+", " ", s).strip()
    while True:
        t = _ART.sub("", s)
        if t == s:
            break
        s = t
    toks = s.split()
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in _ORD and i + 1 < len(toks):          # "first sprint" -> "sprint 1"
            out.append(toks[i + 1])
            out.append(str(_ORD[t]))
            i += 2
            continue
        if t in _NUMWORDS and out:                   # "sprint one" -> "sprint 1"
            out.append(str(_NUMWORDS[t]))
        elif t.startswith("#") and t[1:].isdigit():
            out.append(t[1:])
        else:
            out.append(t)
        i += 1
    out = [lemma(t) if re.fullmatch(r"[a-z][a-z\-]+", t) else t for t in out]
    return " ".join(out).strip()


def display_name(raw: str) -> str:
    """The name shown in menus: the model's words without a leading article or possessive."""
    s = re.sub(r"^(?:the|a|an|my|our|user's|the user's)\s+", "", (raw or "").strip(), flags=re.I)
    return s or (raw or "").strip()


def embed_text(name: str, user_names=()) -> str:
    """What a subject's name embedding is computed from: the normalised name ("the first sprint" -> "sprint 1")."""
    return norm_name(name, user_names) or (name or "").strip().lower()


def name_numbers(name: str) -> frozenset:
    return frozenset(re.findall(r"\d+(?:\.\d+)*", name or ""))


def classes_compatible(a: str, b: str) -> bool:
    if a == b or "thing" in (a, b):
        return True
    return {a, b} in ({"project", "component"}, {"event_series", "thing"})


# ------------------------------------------------------------------------------------------------ registry
@dataclass
class Subject:
    sid: str
    name: str
    cls: str
    aliases: set = field(default_factory=set)
    parent: Optional[str] = None
    last_used: int = 0
    attributes: list = field(default_factory=list)      # slot attributes used so far (most recent last)

    def line(self, local: str, parent_local: Optional[str], parent_name: Optional[str],
             known: Optional[list] = None) -> str:
        """A menu line; `known` = ["attribute = latest value", ...] (MemStore.known), else the recent attributes."""
        cls = self.cls.replace("_", " ")
        part = f"; part of {parent_local or parent_name}" if (parent_local or parent_name) else ""
        if known is not None:
            return f"{local} = {self.name} ({cls}{part})" + (f"; known: {'; '.join(known)}" if known else "")
        atts = ", ".join(list(dict.fromkeys(reversed(self.attributes)))[:6])
        return f"{local} = {self.name} ({cls}{part})" + (f"; attributes: {atts}" if atts else "")


class Registry:
    def __init__(self, db: TypeDB, database: str, embedder, name_tau: float = NAME_TAU, use_vectors: bool = True):
        self.db = db
        self.database = database
        self.emb = embedder
        self.name_tau = name_tau
        self.use_vectors = use_vectors
        self.subjects: dict[str, dict[str, Subject]] = {}   # user_key -> sid -> Subject (mirror of TypeDB)
        self.counter: dict[str, int] = {}
        self.log: dict[str, list] = {}
        self.rejects: list = []

    # -------------------------------------------------------------------------------------------- writes
    def _write(self, queries: list[tuple[str, list]], what: str, user_key: str) -> bool:
        """One write transaction (several templates), serialised; STC2 retried. False when the schema rejects it."""
        for attempt in range(10):
            with WRITE_LOCK:
                try:
                    with self.db.transaction(self.database, "write") as tx:
                        for q, rows in queries:
                            if rows:
                                tx.query(q, given_rows=rows)
                        tx.commit()
                    return True
                except TypeDBError as e:
                    if e.has("STC2") and attempt < 9:   # another process's commit (repro/I9): retry, with jitter
                        time.sleep(0.2 * (attempt + 1) + random.random() * 0.3)
                        continue
                    self.rejects.append({"user": user_key, "what": what, "code": e.code, "codes": e.codes[:4],
                                         "message": e.message[:300]})
                    return False
        return False

    def _read(self, q: str, rows: list) -> list[dict]:
        return self.db.query(self.database, q, given_rows=rows).rows

    def ensure_space(self, user_key: str) -> None:
        if not self._read(Q_SPACE, [{"u": sv(user_key)}]):
            self._write([(T_SPACE, [{"u": sv(user_key)}])], "space", user_key)

    # -------------------------------------------------------------------------------------------- loading
    def load(self, user_key: str) -> dict[str, Subject]:
        """The user's subjects from TypeDB (the mirror is rebuilt from the database)."""
        subs: dict[str, Subject] = {}
        for r in self._read(Q_SUBJECTS, [{"u": sv(user_key)}]):
            subs[r["id"]] = Subject(r["id"], r["n"], r["c"], last_used=int(r["lu"]))
        for r in self._read(Q_ALIASES, [{"u": sv(user_key)}]):
            if r["id"] in subs:
                subs[r["id"]].aliases.add(r["a"])
        for r in self._read(Q_PARENTS, [{"u": sv(user_key)}]):
            if r["id"] in subs:
                subs[r["id"]].parent = r["wid"]
        self.subjects[user_key] = subs
        self.counter[user_key] = max([int(s.rsplit(":s", 1)[1]) for s in subs] + [0])
        return subs

    def user_subject(self, user_key: str, udir: str, user_name: Optional[str]) -> Subject:
        subs = self.subjects.setdefault(user_key, {})
        sid = f"{udir}:s0000"
        if sid in subs:
            return subs[sid]
        aliases = {"user"} | ({norm_name(user_name), norm_name(user_name.split()[0])} if user_name else set())
        self._create(user_key, sid, "the user" + (f" ({user_name})" if user_name else ""), "person", aliases, None, 0)
        return subs[sid]

    # -------------------------------------------------------------------------------------------- creating
    def _create(self, user_key: str, sid: str, name: str, cls: str, aliases: set, parent: Optional[str],
                pos: int) -> Optional[Subject]:
        vec = self.emb.embed([embed_text(name)])[0]
        qs = [(T_SUBJECT, [{"u": sv(user_key), "id": sv(sid), "name": sv(name), "cls": sv(cls),
                            "e": vector_given(vec), "pos": iv(pos)}]),
              (T_ALIAS, [{"id": sv(sid), "a": sv(a)} for a in sorted(aliases) if a])]
        if parent:
            qs.append((T_PART, [{"p": sv(sid), "w": sv(parent)}]))
        if not self._write(qs, f"subject {name!r} ({cls})", user_key):
            return None
        s = Subject(sid, name, cls, set(aliases), parent, pos)
        self.subjects.setdefault(user_key, {})[sid] = s
        return s

    def new_id(self, user_key: str, udir: str) -> str:
        self.counter[user_key] = self.counter.get(user_key, 0) + 1
        return f"{udir}:s{self.counter[user_key]:04d}"

    def add_alias(self, user_key: str, s: Subject, alias: str) -> None:
        if alias and alias not in s.aliases:
            if self._write([(T_ALIAS, [{"id": sv(s.sid), "a": sv(alias)}])], f"alias {alias!r}", user_key):
                s.aliases.add(alias)

    def set_parent(self, user_key: str, s: Subject, parent: Subject) -> bool:
        if s.parent or s.sid == parent.sid or s.sid in self.wholes(parent.sid) + [parent.sid]:
            return False
        if parent.sid in self.parts(s.sid):          # no cycles
            return False
        if self._write([(T_PART, [{"p": sv(s.sid), "w": sv(parent.sid)}])], "part_of", user_key):
            s.parent = parent.sid
            return True
        return False

    def touch(self, user_key: str, s: Subject, pos: int) -> None:
        if pos > s.last_used:
            if self._write([(T_TOUCH, [{"id": sv(s.sid), "pos": iv(pos)}])], "touch", user_key):
                s.last_used = pos

    # -------------------------------------------------------------------------------------------- look-ups
    def by_alias(self, user_key: str, alias: str) -> Optional[Subject]:
        rows = self._read(Q_ALIAS, [{"u": sv(user_key), "a": sv(alias)}])
        subs = self.subjects.get(user_key, {})
        for r in rows:
            if r["id"] in subs:
                return subs[r["id"]]
        return None

    def nearest(self, user_key: str, vecs: list) -> list[dict[str, float]]:
        """Per query vector: subject id -> cosine of its name embedding (all of this user's subjects)."""
        out: list[dict[str, float]] = [dict() for _ in vecs]
        if len(vecs) == 0 or not self.subjects.get(user_key):
            return out
        rows = self._read(Q_NEAREST, [{"u": sv(user_key), "q": vector_given(v), "qi": iv(i)}
                                      for i, v in enumerate(vecs)])
        for r in rows:
            out[int(r["qi"])][r["id"]] = float(r["sim"])
        return out

    def parts(self, sid: str) -> list[str]:
        return [r["pid"] for r in self._read(Q_PARTS, [{"id": sv(sid)}])]

    def wholes(self, sid: str) -> list[str]:
        return [r["wid"] for r in self._read(Q_WHOLES, [{"id": sv(sid)}])]

    def scope_memories(self, sid: str) -> list[str]:
        """Memory ids about the subject or any of its parts (schema function subject_memories; D1's forget scope)."""
        return sorted({r["mid"] for r in self._read(Q_SCOPE_MEMORIES, [{"id": sv(sid)}])})

    # -------------------------------------------------------------------------------------------- the menu
    def menu(self, user_key: str, user_sid: str, chunk_text: str, query_vecs: list, size: int = MENU_SIZE
             ) -> list[Subject]:
        """At most `size` of the user's subjects for this chunk: the user, subjects named in the chunk (an alias as
        a phrase of the normalised text), the nearest names to the chunk's user messages (per-user cosine in
        TypeDB), the parts and wholes of those (closure functions), then the most recently used."""
        subs = self.subjects.get(user_key, {})
        chosen: list[str] = [user_sid]
        text = " " + norm_name(chunk_text) + " "
        named = []
        for s in subs.values():
            if s.sid == user_sid:
                continue
            hits = [a for a in s.aliases if len(a) >= 3 and (" " + a + " ") in text]
            if hits:
                named.append((-max(len(a) for a in hits), -s.last_used, s.sid))
        for _, _, sid in sorted(named):
            if sid not in chosen:
                chosen.append(sid)
        near: dict[str, float] = {}
        if self.use_vectors and len(subs) > 1:
            for d in self.nearest(user_key, query_vecs):
                for sid, sim in d.items():
                    near[sid] = max(near.get(sid, -1.0), sim)
        ranked = [sid for sid, _ in sorted(near.items(), key=lambda x: -x[1]) if sid != user_sid]
        for sid in ranked[:max(0, (size - len(chosen)) // 2 + 2)]:
            if sid not in chosen and len(chosen) < size:
                chosen.append(sid)
        for sid in list(chosen[1:]):
            s = subs.get(sid)
            if s and s.parent and s.parent not in chosen and len(chosen) < size:
                chosen.append(s.parent)
        for sid in list(chosen[1:6]):
            for p in self.parts(sid)[:4]:
                if p not in chosen and len(chosen) < size:
                    chosen.append(p)
        for sid in ranked:
            if len(chosen) >= size:
                break
            if sid not in chosen:
                chosen.append(sid)
        for s in sorted(subs.values(), key=lambda x: -x.last_used):
            if len(chosen) >= size:
                break
            if s.sid not in chosen:
                chosen.append(s.sid)
        return [subs[s] for s in chosen[:size] if s in subs]

    # -------------------------------------------------------------------------------------------- resolution
    def resolve_name(self, user_key: str, udir: str, name: str, cls: Optional[str], user_names=(),
                     user_sid: Optional[str] = None, parent: Optional[Subject] = None, pos: int = 0,
                     create: bool = True) -> tuple[Optional[Subject], str]:
        """A subject the extractor named -> (subject, how): self / alias / vector / new; (None, reason) if not."""
        raw = (name or "").strip()
        alias = norm_name(raw, user_names)
        if not alias:
            return None, "empty name"
        subs = self.subjects.setdefault(user_key, {})
        if alias in SELF_NAMES or raw.lower() in SELF_NAMES or any(
                alias in (norm_name(u), norm_name(u.split()[0])) for u in user_names if u):
            return subs.get(user_sid), "self"
        hit = self.by_alias(user_key, alias)
        if hit is not None:
            return hit, "alias"
        cls = cls if cls in CLASSES else "thing"
        if self.use_vectors and len(subs) > 1:
            vec = self.emb.embed([embed_text(raw, user_names)])[0]
            sims = self.nearest(user_key, [vec])[0]
            nums = name_numbers(alias)
            for sid, sim in sorted(sims.items(), key=lambda x: -x[1])[:5]:
                s = subs.get(sid)
                if s is None or sid == user_sid or sim < self.name_tau:
                    continue
                if name_numbers(norm_name(s.name, user_names)) != nums:
                    continue
                if not classes_compatible(s.cls, cls):
                    continue
                self.log.setdefault(user_key, []).append({"match": "vector", "name": raw, "subject": s.name,
                                                          "cosine": round(sim, 3)})
                self.add_alias(user_key, s, alias)
                return s, "vector"
        if not create:
            return None, "unknown"
        sid = self.new_id(user_key, udir)
        s = self._create(user_key, sid, display_name(raw)[:120], cls, {alias}, parent.sid if parent else None, pos)
        if s is None:
            return None, "rejected"
        return s, "new"

    def attach_number(self, user_key: str, udir: str, s: Subject, text: str, attribute: str, user_names=(),
                      pos: int = 0, value: str = "") -> tuple[Subject, str, Optional[str]]:
        """Numbers kept in names. When the statement text names exactly one numbered thing ("sprint 1") whose noun
        is the subject's name without the number ("sprint"), or a word of the attribute ("sprint deadline" on the
        project), the statement moves to the numbered subject ("sprint 1", part of the project) and the noun leaves
        the attribute; not when the numbered thing is the value itself ("current sprint" = "sprint 2"). Returns
        (subject, attribute, note)."""
        ments = numbered_mentions(text or "")
        if len(ments) != 1:
            return s, attribute, None
        noun, nums = next(iter(ments.items()))
        if len(nums) != 1:
            return s, attribute, None
        n = next(iter(nums))
        if n in numbered_mentions(value or "").get(noun, set()):
            return s, attribute, None            # the numbered thing is the value ("current sprint" = "sprint 2")
        sname = norm_name(s.name, user_names)
        if name_numbers(sname):
            return s, attribute, None
        words = attribute.split()
        target_parent = None
        if sname == noun or sname.endswith(" " + noun):
            target_parent = self.subjects[user_key].get(s.parent) if s.parent else None
            new_attr = attribute
        elif noun in words and str(n) not in words:
            target_parent = s
            new_attr = " ".join(w for w in words if w != noun).strip() or attribute
        else:
            return s, attribute, None
        base = sname if sname.endswith(noun) else noun
        name = f"{base} {n}"
        t, how = self.resolve_name(user_key, udir, name, "event_series" if noun in _SERIES else "thing", user_names,
                                   parent=target_parent, pos=pos)
        if t is None:
            return s, attribute, None
        if target_parent is not None and t.parent is None:
            self.set_parent(user_key, t, target_parent)
        return t, new_attr, f"number kept: {s.name!r}/{attribute!r} -> {t.name!r}/{new_attr!r} ({how})"


_SERIES = {"sprint", "phase", "stage", "week", "round", "iteration", "milestone", "session", "quarter", "season",
           "episode", "semester", "term", "lesson", "module", "chapter", "level"}
