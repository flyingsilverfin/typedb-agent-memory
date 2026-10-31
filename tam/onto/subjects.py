"""Subjects for O1 keys: the thing a value belongs to.

O1a keys a statement by (normalised subject name, ontology property). O1b keys it by (subject instance, ontology
property), where an instance is a per-user thing typed by an ontology class and known by every name it was given:
"the dashboard API", "dashboard api" and "Dashboard API endpoint" can be one instance.

Resolution of a new name, in order (first hit wins):

1. **user**: the user's own name, first name, "user", "I", "me" -> the instance "user" (class schema:Person).
2. **exact**: the normalised name (case, punctuation, leading articles and possessives) equals a known name.
3. **normalised**: the same after singularising each word and dropping spaces and hyphens ("front-end" =
   "frontend", "API endpoints" = "API endpoint"), under the same soft class gate as step 4.
4. **embedding**: cosine of the name embeddings (documents, cached) >= `threshold` with the most similar
   instance, if the two names carry the same numbers ("sprint 1" never joins "sprint 2"; "Python 3.11" never joins
   "Python 3.12") and the classes do not clash (a soft gate: only a person against a non-person blocks a join,
   because the model's class tag for one thing varies from Add to Add).
5. **new**: a new instance.

The threshold (default 0.90) and the number guard are documented in docs/STAGE3_ONTOLOGY.md with the pilot's
nearest-pair cosines; nothing here is specific to a dataset.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

USER_ID = "user"
USER_CLASS = "schema:Person"
PERSON = "schema:Person"
_SELF = {"user", "i", "me", "myself", "self", "the user", "user s", "users", "the users"}
_LEAD = {"the", "a", "an", "my", "his", "her", "their", "our", "your", "its", "this", "that", "these", "those"}
_NUM = re.compile(r"\d+(?:\.\d+)*")
DEFAULT_THRESHOLD = 0.90


def norm_name(name: str, user_names: Iterable[str] = ()) -> str:
    """'The Dashboard-API's' -> 'dashboard api'; the user's own name -> 'user'."""
    s = (name or "").replace("’", "'").lower()
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"[^a-z0-9.]+", " ", s)
    s = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", s)          # keep version dots ("3.11"), drop the rest
    toks = s.split()
    while toks and toks[0] in _LEAD:
        toks = toks[1:]
    s = " ".join(toks)
    names = {"user", "the user"}
    for n in user_names:
        if n:
            nn = " ".join(re.sub(r"[^a-z0-9]+", " ", n.lower()).split())
            names.add(nn)
            if nn.split():
                names.add(nn.split()[0])
    if not s or s in _SELF or s in names:
        return USER_ID
    for n in sorted(names, key=len, reverse=True):           # "Craig Baker's portfolio" -> "portfolio"
        if s.startswith(n + " "):
            rest = s[len(n) + 1:].split()
            while rest and rest[0] in _LEAD:
                rest = rest[1:]
            return " ".join(rest) if rest and " ".join(rest) not in _SELF else USER_ID
    return s


def _singular(t: str) -> str:
    if len(t) > 3 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss") and not t.endswith("us"):
        return t[:-1]
    return t


def loose_name(norm: str) -> str:
    """The normalised name with each word singular and no spaces: 'api endpoints' -> 'apiendpoint'."""
    return "".join(_singular(t) for t in norm.split())


def numbers(norm: str) -> frozenset:
    return frozenset(_NUM.findall(norm))


def subject_slot(norm: str) -> str:
    """The subject part of an O1a key (snake case)."""
    return re.sub(r"[^a-z0-9]+", "_", norm).strip("_") or USER_ID


@dataclass
class Subject:
    sid: str
    name: str                                     # the first surface name
    class_id: Optional[str] = None
    names: list = field(default_factory=list)     # every surface name seen
    norms: set = field(default_factory=set)
    looses: set = field(default_factory=set)
    first_add: int = 0
    n_mentions: int = 0

    def as_dict(self) -> dict:
        return {"sid": self.sid, "name": self.name, "class_id": self.class_id, "names": self.names,
                "first_add": self.first_add, "n_mentions": self.n_mentions}


class SubjectRegistry:
    """One user's subject instances (O1b). `embedder` is any object with embed(texts) -> unit vectors (the cached
    Embedder, or HashEmbedder in tests); without one, step 4 is skipped. `onto` supplies class compatibility."""

    def __init__(self, user_names: Iterable[str] = (), onto=None, embedder=None,
                 threshold: Optional[float] = DEFAULT_THRESHOLD):
        self.user_names = [n for n in user_names if n]
        self.onto = onto
        self.embedder = embedder
        self.threshold = threshold
        self.subjects: dict[str, Subject] = {}
        self._vec: dict[str, np.ndarray] = {}    # normalised name -> vector
        self.log: list[dict] = []
        self._n = 0
        user = Subject(USER_ID, "user", USER_CLASS, ["user"], {USER_ID}, {USER_ID})
        self.subjects[USER_ID] = user

    def _compatible(self, a: Optional[str], b: Optional[str]) -> bool:
        """Soft class gate: the class tag is menu noise (one website was tagged Web Application, Project, Software
        Source Code and Link Role in one pilot run), so two classes block a join only when exactly one of them is
        a person (schema:Person or below): "Rachel" never joins "Rachel's app"."""
        if not a or not b or a == b:
            return True
        if self.onto is None:
            return True
        pa = a == PERSON or PERSON in self.onto.ancestors(a)
        pb = b == PERSON or PERSON in self.onto.ancestors(b)
        return pa == pb

    def lookup(self, name: str) -> Optional[str]:
        """The instance a name resolves to by exact or normalised match, without creating or changing anything."""
        norm = norm_name(name, self.user_names)
        if norm == USER_ID:
            return USER_ID
        loose = loose_name(norm)
        for s in self.subjects.values():
            if norm in s.norms or loose in s.looses:
                return s.sid
        return None

    def vectors(self, norms: list[str]) -> list[Optional[np.ndarray]]:
        if self.embedder is None:
            return [None] * len(norms)
        todo = [n for n in dict.fromkeys(norms) if n not in self._vec]
        if todo:
            for n, v in zip(todo, self.embedder.embed(todo)):
                self._vec[n] = np.asarray(v, dtype=np.float32)
        return [self._vec.get(n) for n in norms]

    def nearest(self, norm: str, class_id: Optional[str] = None) -> tuple[Optional[str], float]:
        """The most similar compatible instance (by any of its names) and its cosine; numbers must match."""
        (v,) = self.vectors([norm])
        if v is None:
            return None, -1.0
        nums = numbers(norm)
        best, score = None, -1.0
        for s in self.subjects.values():
            if s.sid == USER_ID or not self._compatible(class_id, s.class_id):
                continue
            for n in s.norms:
                if numbers(n) != nums:
                    continue
                (w,) = self.vectors([n])
                c = float(v @ w)
                if c > score:
                    best, score = s.sid, c
        return best, score

    def resolve(self, name: str, class_id: Optional[str] = None, add_index: int = 0) -> tuple[str, str]:
        """(instance id, how): how is user | exact | normalised | embedding | new."""
        norm = norm_name(name, self.user_names)
        if norm == USER_ID:
            self.subjects[USER_ID].n_mentions += 1
            return USER_ID, "user"
        how, sid = None, None
        for s in self.subjects.values():
            if norm in s.norms:
                how, sid = "exact", s.sid
                break
        if sid is None:
            loose = loose_name(norm)
            for s in self.subjects.values():
                if loose in s.looses and self._compatible(class_id, s.class_id):
                    how, sid = "normalised", s.sid
                    break
        if sid is None and self.threshold is not None and self.embedder is not None:
            best, score = self.nearest(norm, class_id)
            if best is not None and score >= self.threshold:
                how, sid = "embedding", best
                self.log.append({"add": add_index, "name": name, "joined": best, "cosine": round(score, 3)})
            elif best is not None and score >= 0.70:          # near misses, for the threshold check
                self.log.append({"add": add_index, "name": name, "nearest": best,
                                 "nearest_name": self.subjects[best].name, "cosine": round(score, 3),
                                 "joined": None})
        if sid is None:
            self._n += 1
            sid = f"s{self._n:04d}"
            self.subjects[sid] = Subject(sid, name.strip(), class_id, first_add=add_index)
            how = "new"
        s = self.subjects[sid]
        if name.strip() and name.strip() not in s.names:
            s.names.append(name.strip())
        s.norms.add(norm)
        s.looses.add(loose_name(norm))
        if s.class_id is None and class_id:
            s.class_id = class_id
        s.n_mentions += 1
        return sid, how

    def display(self, sid: str) -> str:
        return self.subjects[sid].name if sid in self.subjects else sid

    def dump(self) -> dict:
        return {"subjects": [s.as_dict() for s in self.subjects.values()], "joins": self.log,
                "threshold": self.threshold}
