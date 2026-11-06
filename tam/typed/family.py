"""E2: the middle identity level between a subject and a fine slot ("family"), held in TypeDB (schema/family.tql).

subject > family > fine slot. A fine slot is E1's slot key (memory.tql's fact_key: subject id, normalised attribute,
element for a single item of a many-valued attribute). A family groups fine slots of one subject; it is decided once,
when the slot's first memory is inserted, and every later memory of the slot joins the same family. How a new slot
finds its family (docs/E2.md, section 1.2):

* `slot`: no middle level (each fine slot is its own family): E1, through the E2 harness;
* `name`: attribute-name families: the cosine of the attribute phrase's embedding with each family label of the
  subject (per-subject bound cosine in TypeDB); the best at >= name_tau, else a new family founded by this attribute;
* `claim`: claim join: the nearest current memory of the same subject (cosine of the claims' stored embeddings,
  per-subject bound in TypeDB) at >= claim_tau gives its family (tried first when combined with `name`);
* `head`: the head of the attribute name: an attribute of two or more words whose last word is a generic property
  noun belongs to the family named by the words before it ("meeting date" -> "meeting"); else to its own.

Typed comparison stays keyed on the fine slot (tam/typed/memstore.py). Every query is a pre-registered template with
`given` parameters; writes go through the registry's lock (repro/I9) and retry a conflicting commit.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Optional

from tam.typed.registry import WRITE_LOCK, iv, sv
from tam.typedb import TypeDB, TypeDBError, vector_given

# generic property nouns: the head of "<thing> <property>" attribute names (docs/E2.md 1.2, written before scoring)
PROPERTY_HEADS = frozenset("""
goal concern date deadline plan strategy approach focus preference preparation improvement status progress level
method style time count amount duration schedule frequency score rate choice decision interest experience feedback
review evaluation result outcome target limit size number total value version location format type option idea
habit routine
""".split())


@dataclass(frozen=True)
class Variant:
    name: str
    basis: str                       # "slot" | "name" | "claim" | "head" (the basis of a family it founds)
    name_tau: Optional[float] = None
    claim_tau: Optional[float] = None
    head: bool = False


VARIANTS = {
    "slot": Variant("slot", "slot"),
    "name80": Variant("name80", "name", name_tau=0.80),
    "name72": Variant("name72", "name", name_tau=0.72),
    "claim85": Variant("claim85", "claim", claim_tau=0.85),
    "name80c85": Variant("name80c85", "name", name_tau=0.80, claim_tau=0.85),
    "head": Variant("head", "head", head=True),
    # the re-extraction diagnostic (docs/E2.md): the model names the thing (prompt v5t, tam/typed/extract_v6.py); the
    # family is the named thing of the subject (exact label, else label cosine >= 0.80), else the attribute itself
    "thing": Variant("thing", "thing", name_tau=0.80),
}


def head_thing(attribute: str) -> str:
    """'meeting date' -> 'meeting'; 'emergency fund goal' -> 'emergency fund'; 'deadline' -> 'deadline';
    'test coverage' -> 'test coverage' (the last word is not a property noun)."""
    toks = (attribute or "").split()
    if len(toks) >= 2 and toks[-1] in PROPERTY_HEADS:
        return " ".join(toks[:-1])
    return attribute or "unspecified"


# ------------------------------------------------------------------------------------------------ templates
T_FAMILY = ('given $sid: string, $fid: string, $label: string, $basis: string; '
            'match $s isa subject, has subject_id == $sid; '
            'insert $f isa slot_family, has family_id == $fid, has family_label == $label, '
            'has family_basis == $basis; $r isa family_scope, links (family: $f, scope: $s);')
T_FAMILY_EMB = ('given $fid: string, $e: vector(1024, "float32"); match $f isa slot_family, has family_id == $fid; '
                'insert $f has family_embedding == $e;')
T_MEMBER = ('given $mid: string, $fid: string; '
            'match $m isa memory, has memory_id == $mid; $f isa slot_family, has family_id == $fid; '
            'insert $r isa family_membership, links (member: $m, family: $f);')
# per-subject bound cosine: the second match receives $e already bound to this subject's family labels (exact)
Q_FAMILY_NEAREST = ('given $sid: string, $q: vector(1024, "float32"); '
                    'match $s isa subject, has subject_id == $sid; $r isa family_scope, links (scope: $s, family: $f); '
                    '$f has family_embedding $e, has family_id $id; '
                    'match let $e, $sim in cosine_similarity_search(family_embedding, $q, -1.0); '
                    'select $id, $sim;')
Q_FAMILY_BY_LABEL = ('given $sid: string, $label: string; '
                     'match $s isa subject, has subject_id == $sid; '
                     '$r isa family_scope, links (scope: $s, family: $f); '
                     '$f has family_label == $label, has family_id $id; select $id;')
# the claim join: current memories of the subject, their families, scored by the claim embedding (per-subject bound)
Q_MEMORY_NEAREST = ('given $sid: string, $q: vector(1024, "float32"); '
                    'match $s isa subject, has subject_id == $sid; $a isa about, links (topic: $s, statement: $m); '
                    'not { $x isa supersession, links (superseded: $m); }; '
                    '$fm isa family_membership, links (member: $m, family: $f); $f has family_id $fid; '
                    '$m has mem_embedding $e, has memory_id $mid; '
                    'match let $e, $sim in cosine_similarity_search(mem_embedding, $q, -1.0); '
                    'select $mid, $fid, $sim;')
# Search templates: a hit expanded into its family (function family_mates), a family's current members, the
# families of a subject and its parts
Q_MATES = ('given $mid: string; match $m isa memory, has memory_id == $mid; let $o in family_mates($m); '
           '$o has memory_id $oid; select $oid;')
Q_FAMILY_CURRENT = ('given $fid: string; match $f isa slot_family, has family_id == $fid; '
                    'let $m in family_current($f); $m has memory_id $mid; select $mid;')
Q_SUBJECT_FAMILIES = ('given $sid: string; match $s isa subject, has subject_id == $sid; '
                      'let $f in subject_families($s); $f has family_id $fid; select $fid;')
Q_DUMP_FAMILY = ('given $u: string; '
                 'match $sp isa memory_space, has user_key == $u; $o isa ownership, links (owner: $sp, owned: $m); '
                 '$m isa memory, has memory_id $mid; $fm isa family_membership, links (member: $m, family: $f); '
                 '$f has family_id $fid, has family_label $fl, has family_basis $fb; '
                 '$sc isa family_scope, links (family: $f, scope: $s); $s has subject_id $sid; '
                 'select $mid, $fid, $fl, $fb, $sid;')

TEMPLATES = {k: v for k, v in globals().items() if k.startswith(("Q_", "T_")) and isinstance(v, str)}


@dataclass
class Family:
    fid: str
    sid: str
    label: str
    basis: str
    slots: list = field(default_factory=list)       # fine slots (fact_keys) in order of creation


class FamilyIndex:
    """Families of one database's users: the Python mirror (slot -> family) plus TypeDB, which holds the families,
    the memberships and the label embeddings, and answers the look-ups (bound cosine, labels, the claim join)."""

    def __init__(self, db: TypeDB, database: str, embedder, variant: Variant):
        self.db = db
        self.database = database
        self.emb = embedder
        self.v = variant
        self.slot_family: dict[tuple[str, str], str] = {}      # (user, fact_key) -> family id
        self.families: dict[str, Family] = {}
        self.counter: dict[str, int] = {}
        self.log: list = []
        self.rejects: list = []

    # -------------------------------------------------------------------------------------------- io
    def _write(self, queries: list, what: str, user_key: str) -> bool:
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
                    if e.has("STC2") and attempt < 9:
                        time.sleep(0.2 * (attempt + 1) + random.random() * 0.3)
                        continue
                    self.rejects.append({"user": user_key, "what": what, "code": e.code, "message": e.message[:300]})
                    return False
        return False

    def _read(self, q: str, rows: list) -> list[dict]:
        return self.db.query(self.database, q, given_rows=rows).rows

    # -------------------------------------------------------------------------------------------- look-ups
    def nearest_family(self, sid: str, vec) -> tuple[Optional[str], float]:
        rows = self._read(Q_FAMILY_NEAREST, [{"sid": sv(sid), "q": vector_given(vec)}])
        best = max(rows, key=lambda r: (float(r["sim"]), r["id"]), default=None)
        return (best["id"], float(best["sim"])) if best else (None, -1.0)

    def nearest_memory(self, sid: str, vec, exclude: str) -> tuple[Optional[str], Optional[str], float]:
        rows = [r for r in self._read(Q_MEMORY_NEAREST, [{"sid": sv(sid), "q": vector_given(vec)}])
                if r["mid"] != exclude]
        best = max(rows, key=lambda r: (float(r["sim"]), r["mid"]), default=None)
        return (best["mid"], best["fid"], float(best["sim"])) if best else (None, None, -1.0)

    def by_label(self, sid: str, label: str) -> Optional[str]:
        rows = self._read(Q_FAMILY_BY_LABEL, [{"sid": sv(sid), "label": sv(label)}])
        return sorted(r["id"] for r in rows)[0] if rows else None

    def mates(self, mid: str) -> list[str]:
        return sorted(r["oid"] for r in self._read(Q_MATES, [{"mid": sv(mid)}]))

    def current(self, fid: str) -> list[str]:
        return sorted(r["mid"] for r in self._read(Q_FAMILY_CURRENT, [{"fid": sv(fid)}]))

    def subject_families(self, sid: str) -> list[str]:
        return sorted({r["fid"] for r in self._read(Q_SUBJECT_FAMILIES, [{"sid": sv(sid)}])})

    # -------------------------------------------------------------------------------------------- assignment
    def _new(self, user_key: str, udir: str, sid: str, label: str, basis: str, vec=None) -> Optional[str]:
        self.counter[user_key] = self.counter.get(user_key, 0) + 1
        fid = f"{udir}:f{self.counter[user_key]:04d}"
        qs = [(T_FAMILY, [{"sid": sv(sid), "fid": sv(fid), "label": sv(label), "basis": sv(basis)}])]
        if vec is not None:
            qs.append((T_FAMILY_EMB, [{"fid": sv(fid), "e": vector_given(vec)}]))
        if not self._write(qs, f"family {label!r}", user_key):
            self.counter[user_key] -= 1
            return None
        self.families[fid] = Family(fid, sid, label, basis)
        return fid

    def assign(self, user_key: str, udir: str, mid: str, sid: str, fact_key: str, attribute: str, claim_vec,
               element: Optional[str] = None, thing: Optional[str] = None) -> Optional[str]:
        """The family of a newly inserted memory (its fine slot's, or a new one for a new slot) and its membership in
        TypeDB. Returns the family id (None if TypeDB rejected the write)."""
        key = (user_key, fact_key)
        fid = self.slot_family.get(key)
        how, score, via = "slot", None, None
        if fid is None and self.v.basis == "thing":
            return self._assign_thing(user_key, udir, mid, sid, fact_key, (thing or attribute or "unspecified"))
        if fid is None:
            v = self.v
            if v.claim_tau is not None and claim_vec is not None:
                other, ofid, sim = self.nearest_memory(sid, claim_vec, exclude=mid)
                if ofid is not None and sim >= v.claim_tau:
                    fid, how, score, via = ofid, "claim", sim, other
            att_vec = None
            if fid is None and v.name_tau is not None:
                att_vec = self.emb.embed([attribute or "unspecified"])[0]
                nf, sim = self.nearest_family(sid, att_vec)
                if nf is not None and sim >= v.name_tau:
                    fid, how, score = nf, "name", sim
            label = attribute or "unspecified"
            if v.head:
                label = head_thing(attribute)
                if fid is None:
                    hit = self.by_label(sid, label)
                    if hit is not None:
                        fid, how = hit, "head"
            if v.basis == "slot":
                label = attribute + (f"={element}" if element else "")
            if fid is None:
                if v.name_tau is not None and att_vec is None:
                    att_vec = self.emb.embed([attribute or "unspecified"])[0]
                fid = self._new(user_key, udir, sid, label, v.basis, att_vec if v.name_tau is not None else None)
                how = "new"
                if fid is None:
                    return None
            self.slot_family[key] = fid
            if fid in self.families:
                self.families[fid].slots.append(fact_key)
            self.log.append({"user": user_key, "slot": fact_key, "family": fid, "how": how,
                             "score": None if score is None else round(score, 4), "via": via})
        if not self._write([(T_MEMBER, [{"mid": sv(mid), "fid": sv(fid)}])], "membership", user_key):
            return None
        return fid

    def _assign_thing(self, user_key, udir, mid, sid, fact_key, label) -> Optional[str]:
        """The thing basis: the family the model's thing names (an exact label of the subject, else the nearest label
        at >= name_tau), else a new family labelled with the thing."""
        how, score = "thing", None
        fid = self.by_label(sid, label)
        vec = self.emb.embed([label])[0]
        if fid is None:
            nf, sim = self.nearest_family(sid, vec)
            if nf is not None and sim >= self.v.name_tau:
                fid, how, score = nf, "name", sim
        if fid is None:
            fid, how = self._new(user_key, udir, sid, label, "thing", vec), "new"
            if fid is None:
                return None
        self.slot_family[(user_key, fact_key)] = fid
        if fid in self.families:
            self.families[fid].slots.append(fact_key)
        self.log.append({"user": user_key, "slot": fact_key, "family": fid, "how": how,
                         "score": None if score is None else round(score, 4), "via": label})
        if not self._write([(T_MEMBER, [{"mid": sv(mid), "fid": sv(fid)}])], "membership", user_key):
            return None
        return fid

    def labels(self, sid: str, k: int = 8) -> list[str]:
        """The subject's family labels, most recently founded first (the menu's known things)."""
        fams = [f for f in self.families.values() if f.sid == sid]
        return [f.label for f in sorted(fams, key=lambda f: f.fid, reverse=True)[:k]]

    # -------------------------------------------------------------------------------------------- dump
    def dump(self, user_key: str) -> dict[str, dict]:
        """memory id -> {family, label, basis, scope} read back from TypeDB."""
        return {r["mid"]: {"family": r["fid"], "label": r["fl"], "basis": r["fb"], "scope": r["sid"]}
                for r in self._read(Q_DUMP_FAMILY, [{"u": sv(user_key)}])}
