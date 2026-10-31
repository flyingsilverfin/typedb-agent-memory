"""The O1 ontology: the normalised concept list (runs/onto/ontology.jsonl), held in memory and in TypeDB as data.

    onto = Ontology.load()                                    # local index: ids, kinds, labels, closures
    db = OntoDB(TypeDB(), "onto")                             # one database per instance
    db.create(onto, vectors)                                  # meta-schema + concepts + relations + embeddings
    hits = db.search(qvec, kind="property", k=10)             # global HNSW lookup, two stages

Every concept is embedded as a document (no instruction) from `concept_text`: "label: description" (plus up to three
aliases). Queries are embedded with QUERY_TASK. The global lookup follows server/README.md: stage 1 is the search
alone (`concept_embedding` unbound, so the planner takes the HNSW path), sorted and over-fetched; stage 2 joins the
hits to their concepts and filters by kind. A search with anything that binds the attribute first (an `isa`, a
`has`) would be planned as a scan of every concept plus an exact cosine (n/2 pricing; joins bypass the index).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from tam import config
from tam.typedb import TypeDB, TypeDBError, vector_given_json

META_PATH = Path(__file__).with_name("meta.tql")
ONTOLOGY_PATH = config.RUNS_DIR / "onto" / "ontology.jsonl"
VEC = 'vector(%d, "float32")' % config.EMBED_DIM

# Value types, not things: schema.org's Enumeration tree and its data types (the terms schema.org 30.1 types as
# schema:DataType in schemaorg-current-https.jsonld, plus DataType itself); their subclasses are excluded too.
NOT_THINGS = {"schema:Enumeration", "schema:DataType", "schema:Boolean", "schema:Date", "schema:DateTime",
              "schema:Number", "schema:Quantity", "schema:Text", "schema:Time"}

# Qwen3-Embedding is asymmetric: concept texts are documents, chunk sentences are queries with this instruction.
QUERY_TASK = ("Given a sentence from a conversation, retrieve the ontology properties and classes that describe the "
              "facts it states")


def concept_text(c: dict, max_aliases: int = 3) -> str:
    """The document text embedded for a concept: "label: description" and up to three aliases."""
    desc = (c.get("description") or "").strip()
    text = c["label"] + (": " + desc if desc else "")
    al = [a for a in (c.get("aliases") or []) if a.lower() != c["label"].lower()][:max_aliases]
    if al:
        text += " (also: " + ", ".join(al) + ")"
    return text


@dataclass
class Ontology:
    concepts: dict[str, dict]
    parents: dict[str, list[str]] = field(default_factory=dict)
    children: dict[str, list[str]] = field(default_factory=dict)
    canon: dict[str, str] = field(default_factory=dict)     # id -> its equivalence group's canonical id

    @classmethod
    def load(cls, path: Path = ONTOLOGY_PATH) -> "Ontology":
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        return cls.from_rows(rows)

    @classmethod
    def from_rows(cls, rows: Iterable[dict]) -> "Ontology":
        concepts = {r["id"]: r for r in rows}
        parents: dict[str, list[str]] = {}
        children: dict[str, list[str]] = {}
        for cid, c in concepts.items():
            ps = [p for p in c.get("parents") or [] if p in concepts and p != cid]
            parents[cid] = ps
            for p in ps:
                children.setdefault(p, []).append(cid)
        # Equivalents (Wikidata P1628 / P1709 to schema.org): a Wikidata concept is shown as its schema.org
        # equivalent of the same kind, so "date of birth" and "birth date" are one key. Two schema.org concepts are
        # never merged (P580 "start time" lists both startDate and startTime; a transitive closure would also pull
        # in dateCreated): with several equivalents, the one whose label shares most words wins.
        def words(x):
            return set(re.findall(r"[a-z0-9]+", concepts[x]["label"].lower()))
        canon = {}
        for cid, c in concepts.items():
            if c["source"] == "schema.org":
                continue
            eq = sorted(e for e in c.get("equivalent") or [] if e in concepts and concepts[e]["kind"] == c["kind"]
                        and concepts[e]["source"] == "schema.org")
            if eq:
                canon[cid] = max(eq, key=lambda e: (len(words(e) & words(cid)), -eq.index(e)))
        return cls(concepts, parents, children, canon)

    def canonical(self, cid: str) -> str:
        return self.canon.get(cid, cid)

    def menu_ok(self, cid: str) -> bool:
        """May appear on a menu: the canonical member of its equivalence group, not a generic property
        (schema.org's domain-Thing properties: name, url, description, ...), and for classes a schema.org type."""
        c = self.concepts.get(cid)
        if c is None or self.canonical(cid) != cid or c.get("generic"):
            return False
        if c["kind"] == "property":
            return True
        # classes on the menu are schema.org types that can type a thing: Wikidata classes are in the data only as
        # the domain / range of Wikidata properties (thousands, many very specific: "taxon", "chemical compound"),
        # and enumerations ("Day Of Week", "Gender Type") and data types ("Text", "Date") are values, not things
        if c["source"] != "schema.org":
            return False
        return not ({cid} | self.ancestors(cid)) & NOT_THINGS

    def __len__(self) -> int:
        return len(self.concepts)

    def __contains__(self, cid: str) -> bool:
        return cid in self.concepts

    def get(self, cid: str) -> Optional[dict]:
        return self.concepts.get(cid)

    def kind(self, cid: str) -> Optional[str]:
        c = self.concepts.get(cid)
        return c["kind"] if c else None

    def ids(self, kind: Optional[str] = None) -> list[str]:
        return sorted(i for i, c in self.concepts.items() if kind is None or c["kind"] == kind)

    def ancestors(self, cid: str) -> set[str]:
        out, todo = set(), list(self.parents.get(cid, []))
        while todo:
            p = todo.pop()
            if p not in out and p != cid:
                out.add(p)
                todo.extend(self.parents.get(p, []))
        return out

    def descendants(self, cid: str) -> set[str]:
        out, todo = set(), list(self.children.get(cid, []))
        while todo:
            p = todo.pop()
            if p not in out and p != cid:
                out.add(p)
                todo.extend(self.children.get(p, []))
        return out

    def compatible_classes(self, a: Optional[str], b: Optional[str]) -> bool:
        """Two subject classes can name one thing: either is unknown, they are equal, or one subsumes the other."""
        if not a or not b or a == b:
            return True
        return a in self.ancestors(b) or b in self.ancestors(a)

    def short(self, cid: str, max_desc: int = 70) -> str:
        """Menu line text: label, then the description cut at a word boundary."""
        c = self.concepts[cid]
        desc = " ".join((c.get("description") or "").split())
        if len(desc) > max_desc:
            cut = desc[:max_desc].rsplit(" ", 1)[0].rstrip(",;:.")
            desc = cut + "..."
        return c["label"] + (" — " + desc if desc else "")

    def texts(self, ids: Sequence[str]) -> list[str]:
        return [concept_text(self.concepts[i]) for i in ids]


# ------------------------------------------------------------------------------------------------ TypeDB
_INS_CONCEPT = ("given $id: string, $l: string, $src: string, $pend: boolean; insert $c isa {t}, "
                "has concept_id == $id, has concept_label == $l, has concept_source == $src, "
                "has concept_pending == $pend;")
_INS_GENERIC = ("given $id: string; match $c isa property_concept, has concept_id == $id; "
                "insert $c has concept_generic == true;")
_INS_MENU = ("given $id: string; match $c isa concept, has concept_id == $id; "
             "insert $c has concept_menu == true;")
_INS_DESC = ("given $id: string, $d: string; match $c isa concept, has concept_id == $id; "
             "insert $c has concept_description == $d;")
_INS_ALIAS = ("given $id: string, $a: string; match $c isa concept, has concept_id == $id; "
              "insert $c has concept_alias == $a;")
_INS_DTYPE = ("given $id: string, $d: string; match $c isa property_concept, has concept_id == $id; "
              "insert $c has concept_datatype == $d;")
_INS_EMB = ("given $id: string, $e: " + VEC + "; match $c isa concept, has concept_id == $id; "
            "insert $c has concept_embedding == $e;")
_INS_REL = {
    "subsumption": ("given $x: string, $y: string; match $a isa concept, has concept_id == $x; "
                    "$b isa concept, has concept_id == $y; insert (subconcept: $a, superconcept: $b) isa subsumption;"),
    "domain_of": ("given $x: string, $y: string; match $p isa property_concept, has concept_id == $x; "
                  "$c isa class_concept, has concept_id == $y; insert (property: $p, domain: $c) isa domain_of;"),
    "range_of": ("given $x: string, $y: string; match $p isa property_concept, has concept_id == $x; "
                 "$c isa class_concept, has concept_id == $y; insert (property: $p, range: $c) isa range_of;"),
    "equivalence": ("given $x: string, $y: string; match $a isa concept, has concept_id == $x; "
                    "$b isa concept, has concept_id == $y; insert (member: $a, member: $b) isa equivalence;"),
    "inverse_of": ("given $x: string, $y: string; match $a isa property_concept, has concept_id == $x; "
                   "$b isa property_concept, has concept_id == $y; insert (member: $a, member: $b) isa inverse_of;"),
    "related_property": ("given $x: string, $y: string; match $a isa property_concept, has concept_id == $x; "
                         "$b isa property_concept, has concept_id == $y; "
                         "insert (member: $a, member: $b) isa related_property;"),
}

# Global lookup, stage 1 alone (HNSW), stage 2 joins and filters. {thr}, {fetch}, {k}, {kind} are formatted in
# (TypeQL takes no variable limit); every value travels as a given row.
SEARCH = ('given $q: ' + VEC + '; '
          'match let $e, $s in cosine_similarity_search(concept_embedding, $q, {thr}); sort $s desc; limit {fetch}; '
          'match $c isa {kind}, has concept_embedding $e, has concept_id $id{src}; '
          'sort $s desc; limit {k}; select $id, $s;')


def _rows(rows: Sequence[dict], vec_key: Optional[str] = None) -> str:
    out = []
    for r in rows:
        items = []
        for k, v in r.items():
            if k == vec_key:
                items.append('"%s": %s' % (k, vector_given_json(v)))
            else:
                items.append("%s: %s" % (json.dumps(k), json.dumps(v, ensure_ascii=False)))
        out.append("{" + ", ".join(items) + "}")
    return "[" + ", ".join(out) + "]"


class OntoDB:
    def __init__(self, client: TypeDB, database: str = "onto"):
        self.db = client
        self.name = database

    # ------------------------------------------------------------------------------------------ write
    def define(self) -> None:
        self.db.query(self.name, META_PATH.read_text(encoding="utf-8"), tx="schema")

    def _batched(self, query: str, rows: list[dict], vec_key: Optional[str] = None, batch: int = 500) -> int:
        n = 0
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            with self.db.transaction(self.name, "write") as tx:
                tx.query(query, given_rows_json=_rows(part, vec_key), timeout=600)
                tx.commit()
            n += len(part)
        return n

    def create(self, onto: Ontology, vectors: Optional[dict[str, np.ndarray]] = None, *, recreate: bool = True,
               progress: bool = False) -> dict:
        """A fresh database with the meta-schema, every concept, its relations and (optionally) its embedding."""
        t0 = time.time()
        if recreate:
            self.db.recreate_database(self.name)
        else:
            self.db.create_database(self.name, exist_ok=True)
        self.define()
        counts: dict[str, int] = {}
        for kind, t in (("class", "class_concept"), ("property", "property_concept")):
            rows = [{"id": c["id"], "l": c["label"], "src": c["source"], "pend": bool(c.get("pending"))}
                    for c in onto.concepts.values() if c["kind"] == kind]
            counts[t] = self._batched(_INS_CONCEPT.format(t=t), rows)
        desc = [{"id": c["id"], "d": c["description"]} for c in onto.concepts.values() if c.get("description")]
        counts["description"] = self._batched(_INS_DESC, desc)
        alias = [{"id": c["id"], "a": a} for c in onto.concepts.values() for a in dict.fromkeys(c.get("aliases") or [])
                 if a and a != c["label"]]
        counts["alias"] = self._batched(_INS_ALIAS, alias, batch=1000)
        dt = [{"id": c["id"], "d": c["datatype"]} for c in onto.concepts.values()
              if c["kind"] == "property" and c.get("datatype")]
        counts["datatype"] = self._batched(_INS_DTYPE, dt)
        gen = [{"id": c["id"]} for c in onto.concepts.values() if c["kind"] == "property" and c.get("generic")]
        counts["generic"] = self._batched(_INS_GENERIC, gen)
        counts["menu"] = self._batched(_INS_MENU, [{"id": c} for c in onto.concepts if onto.menu_ok(c)])
        rels: dict[str, list[dict]] = {k: [] for k in _INS_REL}
        seen_eq = set()
        for c in onto.concepts.values():
            for p in c.get("parents") or []:
                if p in onto and onto.kind(p) == c["kind"] and p != c["id"]:
                    rels["subsumption"].append({"x": c["id"], "y": p})
            if c["kind"] == "property":
                for d in c.get("domain") or []:
                    if onto.kind(d) == "class":
                        rels["domain_of"].append({"x": c["id"], "y": d})
                for r in c.get("range") or []:
                    if onto.kind(r) == "class":
                        rels["range_of"].append({"x": c["id"], "y": r})
            for rel, fld in (("equivalence", "equivalent"), ("inverse_of", "inverse"), ("related_property", "related")):
                for e in c.get(fld) or []:
                    pair = (rel,) + tuple(sorted((c["id"], e)))
                    if e in onto and e != c["id"] and pair not in seen_eq and (
                            rel == "equivalence" or onto.kind(e) == "property" == c["kind"]):
                        seen_eq.add(pair)
                        rels[rel].append({"x": pair[1], "y": pair[2]})
        for k, rows in rels.items():
            counts[k] = self._batched(_INS_REL[k], rows, batch=1000)
        if vectors:
            emb = [{"id": cid, "e": v} for cid, v in vectors.items() if cid in onto]
            counts["embedding"] = self._batched(_INS_EMB, emb, vec_key="e", batch=200)
        counts["seconds"] = round(time.time() - t0, 1)
        if progress:
            print(json.dumps(counts), flush=True)
        return counts

    # ------------------------------------------------------------------------------------------ read
    def count(self, kind: str = "concept") -> int:
        return int(self.db.query(self.name, f"match $c isa {kind}; reduce $n = count;").scalar("n") or 0)

    def search(self, qvec: Sequence[float], kind: str = "concept", k: int = 10, threshold: float = 0.35,
               fetch: int = 300, source: Optional[str] = None, menu_only: bool = False) -> list[tuple[str, float]]:
        """Global top-k concepts of a kind ("class", "property" or "concept") by cosine to a query vector.
        Stage 1 over-fetches `fetch` hits above `threshold` from the HNSW index; stage 2 keeps those of the kind
        (and of one source; with menu_only, those that may appear on a menu)."""
        t = {"class": "class_concept", "property": "property_concept", "concept": "concept"}[kind]
        src = ""
        if source is not None:
            if source not in ("schema.org", "wikidata"):
                raise ValueError(source)
            src = ', has concept_source "%s"' % source
        if menu_only:
            src += ", has concept_menu true"
        q = SEARCH.format(thr=repr(float(threshold)), fetch=int(fetch), k=int(k), kind=t, src=src)
        res = self.db.query(self.name, q, given_rows_json='[{"q": %s}]' % vector_given_json(list(qvec)))
        return [(r["id"], float(r["s"])) for r in res.rows]

    def _fun(self, fun: str, cid: str, kind: str = "concept") -> list[str]:
        q = ("given $id: string; match $c isa %s, has concept_id == $id; let $x in %s($c); "
             "$x has concept_id $xid; select $xid;" % (kind, fun))
        return sorted(set(self.db.query(self.name, q, given_rows_json=_rows([{"id": cid}])).column("xid")))

    def ancestors(self, cid: str) -> list[str]:
        return self._fun("ancestors", cid)

    def descendants(self, cid: str) -> list[str]:
        return self._fun("descendants", cid)

    def applicable_properties(self, class_id: str) -> list[str]:
        return self._fun("applicable_properties", class_id, "class_concept")

    def exists(self) -> bool:
        try:
            return self.db.database_exists(self.name)
        except TypeDBError:
            return False
