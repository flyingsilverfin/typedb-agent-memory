"""N1 in TypeDB: Open English WordNet as data (tam/lex/lex.tql), memories with lemma tags, and the lexical matcher as
TypeQL (tag -> lemma -> sense -> synset joins, hypernym closure functions, gloss-embedding vector lookups).

The loader writes given-row batches (as T1's tam/tags/db.py). Everything vector-shaped follows server/README.md:
query vectors come from the client; global searches are two-stage (the search alone in stage 1).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from tam.lex import wordnet as W
from tam.lex.wordnet import Lexicon
from tam.tags.db import rows_json
from tam.typedb import TypeDB, vector_given_json

SCHEMA_PATH = Path(__file__).with_name("lex.tql")
VEC = 'vector(1024, "float32")'

_INS_SYNSET = ("given $s: string, $p: string, $g: string; "
               "insert $x isa synset, has synset_id == $s, has pos == $p, has gloss == $g;")
_INS_WORD = "given $l: string; insert $w isa word, has lemma_form == $l;"
_INS_SENSE = ("given $l: string, $s: string, $k: string, $r: integer; "
              "match $w isa word, has lemma_form == $l; $y isa synset, has synset_id == $s; "
              "insert (word: $w, synset: $y) isa sense, has sense_key == $k, has sense_rank == $r;")
_INS_HYP = ("given $a: string, $b: string; match $x isa synset, has synset_id == $a; "
            "$y isa synset, has synset_id == $b; insert (hyponym: $x, hypernym: $y) isa hypernymy;")
_INS_HYP_I = ("given $a: string, $b: string; match $x isa synset, has synset_id == $a; "
              "$y isa synset, has synset_id == $b; "
              "insert (hyponym: $x, hypernym: $y) isa hypernymy, has rel_kind \"instance\";")
_INS_MERO = ("given $a: string, $b: string, $k: string; match $x isa synset, has synset_id == $a; "
             "$y isa synset, has synset_id == $b; insert (part: $x, whole: $y) isa meronymy, has rel_kind == $k;")
_INS_SIM = ("given $a: string, $b: string, $k: string; match $x isa synset, has synset_id == $a; "
            "$y isa synset, has synset_id == $b; insert (member: $x, member: $y) isa similarity, has rel_kind == $k;")
_INS_DER = ("given $a: string, $b: string, $k: string; match $x isa sense, has sense_key == $a; "
            "$y isa sense, has sense_key == $b; insert (member: $x, member: $y) isa derivation, has rel_kind == $k;")
_INS_GEMB = ("given $s: string, $e: " + VEC + "; match $x isa synset, has synset_id == $s; "
             "insert $x has gloss_embedding == $e;")

_INS_SPACE = "given $u: string, $n: integer; insert $s isa user_space, has user_key == $u, has mem_count == $n;"
_INS_MEM = ("given $u: string, $id: string, $x: string; match $s isa user_space, has user_key == $u; "
            "insert $m isa memory, has mem_id == $id, has mem_text == $x; (space: $s, item: $m) isa holding;")
_INS_TAG = "given $id: string, $t: string; match $m isa memory, has mem_id == $id; insert $m has tag == $t;"
_INS_CONCEPT = "given $t: string; insert $c isa tag_concept, has tag == $t;"
_INS_USE = ("given $u: string, $t: string, $df: integer, $w: double; match $s isa user_space, has user_key == $u; "
            "$c isa tag_concept, has tag == $t; "
            "insert (space: $s, concept: $c) isa tag_use, has tag_df == $df, has tag_idf == $w;")
_INS_TLEMMA = ("given $t: string; match $c isa tag_concept, has tag == $t; $w isa word, has lemma_form == $t; "
               "insert (concept: $c, word: $w) isa tag_lemma;")
_INS_TSENSE = ("given $u: string, $t: string, $s: string; match $sp isa user_space, has user_key == $u; "
               "$c isa tag_concept, has tag == $t; $y isa synset, has synset_id == $s; "
               "insert (space: $sp, concept: $c, synset: $y) isa tag_sense;")

# ---------------------------------------------------------------------------------------------- read queries
# The candidate senses of a tag (lemma join), first three by rank: the input of disambiguation.
TAG_SENSES = ("given $t: string; match $c isa tag_concept, has tag == $t; (concept: $c, word: $w) isa tag_lemma; "
              "$se isa sense, links (word: $w, synset: $y), has sense_rank $r; $r <= 3; $y has synset_id $sid; "
              "select $sid, $r;")

# Sense disambiguation as a bound vector lookup: the memory text's vector is sent from the client; the tag's
# candidate senses bind their gloss embeddings first, so the search is an exact cosine per bound vector.
WSD = ("given $t: string, $q: " + VEC + "; "
       "match $c isa tag_concept, has tag == $t; (concept: $c, word: $w) isa tag_lemma; "
       "$se isa sense, links (word: $w, synset: $y), has sense_rank $r; $r <= 3; "
       "$y has synset_id $sid, has gloss_embedding $e; "
       "let $e2, $sc in cosine_similarity_search(gloss_embedding, $q, -1.0); $e2 == $e; "
       "select $sid, $sc;")

# Global gloss-neighbour lookup (two-stage, HNSW): synsets whose gloss embedding is near a query vector.
GLOSS_SEARCH = ("given $q: " + VEC + "; "
                "match let $e, $sc in cosine_similarity_search(gloss_embedding, $q, {thr}); sort $sc desc; "
                "limit {fetch}; match $y isa synset, has gloss_embedding $e, has synset_id $sid; select $sid, $sc;")

HYPERNYMS = ("given $s: string; match $x isa synset, has synset_id == $s; let $a in hypernyms($x); "
             "$a has synset_id $aid; select $aid;")
HYPERNYMS_WITHIN = ("given $s: string, $k: integer; match $x isa synset, has synset_id == $s; "
                    "let $a, $d in hypernyms_within($x, $k); $a has synset_id $aid; "
                    "reduce $dmin = min($d) groupby $aid;")
NEIGHBOURHOOD = ("given $s: string, $k: integer; match $x isa synset, has synset_id == $s; "
                 "let $t in lex_neighbourhood($x, $k); $t has synset_id $tid; select $tid;")

# The chosen lexical matcher as one pipeline (see tam/lex/db.py LEXSOFT doc in docs/NIGHT_LEX.md):
# S over lemma tags with G = 1 for the same tag or the same user sense (synonyms) and lam^d for a user sense that is
# a hypernym of the other's within k. Numerator terms keyed by A's or B's tag k, as T1's three-branch S.
_MASS_B = """match
    $b has tag $tb;
    $cb isa tag_concept, has tag $tb;
    (space: $s2, item: $b) isa holding;
    (space: $s2, concept: $cb) isa tag_use, has tag_idf $wb;
reduce $mb = sum($wb) groupby {carry};"""


WSD_SCHEMA = Path(__file__).with_name("lex_wsd.tql")

# All candidate senses of all tags of one memory with their gloss cosine to the memory text (bound lookup; the
# client takes the argmax per tag).
WSD_MEM = ("given $id: string, $q: " + VEC + "; "
           "match $m isa memory, has mem_id == $id; $m has tag $t; $c isa tag_concept, has tag $t; "
           "(concept: $c, word: $w) isa tag_lemma; $se isa sense, links (word: $w, synset: $y), has sense_rank $r; "
           "$r <= 3; $y has synset_id $sid, has gloss_embedding $e; "
           "let $e, $sc in cosine_similarity_search(gloss_embedding, $q, -1.0); select $t, $sid, $r, $sc;")
_INS_MEMEMB = ("given $id: string, $e: " + VEC + "; match $m isa memory, has mem_id == $id; "
               "insert $m has mem_embedding == $e;")
_INS_MEMSYN = ("given $id: string, $s: string; match $m isa memory, has mem_id == $id; "
               "$y isa synset, has synset_id == $s; insert (item: $m, synset: $y) isa mem_synset;")
_INS_SENSEUSE = ("given $u: string, $s: string, $df: integer, $w: double; "
                 "match $sp isa user_space, has user_key == $u; $y isa synset, has synset_id == $s; "
                 "insert (space: $sp, synset: $y) isa sense_use, has tag_df == $df, has tag_idf == $w;")

# H/wsd as one pipeline: A's mass; every other memory B of the user with its text cosine (bound search: the query
# vector is A's text embedding sent from the client) and the IDF of the canonical tags it shares with A (a synset
# both link to, or a tag WordNet does not know), a zero branch keeping B when nothing is shared; B's mass the same
# way; H = 0.5 * weighted Dice + 0.5 * text cosine.
H_WSD = """given $id: string, $q: vector(1024, "float32");
match
    $a isa memory, has mem_id == $id;
    let $ma = wsd_mass($a);
match
    (space: $s, item: $a) isa holding;
    (space: $s, item: $b) isa holding;
    not { $b is $a; };
    $b has mem_embedding $eb;
    let $eb, $tc in cosine_similarity_search(mem_embedding, $q, -1.0);
    { (item: $a, synset: $k) isa mem_synset; (item: $b, synset: $k) isa mem_synset;
      (space: $s, synset: $k) isa sense_use, has tag_idf $w; let $v = $w; }
    or
    { $a has tag $t; $b has tag $t; $k isa tag_concept, has tag $t; not { (concept: $k, word: $x) isa tag_lemma; };
      (space: $s, concept: $k) isa tag_use, has tag_idf $w2; let $v = $w2; }
    or
    { $b has mem_id $bid0; $k isa memory, has mem_id $bid0; let $v = 0.0; };
reduce $shared = sum($v) groupby $a, $ma, $b, $tc;
match
    (space: $s2, item: $b) isa holding;
    { (item: $b, synset: $kb) isa mem_synset; (space: $s2, synset: $kb) isa sense_use, has tag_idf $wb;
      let $vb = $wb; }
    or
    { $b has tag $tb; $kb isa tag_concept, has tag $tb; not { (concept: $kb, word: $xb) isa tag_lemma; };
      (space: $s2, concept: $kb) isa tag_use, has tag_idf $wb2; let $vb = $wb2; }
    or
    { $b has mem_id $bid1; $kb isa memory, has mem_id $bid1; let $vb = 0.0; };
reduce $mb = sum($vb) groupby $a, $ma, $b, $tc, $shared;
match let $score = 0.5 * (2.0 * $shared / ($ma + $mb)) + 0.5 * $tc;
sort $score desc;
limit {k};
match $b has mem_id $bid;
select $bid, $score;"""


# The fast form: the WSD mass stored on the memory (computed in TypeDB by wsd_mass, refreshed in batches like the
# IDF), the shared-key join from A outward (only memories sharing a canonical tag), and the text cosine of those
# candidates; a second request takes the top k by text cosine alone, and the client keeps the best k of the union
# (a memory sharing nothing scores 0.5 * T, so the union holds the exact top k).
FAST_DEFINE = "define attribute wsd_mass_v, value double; entity memory, owns wsd_mass_v @card(0..1);"
FAST_MASS = "match $m isa memory; let $x = wsd_mass($m); insert $m has wsd_mass_v == $x;"
H_WSD_FAST = """given $id: string, $q: vector(1024, "float32");
match
    $a isa memory, has mem_id == $id, has wsd_mass_v $ma;
    (space: $s, item: $a) isa holding;
    { (item: $a, synset: $k) isa mem_synset; (item: $b, synset: $k) isa mem_synset;
      (space: $s, synset: $k) isa sense_use, has tag_idf $w; }
    or
    { $a has tag $t; $k isa tag_concept, has tag $t; not { (concept: $k, word: $x) isa tag_lemma; };
      $b has tag $t; (space: $s, concept: $k) isa tag_use, has tag_idf $w; };
    (space: $s, item: $b) isa holding;
    not { $b is $a; };
    $b has wsd_mass_v $mb, has mem_embedding $eb;
    let $eb, $tc in cosine_similarity_search(mem_embedding, $q, -1.0);
reduce $shared = sum($w) groupby $b, $ma, $mb, $tc;
match let $score = 0.5 * (2.0 * $shared / ($ma + $mb)) + 0.5 * $tc;
sort $score desc;
limit {k};
match $b has mem_id $bid;
select $bid, $score;"""
# The split form: E alone over the canonical keys (A outward; masses stored), and T for every memory of the user;
# the client blends H = 0.5 E + 0.5 T.
E_WSD = """given $id: string;
match
    $a isa memory, has mem_id == $id, has wsd_mass_v $ma;
    (space: $s, item: $a) isa holding;
    { (item: $a, synset: $k) isa mem_synset; (item: $b, synset: $k) isa mem_synset;
      (space: $s, synset: $k) isa sense_use, has tag_idf $w; }
    or
    { $a has tag $t; $k isa tag_concept, has tag $t; not { (concept: $k, word: $x) isa tag_lemma; };
      $b has tag $t; (space: $s, concept: $k) isa tag_use, has tag_idf $w; };
    (space: $s, item: $b) isa holding;
    not { $b is $a; };
reduce $shared = sum($w) groupby $b, $ma;
match $b has wsd_mass_v $mb, has mem_id $bid;
    let $e = 2.0 * $shared / ($ma + $mb);
select $bid, $e;"""
T_ALL = """given $id: string, $q: vector(1024, "float32");
match
    $a isa memory, has mem_id == $id;
    (space: $s, item: $a) isa holding;
    (space: $s, item: $b) isa holding;
    not { $b is $a; };
    $b has mem_embedding $eb, has mem_id $bid;
    let $eb, $tc in cosine_similarity_search(mem_embedding, $q, -1.0);
select $bid, $tc;"""
T_TOP = """given $id: string, $q: vector(1024, "float32");
match
    $a isa memory, has mem_id == $id;
    (space: $s, item: $a) isa holding;
    (space: $s, item: $b) isa holding;
    not { $b is $a; };
    $b has mem_embedding $eb;
    let $eb, $tc in cosine_similarity_search(mem_embedding, $q, -1.0);
sort $tc desc;
limit {k};
match $b has mem_id $bid;
select $bid, $tc;"""


class LexDB:
    def __init__(self, client: TypeDB, database: str = "lex"):
        self.db = client
        self.name = database

    def _batched(self, query: str, rows: list[dict], vec_key: Optional[str] = None, batch: int = 1000) -> int:
        for i in range(0, len(rows), batch):
            with self.db.transaction(self.name, "write") as tx:
                tx.query(query, given_rows_json=rows_json(rows[i:i + batch], vec_key), timeout=600)
                tx.commit()
        return len(rows)

    # ------------------------------------------------------------------------------------------ load
    def create_lexicon(self, lex: Lexicon, gvec: dict[str, np.ndarray], log=print) -> dict:
        t0 = time.time()
        self.db.recreate_database(self.name)
        self.db.query(self.name, SCHEMA_PATH.read_text(encoding="utf-8"), tx="schema")
        c = {}
        c["synsets"] = self._batched(_INS_SYNSET, [{"s": s.sid, "p": s.pos, "g": s.gloss}
                                                   for s in lex.synsets.values()], batch=2000)
        log(f"  synsets {c['synsets']} ({time.time() - t0:.0f} s)")
        c["words"] = self._batched(_INS_WORD, [{"l": w} for w in lex.entries], batch=2000)
        log(f"  words {c['words']} ({time.time() - t0:.0f} s)")
        senses = []
        for w, ss in lex.entries.items():
            # rank = position of the synset in the lemma's de-duplicated sense order (Lexicon.synsets_of): entries
            # that differ only in case ("KB", "kB") are merged under one lower-cased lemma
            rank = {sid: i for i, sid in enumerate(lex.synsets_of(w), 1)}
            for p, sid, key in ss:
                if sid in lex.synsets:
                    senses.append({"l": w, "s": sid, "k": key, "r": rank[sid]})
        c["senses"] = self._batched(_INS_SENSE, senses, batch=2000)
        log(f"  senses {c['senses']} ({time.time() - t0:.0f} s)")
        hyp, hyp_i, mero, sim = [], [], [], set()
        for s in lex.synsets.values():
            for t in s.rels.get("hypernym", []):
                hyp.append({"a": s.sid, "b": t})
            for t in s.rels.get("instance_hypernym", []):
                hyp_i.append({"a": s.sid, "b": t})
            for k in ("mero_part", "mero_member", "mero_substance"):
                for t in s.rels.get(k, []):
                    mero.append({"a": t, "b": s.sid, "k": k.split("_")[1]})
            for k in ("similar", "also"):
                for t in s.rels.get(k, []):
                    a, b = sorted((s.sid, t))
                    sim.add((a, b, k))
        c["hypernymy"] = self._batched(_INS_HYP, hyp, batch=2000) + self._batched(_INS_HYP_I, hyp_i, batch=2000)
        log(f"  hypernymy {c['hypernymy']} ({time.time() - t0:.0f} s)")
        c["meronymy"] = self._batched(_INS_MERO, mero, batch=2000)
        c["similarity"] = self._batched(_INS_SIM, [{"a": a, "b": b, "k": k} for a, b, k in sorted(sim)], batch=2000)
        der = set()
        for key, rels in lex.sense_rels.items():
            for rt, tgt in rels:
                if rt in ("derivation", "pertainym", "participle") and tgt in lex.sense_of:
                    a, b = sorted((key, tgt))
                    der.add((a, b, rt))
        c["derivation"] = self._batched(_INS_DER, [{"a": a, "b": b, "k": k} for a, b, k in sorted(der)], batch=2000)
        log(f"  meronymy {c['meronymy']}, similarity {c['similarity']}, derivation {c['derivation']} "
            f"({time.time() - t0:.0f} s)")
        c["gloss_embeddings"] = self._batched(_INS_GEMB, [{"s": s, "e": v} for s, v in gvec.items()],
                                              vec_key="e", batch=200)
        c["seconds"] = round(time.time() - t0, 1)
        log(f"  gloss embeddings {c['gloss_embeddings']} ({c['seconds']} s)")
        return c

    def add_memories(self, users: dict, lex: Lexicon) -> dict:
        """users: uid -> {"memories": [{"id", "text", "tags"}], "idf": {tag: w}, "df": {tag: n},
        "senses": {tag: synset id}} (tags lemma-normalised)."""
        t0 = time.time()
        c = {}
        c["spaces"] = self._batched(_INS_SPACE, [{"u": u, "n": len(d["memories"])} for u, d in users.items()])
        c["memories"] = self._batched(_INS_MEM, [{"u": u, "id": m["id"], "x": m["text"]}
                                                 for u, d in users.items() for m in d["memories"]])
        c["memory_tags"] = self._batched(_INS_TAG, [{"id": m["id"], "t": t} for d in users.values()
                                                    for m in d["memories"] for t in m["tags"]])
        tags = sorted({t for d in users.values() for m in d["memories"] for t in m["tags"]})
        c["tag_concepts"] = self._batched(_INS_CONCEPT, [{"t": t} for t in tags])
        c["tag_uses"] = self._batched(_INS_USE, [{"u": u, "t": t, "df": int(d["df"][t]), "w": float(w)}
                                                 for u, d in users.items() for t, w in d["idf"].items()])
        c["tag_lemmas"] = self._batched(_INS_TLEMMA, [{"t": t} for t in tags if t in lex.entries])
        c["tag_senses"] = self._batched(_INS_TSENSE, [{"u": u, "t": t, "s": s} for u, d in users.items()
                                                      for t, s in d["senses"].items() if s])
        c["seconds"] = round(time.time() - t0, 1)
        return c

    def define_wsd(self) -> None:
        self.db.query(self.name, WSD_SCHEMA.read_text(encoding="utf-8"), tx="schema")

    def add_wsd(self, emb_rows: list[dict], syn_rows: list[dict], use_rows: list[dict]) -> dict:
        t0 = time.time()
        c = {"mem_embeddings": self._batched(_INS_MEMEMB, emb_rows, vec_key="e", batch=200),
             "mem_synsets": self._batched(_INS_MEMSYN, syn_rows),
             "sense_uses": self._batched(_INS_SENSEUSE, use_rows)}
        c["seconds"] = round(time.time() - t0, 1)
        return c

    # ------------------------------------------------------------------------------------------ read
    def qv(self, query: str, row: dict, vec_key: str):
        """One query with a vector in its given row (the vector sent from the client)."""
        t0 = time.perf_counter()
        res = self.db.query(self.name, query, given_rows_json=rows_json([row], vec_key))
        return res.rows, time.perf_counter() - t0

    def q(self, query: str, rows: Sequence[dict], vec_key: Optional[str] = None):
        t0 = time.perf_counter()
        res = self.db.query(self.name, query, given_rows_json=rows_json(rows, vec_key))
        return res.rows, time.perf_counter() - t0


# ---------------------------------------------------------------------------------------------- relation variant
# S/H with G = 1 for synonyms (the same user sense) and 0.8^d for a user sense that is a hypernym of the other's
# within 2 steps (Python: tam.lex.match.relation_G with RelSpec(hyp_k=2), sense mode "usense"). The edges are
# materialised per user space by TypeQL itself, with the recursive closure function hypernyms_within.
REL_DEFINE = """define
attribute lex_sim, value double;
relation lex_edge, relates space @card(1), relates member @card(2), owns lex_sim @card(1);
entity user_space, plays lex_edge:space;
entity tag_concept, plays lex_edge:member;"""
REL_SYN_EDGES = """match
    $sp isa user_space;
    (space: $sp, concept: $k, synset: $y) isa tag_sense;
    (space: $sp, concept: $u, synset: $y) isa tag_sense;
    $k has tag $tk; $u has tag $tu; $tk < $tu;
insert (space: $sp, member: $k, member: $u) isa lex_edge, has lex_sim 1.0;"""
REL_HYP_EDGES = """match
    $sp isa user_space;
    (space: $sp, concept: $k, synset: $y1) isa tag_sense;
    let $y2, $d in hypernyms_within($y1, 2);
    (space: $sp, concept: $u, synset: $y2) isa tag_sense;
    let $v = 0.8 ^ $d;
insert (space: $sp, member: $k, member: $u) isa lex_edge, has lex_sim == $v;"""
REL_EDGES_OF = """given $u: string;
match $sp isa user_space, has user_key == $u;
    $e isa lex_edge, links (space: $sp, member: $k, member: $x), has lex_sim $v;
    $k has tag $tk; $x has tag $tx; $tk < $tx;
reduce $best = max($v) groupby $tk, $tx;"""
S_REL = """given $id: string;
match
    $a isa memory, has mem_id == $id;
    let $ma = tag_mass($a);
match
    (space: $s, item: $a) isa holding;
    { $a has tag $k; $b isa memory, has tag $k; let $v = 2.0; } or
    { $a has tag $k; $ck isa tag_concept, has tag $k;
      $e isa lex_edge, links (space: $s, member: $ck, member: $cu), has lex_sim $sv;
      $cu has tag $u; $b isa memory, has tag $u; not { $b has tag $k; }; let $v = $sv; } or
    { $a has tag $t2; $c2 isa tag_concept, has tag $t2;
      $e2 isa lex_edge, links (space: $s, member: $c2, member: $ck2), has lex_sim $sv2;
      $ck2 has tag $k; $b isa memory, has tag $k; not { $a has tag $k; }; let $v = $sv2; };
    (space: $s, item: $b) isa holding;
    not { $b is $a; };
reduce $best = max($v) groupby $a, $ma, $b, $k;
match
    (space: $s3, item: $a) isa holding;
    $kc isa tag_concept, has tag $k;
    (space: $s3, concept: $kc) isa tag_use, has tag_idf $w;
    let $p = $best * $w;
reduce $num = sum($p) groupby $a, $ma, $b;
match
    $b has tag $tb;
    $cb isa tag_concept, has tag $tb;
    (space: $s2, item: $b) isa holding;
    (space: $s2, concept: $cb) isa tag_use, has tag_idf $wb;
reduce $mb = sum($wb) groupby $a, $ma, $b, $num;
match let $score = $num / ($ma + $mb);
sort $score desc;
limit {k};
match $b has mem_id $bid;
select $bid, $score;"""


# ---------------------------------------------------------------------------------------------- local-LLM knowledge
LLM_SCHEMA = Path(__file__).with_name("lex_llm.tql")
_INS_WORD_IF_NEW = "given $l: string; match not { $w isa word, has lemma_form == $l; }; insert $n isa word, has lemma_form == $l;"
_INS_ABBR = ("given $a: string, $b: string, $src: string; match $x isa word, has lemma_form == $a; "
             "$y isa word, has lemma_form == $b; insert (short: $x, long: $y) isa abbreviation, has abbr_source == $src;")
_INS_TDEF = ("given $t: string, $d: string, $e: " + VEC + "; match $c isa tag_concept, has tag == $t; "
             "insert $c has tag_definition == $d, has definition_embedding == $e;")
# the expansions of a tag (its own word, or the word of the same string), and the tags carrying an expansion
EXPAND = ("given $t: string; match $w isa word, has lemma_form == $t; "
          "(short: $w, long: $x) isa abbreviation, has abbr_source $src; $x has lemma_form $l; select $l, $src;")
DEF_SEARCH = ("given $q: " + VEC + "; "
              "match let $e, $sc in cosine_similarity_search(definition_embedding, $q, {thr}); sort $sc desc; "
              "limit {fetch}; match $c isa tag_concept, has definition_embedding $e, has tag $t; select $t, $sc;")
