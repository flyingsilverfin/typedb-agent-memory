"""N3 in TypeDB: load the memory graph (`tam/graph/graph.tql`) and run the expansion traversals as TypeQL.

Every traversal is one pipeline that starts from the user and the question vector, per-user bound (the planner caveat
in server/README.md: the user's messages or memories bind the embedding before the search, so the search is an exact
cosine over that user's items and never a global HNSW walk joined afterwards):

* MEMHOP   the user's memories by cosine, top k -> evidence_of() -> message ids;
* NBRHOP   the user's messages by cosine, top n (or memories, top k) -> the memories that cite them -> edges
           (h_edges / subject_edges / tag_edges, a disjunction) -> the reached memories' evidence; a second hop is a
           second pipeline from the newly reached memories;
* SUBJECT  top n messages -> citing memories -> their subjects (Python votes by seed rank, as the reference) ->
           every memory about the chosen subjects, each with its exact cosine to the question, and its evidence;
* TIMELINE a one-pipeline variant done entirely in TypeQL (subject votes = sum of the seeds' cosines, `reduce`),
           measured for latency only (its vote weighting differs from the reference).

The rows are turned into the same ordered expansion lists as tam/graph/expand.py (ordering, de-duplication and the
score arithmetic happen in Python on the returned rows), so parity is checked list against list.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from tam.typedb import TypeDB, vector_given_json

SCHEMA_PATH = Path(__file__).with_name("graph.tql")
VEC = 'vector(1024, "float32")'
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def rows_json(rows: Sequence[dict], vec_keys: Sequence[str] = ()) -> str:
    out = []
    for r in rows:
        items = []
        for k, v in r.items():
            if k in vec_keys:
                items.append('"%s": %s' % (k, vector_given_json([float(x) for x in v])))
            else:
                items.append("%s: %s" % (json.dumps(k), json.dumps(v, ensure_ascii=False)))
        out.append("{" + ", ".join(items) + "}")
    return "[" + ", ".join(out) + "]"


def ts_string(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return (dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=int(ms))).strftime("%Y-%m-%dT%H:%M:%S.%f")


# ------------------------------------------------------------------------------------------------ load
_INS_SPACE = "given $u: string, $n: integer; insert $s isa memory_space, has user_key == $u, has mem_count == $n;"
_INS_MSG = ("given $u: string, $id: string, $b: string, $sk: string, $seq: integer, $sp: integer, $r: string, "
            "$c: string, $e: " + VEC + "; match $s isa memory_space, has user_key == $u; "
            "insert $m isa message, has message_id == $id, has base_id == $b, has session_key == $sk, has seq == $seq, "
            "has spos == $sp, has speaker == $r, has content == $c, has msg_embedding == $e; "
            "(owner: $s, owned: $m) isa ownership;")
_INS_MSG_T = "given $id: string, $t: datetime; match $m isa message, has message_id == $id; insert $m has said_at == $t;"
_INS_MEM = ("given $u: string, $id: string, $x: string, $k: string, $fk: string, $seq: integer, $cur: boolean, "
            "$e: " + VEC + "; match $s isa memory_space, has user_key == $u; "
            "insert $m isa memory, has mem_id == $id, has mem_text == $x, has mem_kind == $k, has fact_key == $fk, "
            "has mem_seq == $seq, has is_current == $cur, has mem_embedding == $e; (owner: $s, owned: $m) isa ownership;")
_INS_TAG = "given $id: string, $t: string; match $m isa memory, has mem_id == $id; insert $m has tag == $t;"
_INS_DATE = "given $id: string, $d: date; match $m isa memory, has mem_id == $id; insert $m has stated_on == $d;"
_INS_SRC = ("given $id: string, $x: string, $p: integer; match $m isa memory, has mem_id == $id; "
            "$y isa message, has message_id == $x; insert (sourced: $m, evidence: $y) isa sourcing, has cite_pos == $p;")
_INS_SUBJ = ("given $u: string, $k: string, $n: string, $df: integer, $w: double; "
             "match $s isa memory_space, has user_key == $u; "
             "insert $x isa subject, has subject_key == $k, has name == $n, has subj_df == $df, has subj_weight == $w; "
             "(owner: $s, owned: $x) isa ownership;")
_INS_ALIAS = "given $k: string, $a: string; match $x isa subject, has subject_key == $k; insert $x has subj_alias == $a;"
_INS_ABOUT = ("given $id: string, $k: string; match $m isa memory, has mem_id == $id; $x isa subject, "
              "has subject_key == $k; insert (memory: $m, topic: $x) isa about;")
_INS_NBR = ("given $a: string, $b: string, $w: double; match $x isa memory, has mem_id == $a; "
            "$y isa memory, has mem_id == $b; insert (origin: $x, target: $y) isa neighbour, has weight == $w;")
_INS_USE = ("given $u: string, $t: string, $i: double, $df: integer, $w: double; "
            "match $s isa memory_space, has user_key == $u; "
            "insert (space: $s) isa tag_use, has tag == $t, has tag_idf == $i, has tag_df == $df, has tag_weight == $w;")
_INS_PAIR = ("given $u: string, $a: string, $b: string, $n: integer; match $s isa memory_space, has user_key == $u; "
             "insert (space: $s) isa tag_pair, has tag == $a, has tag == $b, has co_count == $n;")
_INS_COSUBJ = ("given $a: string, $b: string, $n: integer; match $x isa subject, has subject_key == $a; "
               "$y isa subject, has subject_key == $b; insert (member: $x, member: $y) isa co_subject, "
               "has co_count == $n;")


TAG_LINK_SCHEMA = """define
relation tag_link,
    relates origin @card(1),
    relates target @card(1),
    owns weight @card(1);
entity memory,
    plays tag_link:origin,
    plays tag_link:target;
fun t_links($a: memory) -> { memory, double }:
    match
        $e isa tag_link, links (origin: $a, target: $b), has weight $w;
        let $v = $w + 0.0;
    return { $b, $v };
"""
_INS_TLINK = ("given $a: string, $b: string, $w: double; match $x isa memory, has mem_id == $a; "
              "$y isa memory, has mem_id == $b; insert (origin: $x, target: $y) isa tag_link, has weight == $w;")


def mem_key(uid: str, mid: str) -> str:
    return "%s/%s" % (uid, mid)


def subj_key(uid: str, name: str) -> str:
    return "%s|%s" % (uid, name)


class GraphDB:
    def __init__(self, client: TypeDB, database: str):
        self.db = client
        self.name = database

    def _batched(self, query: str, rows: list[dict], vec_keys: Sequence[str] = (), batch: int = 500) -> int:
        for i in range(0, len(rows), batch):
            with self.db.transaction(self.name, "write") as tx:
                tx.query(query, given_rows_json=rows_json(rows[i:i + batch], vec_keys), timeout=900)
                tx.commit()
        return len(rows)

    def load(self, ctx, k_nbr: int = 3, floor: float = 0.55, recreate: bool = True) -> dict:
        """Load every user of a tam.graph.runner.Context: messages with vectors, memories with vectors, tags,
        dates, sourcing, subjects, H neighbour edges (top k_nbr at or above floor), tag statistics, co-occurrence."""
        t0 = time.time()
        if recreate:
            self.db.recreate_database(self.name)
            self.db.query(self.name, SCHEMA_PATH.read_text(encoding="utf-8"), tx="schema")
        c: dict = defaultdict(int)
        for uid in ctx.users:
            g = ctx.graph(uid)
            ms, mat, _ = ctx.ix.users[uid]
            c["spaces"] += self._batched(_INS_SPACE, [{"u": uid, "n": g.n}])
            c["messages"] += self._batched(_INS_MSG, [
                {"u": uid, "id": m.mid, "b": m.base, "sk": m.session_id, "seq": m.upos, "sp": m.spos, "r": m.role,
                 "c": m.content, "e": mat[i]} for i, m in enumerate(ms)], vec_keys=("e",), batch=200)
            c["message_times"] += self._batched(_INS_MSG_T, [{"id": m.mid, "t": ts_string(m.timestamp)} for m in ms
                                                             if m.timestamp is not None], batch=1000)
            c["memories"] += self._batched(_INS_MEM, [
                {"u": uid, "id": mem_key(uid, mm.mid), "x": mm.text, "k": mm.kind, "fk": mm.key, "seq": mm.idx,
                 "cur": mm.current, "e": g.X[mm.idx].astype(np.float32)} for mm in g.mems], vec_keys=("e",), batch=200)
            c["memory_tags"] += self._batched(_INS_TAG, [{"id": mem_key(uid, mm.mid), "t": t} for mm in g.mems
                                                         for t in mm.tags], batch=1000)
            c["memory_dates"] += self._batched(_INS_DATE, [{"id": mem_key(uid, mm.mid), "d": d} for mm in g.mems
                                                           for d in dict.fromkeys(mm.stated) if _DATE.match(str(d))],
                                               batch=1000)
            P: dict = defaultdict(list)
            for m in ms:
                P[m.base].append(m)
            c["sourcing"] += self._batched(_INS_SRC, [
                {"id": mem_key(uid, mm.mid), "x": u.mid, "p": p} for mm in g.mems for p, b in enumerate(mm.evidence)
                for u in P.get(b, [])], batch=1000)
            c["subjects"] += self._batched(_INS_SUBJ, [
                {"u": uid, "k": subj_key(uid, s), "n": s, "df": len(js), "w": 1.0 / math.sqrt(len(js))}
                for s, js in g.subj_mems.items()], batch=500)
            c["aliases"] += self._batched(_INS_ALIAS, [{"k": subj_key(uid, s), "a": a}
                                                       for s, al in g.subj_alias.items() for a in al], batch=1000)
            c["about"] += self._batched(_INS_ABOUT, [{"id": mem_key(uid, mm.mid), "k": subj_key(uid, s)}
                                                     for mm in g.mems for s in mm.subjects], batch=1000)
            c["neighbour_edges"] += self._batched(_INS_NBR, [
                {"a": mem_key(uid, mm.mid), "b": mem_key(uid, g.mems[j].mid), "w": float(w)}
                for mm in g.mems for j, w in g.neighbours(mm.idx, k_nbr, floor)], batch=1000)
            mx = max(g.idf.values()) if g.idf else 1.0
            df = {t: len(js) for t, js in g.tag_mems.items()}
            c["tag_uses"] += self._batched(_INS_USE, [{"u": uid, "t": t, "i": float(w), "df": int(df[t]),
                                                       "w": float(w / mx)} for t, w in g.idf.items()], batch=1000)
            c["tag_pairs"] += self._batched(_INS_PAIR, [{"u": uid, "a": a, "b": b, "n": n}
                                                        for (a, b), n in g.tag_cooccurrence(2).items()], batch=1000)
            c["co_subjects"] += self._batched(_INS_COSUBJ, [{"a": subj_key(uid, a), "b": subj_key(uid, b), "n": n}
                                                            for (a, b), n in g.subject_cooccurrence().items()],
                                              batch=1000)
        c["seconds"] = round(time.time() - t0, 1)
        return dict(c)

    def load_tag_links(self, ctx, min_idf: float = 3.0) -> dict:
        """Materialise the shared-rare-tag edges (tag per-user IDF >= min_idf; weight idf / the user's max idf,
        the max over shared tags) as `tag_link` relations, so a traversal reads stored edges instead of joining
        through the shared tag instance (which every user's memories own) at query time."""
        t0 = time.time()
        self.db.query(self.name, TAG_LINK_SCHEMA, tx="schema")
        n = 0
        for uid in ctx.users:
            g = ctx.graph(uid)
            mx = max(g.idf.values()) if g.idf else 1.0
            best: dict = {}
            for t, js in g.tag_mems.items():
                if g.idf.get(t, 0.0) < min_idf:
                    continue
                w = g.idf[t] / mx
                for i in js:
                    for j in js:
                        if i != j and w > best.get((i, j), 0.0):
                            best[(i, j)] = w
            n += self._batched(_INS_TLINK, [{"a": mem_key(uid, g.mems[i].mid), "b": mem_key(uid, g.mems[j].mid),
                                             "w": float(w)} for (i, j), w in best.items()], batch=1000)
        return {"tag_links": n, "min_idf": min_idf, "seconds": round(time.time() - t0, 1)}

    # ------------------------------------------------------------------------------------------ read
    def q(self, query: str, rows: list[dict], vec_keys=("q",)):
        t0 = time.perf_counter()
        res = self.db.query(self.name, query, given_rows_json=rows_json(rows, vec_keys), timeout=120)
        return res.rows, time.perf_counter() - t0


_SEEDS_MSG = """match
    $sp isa memory_space, has user_key == $u;
    $o isa ownership, links (owner: $sp, owned: $x);
    $x isa message, has msg_embedding $e;
    let $e, $sc in cosine_similarity_search(msg_embedding, $q, -1.0);
sort $sc desc;
limit {n};
"""
_SEEDS_MEM = """match
    $sp isa memory_space, has user_key == $u;
    $o isa ownership, links (owner: $sp, owned: $a);
    $a isa memory, has mem_embedding $e;
    let $e, $sc in cosine_similarity_search(mem_embedding, $q, -1.0);
sort $sc desc;
limit {n};
"""
MEMHOP = ("given $u: string, $q: " + VEC + ";\n" + _SEEDS_MEM + """match
    $a has mem_id $aid, has mem_seq $as;
    let $x, $p in evidence_of($a);
    $x has message_id $xid;
select $aid, $as, $sc, $p, $xid;""")


def edge_branches(edges: str, subj_df: int, tag_idf: float) -> str:
    if edges == "T":     # shared rare tags, materialised as tag_link relations (load_tag_links)
        return "let $b, $w in t_links($a);"
    br = []
    if "h" in edges:
        br.append("let $b, $w in h_edges($a);")
    if "s" in edges:
        br.append("let $b, $w in subject_edges($a, %d);" % subj_df)
    if "t" in edges:
        br.append("let $b, $w in tag_edges($a, %r);" % float(tag_idf))
    if len(br) == 1:
        return br[0]
    if edges == "hst":
        return "let $b, $w in hst_edges($a, %d, %r);" % (subj_df, float(tag_idf))
    raise ValueError("edge set %r: one kind or all three" % edges)


def nbrhop_query(seeds: str, n: int, edges: str, subj_df: int, tag_idf: float) -> str:
    """Hop 1 from the seeds, with the reached memories' evidence."""
    head = "given $u: string, $q: " + VEC + ";\n"
    if seeds == "msg":
        head += _SEEDS_MSG.replace("{n}", str(n)) + """match
    $x has message_id $xid, has seq $xs;
    $so isa sourcing, links (sourced: $a, evidence: $x);
"""
        sel = "$xid, $xs, $sc, $aid, $as, $bid, $bs, $w, $p, $yid"
    else:
        head += _SEEDS_MEM.replace("{n}", str(n)) + "match\n"
        sel = "$sc, $aid, $as, $bid, $bs, $w, $p, $yid"
    return head + """    $a has mem_id $aid, has mem_seq $as;
    """ + edge_branches(edges, subj_df, tag_idf) + """
    $b has mem_id $bid, has mem_seq $bs;
    try { let $y, $p in evidence_of($b); $y has message_id $yid; };
select """ + sel + ";"


def hop_query(edges: str, subj_df: int, tag_idf: float) -> str:
    """One more hop from given memories (one given row per memory)."""
    return """given $id: string;
match
    $a isa memory, has mem_id == $id;
    """ + edge_branches(edges, subj_df, tag_idf) + """
    $b has mem_id $bid, has mem_seq $bs;
    try { let $y, $p in evidence_of($b); $y has message_id $yid; };
select $id, $bid, $bs, $w, $p, $yid;"""


def subject_seed_query(seeds: str, n: int) -> str:
    head = "given $u: string, $q: " + VEC + ";\n"
    if seeds == "msg":
        head += _SEEDS_MSG.replace("{n}", str(n)) + """match
    $x has message_id $xid, has seq $xs;
    $so isa sourcing, links (sourced: $a, evidence: $x);
"""
        sel = "$xid, $xs, $sc, $aid, $as, $sk"
    else:
        head += _SEEDS_MEM.replace("{n}", str(n)) + "match\n"
        sel = "$sc, $aid, $as, $sk"
    return head + """    $a has mem_id $aid, has mem_seq $as;
    $ab isa about, links (memory: $a, topic: $s);
    $s has subject_key $sk;
select """ + sel + ";"


SUBJECT_MEMBERS = """given $q: """ + VEC + """, $sk: string;
match
    $s isa subject, has subject_key == $sk;
    $ab isa about, links (memory: $m, topic: $s);
    $m has mem_embedding $e, has mem_id $mid, has mem_seq $ms;
    let $e, $sc in cosine_similarity_search(mem_embedding, $q, -1.0);
    let $x, $p in evidence_of($m);
    $x has message_id $xid;
select $mid, $ms, $sc, $p, $xid;"""

# Entirely in TypeQL: seeds, subject votes (sum of seed cosines), the top subject, its evidence in history order.
TIMELINE = """given $u: string, $q: """ + VEC + """;
""" + _SEEDS_MSG.replace("{n}", "{n}") + """match
    $so isa sourcing, links (sourced: $a, evidence: $x);
    $ab isa about, links (memory: $a, topic: $s);
reduce $votes = sum($sc) groupby $s;
sort $votes desc;
limit 1;
match
    $ab2 isa about, links (memory: $m, topic: $s);
    let $y, $p in evidence_of($m);
    $y has message_id $yid, has seq $ys;
    $s has name $nm;
sort $ys asc;
select $nm, $votes, $yid, $ys;"""

# The seed list alone, as the reference builds it: the top n units with every memory citing each (or none), or the
# top k memories (with or without evidence).
SEED_UNITS = ("given $u: string, $q: " + VEC + ";\n" + _SEEDS_MSG + """match
    $x has message_id $xid, has seq $xs;
    try { $so isa sourcing, links (sourced: $a, evidence: $x); $a has mem_id $aid, has mem_seq $as; };
select $xid, $xs, $sc, $aid, $as;""")
SEED_MEMS = ("given $u: string, $q: " + VEC + ";\n" + _SEEDS_MEM + """match
    $a has mem_id $aid, has mem_seq $as;
select $aid, $as, $sc;""")

# The user's own turns among the top 200 by cosine (the user-turn control; ranked as the vector list).
USER_TURNS = ("given $u: string, $q: " + VEC + ";\n" + _SEEDS_MSG.replace("{n}", "200") + """match
    $x has message_id $xid, has seq $xs, has speaker "user";
select $xid, $xs, $sc;""")

VECTOR_TOP = ("given $u: string, $q: " + VEC + ";\n" + _SEEDS_MSG + "match $x has message_id $xid;\nselect $xid, $sc;")


class TypeDBExpander:
    """The traversals of tam.graph.expand.Expander, run in TypeDB; returns the same expansion lists."""

    def __init__(self, gdb: GraphDB, ex, tag_links: bool = False):
        self.g = gdb
        self.ex = ex                  # the Python expander: Msg objects, Params semantics, merge + assembly
        self.timings: dict = defaultdict(list)
        self.tag_links = tag_links    # read edges "t" (at tag_idf 3.0) from materialised tag_link relations

    def _units(self, uid: str) -> dict:
        return {m.mid: m for m in self.ex.ix.users[uid][0]}

    def _ordered_msgs(self, uid: str, mem_rows: dict, mem_order: list) -> list[tuple]:
        """mem_rows: mem_id -> {(cite_pos, unit id)}; mem_order: [(mem_id, score)] -> [(Msg, score)] with each base
        once, units in citation order then unit order (as Expander.msgs_of with win 0)."""
        U = self._units(uid)
        out, seen = [], set()
        for mid, sc in mem_order:
            by_pos: dict = defaultdict(list)
            for p, xid in mem_rows.get(mid, ()):
                by_pos[p].append(U[xid])
            for p in sorted(by_pos):
                us = sorted(by_pos[p], key=lambda m: m.upos)
                b = us[0].base
                if b in seen:
                    continue
                seen.add(b)
                out.extend((m, sc) for m in us)
        return out

    def memhop(self, uid: str, qv, p) -> list[tuple]:
        rows, t = self.g.q(MEMHOP.replace("{n}", str(p.k_mem)), [{"u": uid, "q": qv}])
        self.timings["memhop"].append(t)
        mem_rows: dict = defaultdict(set)
        score: dict = {}
        for r in rows:
            mem_rows[r["aid"]].add((int(r["p"]), r["xid"]))
            score[r["aid"]] = (float(r["sc"]), int(r["as"]))
        # memories in cosine order; ties by store order (numpy's stable argsort over the store order)
        order = sorted(score, key=lambda a: (-score[a][0], score[a][1]))
        order = [a for a in order if score[a][0] >= p.mem_floor]
        return self._ordered_msgs(uid, mem_rows, [(a, score[a][0]) for a in order])

    def _seeds(self, rows, p) -> list[tuple]:
        """Seed memories in the reference's order with their seed scores, from rows carrying the seed columns."""
        if p.seeds == "mem":
            sc = {}
            for r in rows:
                sc[r["aid"]] = (float(r["sc"]), int(r["as"]))
            order = sorted(sc, key=lambda a: (-sc[a][0], sc[a][1]))
            return [(a, sc[a][0], sc[a][1]) for a in order if sc[a][0] >= p.mem_floor]
        units = {}
        cites: dict = defaultdict(set)
        for r in rows:
            units[r["xid"]] = (float(r["sc"]), int(r["xs"]))
            if r.get("aid") is not None:
                cites[r["xid"]].add((int(r["as"]), r["aid"]))
        out, seen = [], set()
        for rnk, x in enumerate(sorted(units, key=lambda x: (-units[x][0], units[x][1]))):
            for a_s, a in sorted(cites[x]):
                if a not in seen:
                    seen.add(a)
                    out.append((a, 1.0 / (rnk + 1), a_s))
        return out

    def nbrhop(self, uid: str, qv, p) -> list[tuple]:
        n = p.n_seeds if p.seeds == "msg" else p.k_mem
        ek = "T" if (self.tag_links and p.edges == "t" and p.tag_idf == 3.0) else p.edges
        q = nbrhop_query(p.seeds, n, ek, p.subj_df, p.tag_idf)
        rows, t = self.g.q(q, [{"u": uid, "q": qv}])
        self.timings["nbrhop_h1"].append(t)
        srows, t2 = self.g.q((SEED_UNITS if p.seeds == "msg" else SEED_MEMS).replace("{n}", str(n)),
                             [{"u": uid, "q": qv}])
        self.timings["nbrhop_seeds"].append(t2)
        seeds = self._seeds(srows, p)
        sscore = {a: s for a, s, _ in seeds}
        seq = {a: s for a, _, s in seeds}
        edges: dict = defaultdict(dict)        # a -> b -> w (max over kinds)
        ev: dict = defaultdict(set)
        for r in rows:
            a, b, w = r["aid"], r["bid"], float(r["w"])
            seq[b] = int(r["bs"])
            edges[a][b] = max(edges[a].get(b, 0.0), w)
            if r.get("yid") is not None:
                ev[b].add((int(r["p"]), r["yid"]))
        best = {a: (0, -s) for a, s in sscore.items()}
        frontier = list(sscore.items())
        for h in range(1, p.hops + 1):
            if h > 1:
                new = [a for a, _ in frontier if a not in edges]
                if new:
                    rows2, t3 = self.g.q(hop_query(ek, p.subj_df, p.tag_idf), [{"id": a} for a in new], ())
                    self.timings["nbrhop_h%d" % h].append(t3)
                    for r in rows2:
                        a, b, w = r["id"], r["bid"], float(r["w"])
                        seq[b] = int(r["bs"])
                        edges[a][b] = max(edges[a].get(b, 0.0), w)
                        if r.get("yid") is not None:
                            ev[b].add((int(r["p"]), r["yid"]))
            nxt: dict = {}
            for a, sc in frontier:
                for b, w in sorted(edges.get(a, {}).items(), key=lambda x: (-x[1], seq[x[0]])):
                    v = sc * w
                    if v > nxt.get(b, 0.0):
                        nxt[b] = v
            frontier = []
            for b, v in nxt.items():
                if b not in best:
                    best[b] = (h, -v)
                    frontier.append((b, v))
        reached = sorted(((b, hv) for b, hv in best.items() if hv[0] > 0), key=lambda x: (x[1], seq[x[0]]))
        return self._ordered_msgs(uid, ev, [(b, -hv[1]) for b, hv in reached])

    def subject(self, uid: str, qv, p) -> list[tuple]:
        n = p.n_seeds if p.seeds == "msg" else p.k_mem
        rows, t = self.g.q(subject_seed_query(p.seeds, n), [{"u": uid, "q": qv}])
        self.timings["subject_seeds"].append(t)
        # seeds as the reference orders them (all seed memories, with or without subjects)
        srows, t2 = self.g.q((SEED_UNITS if p.seeds == "msg" else SEED_MEMS).replace("{n}", str(n)),
                             [{"u": uid, "q": qv}])
        self.timings["subject_seed_list"].append(t2)
        seeds = self._seeds(srows, p)
        subj: dict = defaultdict(list)
        for r in rows:
            if r["sk"] not in subj[r["aid"]]:
                subj[r["aid"]].append(r["sk"])
        votes: dict = {}
        for rnk, (a, _, _) in enumerate(seeds):
            for sk in subj.get(a, []):
                votes[sk] = votes.get(sk, 0.0) + 1.0 / (rnk + 1)
        prefix = uid + "|"
        top = sorted(votes.items(), key=lambda x: (-x[1], x[0][len(prefix):]))[:p.n_subj]
        if not top:
            return []
        rows2, t3 = self.g.q(SUBJECT_MEMBERS, [{"q": qv, "sk": sk} for sk, _ in top])
        self.timings["subject_members"].append(t3)
        mem_rows: dict = defaultdict(set)
        sc: dict = {}
        for r in rows2:
            mem_rows[r["mid"]].add((int(r["p"]), r["xid"]))
            sc[r["mid"]] = (float(r["sc"]), int(r["ms"]))
        order = sorted(sc, key=lambda a: (-sc[a][0], sc[a][1]))
        return self._ordered_msgs(uid, mem_rows, [(a, sc[a][0]) for a in order])

    def userturn(self, uid: str, qv, p) -> list[tuple]:
        rows, t = self.g.q(USER_TURNS, [{"u": uid, "q": qv}])
        self.timings["userturn"].append(t)
        U = self._units(uid)
        rows.sort(key=lambda r: (-float(r["sc"]), int(r["xs"])))
        return [(U[r["xid"]], float(r["sc"])) for r in rows]

    def expansion(self, uid: str, qv, p) -> list[list]:
        if p.strategy == "userturn":
            return [self.userturn(uid, qv, p)]
        if p.strategy == "ut_memhop":
            return [self.userturn(uid, qv, p), self.memhop(uid, qv, p)]
        if p.strategy == "ut_nbrhop":
            return [self.userturn(uid, qv, p), self.nbrhop(uid, qv, p)]
        if p.strategy == "memhop":
            return [self.memhop(uid, qv, p)]
        if p.strategy == "nbrhop":
            return [self.nbrhop(uid, qv, p)]
        if p.strategy == "subject":
            return [self.subject(uid, qv, p)]
        if p.strategy == "fuse":
            return [self.memhop(uid, qv, p), self.nbrhop(uid, qv, p)]
        raise ValueError(p.strategy)
