"""T1 in TypeDB: load memories with tag sets (`tam/tags/tags.tql`) and query neighbours by weighted tag overlap.

* Tags are one shared `tag` attribute instance per distinct string: every memory carrying "deadline" owns the same
  instance, and so does the `tag_concept` that holds its embedding.
* Per-user weights live in `tag_use` (space, concept) with `tag_df` and `tag_idf`; `df` is recomputed by a grouped
  count in TypeQL and checked (`check_df`), and so is the IDF (TypeQL has no `ln`, so the check uses
  ln x ~ n (x^(1/2n) - x^(-1/2n)), n = 1e5, accurate to ~1e-9 for these magnitudes).
* E (weighted Dice) is one pipeline: a shared-tag join with a grouped sum per neighbour, then the two masses
  (schema function `tag_mass`), sort, limit (`EXACT`).
* Soft matching: near-synonym edges `tag_similar` are materialised from the HNSW index (two-stage lookup per tag, the
  query vector sent from the client, stage 1 the search alone, as server/README.md prescribes), then S is a pure
  join over the edges with grouped max and sum reduces (`SOFT`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from tam.typedb import TypeDB, vector_given_json

SCHEMA_PATH = Path(__file__).with_name("tags.tql")
VEC = 'vector(1024, "float32")'


def rows_json(rows: Sequence[dict], vec_key: Optional[str] = None) -> str:
    out = []
    for r in rows:
        items = []
        for k, v in r.items():
            if k == vec_key:
                items.append('"%s": %s' % (k, vector_given_json([float(x) for x in v])))
            else:
                items.append("%s: %s" % (json.dumps(k), json.dumps(v, ensure_ascii=False)))
        out.append("{" + ", ".join(items) + "}")
    return "[" + ", ".join(out) + "]"


_INS_SPACE = "given $u: string, $n: integer; insert $s isa user_space, has user_key == $u, has mem_count == $n;"
_INS_MEM = ("given $u: string, $id: string, $x: string, $sl: string; match $s isa user_space, has user_key == $u; "
            "insert $m isa memory, has mem_id == $id, has mem_text == $x, has mem_slot == $sl; "
            "(space: $s, item: $m) isa holding;")
_INS_TAG = "given $id: string, $t: string; match $m isa memory, has mem_id == $id; insert $m has tag == $t;"
_INS_CONCEPT = "given $t: string, $e: " + VEC + "; insert $c isa tag_concept, has tag == $t, has tag_embedding == $e;"
_INS_USE = ("given $u: string, $t: string, $df: integer, $w: double; match $s isa user_space, has user_key == $u; "
            "$c isa tag_concept, has tag == $t; "
            "insert (space: $s, concept: $c) isa tag_use, has tag_df == $df, has tag_idf == $w;")
_INS_SIM = ("given $x: string, $y: string, $v: double; match $a isa tag_concept, has tag == $x; "
            "$b isa tag_concept, has tag == $y; insert (member: $a, member: $b) isa tag_similar, has similarity == $v;")

# Stage 1: the search alone (attribute unbound: HNSW); stage 2: the hits' concepts.
TAG_SEARCH = ("given $q: " + VEC + "; "
              "match let $e, $sc in cosine_similarity_search(tag_embedding, $q, {thr}); sort $sc desc; limit {fetch}; "
              "match $c isa tag_concept, has tag_embedding $e, has tag $t; select $t, $sc;")

# Grouped document frequency of every tag of one user, and N.
DF = ("given $u: string; match $s isa user_space, has user_key == $u; (space: $s, item: $m) isa holding; "
      "$m has tag $t; reduce $df = count groupby $t;")
# Stored idf against ln(N / df) recomputed in TypeQL (no ln: n (x^(1/2n) - x^(-1/2n)), n = 1e5).
IDF_CHECK = ("given $u: string; match $s isa user_space, has user_key == $u, has mem_count $n; "
             "$use isa tag_use, links (space: $s, concept: $c), has tag_df $df, has tag_idf $w; $c has tag $t; "
             "let $x = $n / $df; let $ln = 100000.0 * ($x ^ 0.000005 - $x ^ (0.0 - 0.000005)); "
             "let $err = $ln - $w; select $t, $w, $ln, $err;")

# E: weighted Dice, one pipeline. Stage 1 computes A's mass once (a function call per row of the join costs ~0.4 ms
# per candidate); stage 2 is the shared-tag join with a grouped sum of the shared tags' per-user IDF per neighbour B;
# stage 3 is B's mass as a grouped sum (cheaper than calling tag_mass per candidate); then the score and the top k.
_MASS_B = """match
    $b has tag $tb;
    $cb isa tag_concept, has tag $tb;
    (space: $s2, item: $b) isa holding;
    (space: $s2, concept: $cb) isa tag_use, has tag_idf $wb;
reduce $mb = sum($wb) groupby {carry};"""
EXACT = """given $id: string;
match
    $a isa memory, has mem_id == $id;
    let $ma = tag_mass($a);
match
    (space: $s, item: $a) isa holding;
    $a has tag $t;
    $c isa tag_concept, has tag $t;
    (space: $s, concept: $c) isa tag_use, has tag_idf $w;
    $b isa memory, has tag $t;
    (space: $s, item: $b) isa holding;
    not { $b is $a; };
reduce $shared = sum($w) groupby $a, $ma, $b;
""" + _MASS_B.replace("{carry}", "$a, $ma, $b, $shared") + """
match let $score = 2.0 * $shared / ($ma + $mb);
sort $score desc;
limit {k};
match $b has mem_id $bid;
select $bid, $score;"""

# S at tau: soft weighted Dice over the materialised near-synonym edges, as one pipeline. The numerator
# A->B + B->A is one sum over three disjoint kinds of terms, keyed by the tag k they weigh:
#   k in A and B (the same tag): 2 * idf(k)   (it counts once in each direction);
#   k in A only: idf(k) * its best edge to a tag of B;   k in B only: idf(k) * its best edge to a tag of A.
# So one row stream, a grouped max per (B, k), the per-user idf of k, a grouped sum per B, then B's mass.
# Shapes that were slower or broke on this snapshot: per-candidate query-local functions (~3.4 s); a second stage
# re-joining A's tags with B bound (~0.5 s: the A-side expansion is redone per candidate); the idf lookup inside the
# disjunction stage (+180 ms); `{ $x is $y; ... } or { ... }` (QPL1 planner error); and a four-branch disjunction
# with `let $d = 1;` integer markers, which panicked the server (immediate_executor.rs:611, "range end index 30 out
# of range for slice of length 16").
SOFT = """given $id: string;
match
    $a isa memory, has mem_id == $id;
    let $ma = tag_mass($a);
match
    (space: $s, item: $a) isa holding;
    { $a has tag $k; $b isa memory, has tag $k; let $v = 2.0; } or
    { $a has tag $k; $ck isa tag_concept, has tag $k;
      $e isa tag_similar, links (member: $ck, member: $cu), has similarity $sv; $sv >= {tau};
      $cu has tag $u; $b isa memory, has tag $u; not { $b has tag $k; }; let $v = $sv; } or
    { $a has tag $t2; $c2 isa tag_concept, has tag $t2;
      $e2 isa tag_similar, links (member: $c2, member: $ck2), has similarity $sv2; $sv2 >= {tau};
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
""" + _MASS_B.replace("{carry}", "$a, $ma, $b, $num") + """
match let $score = $num / ($ma + $mb);
sort $score desc;
limit {k};
match $b has mem_id $bid;
select $bid, $score;"""


class TagDB:
    def __init__(self, client: TypeDB, database: str = "tags"):
        self.db = client
        self.name = database

    def _batched(self, query: str, rows: list[dict], vec_key: Optional[str] = None, batch: int = 500) -> int:
        for i in range(0, len(rows), batch):
            with self.db.transaction(self.name, "write") as tx:
                tx.query(query, given_rows_json=rows_json(rows[i:i + batch], vec_key), timeout=600)
                tx.commit()
        return len(rows)

    def create(self, users: dict, tag_vecs: dict[str, np.ndarray]) -> dict:
        """users: uid -> {"memories": [{"id", "text", "slot", "tags"}], "idf": {tag: w}, "df": {tag: n}}."""
        t0 = time.time()
        self.db.recreate_database(self.name)
        self.db.query(self.name, SCHEMA_PATH.read_text(encoding="utf-8"), tx="schema")
        counts = {}
        counts["spaces"] = self._batched(_INS_SPACE, [{"u": u, "n": len(d["memories"])} for u, d in users.items()])
        counts["memories"] = self._batched(_INS_MEM, [{"u": u, "id": m["id"], "x": m["text"], "sl": m["slot"]}
                                                      for u, d in users.items() for m in d["memories"]])
        counts["memory_tags"] = self._batched(_INS_TAG, [{"id": m["id"], "t": t} for d in users.values()
                                                         for m in d["memories"] for t in m["tags"]], batch=1000)
        tags = sorted({t for d in users.values() for m in d["memories"] for t in m["tags"]})
        counts["tag_concepts"] = self._batched(_INS_CONCEPT, [{"t": t, "e": tag_vecs[t]} for t in tags],
                                               vec_key="e", batch=200)
        counts["tag_uses"] = self._batched(_INS_USE, [{"u": u, "t": t, "df": int(d["df"][t]), "w": float(w)}
                                                      for u, d in users.items() for t, w in d["idf"].items()],
                                           batch=1000)
        counts["seconds"] = round(time.time() - t0, 1)
        return counts

    def add_similar(self, edges: list[tuple[str, str, float]]) -> int:
        return self._batched(_INS_SIM, [{"x": a, "y": b, "v": float(v)} for a, b, v in edges], batch=1000)

    # ------------------------------------------------------------------------------------------ read
    def search_tags(self, qvec: Sequence[float], threshold: float, fetch: int = 200) -> tuple[list, float]:
        q = TAG_SEARCH.format(thr=repr(float(threshold)), fetch=int(fetch))
        t0 = time.perf_counter()
        res = self.db.query(self.name, q, given_rows_json='[{"q": %s}]' % vector_given_json([float(x) for x in qvec]))
        return [(r["t"], float(r["sc"])) for r in res.rows], time.perf_counter() - t0

    def df(self, uid: str) -> dict[str, int]:
        res = self.db.query(self.name, DF, given_rows_json=rows_json([{"u": uid}]))
        return {r["t"]: int(r["df"]) for r in res.rows}

    def idf_check(self, uid: str) -> list[dict]:
        return self.db.query(self.name, IDF_CHECK, given_rows_json=rows_json([{"u": uid}])).rows

    def exact(self, mem_id: str, k: int = 10) -> tuple[list[tuple[str, float]], float]:
        t0 = time.perf_counter()
        res = self.db.query(self.name, EXACT.replace("{k}", str(int(k))), given_rows_json=rows_json([{"id": mem_id}]))
        return [(r["bid"], float(r["score"])) for r in res.rows], time.perf_counter() - t0

    def soft(self, mem_id: str, tau: float, k: int = 10) -> tuple[list[tuple[str, float]], float]:
        q = SOFT.replace("{k}", str(int(k))).replace("{tau}", repr(float(tau)))
        t0 = time.perf_counter()
        res = self.db.query(self.name, q, given_rows_json=rows_json([{"id": mem_id}]))
        return [(r["bid"], float(r["score"])) for r in res.rows], time.perf_counter() - t0


def same_up_to_ties(db_top: list[tuple[str, float]], py_scores: dict[str, float], k: int,
                    eps: float = 1e-6) -> tuple[bool, str]:
    """TypeDB's top-k equals Python's up to ties: the same score list (within eps); every memory Python scores
    strictly above the k-th score is in TypeDB's list; every TypeDB member has Python score within eps of the score
    TypeDB gave it."""
    py_sorted = sorted(((s, m) for m, s in py_scores.items() if s > 0), reverse=True)[:k]
    if len(db_top) != len(py_sorted):
        return False, f"length {len(db_top)} vs {len(py_sorted)}"
    for (m, s), (ps, _) in zip(db_top, py_sorted):
        if abs(s - ps) > eps:
            return False, f"score {m} {s:.6f} vs python rank score {ps:.6f}"
        if abs(py_scores.get(m, 0.0) - s) > eps:
            return False, f"{m}: typedb {s:.6f} python {py_scores.get(m, 0.0):.6f}"
    if py_sorted:
        kth = py_sorted[-1][0]
        must = {m for m, s in py_scores.items() if s > kth + eps}
        got = {m for m, _ in db_top}
        if not must <= got:
            return False, f"missing {sorted(must - got)[:3]}"
    return True, ""
