"""Tier 0 with TypeDB as the ranker: datasets in, vectors out, straight into TypeDB.

Loads one prepared dataset's messages and embeddings into a fresh database on the pinned vector build, then
ranks each question's user's messages with the per-user bound cosine shape (bind the user's space first, so
the search scores only that user's messages exactly). The check is that TypeDB ranks exactly as numpy does.

    python -m tam.tier0_typedb locomo_refined [--db tier0_locomo] [--keep]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from tam import config, tier0
from tam.schema import define_schema
from tam.typedb import TypeDB, vector_given, vector_given_json

INSERT_MESSAGES = (
    'given $ukey: string, $mid: string, $c: string, $seq: integer, $e: vector(1024, "float32"); '
    'match $sp isa memory_space, has user_key == $ukey; '
    'insert $m isa chat_source, has message_id == $mid, has speaker "user", has content == $c, has seq == $seq, '
    'has msg_embedding == $e; (owner: $sp, owned: $m) isa ownership;')

PER_USER_RANK = (
    'given $u: string, $q: vector(1024, "float32"); '
    'match $sp isa memory_space, has user_key == $u; '
    '$_ isa ownership, links (owner: $sp, owned: $m); $m isa chat_source, has msg_embedding $e, has message_id $mid; '
    'let $e, $s in cosine_similarity_search(msg_embedding, $q, -1.0); '
    'sort $s desc; limit {k}; select $mid, $s;')


class TypeDBRanker:
    def __init__(self, db: str, client: TypeDB | None = None, batch: int = 200):
        self.db = db
        self.client = client or TypeDB()
        self.batch = batch
        self.by_id: dict[str, tier0.Message] = {}
        self.load_seconds = 0.0
        self.rank_ms: list[float] = []

    def load(self, msgs: list[tier0.Message], vecs: np.ndarray) -> None:
        t0 = time.time()
        c = self.client
        c.recreate_database(self.db)
        define_schema(c, self.db)
        users = list(dict.fromkeys(m.user_id for m in msgs))
        for i in range(0, len(users), 200):
            part = users[i:i + 200]
            c.query(self.db, "insert " + " ".join(
                "$s%d isa memory_space, has user_key %s;" % (j, json.dumps(u)) for j, u in enumerate(part)),
                tx="write")
        for i in range(0, len(msgs), self.batch):
            rows = []
            for m, v in zip(msgs[i:i + self.batch], vecs[i:i + self.batch]):
                rows.append('{"ukey": %s, "mid": %s, "c": %s, "seq": %d, "e": %s}' % (
                    json.dumps(m.user_id), json.dumps(m.mid), json.dumps(m.content), m.order,
                    vector_given_json(v)))
            res = c.query(self.db, INSERT_MESSAGES, tx="write", given_rows_json="[" + ",".join(rows) + "]")
            if len(res.rows) != len(rows):
                raise RuntimeError(f"batch at {i}: inserted {len(res.rows)} of {len(rows)} messages")
        self.by_id = {m.mid: m for m in msgs}
        self.load_seconds = time.time() - t0

    def rank(self, user_id: str, qvec: np.ndarray, k: int) -> list[tuple[tier0.Message, float]]:
        t0 = time.time()
        res = self.client.query(self.db, PER_USER_RANK.format(k=k),
                                given_rows=[{"u": user_id, "q": vector_given(qvec)}])
        self.rank_ms.append((time.time() - t0) * 1000)
        return [(self.by_id[mid], float(s)) for mid, s in zip(res.column("mid"), res.column("s"))]


def compare(dataset: str, db: str, keep: bool = False) -> dict:
    msgs, questions, _ = tier0.load_prepared(dataset)
    emb = tier0.Embedder()
    vecs = emb.embed([m.content for m in msgs])
    qs = [q for q in questions if q["evidence"]]
    qvecs = emb.embed_queries([q["query"] for q in qs])
    ref = tier0.NumpyRanker(msgs, vecs)
    tdb = TypeDBRanker(db)
    tdb.load(msgs, vecs)

    identical, tie_only, differ, max_diff = 0, 0, 0, 0.0
    examples = []
    for q, qv in zip(qs, qvecs):
        a = ref.rank(q["user_id"], qv, tier0.TOP_K)
        b = tdb.rank(q["user_id"], qv, tier0.TOP_K)
        if any(m.user_id != q["user_id"] for m, _ in b):
            raise AssertionError(f"{q['qa_id']}: TypeDB returned another user's message")
        ids_a, ids_b = [m.mid for m, _ in a], [m.mid for m, _ in b]
        diff = max(abs(x - y) for (_, x), (_, y) in zip(a, b)) if a else 0.0
        max_diff = max(max_diff, diff)
        if ids_a == ids_b:
            identical += 1
        elif len(ids_a) == len(ids_b) and diff < 1e-5 and sorted(ids_a[:-1]) == sorted(ids_b[:-1]) or \
                _same_up_to_ties(a, b):
            tie_only += 1
        else:
            differ += 1
            if len(examples) < 5:
                examples.append({"qa_id": q["qa_id"], "first_difference": next(
                    i for i, (x, y) in enumerate(zip(ids_a, ids_b)) if x != y)})
    tok_cache: dict[str, int] = {}
    rows_tdb = [tier0.score_question(q, tdb.rank(q["user_id"], qv, tier0.TOP_K), tok_cache) for q, qv in zip(qs, qvecs)]
    rows_ref = [tier0.score_question(q, ref.rank(q["user_id"], qv, tier0.TOP_K), tok_cache) for q, qv in zip(qs, qvecs)]
    out = {"dataset": dataset, "messages": len(msgs), "users": len(ref.by_user), "questions": len(qs),
           "load_seconds": round(tdb.load_seconds, 1), "load_msgs_per_s": round(len(msgs) / tdb.load_seconds, 1),
           "rank_ms_p50": round(float(np.percentile(tdb.rank_ms, 50)), 1),
           "rank_ms_p95": round(float(np.percentile(tdb.rank_ms, 95)), 1),
           "top100_identical": identical, "top100_same_up_to_ties": tie_only, "top100_differ": differ,
           "max_similarity_diff": max_diff, "examples": examples,
           "summary_typedb": tier0.summarise(rows_tdb)["all"], "summary_numpy": tier0.summarise(rows_ref)["all"]}
    if not keep:
        tdb.client.delete_database(db)
    return out


def _same_up_to_ties(a, b, tol: float = 1e-5) -> bool:
    """Same multiset of (id) within each group of equal similarity, except possibly the cut-off group."""
    if len(a) != len(b):
        return False
    for (ma, sa), (mb, sb) in zip(a, b):
        if abs(sa - sb) > tol:
            return False
    cut = a[-1][1]
    keep_a = sorted(m.mid for m, s in a if s > cut + tol)
    keep_b = sorted(m.mid for m, s in b if s > cut + tol)
    return keep_a == keep_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--db")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    out = compare(args.dataset, args.db or f"tier0_{args.dataset}", args.keep)
    config.RUNS_DIR.joinpath("tier0").mkdir(parents=True, exist_ok=True)
    path = config.RUNS_DIR / "tier0" / f"{args.dataset}_typedb_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
