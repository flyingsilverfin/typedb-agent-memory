"""I9: concurrent inserts of the same long string attribute value conflict at commit ([STC2]).

    .venv/bin/python repro/I9/i9.py minimal            # L=16 vs L=17, 4 overlapping write txs (run.sh uses this)
    .venv/bin/python repro/I9/i9.py sweep [--n 4]      # every length 8..64, five variants, conflicts per length
    .venv/bin/python repro/I9/i9.py soak               # 4 threaded writers with retries, as an application sees it
    .venv/bin/python repro/I9/i9.py vector             # alpha only: the same check for an equal vector value

The server is the one at TAM_TYPEDB_HTTP (admin/password). Each mode recreates its own database (i9_*).
"Overlapping" means: open N write transactions, run one query in each, then commit them one by one. All N snapshots
are taken before any commit, so the outcome is deterministic: the first commit wins, and each later one either
commits or fails with STC2.
"""
from __future__ import annotations

import argparse
import random
import secrets
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tam.typedb import TypeDB, TypeDBError  # noqa: E402

MIN_SCHEMA = """define
  attribute name, value string;
  entity item, owns name;"""

SWEEP_SCHEMA = """define
  attribute name, value string;
  entity item, owns name, plays link:item;
  entity hub, owns name, plays link:hub;
  relation link, relates hub, relates item;"""


def fresh(length: int) -> str:
    """A string of exactly `length` bytes (ASCII hex) that is not in the database yet."""
    return secrets.token_hex(length)[:length]


def setup(db: TypeDB, name: str, schema: str) -> None:
    db.recreate_database(name)
    db.query(name, schema, tx="schema")


def overlap(db: TypeDB, database: str, queries: list[str]) -> list[TypeDBError | None]:
    """Open one write transaction per query, run each query, then commit in order. None = committed."""
    txs = [db.transaction(database, "write") for _ in queries]
    for tx, q in zip(txs, queries):
        tx.query(q)
    out: list[TypeDBError | None] = []
    for tx in txs:
        try:
            tx.commit()
            out.append(None)
        except TypeDBError as e:
            out.append(e)
        finally:
            tx.close()
    return out


def stc2(results: list[TypeDBError | None]) -> int:
    return sum(1 for r in results if r is not None and r.has("STC2"))


def other_errors(results: list[TypeDBError | None]) -> list[TypeDBError]:
    return [r for r in results if r is not None and not r.has("STC2")]


def count_items(db: TypeDB, database: str, value: str) -> int:
    res = db.query(database, 'match $x isa item, has name "%s"; reduce $n = count;' % value)
    return int(res.scalar("n"))


# ------------------------------------------------------------------------------------------------ minimal
def minimal(db: TypeDB, n: int) -> int:
    database = "i9_min"
    setup(db, database, MIN_SCHEMA)
    print("version:", db.version())
    print("schema:\n" + MIN_SCHEMA)
    rows = {}
    first_error = None
    for length in (16, 17):
        v = fresh(length)
        q = 'insert $x isa item, has name "%s";' % v
        res = overlap(db, database, [q] * n)
        rows[length] = stc2(res)
        print("\nL=%d  query (x%d overlapping write transactions): %s" % (length, n, q))
        print("      commits ok: %d   STC2 conflicts: %d   items now owning the value: %d"
              % (sum(r is None for r in res), rows[length], count_items(db, database, v)))
        for e in other_errors(res):
            print("      unexpected error:", e)
        if first_error is None:
            first_error = next((r for r in res if r is not None and r.has("STC2")), None)
    if first_error is not None:
        print("\nverbatim error (commit of the 2nd transaction):\n  code=%s\n  message=%s"
              % (first_error.code, first_error.message))
    # control: the same 17-byte value already committed before the transactions open -> no conflict
    v = fresh(17)
    db.query(database, 'insert $s isa item, has name "%s";' % v, tx="write")
    res = overlap(db, database, ['insert $x isa item, has name "%s";' % v] * n)
    print("\ncontrol L=17, value committed BEFORE the %d transactions open: STC2 conflicts: %d" % (n, stc2(res)))
    reproduced = rows[16] == 0 and rows[17] == n - 1
    print("\n%s: L=16 -> %d/%d conflicts, L=17 -> %d/%d conflicts (new value, %d overlapping inserts)"
          % ("REPRODUCED" if reproduced else "NOT REPRODUCED", rows[16], n - 1, rows[17], n - 1, n))
    db.delete_database(database)
    return 0 if reproduced else 1


# ------------------------------------------------------------------------------------------------ sweep
def sweep(db: TypeDB, n: int, lengths: list[int]) -> None:
    database = "i9_sweep"
    setup(db, database, SWEEP_SCHEMA)
    print("version:", db.version())
    print("N=%d overlapping write transactions per cell; a cell is the number of STC2 commit failures (max %d)."
          % (n, n - 1))
    print("insert:   each tx  insert $x isa item, has name V;         (V new, same in all txs)")
    print("put:      each tx  put $x isa item, has name V;            (V new, same in all txs); items = owners after")
    print("existing: each tx  insert $x isa item, has name V;         (V committed earlier by a hub)")
    print("hub-link: each tx  match $h isa hub, has name V; insert $x isa item; link (hub: $h, item: $x);")
    print("distinct: each tx  insert $x isa item, has name V_i;       (V_i new, different, same first 8 bytes)")
    print("\n  L | insert | put (items) | existing | hub-link | distinct")
    summary: dict[str, list[int]] = {k: [] for k in ("insert", "put", "existing", "hub-link", "distinct")}
    for length in lengths:
        cells = {}
        v = fresh(length)
        cells["insert"] = stc2(overlap(db, database, ['insert $x isa item, has name "%s";' % v] * n))
        v = fresh(length)
        res = overlap(db, database, ['put $x isa item, has name "%s";' % v] * n)
        cells["put"] = stc2(res)
        put_items = count_items(db, database, v)
        v = fresh(length)
        db.query(database, 'insert $h isa hub, has name "%s";' % v, tx="write")
        cells["existing"] = stc2(overlap(db, database, ['insert $x isa item, has name "%s";' % v] * n))
        cells["hub-link"] = stc2(overlap(db, database, [
            'match $h isa hub, has name "%s"; insert $x isa item; link (hub: $h, item: $x);' % v] * n))
        base = fresh(8)
        values = [(base + fresh(length))[:length] if length > 8 else fresh(length) for _ in range(n)]
        cells["distinct"] = stc2(overlap(db, database, ['insert $x isa item, has name "%s";' % x for x in values]))
        for k, c in cells.items():
            summary[k].append(c)
        print("%3d | %6d | %3d (%d)     | %8d | %8d | %8d"
              % (length, cells["insert"], cells["put"], put_items, cells["existing"], cells["hub-link"],
                 cells["distinct"]))
    # bytes, not characters: 'é' is 2 bytes in UTF-8
    print("\nUTF-8 check (insert, new value of k x 'é'):")
    for k in (8, 9):
        v = "é" * (k - 1) + random.choice("áíóú")
        c = stc2(overlap(db, database, ['insert $x isa item, has name "%s";' % v] * n))
        print("  %d chars = %d bytes: %d STC2" % (k, len(v.encode()), c))
    for k, cells in summary.items():
        bad = [length for length, c in zip(lengths, cells) if c]
        print("%-9s conflicting lengths: %s" % (k, "%d..%d (%d of %d)" % (min(bad), max(bad), len(bad), len(lengths))
                                               if bad else "none"))
    db.delete_database(database)


# ------------------------------------------------------------------------------------------------ soak
def soak(db: TypeDB, writers: int, rounds: int) -> None:
    """Threaded writers with retries, the way an application sees it. Each round, all writers start together
    (barrier) and each commits one transaction, retrying on STC2 with jittered backoff."""
    database = "i9_soak"
    setup(db, database, SWEEP_SCHEMA)
    print("version:", db.version())
    hub_value = fresh(64)
    db.query(database, 'insert $h isa hub, has name "%s";' % hub_value, tx="write")
    const_value = fresh(64)

    def run(label: str, query_for_round) -> None:
        retries = [0] * writers
        barrier = threading.Barrier(writers)
        errors: list[str] = []

        def writer(w: int) -> None:
            for r in range(rounds):
                barrier.wait()
                q = query_for_round(r, w)
                for attempt in range(20):
                    try:
                        with db.transaction(database, "write") as tx:
                            tx.query(q)
                            tx.commit()
                        break
                    except TypeDBError as e:
                        if not e.has("STC2"):
                            errors.append(str(e))
                            return
                        retries[w] += 1
                        time.sleep(random.uniform(0.001, 0.01) * (attempt + 1))

        t0 = time.perf_counter()
        threads = [threading.Thread(target=writer, args=(w,)) for w in range(writers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        print("%-58s commits %4d  STC2 retries %4d  (%.1fs)%s" % (
            label, writers * rounds, sum(retries), time.perf_counter() - t0,
            "  ERRORS: %s" % errors[:1] if errors else ""))

    per_round16 = [fresh(16) for _ in range(rounds)]
    per_round17 = [fresh(17) for _ in range(rounds)]
    per_round64 = [fresh(64) for _ in range(rounds)]
    print("%d writers x %d rounds, all writers of a round start together:" % (writers, rounds))
    run("same NEW 16-byte value per round (inline)",
        lambda r, w: 'insert $x isa item, has name "%s";' % per_round16[r])
    run("same NEW 17-byte value per round (hashed)",
        lambda r, w: 'insert $x isa item, has name "%s";' % per_round17[r])
    run("same NEW 64-byte value per round (hashed)",
        lambda r, w: 'insert $x isa item, has name "%s";' % per_round64[r])
    run("one constant 64-byte value for all rounds (new in round 0)",
        lambda r, w: 'insert $x isa item, has name "%s";' % const_value)
    run("link to a hub that owns a 64-byte value (committed)",
        lambda r, w: 'match $h isa hub, has name "%s"; insert $x isa item; link (hub: $h, item: $x);' % hub_value)
    db.delete_database(database)


# ------------------------------------------------------------------------------------------------ vector (alpha only)
def vector(db: TypeDB, n: int) -> None:
    """Vector attributes (alpha build only): the same check for an equal vector value, new and pre-existing."""
    database = "i9_vec"
    db.recreate_database(database)
    db.query(database, 'define attribute emb, value vector(4, "float32") @index(hnsw:cosine); '
                       'entity item, owns emb;', tx="schema")
    print("version:", db.version())

    def literal() -> str:
        return 'vector([%s], "float32")' % ", ".join("%.6f" % random.random() for _ in range(4))

    v = literal()
    print("new vector, %d overlapping inserts: STC2 %d" % (
        n, stc2(overlap(db, database, ["insert $x isa item, has emb %s;" % v] * n))))
    v = literal()
    db.query(database, "insert $s isa item, has emb %s;" % v, tx="write")
    print("vector committed before the transactions open, %d overlapping inserts: STC2 %d" % (
        n, stc2(overlap(db, database, ["insert $x isa item, has emb %s;" % v] * n))))
    db.delete_database(database)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("minimal", "sweep", "soak", "vector"))
    ap.add_argument("--n", type=int, default=4, help="overlapping transactions (minimal, sweep)")
    ap.add_argument("--lengths", default="8-64", help="sweep lengths in bytes, e.g. 8-64 or 15,16,17,24")
    ap.add_argument("--writers", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=25)
    a = ap.parse_args()
    db = TypeDB()
    if a.mode == "minimal":
        return minimal(db, a.n)
    if a.mode == "sweep":
        if "-" in a.lengths:
            lo, hi = map(int, a.lengths.split("-"))
            lengths = list(range(lo, hi + 1))
        else:
            lengths = [int(x) for x in a.lengths.split(",")]
        sweep(db, a.n, lengths)
        return 0
    if a.mode == "vector":
        vector(db, a.n)
        return 0
    soak(db, a.writers, a.rounds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
