"""I10 synthetic benchmarks (no dataset content). Run from the repo root with the venv:

    TAM_TYPEDB_HTTP=http://127.0.0.1:40100 .venv/bin/python repro/I10/bench.py [--reps N] [--json OUT]

Part A: one function called with the SAME argument for every row of a join, vs the inlined pattern, vs calling it
once in an earlier stage. Part B: one item -> shared tag -> items traversal through a shared attribute instance vs
through a relation to a tag entity vs a stored (materialised) item -> item edge. Part C: the project's shape, one tag
shared across 16 spaces with a same-space filter vs per-space keys/edges. Prints medians in ms and the verdicts.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tam.typedb import TypeDB  # noqa: E402

POWER = Path(__file__).resolve().parents[2] / "var" / "power_state"
K = 100                       # weights per hub: mass(hub) sums K values
A_SIZES = [500, 2000, 8000]   # items linked to hub h (h = 1, 2, 3)
B_SIZES = [1000, 4000, 16000] # items sharing tag "g<M>"

SCHEMA_A = """define
attribute id, value integer;
attribute w, value double;
entity hub, owns id @key, owns w @card(0..), plays link:hub;
entity item, owns w @card(0..), plays link:item;
relation link, relates item, relates hub;
fun mass($h: hub) -> double:
  match $h has w $w;
  return sum($w);
fun imass($i: item) -> double:
  match $i has w $w;
  return sum($w);
"""

SCHEMA_B = """define
attribute id, value integer;
attribute tag, value string;
attribute stag, value string;
entity item, owns id @key, owns tag, owns stag, plays tagging:item, plays edge:origin, plays edge:target,
    plays holding:item;
entity tagnode, owns tag @key, plays tagging:tag;
entity space, owns id @key, plays holding:space;
relation tagging, relates item, relates tag;
relation edge, relates origin, relates target;
relation holding, relates space, relates item;
"""

# ---- Part A queries; {h} is the hub id. Every query returns sum = items * mass(hub) = N * 5050.
A_QUERIES = {
    "join_only":      "match $h isa hub, has id {h}; link(item: $i, hub: $h); reduce $n = count;",
    # same stage, the planner binds $h first and calls mass($h) once
    "fn_hoisted":     "match $h isa hub, has id {h}; link(item: $i, hub: $h); let $m = mass($h); reduce $t = sum($m);",
    # same stage, the planner starts from the items (has w 1.0) and calls mass($h) once per row, same $h every time
    "fn_late":        "match $i isa item, has w 1.0; link(item: $i, hub: $h); $h has id {h}; let $m = mass($h); reduce $t = sum($m);",
    # the call in the next stage: once per input row, same $h every time
    "fn_next_stage":  "match $h isa hub, has id {h}; link(item: $i, hub: $h); match let $m = mass($h); reduce $t = sum($m);",
    # the body inlined into the join: N * K rows
    "inlined":        "match $h isa hub, has id {h}; link(item: $i, hub: $h); $h has w $w; reduce $t = sum($w);",
    # the call in an earlier stage, before the fan-out: once
    "fn_prior_stage": "match $h isa hub, has id {h}; let $m = mass($h); match link(item: $i, hub: $h); reduce $t = sum($m);",
    # distinct arguments (each item owns w 1..5): per-row call vs one grouped reduce; sum = N * 15
    "item_fn_per_row": "match $h isa hub, has id {h}; link(item: $i, hub: $h); let $m = imass($i); reduce $t = sum($m);",
    "item_groupby":    "match $h isa hub, has id {h}; link(item: $i, hub: $h); $i has w $w; reduce $m = sum($w) groupby $i; reduce $t = sum($m);",
}

# ---- Part B queries; {p} is the probe item's id. Every query returns n = M (the probe counts itself).
B_QUERIES = {
    "via_attribute": "match $a isa item, has id {p}; $a has tag $t; $b isa item, has tag $t; reduce $n = count;",
    "via_relation":  "match $a isa item, has id {p}; tagging(item: $a, tag: $g); tagging(item: $b, tag: $g); reduce $n = count;",
    "stored_edge":   "match $a isa item, has id {p}; edge(origin: $a, target: $b); reduce $n = count;",
}

# ---- Part C: the project's shape. FAN items share tag "f" across SPACES spaces; count the probe's same-space sharers
# (FAN / SPACES). The first two fan out across all spaces before the holding filter; the last two are scoped.
FAN, SPACES, C_PROBE = 16000, 16, 1_000_000
C_QUERIES = {
    "attribute+filter": "match $a isa item, has id {p}; holding(space: $s, item: $a); $a has tag $t; $b isa item, has tag $t; holding(space: $s, item: $b); reduce $n = count;",
    "relation+filter":  "match $a isa item, has id {p}; holding(space: $s, item: $a); tagging(item: $a, tag: $g); tagging(item: $b, tag: $g); holding(space: $s, item: $b); reduce $n = count;",
    "scoped_attribute": "match $a isa item, has id {p}; $a has stag $t; $b isa item, has stag $t; reduce $n = count;",
    "scoped_edge":      "match $a isa item, has id {p}; edge(origin: $a, target: $b); reduce $n = count;",
}


def wait_power():
    while True:
        try:
            state = POWER.read_text().strip()
        except OSError:
            return
        if state != "paused":
            return
        print("power guard paused; waiting", file=sys.stderr)
        time.sleep(30)


def load_a(db: TypeDB, name: str):
    db.recreate_database(name)
    db.query(name, SCHEMA_A, tx="schema")
    for h, n in enumerate(A_SIZES, start=1):
        db.query(name, "insert $h isa hub, has id %d, %s;" % (h, ", ".join("has w %d.0" % (k + 1) for k in range(K))),
                 tx="write")
        for start in range(0, n, 500):
            m = min(500, n - start)
            body = " ".join("$i%d isa item, has w 1.0, has w 2.0, has w 3.0, has w 4.0, has w 5.0; link(item: $i%d, hub: $h);"
                            % (j, j) for j in range(m))
            db.query(name, "match $h isa hub, has id %d; insert %s" % (h, body), tx="write")


def load_b(db: TypeDB, name: str):
    db.recreate_database(name)
    db.query(name, SCHEMA_B, tx="schema")
    base = 0
    for m in B_SIZES:
        tag = "g%d" % m
        db.query(name, 'insert $g isa tagnode, has tag "%s";' % tag, tx="write")
        for start in range(0, m, 500):
            c = min(500, m - start)
            body = " ".join('$x%d isa item, has id %d, has tag "%s"; tagging(item: $x%d, tag: $g);'
                            % (j, base + start + j, tag, j) for j in range(c))
            db.query(name, 'match $g isa tagnode, has tag "%s"; insert %s' % (tag, body), tx="write")
        db.query(name, 'match $p isa item, has id %d; $x isa item, has tag "%s"; insert edge(origin: $p, target: $x);'
                 % (base, tag), tx="write")  # stored edges probe -> every sharer (itself included)
        base += m
    # Part C: FAN items, tag "f" shared by all, scoped tag "f@<space>", SPACES spaces, per-space stored edges
    db.query(name, 'insert $g isa tagnode, has tag "f";', tx="write")
    per = FAN // SPACES
    for sp in range(SPACES):
        body = " ".join('$x%d isa item, has id %d, has tag "f", has stag "f@%d"; tagging(item: $x%d, tag: $g); '
                        'holding(space: $s, item: $x%d);' % (j, C_PROBE + sp * per + j, sp, j, j) for j in range(per))
        db.query(name, 'match $g isa tagnode, has tag "f"; insert $s isa space, has id %d; %s' % (sp, body), tx="write")
    db.query(name, 'match $p isa item, has id %d; $x isa item, has stag "f@0"; insert edge(origin: $p, target: $x);'
             % C_PROBE, tx="write")


def timed_set(db: TypeDB, name: str, queries: dict, reps: int, warm: int):
    """Median ms and first answer row per query; the queries run interleaved (round robin) so drift hits all alike."""
    rows, times = {}, {k: [] for k in queries}
    for _ in range(warm):
        for k, q in queries.items():
            rows[k] = db.query(name, q).rows
    for _ in range(reps):
        for k, q in queries.items():
            wait_power()
            t0 = time.perf_counter()
            out = db.query(name, q)
            times[k].append((time.perf_counter() - t0) * 1000)
            rows[k] = out.rows
    return {k: (statistics.median(times[k]), (rows[k] or [{}])[0]) for k in queries}


def table(title, sizes, cols, check, out):
    """cols: {size: {label: (ms, row)}}; prints one line per label, one column per size."""
    print("\n" + title)
    print("%-17s" % "" + "".join("%11d" % n for n in sizes))
    for label in cols[sizes[0]]:
        cells = []
        for n in sizes:
            ms, row = cols[n][label]
            val = row.get("t", row.get("n"))
            ok = check(label, n, val)
            out.setdefault(label, {})[n] = {"ms": round(ms, 2), "value": val, "ok": ok}
            cells.append("%9.1f%s" % (ms, "  " if ok else " !"))
        print("%-17s" % label + "".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--json")
    ap.add_argument("--no-load", action="store_true")
    ap.add_argument("--cleanup", action="store_true", help="delete the two databases at the end")
    args = ap.parse_args()
    db = TypeDB()
    print("version:", json.dumps(db.version()))
    wait_power()
    if not args.no_load:
        t0 = time.time()
        load_a(db, "i10_fn")
        t1 = time.time()
        load_b(db, "i10_join")
        print("load A %.1f s, B %.1f s" % (t1 - t0, time.time() - t1))
    res = {"version": db.version(), "A": {}, "B": {}, "C": {}}

    def check_a(label, n, val):
        expect = n if label == "join_only" else n * 15.0 if label.startswith("item_") else n * 5050.0
        return val is not None and abs(float(val) - expect) < 1e-6 * expect

    cols = {n: timed_set(db, "i10_fn", {k: q.format(h=h) for k, q in A_QUERIES.items()}, args.reps, args.warm)
            for h, n in enumerate(A_SIZES, start=1)}
    table("A: mass(hub) sums %d weights; every row carries the same hub (median ms, %d reps; columns = rows)"
          % (K, args.reps), A_SIZES, cols, check_a, res["A"])

    base, b = {}, 0
    for m in B_SIZES:
        base[m], b = b, b + m
    cols = {m: timed_set(db, "i10_join", {k: q.format(p=base[m]) for k, q in B_QUERIES.items()}, args.reps, args.warm)
            for m in B_SIZES}
    table("B: one item -> its tag -> every item sharing it (median ms, %d reps; columns = sharers)" % args.reps,
          B_SIZES, cols, lambda label, m, val: val == m, res["B"])

    cols = {FAN: timed_set(db, "i10_join", {k: q.format(p=C_PROBE) for k, q in C_QUERIES.items()}, args.reps,
                           args.warm)}
    table("C: %d items in %d spaces share one tag; count the probe's same-space sharers (median ms, %d reps)"
          % (FAN, SPACES, args.reps), [FAN], cols, lambda label, m, val: val == FAN // SPACES, res["C"])

    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    verdict(res)
    if args.cleanup:
        db.delete_database("i10_fn")
        db.delete_database("i10_join")


def verdict(res):
    a, b, c = res["A"], res["B"], res["C"]
    n, m = A_SIZES[-1], B_SIZES[-1]
    ms = lambda part, label, k: part[label][k]["ms"]  # noqa: E731
    correct = all(v["ok"] for part in (a, b) for row in part.values() for v in row.values()) and \
        all(v[FAN]["ok"] for v in c.values())
    once = max(ms(a, "fn_hoisted", n), ms(a, "fn_prior_stage", n))
    per_row = min(ms(a, "fn_late", n), ms(a, "fn_next_stage", n))
    scale = ms(a, "fn_next_stage", n) / ms(a, "fn_next_stage", A_SIZES[0])
    a_rep = per_row > 10 * once and scale > 8
    print("\nresults correct (every query returned the expected value): %s" % correct)
    print("I10(a) %s: mass($h) with the same $h on %d rows takes %.0f ms (same stage, late) / %.0f ms (next stage), "
          "vs %.0f ms / %.0f ms when called once (hoisted / prior stage); %.3f ms per repeated call; "
          "x%.1f from %d to %d rows (no per-argument caching)"
          % ("REPRODUCED" if a_rep else "NOT REPRODUCED", n, ms(a, "fn_late", n), ms(a, "fn_next_stage", n),
             ms(a, "fn_hoisted", n), ms(a, "fn_prior_stage", n),
             (ms(a, "fn_next_stage", n) - ms(a, "fn_prior_stage", n)) / n, scale, A_SIZES[0], n))
    attr, rel = ms(b, "via_attribute", m), ms(b, "via_relation", m)
    fattr, frel = c["attribute+filter"][FAN]["ms"], c["relation+filter"][FAN]["ms"]
    b_rep = attr > 1.5 * rel or fattr > 1.5 * frel  # the project saw 1.6x (124 vs 79 ms) and 1.9x (191 vs 99 ms)
    print("I10(b) %s: item -> shared tag -> %d items: via shared attribute %.1f ms, via relation %.1f ms, "
          "stored one-hop edge %.1f ms; across %d spaces with a scope filter: attribute %.1f ms, relation %.1f ms"
          % ("REPRODUCED" if b_rep else "NOT REPRODUCED", m, attr, rel, ms(b, "stored_edge", m), SPACES, fattr, frel))
    print("RESULT: %s" % ("REPRODUCED" if (a_rep or b_rep) else "NOT REPRODUCED")
          + " (a: %s, b: %s)" % ("reproduced" if a_rep else "not reproduced", "reproduced" if b_rep else "not reproduced"))


if __name__ == "__main__":
    main()
