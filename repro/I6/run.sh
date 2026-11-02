#!/usr/bin/env bash
# I6: a variable bound in only one branch of a disjunction is not part of its answers, so rows that differ only in
# it collapse and `reduce sum/count` comes out lower than the printed rows suggest.
#   bash repro/I6/run.sh alpha|release
# Starts that build via server.ctl (development mode), runs the repro in a fresh database `i6`,
# prints REPRODUCED / NOT REPRODUCED with the evidence, then deletes the database and stops the server.
set -u
ROOT=/home/user/typedb-agent-memory
BUILD=${1:-}
case "$BUILD" in
  alpha)
    export TAM_VAR_DIR=$ROOT/var/repro/I6/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40060 TAM_TYPEDB_GRPC=127.0.0.1:41060
    unset TAM_TYPEDB_DIST ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I6/release TAM_TYPEDB_HTTP=http://127.0.0.1:40065 TAM_TYPEDB_GRPC=127.0.0.1:41065 ;;
  *) echo "usage: bash $0 alpha|release" >&2; exit 2 ;;
esac

# The power guard SIGSTOPs TypeDB and .venv python on low battery: wait until it is running again.
while [ "$(cat "$ROOT/var/power_state" 2>/dev/null || echo running)" != "running" ]; do
  echo "power_state=$(cat "$ROOT/var/power_state"); waiting 30 s"; sleep 30
done

cd "$ROOT" || exit 2
stop_server() { .venv/bin/python -m server.ctl stop; }
trap stop_server EXIT
.venv/bin/python -m server.ctl start || exit 1
echo "GET /v1/version: $(curl -s "$TAM_TYPEDB_HTTP/v1/version")"

.venv/bin/python - <<'PY'
from tam.typedb import TypeDB

DB = "i6"
db = TypeDB()
db.recreate_database(DB)
SCHEMA = "define attribute val, value integer; entity a, owns val; entity b, owns val;"
DATA = "insert $a1 isa a, has val 5; $a2 isa a, has val 5; $b1 isa b, has val 7;"
db.query(DB, SCHEMA, tx="schema")
db.query(DB, DATA, tx="write")
print("Schema: " + SCHEMA)
print("Data:   " + DATA)

def rows(q):
    return db.query(DB, q).rows

def agg(q):
    r = rows(q + " reduce $s = sum($v), $n = count;")[0]
    return int(r["s"]), int(r["n"])

def count(q):
    return int(rows(q + " reduce $n = count;")[0]["n"])

def show(label, q, res):
    print("  %-34s %-30s %s" % (label, res, q))

D = "match { $x isa a, has val $v; } or { $y isa b, has val $v; };"       # $x, $y each in one branch only
K = "match { $k isa a, has val $v; } or { $k isa b, has val $v; };"       # the key bound in every branch
C = "match $x isa a, has val $v;"                                         # no disjunction

print("\n1. The I6 collapse (sum over a disjunction whose rows differ only in a branch-local variable)")
control = agg(C)
show("control, no `or`", C + " reduce ...", "sum=%d count=%d" % control)
printed = [r["v"] for r in rows(D)]
show("disjunction, rows printed", D, "%d rows, $v = %s" % (len(printed), printed))
collapsed = agg(D)
show("same disjunction, reduce", D + " reduce ...", "sum=%d count=%d" % collapsed)
fixed = agg(K)
show("key bound in every branch", K + " reduce ...", "sum=%d count=%d" % fixed)

print("\n2. The printed duplicate is a zero-multiplicity row that the answer stream still sends")
off = [r["v"] for r in rows(D[:-1] + "; offset 2;")]
off_n = count(D[:-1] + "; offset 2;")
show("offset 2, rows printed", "... offset 2;", "%d row(s), $v = %s" % (len(off), off))
show("offset 2, reduce count", "... offset 2; reduce $n = count;", "count=%d" % off_n)
dist = [r["v"] for r in rows(D[:-1] + "; distinct;")]
show("distinct, rows printed", "... distinct;", "%d rows, $v = %s" % (len(dist), dist))

print("\n3. Branch order (same mechanism; the I3 side observation)")
O1 = "match { $x has val $v; } or { $x has val $v; $v == 5; };"
O2 = "match { $x has val $v; $v == 5; } or { $x has val $v; };"
name = {}
for t in ("a", "b"):                                                      # readable names for the instances
    for i, iid in enumerate(sorted(r["x"] for r in rows("match $x isa %s;" % t)), 1):
        name[iid] = "%s%d" % (t, i)
order = {}
for label, q in (("order 1", O1), ("order 2 (swapped)", O2)):
    pr = ["%s:%s" % (name[r["x"]], r["v"]) for r in rows(q)]
    order[label] = (len(pr), count(q))
    show(label, q, "printed %d, count=%d" % order[label])
    print("  %-34s rows ($x:$v): %s" % ("", " ".join(pr)))

ok_i6 = collapsed == (12, 2) and fixed == (17, 3) and control == (10, 2) and len(printed) == 3
ok_leak = len(off) == 1 and off_n == 0 and len(dist) == 3
ok_order = order["order 1"] != order["order 2 (swapped)"] and order["order 1"][1] == order["order 2 (swapped)"][1] == 3
print()
if ok_i6:
    print("REPRODUCED: the disjunction prints 3 rows ($v = 5, 5, 7, total 17) but reduce gives sum=12 count=2; binding "
          "the key as $k in both branches gives sum=17 count=3.")
else:
    print("NOT REPRODUCED: control=%r printed=%r collapsed=%r fixed=%r" % (control, printed, collapsed, fixed))
print("  zero-multiplicity row leak (offset 2 prints 1 row that counts 0; distinct keeps the duplicate): %s"
      % ("REPRODUCED" if ok_leak else "NOT REPRODUCED"))
print("  branch-order dependence of printed rows, reduce count unchanged at 3: %s"
      % ("REPRODUCED" if ok_order else "NOT REPRODUCED (%r)" % order))
db.delete_database(DB)
PY
