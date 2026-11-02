#!/usr/bin/env bash
# I4 repro: a disjunction branch that joins on a branch-local variable panics the server when the join yields a
# cartesian product (executor/read/immediate_executor.rs:611, CartesianIterator::activate); the process exits.
#
#   bash repro/I4/run.sh alpha|release
#
# Starts that build through the supervisor (development mode), loads a 2-entity dataset into database `i4`,
# runs a control query (the same join with $m bound outside the disjunction) and the repro query, then prints
# REPRODUCED or NOT REPRODUCED with the evidence from the server log, and stops the server.
set -u
ROOT=/home/user/typedb-agent-memory
BUILD=${1:-}
case "$BUILD" in
  alpha)
    export TAM_VAR_DIR=$ROOT/var/repro/I4/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40040 TAM_TYPEDB_GRPC=127.0.0.1:41040
    unset TAM_TYPEDB_DIST ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I4/release TAM_TYPEDB_HTTP=http://127.0.0.1:40045 TAM_TYPEDB_GRPC=127.0.0.1:41045 ;;
  *) echo "usage: bash repro/I4/run.sh alpha|release" >&2; exit 2 ;;
esac

# The power guard may pause TypeDB and .venv python on low battery: wait until it reports running.
while [ -f "$ROOT/var/power_state" ] && ! grep -q '^running' "$ROOT/var/power_state"; do
  echo "power guard: $(cat "$ROOT/var/power_state"); waiting 30 s"; sleep 30
done

ctl() { (cd "$ROOT" && "$ROOT/.venv/bin/python" -m server.ctl "$@"); }
ctl start || { echo "NOT REPRODUCED (server did not start)"; exit 2; }
LOG=$TAM_VAR_DIR/typedb/logs/server.out
OFF=$(stat -c %s "$LOG")

(cd "$ROOT" && "$ROOT/.venv/bin/python" - <<'PY')
import os, time
from tam.typedb import TypeDB, TypeDBError, TypeDBConnectionError

SCHEMA = """define
  attribute tag, value string;
  entity item, owns tag @card(0..);"""
DATA = """insert
  $x isa item, has tag "x", has tag "a", has tag "b";
  $y isa item, has tag "a", has tag "b";"""
# Control: the same query with $m bound outside the disjunction. Runs on both builds (5 rows).
CONTROL = """match
  $m has tag "x";
  { $m has tag $k; $b has tag $k; } or { $b has tag $k; };
select $b, $k;"""
# Repro: $m is local to the first branch.
REPRO = """match
  { $m has tag "x"; $m has tag $k; $b has tag $k; }
  or { $b has tag $k; };"""

db = TypeDB(os.environ["TAM_TYPEDB_HTTP"], timeout=60)
print("version:", db.version())
db.recreate_database("i4")
db.query("i4", SCHEMA, tx="schema")
db.query("i4", DATA, tx="write")
# The server refreshes its planner statistics in the background ~40 ms after a commit. With empty statistics the
# planner orders the first branch differently and never builds the failing 2-iterator intersection, so wait.
time.sleep(2)
rows = db.query("i4", CONTROL).rows
print("control query: %d rows, $k values %s" % (len(rows), sorted(r["k"] for r in rows)))
print("repro query:\n" + REPRO)
try:
    res = db.query("i4", REPRO)
    print("repro query: answered, %d rows" % len(res.rows))
except TypeDBError as e:
    print("repro query: error %s %s" % (e.code, e.message))
except TypeDBConnectionError as e:
    print("repro query: transport failure: %s" % e)
print("server healthy after repro query:", db.health())
PY

sleep 1
EVIDENCE=$(tail -c +"$((OFF + 1))" "$LOG" | grep -A16 'A panic occurred\|panicked at' | grep -v '^\s*$' | head -18)
ALIVE=$(cd "$ROOT" && "$ROOT/.venv/bin/python" -c "from tam.typedb import TypeDB; import os; print(TypeDB(os.environ['TAM_TYPEDB_HTTP']).health())")
echo "---- server log ($LOG, new lines matching the panic)"
echo "${EVIDENCE:-<no panic in the log>}"
echo "----"
if [ -n "$EVIDENCE" ] && [ "$ALIVE" = "False" ]; then
  echo "REPRODUCED ($BUILD): the server panicked at executor/read/immediate_executor.rs:611 and exited"
  RC=0
else
  echo "NOT REPRODUCED ($BUILD): server alive=$ALIVE, panic in log: $([ -n "$EVIDENCE" ] && echo yes || echo no)"
  RC=1
fi
ctl stop
exit $RC
