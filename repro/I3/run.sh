#!/usr/bin/env bash
# I3: an `is` constraint inside disjunction branches fails to plan ([QPL1] "no valid pattern ordering").
#   bash repro/I3/run.sh alpha|release
# Starts that build via server.ctl (development mode), runs the repro in a fresh database `i3`,
# prints REPRODUCED / NOT REPRODUCED with the evidence, then stops the server.
set -u
ROOT=/home/user/typedb-agent-memory
BUILD=${1:-}
case "$BUILD" in
  alpha)
    export TAM_VAR_DIR=$ROOT/var/repro/I3/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40030 TAM_TYPEDB_GRPC=127.0.0.1:41030
    unset TAM_TYPEDB_DIST ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I3/release TAM_TYPEDB_HTTP=http://127.0.0.1:40035 TAM_TYPEDB_GRPC=127.0.0.1:41035 ;;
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
from tam.typedb import TypeDB, TypeDBError

DB = "i3"
db = TypeDB()
db.recreate_database(DB)
db.query(DB, "define entity item;", tx="schema")
db.query(DB, "insert $a isa item; $b isa item;", tx="write")
print("Schema: define entity item;   Data: insert $a isa item; $b isa item;")

def run(label, q):
    """Run a read query; print the row count or the error. Returns the row count, or the TypeDBError."""
    try:
        n = len(db.query(DB, q).rows)
        print("  %-11s %-8s %s" % (label, "%d rows" % n, q))
        return n
    except TypeDBError as e:
        print("  %-11s %-8s %s\n      %s" % (label, "ERROR", q, e.message.replace("\n", "\n      ")))
        return e

M = "match $x isa item; $y isa item; "
print("Control (no disjunction):")
control = run("control", M + "$x is $y;")
print("Trigger (every branch binds $x and $y only through `is`):")
trigger = run("trigger", M + "{ $x is $y; } or { $y is $x; };")
smallest = run("smallest", "match $x isa item; { $x is $x; } or { $x is $x; };")
print("Contrast (one branch leaves $y unbound, so the disjunction waits for it):")
run("works", M + "{ $x is $y; } or { $x isa item; };")
print("Workaround (restate a binding constraint for one side in every branch):")
work = run("workaround", M + "{ $y isa item; $x is $y; } or { $y isa item; $y is $x; };")

ok = (control == 2 and isinstance(trigger, TypeDBError) and trigger.code == "QPL1"
      and isinstance(smallest, TypeDBError) and smallest.code == "QPL1" and work == 2)
if ok:
    print("REPRODUCED: the disjunction fails with [QPL1] while the same constraint without `or` returns 2 rows;"
          " the workaround returns the same 2 rows.")
else:
    print("NOT REPRODUCED: control=%r trigger=%r smallest=%r workaround=%r" % (control, trigger, smallest, work))
db.delete_database(DB)
PY
