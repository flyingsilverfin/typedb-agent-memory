#!/usr/bin/env bash
# I5: a value variable bound by function calls in two disjunction branches is rejected with [CEX7].
#   bash repro/I5/run.sh alpha|release
# Starts that build via server.ctl (development mode), runs the repro in a fresh database `i5`,
# prints REPRODUCED / NOT REPRODUCED with the evidence, then stops the server.
set -u
ROOT=/home/user/typedb-agent-memory
BUILD=${1:-}
case "$BUILD" in
  alpha)
    export TAM_VAR_DIR=$ROOT/var/repro/I5/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40050 TAM_TYPEDB_GRPC=127.0.0.1:41050
    unset TAM_TYPEDB_DIST ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I5/release TAM_TYPEDB_HTTP=http://127.0.0.1:40055 TAM_TYPEDB_GRPC=127.0.0.1:41055 ;;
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

DB = "i5"
SCHEMA = "define fun f() -> { integer }: match let $x = 1; return { $x };"
TRIGGER = "match { let $w in f(); } or { let $w in f(); };"

db = TypeDB()
db.recreate_database(DB)

def run(label, query, tx="read"):
    """Run one query. Returns (rows, None) on success, (None, error) otherwise."""
    try:
        res = db.query(DB, query, tx=tx)
        print("  %-62s OK, %d row(s): %s" % (label, len(res), res.rows))
        return res.rows, None
    except TypeDBError as e:
        print("  %-62s ERROR %s\n      %s" % (label, e.code, e.message.replace("\n", "\n      ")))
        return None, e

print("Schema:  " + SCHEMA)
run("define", SCHEMA, tx="schema")

print("Repro:")
_, err = run("1. " + TRIGGER, TRIGGER)

print("Controls (same shape, expected to work):")
ctl_rows, ctl_err = run("C1. match { let $w = 1; } or { let $w = 1; };", "match { let $w = 1; } or { let $w = 1; };")
run("C2. match let $w in f();  (one call, no disjunction)", "match let $w in f();")

print("Workarounds:")
w1_rows, _ = run("W1. per-branch name, then let $w = <it> in each branch",
                 "match { let $v in f(); let $w = $v; } or { let $u in f(); let $w = $u; }; select $w;")
run("W2a. define one function holding the disjunction (plain lets)",
    "define fun f_or() -> { integer }: match { let $w = 1; } or { let $w = 1; }; return { $w };", tx="schema")
run("W2b. match let $w in f_or();", "match let $w in f_or();")
print("Same bug inside a function body (rejected at schema commit):")
run("N1. define fun g(): the repro disjunction as its body",
    "define fun g() -> { integer }: match { let $w in f(); } or { let $w in f(); }; return { $w };", tx="schema")

if err is not None and err.has("CEX7") and ctl_err is None and w1_rows:
    print("REPRODUCED: function-call bindings of $w in two disjunction branches fail with [CEX7] (%s), "
          "while expression bindings in the same branches return %s" % (", ".join(err.codes), ctl_rows))
else:
    print("NOT REPRODUCED: step 1 %s; control C1 %s"
          % ("succeeded" if err is None else "failed differently: %s" % ", ".join(err.codes),
             "ok" if ctl_err is None else "failed: %s" % ctl_err.code))
db.delete_database(DB)
PY
