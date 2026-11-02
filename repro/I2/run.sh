#!/usr/bin/env bash
# I2: a `reduce` stage drops `given` variables, so a later stage that uses them fails with [REP44].
# Usage: bash repro/I2/run.sh alpha|release
# Starts that build via the supervisor (development mode), runs the repro on an empty database (no schema, no data),
# prints REPRODUCED or NOT REPRODUCED with the evidence, and stops the server.
set -euo pipefail
ROOT=/home/user/typedb-agent-memory

case "${1:-}" in
  alpha)
    unset TAM_TYPEDB_DIST
    export TAM_VAR_DIR=$ROOT/var/repro/I2/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40020 TAM_TYPEDB_GRPC=127.0.0.1:41020 ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I2/release TAM_TYPEDB_HTTP=http://127.0.0.1:40025 TAM_TYPEDB_GRPC=127.0.0.1:41025 ;;
  *) echo "usage: bash repro/I2/run.sh alpha|release" >&2; exit 2 ;;
esac

wait_power() {  # the power guard SIGSTOPs servers and .venv python while paused
  while [ "$(cat "$ROOT/var/power_state" 2>/dev/null || echo running)" = "paused" ]; do
    echo "power guard paused; waiting 60 s"; sleep 60
  done
}

cd "$ROOT"
wait_power
.venv/bin/python -m server.ctl start
trap 'cd "$ROOT" && .venv/bin/python -m server.ctl stop' EXIT

wait_power
.venv/bin/python - <<'PY'
import os, sys
sys.path.insert(0, "/home/user/typedb-agent-memory")
from tam.typedb import TypeDB, TypeDBError

db = TypeDB(os.environ["TAM_TYPEDB_HTTP"])
print("/v1/version:", db.version())
DB = "i2_reduce_given"
db.recreate_database(DB)  # empty database: no schema, no data needed

def run(query, given):
    try:
        return "OK", db.query(DB, query, given_rows=[given]).rows
    except TypeDBError as e:
        return "ERR", e

# The repro: the given variable $q is used after a reduce stage. One query per ordinary given type.
CASES = [
    ("integer",  {"q": 10},                    'given $q: integer; match let $v = 1; reduce $c = count; match let $r = $q;'),
    ("string",   {"q": "abc"},                 'given $q: string; match let $v = 1; reduce $c = count; match let $r = $q;'),
    ("datetime", {"q": "2026-01-02T03:04:05"}, 'given $q: datetime; match let $v = 1; reduce $c = count; match let $r = $q;'),
]
# Controls: the same query without the reduce stage, and with `groupby $q` (keeps $q in the reduce output).
CONTROLS = [
    ("no reduce",    {"q": 10}, 'given $q: integer; match let $v = 1; match let $r = $q;'),
    ("groupby $q",   {"q": 10}, 'given $q: integer; match let $v = 1; reduce $c = count groupby $q; match let $r = $q;'),
]

hits = 0
for name, given, q in CASES:
    status, res = run(q, given)
    print("\n[%s] %s\n  givenRows=[%s]" % (name, q, given))
    if status == "ERR":
        print("  -> HTTP %d, code %s, message:\n%s" % (res.status, res.code,
                                                       "\n".join("     | " + l for l in res.message.splitlines())))
        hits += res.has("REP44")
    else:
        print("  -> OK rows=%s" % res)
controls_ok = 0
for name, given, q in CONTROLS:
    status, res = run(q, given)
    print("\n[control: %s] %s\n  -> %s" % (name, q, ("OK rows=%s" % res) if status == "OK" else "ERR %s" % res.message.splitlines()[0]))
    controls_ok += status == "OK" and len(res) == 1 and res[0].get("r") == 10

db.delete_database(DB)
print()
if hits == len(CASES) and controls_ok == len(CONTROLS):
    print("REPRODUCED: [REP44] for all %d given types after reduce; both controls return r=10" % hits)
else:
    print("NOT REPRODUCED: %d/%d cases raised REP44, %d/%d controls OK" % (hits, len(CASES), controls_ok, len(CONTROLS)))
PY
