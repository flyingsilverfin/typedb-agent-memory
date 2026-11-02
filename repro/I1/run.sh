#!/usr/bin/env bash
# I1: re-running the same `define` fails once the schema contains a function ([FUN5]).
#   bash repro/I1/run.sh alpha|release
# Starts that build via server.ctl (development mode), runs the repro in a fresh database `i1`,
# prints REPRODUCED / NOT REPRODUCED with the evidence, then stops the server.
set -u
ROOT=/home/user/typedb-agent-memory
BUILD=${1:-}
case "$BUILD" in
  alpha)
    export TAM_VAR_DIR=$ROOT/var/repro/I1/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40010 TAM_TYPEDB_GRPC=127.0.0.1:41010
    unset TAM_TYPEDB_DIST ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I1/release TAM_TYPEDB_HTTP=http://127.0.0.1:40015 TAM_TYPEDB_GRPC=127.0.0.1:41015 ;;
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
import re
import urllib.request
from tam.typedb import TypeDB, TypeDBError

TYPES = "define attribute name value string;"
SCHEMA = """define
attribute name value string;
fun all_names() -> { name }: match $n isa name; return { $n };"""

db = TypeDB()
db.recreate_database("i1")

def schema_tx(label, *queries):
    """Run queries in one schema transaction and commit. Returns None on success, the error otherwise."""
    try:
        with db.transaction("i1", "schema") as tx:
            for q in queries:
                tx.query(q)
            tx.commit()
        print("  %-58s OK" % label)
        return None
    except TypeDBError as e:
        print("  %-58s ERROR %s\n      %s" % (label, e.code, e.message.replace("\n", "\n      ")))
        return e

print("Repro (database i1):")
schema_tx("1. define SCHEMA (type + function)", SCHEMA)
schema_tx("2. define the type alone again (control)", TYPES)
err = schema_tx("3. define SCHEMA again (same text as step 1)", SCHEMA)

print("Workarounds:")
schema_tx("W1. redefine fun all_names (identical body)",
          "redefine fun all_names() -> { name }: match $n isa name; return { $n };")
schema_tx("W2. undefine fun all_names; + define SCHEMA, one tx", "undefine fun all_names;", SCHEMA)
db.recreate_database("i1")
schema_tx("W3a. fresh i1: define the type alone", TYPES)
schema_tx("W3b. redefine fun all_names where it does not exist yet",
          "redefine fun all_names() -> { name }: match $n isa name; return { $n };")

def stored_functions():
    """Names of the functions stored in i1, from the schema export (GET /v1/databases/i1/schema, plain text)."""
    req = urllib.request.Request(db.base + "/v1/databases/i1/schema", headers={"Authorization": "Bearer " + db._token})
    return re.findall(r"^\s*fun\s+(\w+)\s*\(", urllib.request.urlopen(req).read().decode(), re.M)

def apply_schema_idempotently(label):
    """W4: one schema tx = undefine the file's functions that are already stored, then the unchanged define."""
    present = [f for f in stored_functions() if f in re.findall(r"\bfun\s+(\w+)\s*\(", SCHEMA)]
    pre = ["undefine " + " ".join("fun %s;" % f for f in present)] if present else []
    return schema_tx("%s (undefines %s)" % (label, present or "nothing"), *pre, SCHEMA)

db.recreate_database("i1")
apply_schema_idempotently("W4a. fresh i1: apply SCHEMA")
apply_schema_idempotently("W4b. apply SCHEMA again")

if err is not None and err.has("FUN5"):
    print("REPRODUCED: re-running the same define fails with [%s] (%s)" % (err.code, ", ".join(err.codes)))
else:
    print("NOT REPRODUCED: step 3 %s" % ("succeeded" if err is None else "failed differently: %s" % err))
db.delete_database("i1")
PY
