#!/usr/bin/env bash
# I7: analyze (POST /v1/transactions/{id}/analyze) accepts `given $v: integer` compared with a string attribute;
#     execution then silently matches nothing (or fails decoding the given row).
#   bash repro/I7/run.sh alpha|release
# Starts that build via server.ctl (development mode), runs the repro in a fresh database `i7`,
# prints REPRODUCED / NOT REPRODUCED with the evidence, then stops the server.
set -u
ROOT=/home/user/typedb-agent-memory
BUILD=${1:-}
case "$BUILD" in
  alpha)
    export TAM_VAR_DIR=$ROOT/var/repro/I7/alpha TAM_TYPEDB_HTTP=http://127.0.0.1:40070 TAM_TYPEDB_GRPC=127.0.0.1:41070
    unset TAM_TYPEDB_DIST ;;
  release)
    export TAM_TYPEDB_DIST=$ROOT/server/dist/release-3.14.1/linux-arm64
    export TAM_VAR_DIR=$ROOT/var/repro/I7/release TAM_TYPEDB_HTTP=http://127.0.0.1:40075 TAM_TYPEDB_GRPC=127.0.0.1:41075 ;;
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

SCHEMA = "define attribute name, value string; entity person, owns name;"
DATA = 'insert $p isa person, has name "1";'
BAD = "given $v: integer; match $p isa person, has name == $v; select $p;"    # integer given vs string attribute
GOOD = "given $v: string; match $p isa person, has name == $v; select $p;"    # control: correct given type
ARITH = "given $v: integer; match $p isa person, has name $n; let $x = $n + $v; select $p;"  # contrast

db = TypeDB()
db.recreate_database("i7")
db.query("i7", SCHEMA, tx="schema")
db.query("i7", DATA, tx="write")
first = lambda m: m.splitlines()[0]

def analyze(q):
    """POST /v1/transactions/{id}/analyze in a read transaction -> (response, None) or (None, error)."""
    with db.transaction("i7", "read") as tx:
        try:
            return db._request("POST", "/v1/transactions/%s/analyze" % tx.id, {"query": q}), None
        except TypeDBError as e:
            return None, e

def run(q, row):
    """POST /v1/query (read) with one given row -> (answer count, None) or (None, error)."""
    try:
        return len(db.query("i7", q, tx="read", given_rows=[row])), None
    except TypeDBError as e:
        return None, e

print("Repro (database i7):\n  schema: %s\n  data:   %s\n  query:  %s" % (SCHEMA, DATA, BAD))
res, err = analyze(BAD)
if err:
    print("1. analyze(query)                         -> ERROR %s: %s" % (err.code, first(err.message)))
else:
    given_vt = res["given"]["variableAnnotations"]["0"]["valueTypes"]
    attr_vt = sorted({c["type"]["type"].get("valueType") for c in res["query"]["conjunctions"][0]["constraints"]
                      if c["tag"] == "isa" and c["type"]["type"]["kind"] == "attributeType"})
    print("1. analyze(query)                         -> 200 OK, no error; it reports $v valueTypes %s "
          "and attribute name valueType %s" % (given_vt, attr_vt))
_, aerr = analyze(ARITH)
print("   contrast analyze(%s)\n                                             -> %s" % (
    ARITH, ("ERROR %s: %s" % (aerr.code, first(aerr.message))) if aerr else "200 OK"))

cases = [
    ("2. run query, $v = integer 1 (declared type)", BAD, {"v": {"kind": "value", "valueType": "integer", "value": 1}}),
    ("3. run query, $v = string \"1\" (attribute's type)", BAD, {"v": {"kind": "value", "valueType": "string", "value": "1"}}),
    ("4. run query, $v = bare JSON \"1\" (service style)", BAD, {"v": "1"}),
    ("5. control: given $v: string, $v = \"1\"", GOOD, {"v": {"kind": "value", "valueType": "string", "value": "1"}}),
]
out = {}
for label, q, row in cases:
    n, e = run(q, row)
    out[label[:2]] = (n, e)
    print("%-48s -> %s" % (label, ("%d answers" % n) if e is None else "ERROR %s: %s" % (e.code, e.message.replace("\n", " "))))

reproduced = (err is None and out["2."] == (0, None) and out["5."] == (1, None)
              and out["3."][1] is not None and out["3."][1].has("GVN7"))


def incomparable_comparisons(analyzed):
    """Workaround: the client-side check analyze does not do. Walk every comparison in the analyze response and
    return the ones where no value type on the left is comparable with any value type on the right."""
    def category(vt):
        return "numeric" if vt in ("integer", "double", "decimal") else vt.split("(")[0]
    bad = []
    for conj in analyzed["query"]["conjunctions"]:
        ann = conj["annotations"]["variableAnnotations"]
        def value_types(side):
            if side["tag"] == "value":  # a literal
                return [side["valueType"]]
            a = ann.get(side.get("id"), {})
            if a.get("tag") == "value":  # given / let / reduce variable
                return a.get("valueTypes") or []
            return [t["valueType"] for t in a.get("annotations", []) if t.get("valueType")]  # attribute variable
        for c in conj["constraints"]:
            if c["tag"] != "comparison":
                continue
            lhs, rhs = value_types(c["lhs"]), value_types(c["rhs"])
            if c["comparator"] in ("like", "contains"):
                ok = "string" in lhs and "string" in rhs
            else:
                ok = any(category(l) == category(r) for l in lhs for r in rhs)
            if lhs and rhs and not ok:
                bad.append("%s %s %s at %s" % (lhs, c["comparator"], rhs, analyzed["source"][c["textSpan"]["begin"]:c["textSpan"]["end"]]))
    return bad

flag_bad = incomparable_comparisons(res) if res else None
flag_good = incomparable_comparisons(analyze(GOOD)[0])
print("6. workaround: client-side comparison check over the analyze response\n"
      "     query   -> flagged %s\n     control -> flagged %s" % (flag_bad, flag_good))
print()
if reproduced:
    print("REPRODUCED: analyze accepts the integer `given` compared with a string attribute; execution matches nothing "
          "(0 answers vs 1 for the correctly typed control) or fails decoding the given row ([GVN7]).")
else:
    print("NOT REPRODUCED: analyze error=%s; run results=%s" % (err and err.code, {k: (v[0], v[1] and v[1].code) for k, v in out.items()}))
PY
