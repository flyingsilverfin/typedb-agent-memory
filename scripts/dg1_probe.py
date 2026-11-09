#!/usr/bin/env python
"""DG1 step 0: TypeQL datetime/duration arithmetic probe. Env: TAM_TYPEDB_HTTP (own server, var/dg1)."""
import json, sys
from tam.typedb import TypeDB, TypeDBError
db = TypeDB(); DB = "dg1_probe"
db.recreate_database(DB)
db.query(DB, """define attribute ts, value datetime; attribute dur, value duration; attribute num, value integer;
entity ev, owns ts @card(0..4), owns num;""", tx="schema")
cases = [
 ("add P1D", "match let $x = 2024-01-31T00:00:00 + P1D; select $x;"),
 ("add P7D", "match let $x = 2024-01-31T00:00:00 + P7D; select $x;"),
 ("add P1M jan31", "match let $x = 2024-01-31T00:00:00 + P1M; select $x;"),
 ("add P1M jan30 leap", "match let $x = 2024-01-30T00:00:00 + P1M; select $x;"),
 ("add P1M feb29", "match let $x = 2024-02-29T00:00:00 + P1M; select $x;"),
 ("add P1Y feb29", "match let $x = 2024-02-29T00:00:00 + P1Y; select $x;"),
 ("add P1Y", "match let $x = 2023-03-05T00:00:00 + P1Y; select $x;"),
 ("sub P1D", "match let $x = 2024-03-01T00:00:00 - P1D; select $x;"),
 ("sub P1M mar31", "match let $x = 2024-03-31T00:00:00 - P1M; select $x;"),
 ("sub P1Y feb29", "match let $x = 2024-02-29T00:00:00 - P1Y; select $x;"),
 ("sub P14D", "match let $x = 2024-03-10T00:00:00 - P14D; select $x;"),
 ("date + P1D (expect error)", "match let $x = 2024-01-31 + P1D; select $x;"),
 ("datetime - datetime", "match let $x = 2024-03-01T00:00:00 - 2024-01-01T00:00:00; select $x;"),
 ("datetime - datetime reversed", "match let $x = 2024-01-01T00:00:00 - 2024-03-01T00:00:00; select $x;"),
 ("compare <", "match $a = 2024-01-01T00:00:00; $b = 2024-03-01T00:00:00; $a < $b; select $a;"),
 ("duration compare", "match let $d = 2024-03-01T00:00:00 - 2024-01-01T00:00:00; $d > P30D; select $d;"),
 ("duration literal sum", "match let $d = P1M + P3D; select $d;"),
 ("div duration/days?", "match let $d = (2024-03-01T00:00:00 - 2024-01-01T00:00:00) / P1D; select $d;"),
]
for name, q in cases:
    try:
        r = db.query(DB, q, tx="read")
        print(name, "->", json.dumps(r.rows, default=str)[:300])
    except TypeDBError as e:
        print(name, "-> ERR", str(e).replace("\n", " ")[:260])
# stored intervals & overlap
db.query(DB, """insert $a isa ev, has ts 2024-03-01T00:00:00, has ts 2024-04-01T00:00:00, has num 1;
$b isa ev, has ts 2024-03-10T00:00:00, has ts 2024-03-11T00:00:00, has num 2;
$c isa ev, has ts 2024-05-01T00:00:00, has ts 2024-05-02T00:00:00, has num 3;""", tx="write", commit=True)
for name, q in [
 ("stored diff", "match $a isa ev, has num 1, has ts $s1; $b isa ev, has num 3, has ts $s3; $s1 < 2024-03-15T00:00:00; $s3 > 2024-04-15T00:00:00; let $d = $s3 - $s1; select $d;"),
 ("stored + P1M", "match $a isa ev, has num 1, has ts $s; $s < 2024-03-15T00:00:00; let $x = $s + P1M; select $x;"),
]:
    try:
        print(name, "->", json.dumps(db.query(DB, q).rows, default=str)[:300])
    except TypeDBError as e:
        print(name, "-> ERR", str(e).replace("\n", " ")[:260])
db.delete_database(DB)
