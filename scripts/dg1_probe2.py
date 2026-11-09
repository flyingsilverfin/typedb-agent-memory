#!/usr/bin/env python
"""DG1 step 0b: overlap match, duration comparison, integer day-ordinal diff."""
import json
from tam.typedb import TypeDB, TypeDBError
db = TypeDB(); DB = "dg1_probe"
db.recreate_database(DB)
db.query(DB, """define attribute ts, value datetime; attribute dn, value integer; attribute num, value integer;
relation tm, relates e, owns ts @card(0..4), owns dn @card(0..4);
entity ev, owns num, plays tm:e;""", tx="schema")
db.query(DB, """insert $a isa ev, has num 1; $b isa ev, has num 2; $c isa ev, has num 3;
$r1 isa tm(e:$a), has ts 2024-03-01T00:00:00, has ts 2024-04-01T00:00:00;
$r2 isa tm(e:$b), has ts 2024-03-10T00:00:00, has ts 2024-03-11T00:00:00;
$r3 isa tm(e:$c), has ts 2024-05-01T00:00:00, has ts 2024-05-02T00:00:00;""", tx="write", commit=True)
Q = [
 ("duration cmp P2M > P30D", "match let $d = 2024-03-01T00:00:00 - 2024-01-01T00:00:00; $d > P30D; select $d;"),
 ("duration cmp P2M < P90D", "match let $d = 2024-03-01T00:00:00 - 2024-01-01T00:00:00; $d < P90D; select $d;"),
 ("duration cmp P10D<P1M", "match let $d = 2024-01-11T00:00:00 - 2024-01-01T00:00:00; $d < P1M; select $d;"),
 ("dt diff days 40", "match let $d = 2024-02-10T00:00:00 - 2024-01-01T00:00:00; select $d;"),
 ("dt diff 400 days", "match let $d = 2025-02-04T00:00:00 - 2024-01-01T00:00:00; select $d;"),
 ("dt diff 45d", "match let $d = 2024-02-15T00:00:00 - 2024-01-01T00:00:00; select $d;"),
 ("dt + diff = roundtrip", "match let $d = 2024-02-15T00:00:00 - 2024-01-01T00:00:00; let $x = 2024-01-01T00:00:00 + $d; select $x;"),
 ("var<var datetime", "match $r1 isa tm, has ts $a; $r2 isa tm, has ts $b; $a < $b; select $a, $b;"),
 ("overlap [2024-03-05,2024-03-20)", """match $r isa tm, has ts $s, has ts $e; $s < $e; $s < 2024-03-20T00:00:00; $e > 2024-03-05T00:00:00; select $r, $s, $e;"""),
 ("shift: s + P1M inside compare", """match $r isa tm, has ts $s, has ts $e; $s < $e; let $m = $s + P1M; $m <= $e; select $s, $e;"""),
 ("integer diff (dn)", """match let $d = 19800 - 19750; select $d;"""),
 ("dt as day: datetime / ??", "match let $x = 2024-03-01T00:00:00; select $x;"),
]
for name, q in Q:
    try: print(name, "->", json.dumps(db.query(DB, q).rows, default=str)[:400])
    except TypeDBError as e: print(name, "-> ERR", str(e).replace("\n", " ")[:300])
db.delete_database(DB)
