#!/usr/bin/env python
"""DG1 step 4c: store oracle event intervals in TypeDB (own server, var/dg1) and compute day differences in TypeQL; parity with Python."""
import json, sys
from datetime import date, timedelta
sys.path.insert(0, "/home/user/typedb-agent-memory")
from tam.typedb import TypeDB
R = "/home/user/typedb-agent-memory/"; DB = "dg1"
rows = [r for r in json.load(open(R + "var/dg1/compute_rows.json")) if r["cls"] == "duration" and r["oracle_message"]["status"] == "ok" and len(r["oracle_message"]["days"]) == 2]
rows = rows[:60]
db = TypeDB(); db.recreate_database(DB)
SCHEMA = """define
attribute qid, value string;
attribute slot, value string;
attribute grain, value string;
attribute start_ts, value datetime;
attribute end_ts, value datetime;
attribute day_ord, value integer;
entity time_mention, owns qid, owns slot, owns grain, owns start_ts, owns end_ts, owns day_ord;"""
db.query(DB, SCHEMA, tx="schema")
def lit(d): return d.isoformat() + "T00:00:00"
with db.transaction(DB, "write") as tx:
    for r in rows:
        for slot, ds in zip("AB", r["oracle_message"]["days"]):
            d = date.fromisoformat(ds)
            tx.query(f'insert $m isa time_mention, has qid "{r["qa_id"]}", has slot "{slot}", has grain "day", has start_ts {lit(d)}, has end_ts {lit(d + timedelta(days=1))}, has day_ord {d.toordinal()};')
    tx.commit()
res = db.query(DB, 'match $a isa time_mention, has qid $q, has slot "A", has day_ord $x; $b isa time_mention, has qid $q, has slot "B", has day_ord $y; let $d = $y - $x; select $q, $d;').rows
tq = {x["q"]: int(x["d"]) for x in res}
ok = 0; bad = []
for r in rows:
    a, b = map(date.fromisoformat, r["oracle_message"]["days"]); py = (b - a).days
    if tq.get(r["qa_id"]) == py: ok += 1
    else: bad.append(r["qa_id"])
# calendar-month view and interval-overlap / range demo
cal = db.query(DB, 'match $m isa time_mention, has start_ts $s; $s >= 2023-05-01T00:00:00; $s < 2023-06-01T00:00:00; select $m;').rows
ovl = db.query(DB, 'match $m isa time_mention, has start_ts $s, has end_ts $e; $s < 2023-06-01T00:00:00; $e > 2023-05-01T00:00:00; select $m;').rows
shift = db.query(DB, 'match $m isa time_mention, has start_ts $s; $s >= 2023-05-01T00:00:00; $s < 2023-05-02T00:00:00; let $p = $s - P1Y; select $p;').rows[:1]
out = dict(questions=len(rows), tql_rows=len(res), parity_equal=ok, mismatches=bad, range_in_may2023=len(cal), overlap_may2023=len(ovl), minus_P1Y_sample=shift,
           note="day difference computed as integer subtraction of day_ord in TypeQL; datetime - datetime yields calendar durations (P1M9D), not day counts")
json.dump(out, open(R + "runs/dg1/typeql_parity.json", "w"), indent=1); print(json.dumps(out, indent=1))
db.delete_database(DB)
