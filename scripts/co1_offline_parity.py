"""CO1: the captured live Search lists against the offline `A2 fitw0@32768` item files (the arm that reproduces the service,
docs/STAGE2.md). CPU only. Writes runs/co1/offline_parity.json (counts only)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cap = {}
for line in open(ROOT / "var" / "co1" / "work" / "search.jsonl"):
    r = json.loads(line)
    cap[r["qa_id"]] = [x["content"] for x in r["response"]["data"]]
out = {}
for ds in ("locomo_refined", "beam_100k"):
    f = ROOT / "runs" / "arms" / "t1items" / "items" / ("A2_fitw0@32768_%s.jsonl" % ds)
    tot = same = same_set = 0
    for line in open(f):
        r = json.loads(line)
        if r["qa_id"] in cap:
            tot += 1
            off = [i["content"] for i in r["items"]]
            same += off == cap[r["qa_id"]]
            same_set += sorted(off) == sorted(cap[r["qa_id"]])
    out[ds] = {"sampled_questions_in_offline_file": tot, "identical_lists_in_order": same, "identical_as_sets": same_set}
(ROOT / "runs" / "co1" / "offline_parity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
