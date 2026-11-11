"""EV1 reader+judge runs: S1, EVS, EVL on changed prompts; order: sample order (targets with 1 control per 2.5).  flock var/mac_chat.lock .venv/bin/python scripts/ev1_run.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import common as C
CAP = 7000.0
sample = json.load(open(ROOT / "runs/ev1/sample.json"))["questions"]
qs = {}
for s in sample:
    for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
        if f'"{s["qa_id"]}"' in line[:200]:
            q = json.loads(line); q["_dataset"] = s["dataset"]; qs[q["qa_id"]] = q; break
items = {a: C.load_items_file(ROOT / "var/ev1/items" / (a + ".jsonl")) for a in ("S1", "EVS", "EVL")}
print(C.run_changed("ev1", ["S1", "EVS", "EVL"], qs, items, [s["qa_id"] for s in sample], cap_s=CAP, chunk=2))
