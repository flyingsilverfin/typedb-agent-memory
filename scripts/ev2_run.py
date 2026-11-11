"""EV2 reader+judge runs: S1, EVS, EVL on changed prompts at EV1's budgets (LoCoMo 24000, others 12000), sample order, work cap 12,000 s (stalls excluded).
  flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/ev2_run.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import common as C
from tam.night5 import common as K
CAP = 12000.0
VAR, RUNS = ROOT / "var/ev2", ROOT / "runs/ev2"
sample = json.load(open(RUNS / "sample.json"))["questions"]
qs = {}
for s in sample:
    for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
        if f'"{s["qa_id"]}"' in line[:200]:
            q = json.loads(line); q["_dataset"] = s["dataset"]; qs[q["qa_id"]] = q; break
arms = ["S1", "EVS", "EVL"]
items = {a: C.load_items_file(VAR / (a + ".jsonl")) for a in arms}
order = [s["qa_id"] for s in sample]
bo = lambda a, ds: C.BUDGET[ds]  # noqa: E731
ch, un = K.changed_split(arms, qs, items, order, bo)
(RUNS / "changed.json").write_text(json.dumps({"order": order, "changed": ch, "unchanged": un}))
K.log("ev2 changed", len(ch), "unchanged", len(un))
print(K.run_multi("ev2", arms, qs, items, bo, ch, var=VAR, runs=RUNS, cap_s=CAP, chunk=2))
