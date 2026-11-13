"""DR2 reader+judge runs (through tam.night5.common: client timeout 600 s, 3 attempts, stalls logged to var/night5/stalls.jsonl and excluded from compute).
Stage main: arms OLD, DATES, BEST, A1 per question in sample order (chunks of 2), reader budget 24,000 (LoCoMo) / 12,000 (others), cap on work seconds.
Stage big: DATES_BIG, BEST_BIG at the shipped 30,000 on the first 40 non-LoCoMo questions of the order, cap on work seconds.
A question's identical prompts reuse the cached answer (temperature 0). Caps are fixed before any answer exists and never changed.
  flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/dr2_run.py main|big"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import common as C
from tam.night5 import common as K
CAPS = {"main": 22000.0, "big": 7000.0}
BIG, BIG_N = 30000, 40
VAR, RUNS, ITEMS = ROOT / "var/dr2", ROOT / "runs/dr2", ROOT / "var/dr2/items"
sample = json.load(open(RUNS / "sample.json"))["questions"]
qs = {}
for s in sample:
    for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
        if f'"{s["qa_id"]}"' in line[:200]:
            q = json.loads(line); q["_dataset"] = s["dataset"]; qs[q["qa_id"]] = q; break
stage = sys.argv[1]
if stage == "main":
    arms = ["OLD", "DATES", "BEST", "A1"]
    items = {a: C.load_items_file(ITEMS / (a + ".jsonl")) for a in arms}
    order = [s["qa_id"] for s in sample]
    bo = lambda a, ds: C.BUDGET[ds]  # noqa: E731
else:
    arms = ["DATES_BIG", "BEST_BIG"]
    items = {a: C.load_items_file(ITEMS / (a + ".jsonl")) for a in arms}
    order = [s["qa_id"] for s in sample if s["dataset"] != "locomo_refined"][:BIG_N]
    bo = lambda a, ds: BIG  # noqa: E731
ch, un = K.changed_split(arms, qs, items, order, bo, base=arms[0])
if stage == "big": run_order = ch
else: run_order = order   # A1 always differs: every question runs
(RUNS / ("changed_%s.json" % stage)).write_text(json.dumps({"order": order, "changed": ch, "unchanged": un}))
K.log("dr2", stage, "changed", len(ch), "unchanged", len(un))
rdir = RUNS / stage; rdir.mkdir(exist_ok=True)
print(K.run_multi("dr2", arms, qs, items, bo, run_order, var=VAR / stage, runs=rdir, cap_s=CAPS[stage], chunk=2))
