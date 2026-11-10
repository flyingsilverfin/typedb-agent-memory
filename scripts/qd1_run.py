"""QD1 answers (arm QD) for the 54 questions; cap 5,400 s total compute incl. decomposition.
    flock .../var/mac_chat.lock .venv/bin/python scripts/qd1_run.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3 import common as N
from tam.tier1 import items as items_mod
from tam.ub1 import common as UC
VAR, RUNS = ROOT / "var/qd1", ROOT / "runs/qd1"
samp = json.load(open(RUNS / "sample.json"))
allq = {q["qa_id"]: q for q in UC.load_questions()}
# interleave targeted and controls so a cap cut keeps both
order = []
for t, c in zip(samp["targeted"], samp["controls"]):
    order += [t["qa_id"], c["qa_id"]]
items = items_mod.load_items(VAR / "items" / "QD.jsonl")
order = [q for q in order if q in items]
print(N.run_arm("qd1", "QD", {q: allq[q] for q in order}, {q: items[q] for q in order}, N.BUDGET, var=VAR, runs=RUNS, cache_path=VAR / "llm_calls.sqlite", cap_s=4500.0, order=order))
