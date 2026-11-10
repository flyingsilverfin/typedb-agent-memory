"""DT3 answers: arms S0, DATES, DG question by question in the sample's nested order; cap 9,000 s model compute.
    flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/dt3_run.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3 import common as N
from tam.night3.multi import run_multi
from tam.tier1 import items as items_mod

VAR, RUNS = ROOT / "var/dt3", ROOT / "runs/dt3"
sample = json.load(open(RUNS / "sample.json"))
qs = {q["qa_id"]: N.question(q["dataset"], q["qa_id"]) for q in sample["questions"]}
ARMS = ["S0", "DATES", "DG"]
items = {a: items_mod.load_items(VAR / "items" / f"{a}.jsonl") for a in ARMS}
order = [q["qa_id"] for q in sample["questions"] if q["qa_id"] in items["S0"]]
print(run_multi("dt3", ARMS, qs, items, sample["budget"], order, var=VAR, runs=RUNS, cache_path=VAR / "llm_calls.sqlite", cap_s=9000.0))
