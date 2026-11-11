"""RR1 reader+judge runs: S1 and RR1a90 on changed prompts.   flock var/mac_chat.lock .venv/bin/python scripts/rr1_run.py"""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import common as C
from tam.ub1 import common as UC
CAP = 4500.0
qs = {q["qa_id"]: q for q in UC.load_questions()}
items = {"S1": C.s1_dr1(), "RR1a90": C.load_items_file(ROOT / "var/rr1/items/RR1a90.jsonl")}
pri = {"beam_100k": 0, "beam_1m": 0, "longmemeval_s": 1, "locomo_refined": 2}
order = sorted(qs, key=lambda q: pri[qs[q]["_dataset"]])  # stable: sample order inside a priority class
print(C.run_changed("rr1", ["S1", "RR1a90"], qs, items, order, cap_s=CAP, chunk=2))
