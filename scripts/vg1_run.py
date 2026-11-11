"""VG1 reader+judge runs: S1, VG, VGC on changed prompts; order: 2 targets then 1 control.  flock var/mac_chat.lock .venv/bin/python scripts/vg1_run.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import common as C
CAP = 11200.0  # amended 2026-11-10 (before any VG1 answer was read): 3,176 s of the compute counter are two stalled Ollama calls
sample = json.load(open(ROOT / "runs/vg1/sample.json"))["questions"]
qs = {}
for s in sample:
    for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
        if f'"{s["qa_id"]}"' in line[:200]:
            q = json.loads(line); q["_dataset"] = s["dataset"]; qs[q["qa_id"]] = q; break
items = {a: C.load_items_file(ROOT / "var/vg1" / (a + ".jsonl")) for a in ("S1", "VG", "VGC")}
tg = [s["qa_id"] for s in sample if s["role"] == "target"]; ct = [s["qa_id"] for s in sample if s["role"] == "control"]
order, ci = [], iter(ct)
for i, t in enumerate(tg):
    order.append(t)
    if i % 2 == 1:
        c = next(ci, None)
        if c: order.append(c)
order += list(ci)
print(C.run_changed("vg1", ["S1", "VG", "VGC"], qs, items, order, cap_s=CAP, chunk=2))
