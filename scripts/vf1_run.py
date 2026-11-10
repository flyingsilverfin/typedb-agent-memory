"""VF1 step 2: reader on S0 folders with the note prepended, for the 'not covered' questions only (others keep S0's answer).
Cap: total VF1 compute 3,000 s.  flock .../var/mac_chat.lock .venv/bin/python scripts/vf1_run.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3 import common as N
from tam.tier1.items import Item
from tam.vf1 import data as D
VAR, RUNS = ROOT / "var/vf1", ROOT / "runs/vf1"
samp = json.load(open(RUNS / "sample.json"))
src = {p["qa_id"]: p for p in samp["abstention"] + samp["controls"]}
cls = {json.loads(l)["qa_id"]: json.loads(l) for l in open(VAR / "classify.jsonl")}
flagged = [q for q, r in cls.items() if r["verdict"] == "not covered"]
# abstention and controls alternate so a cap cut keeps both
flagged.sort(key=lambda q: (src[q]["kind"] if "kind" in src[q] else ("abstention" if src[q]["abstention"] else "control")))
ab = [q for q in flagged if src[q]["abstention"]]; ct = [q for q in flagged if not src[q]["abstention"]]
order = [x for pair in zip(ab, ct) for x in pair] + ab[len(ct):] + ct[len(ab):]
qs = {q: N.question(src[q]["dataset"], q) for q in order}
items = {q: [Item(cls[q]["note"], [], None)] + D.s0_items(q, src[q]["src"]) for q in order}
print(N.run_arm("vf1", "VF", qs, items, N.BUDGET, var=VAR, runs=RUNS, cache_path=VAR / "llm_calls.sqlite", cap_s=3000.0, order=order))
