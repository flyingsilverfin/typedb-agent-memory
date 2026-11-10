"""VF1 population (metadata only, seed 20261110): every abstention question that has an S0 row (DR1's 136 + DT3's finished
questions) and 40 answerable controls with S0 rows, matched to abstention questions by dataset then category (relaxed to dataset).
-> runs/vf1/sample.json (ids and metadata)"""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3.common import question, load_rows
from tam.ub1 import common as UC
pop = []
for q in UC.load_questions():
    pop.append({"qa_id": q["qa_id"], "dataset": q["_dataset"], "category": q["category"], "user": q["user_id"], "abstention": q["_abst"], "src": "dr1"})
dt3 = json.load(open(ROOT / "runs/dt3/sample.json"))
done = load_rows(ROOT / "var/dt3/answers/DG.jsonl")
for q in dt3["questions"]:
    if q["qa_id"] in done:
        pop.append({"qa_id": q["qa_id"], "dataset": q["dataset"], "category": q["category"], "user": q["user"], "abstention": q["abstention"], "src": "dt3"})
ab = [p for p in pop if p["abstention"]]
cands = [p for p in pop if not p["abstention"]]
rng = random.Random(20261110)
rng.shuffle(cands)
ctrl, used = [], set()
for i in range(40):
    a = ab[i % len(ab)]
    for rule in (lambda c: c["dataset"] == a["dataset"] and c["category"] == a["category"], lambda c: c["dataset"] == a["dataset"], lambda c: True):
        pick = next((c for c in cands if c["qa_id"] not in used and rule(c)), None)
        if pick: break
    used.add(pick["qa_id"]); ctrl.append(dict(pick, matched_to=a["qa_id"]))
rec = {"seed": 20261110, "abstention": ab, "controls": ctrl}
(ROOT / "runs/vf1").mkdir(exist_ok=True)
(ROOT / "runs/vf1/sample.json").write_text(json.dumps(rec, indent=1))
import collections
print(len(ab), len(ctrl), collections.Counter(p["dataset"] for p in ab), collections.Counter(p["dataset"] for p in ctrl))
