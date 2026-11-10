"""QD1 sample: DR1 questions in G4_TCALC, G7_AGG, G2_PARTIAL (all S0-wrong) + an equal number of S0-correct controls matched
on (dataset, category), seed 20261110, chosen from the 55 S0-correct questions with no group. -> runs/qd1/sample.json (ids only)"""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.ub1 import common as UC
qs = UC.load_questions()
tgt = [q for q in qs if q["_group"] in ("G4_TCALC", "G7_AGG", "G2_PARTIAL")]
pool = [q for q in qs if q["_group"] == "NONE_S0_OK" and q["_s0"]["score"] >= 0.999]
rng = random.Random(20261110)
ctrl, used = [], set()
for t in tgt:
    cands = [c for c in pool if c["qa_id"] not in used and c["_dataset"] == t["_dataset"] and c["category"] == t["category"]]
    if not cands:    # relax to dataset only
        cands = [c for c in pool if c["qa_id"] not in used and c["_dataset"] == t["_dataset"]]
    if not cands:
        cands = [c for c in pool if c["qa_id"] not in used]
    c = rng.choice(cands); used.add(c["qa_id"]); ctrl.append((c, t))
rec = {"seed": 20261110, "targeted": [{"qa_id": q["qa_id"], "group": q["_group"], "dataset": q["_dataset"], "category": q["category"], "user": q["user_id"]} for q in tgt],
       "controls": [{"qa_id": c["qa_id"], "matched_to": t["qa_id"], "dataset": c["_dataset"], "category": c["category"], "user": c["user_id"],
                     "exact_category_match": c["category"] == t["category"]} for c, t in ctrl]}
(ROOT / "runs/qd1/sample.json").write_text(json.dumps(rec, indent=1))
print(len(tgt), len(ctrl), sum(c["exact_category_match"] for c in rec["controls"]))
