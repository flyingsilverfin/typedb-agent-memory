"""VG1 sample (seed 20261110): 65 update/contradiction targets (BEAM KU+CR 25 per size incl. all in DR1's 136; LME knowledge-update 15 non-abstention
incl. DR1's) and 65 other-category controls with the same dataset mix (DR1's first). Ids and categories only -> runs/vg1/sample.json."""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.ub1 import common as UC
rng = random.Random(20261110)
dr1 = {q["qa_id"] for q in UC.load_questions()}
allq = {ds: [json.loads(l) for l in open(ROOT / "data/prepared" / ds / "questions.jsonl")] for ds in ("longmemeval_s", "beam_100k", "beam_1m")}
TGT = {"beam_100k": ({"knowledge_update", "contradiction_resolution"}, 25), "beam_1m": ({"knowledge_update", "contradiction_resolution"}, 25),
       "longmemeval_s": ({"knowledge-update"}, 15)}
def take(ds, cats, n, want_target):
    pool = [q for q in allq[ds] if not q.get("_abstention") and ((q["category"] in cats) == want_target)]
    a = [q for q in pool if q["qa_id"] in dr1]; b = [q for q in pool if q["qa_id"] not in dr1]
    rng.shuffle(b)
    if want_target:
        a = a[:n]
        # balance categories among the added ones
        return a + b[:n - len(a)]
    rng.shuffle(a)
    return (a + b)[:n]
out = []
for ds, (cats, n) in TGT.items():
    for want in (True, False):
        for q in take(ds, cats, n, want):
            out.append({"qa_id": q["qa_id"], "user_id": q["user_id"], "dataset": ds, "category": q["category"], "role": "target" if want else "control",
                        "in_dr1": q["qa_id"] in dr1})
tg = [x for x in out if x["role"] == "target"]; ct = [x for x in out if x["role"] == "control"]
rng.shuffle(tg); rng.shuffle(ct)
order = [x for p in zip(tg, ct) for x in p]
(ROOT / "runs/vg1").mkdir(parents=True, exist_ok=True)
(ROOT / "runs/vg1/sample.json").write_text(json.dumps({"seed": 20261110, "questions": order}, indent=0))
import collections
print(len(tg), len(ct), collections.Counter((x["dataset"], x["category"], x["role"]) for x in order))
