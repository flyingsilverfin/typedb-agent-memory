"""EV1 sample (seed 20261110). Users: those of DR1's analysed temporal / event-ordering / summarization questions in LoCoMo, LongMemEval-S, BEAM 100K
(BEAM 1M left out for cost). Targets: DR1's temporal/ordering questions of those users + extra BEAM 100K temporal/ordering and LoCoMo temporal questions of the same users
(12 + 13). Controls: DR1's other answerable questions of the same users. Ids and categories only -> runs/ev1/sample.json."""
import json, random, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.ub1 import common as UC
rng = random.Random(20261110)
qs = UC.load_questions()
SCOPE = {"locomo_refined", "longmemeval_s", "beam_100k"}
TEMP = {"temporal", "temporal-reasoning", "temporal_reasoning", "event_ordering", "summarization"}
TGT = {"temporal", "temporal-reasoning", "temporal_reasoning", "event_ordering"}
users = {q["user_id"] for q in qs if q["_dataset"] in SCOPE and q["category"] in TEMP}
dr1 = {q["qa_id"] for q in qs}
out = []
for q in qs:
    if q["user_id"] in users and q["_dataset"] in SCOPE:
        if q["category"] in TGT:
            out.append((q, "target", True))
        elif not q["_abst"] and q["category"] != "summarization":
            out.append((q, "control", True))
extra = {"locomo_refined": 13, "beam_100k": 12}
for ds, n in extra.items():
    pool = [json.loads(l) for l in open(ROOT / "data/prepared" / ds / "questions.jsonl")]
    pool = [q for q in pool if q["user_id"] in users and q["category"] in TGT and q["qa_id"] not in dr1]
    rng.shuffle(pool)
    for q in pool[:n]:
        out.append((q, "target", False))
rows = [{"qa_id": q["qa_id"], "user_id": q["user_id"], "dataset": q.get("_dataset") or ds_of, "category": q["category"], "role": r, "in_dr1": d}
        for q, r, d in [(q, r, d) for q, r, d in out] for ds_of in [q.get("_dataset", "")]]
for r in rows:
    if not r["dataset"]:
        r["dataset"] = r["qa_id"].split(":")[0] if not r["qa_id"].startswith("beam") else r["qa_id"].split(":")[0]
tg = [r for r in rows if r["role"] == "target"]; ct = [r for r in rows if r["role"] == "control"]
rng.shuffle(tg); rng.shuffle(ct)
order = []
ci = iter(ct)
for i, t in enumerate(tg):  # about 1 control per 2.5 targets, interleaved
    order.append(t)
    if i % 5 in (1, 3):
        c = next(ci, None)
        if c: order.append(c)
order += list(ci)
(ROOT / "runs/ev1").mkdir(parents=True, exist_ok=True)
(ROOT / "runs/ev1/sample.json").write_text(json.dumps({"seed": 20261110, "users": sorted(users), "questions": order}))
print(len(tg), len(ct), len(users), collections.Counter((r["dataset"], r["role"]) for r in order))
