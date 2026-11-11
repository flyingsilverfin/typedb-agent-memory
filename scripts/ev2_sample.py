"""EV2 sample (seed 20261111): the 31 users EV1 extracted events for (runs/ev1/sample.json users; no new extraction). Targets: temporal / event-ordering questions of those users
(all LoCoMo temporal questions of the 10 users are drawn at random to 28; LongMemEval-S temporal-reasoning 11 (one per user); BEAM 100K temporal_reasoning + event_ordering 31 at random);
total 70 (EV1's 73 targets are eligible, EV1 answers are not reused). Controls 30: answerable non-temporal, non-summarization questions of the same users (LoCoMo 12, BEAM 100K 18; LongMemEval users have one question each).
Ids/categories only -> runs/ev2/sample.json."""
import json, random, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rng = random.Random(20261111)
users = set(json.load(open(ROOT / "runs/ev1/sample.json"))["users"])
TG = {"temporal", "temporal-reasoning", "temporal_reasoning", "event_ordering"}
QT = {"locomo_refined": 28, "longmemeval_s": 11, "beam_100k": 31}; QC = {"locomo_refined": 12, "longmemeval_s": 0, "beam_100k": 18}
tg, ct = [], []
for ds in QT:
    qs = [json.loads(l) for l in open(ROOT / "data/prepared" / ds / "questions.jsonl")]
    qs = [q for q in qs if q["user_id"] in users and not q.get("_abstention")]
    def row(q, role): return {"qa_id": q["qa_id"], "user_id": q["user_id"], "dataset": ds, "category": q["category"], "role": role}
    t = [row(q, "target") for q in qs if q["category"] in TG]; c = [row(q, "control") for q in qs if q["category"] not in TG and q["category"] != "summarization"]
    rng.shuffle(t); rng.shuffle(c)
    print(ds, "available targets", len(t), "controls", len(c))
    tg += t[:QT[ds]]; ct += c[:QC[ds]]
rng.shuffle(tg); rng.shuffle(ct)
order, ci = [], iter(ct)
for i, t in enumerate(tg):  # 7 targets : 3 controls
    order.append(t)
    if i % 7 in (1, 3, 5):
        c = next(ci, None)
        if c: order.append(c)
order += list(ci)
(ROOT / "runs/ev2").mkdir(exist_ok=True)
(ROOT / "runs/ev2/sample.json").write_text(json.dumps({"seed": 20261111, "users": sorted(users), "questions": order}))
print(len(tg), len(ct), collections.Counter((x["dataset"], x["role"]) for x in order))
