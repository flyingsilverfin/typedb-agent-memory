"""VG2 sample (seed 20261111): fresh targets and controls disjoint from VG1's sample and DR1's 136 + pilot. No model.
Targets: BEAM 100K and BEAM 1M (12 DR1-ingested users) knowledge_update + contradiction_resolution, LongMemEval-S knowledge-update (non-abstention): all that remain.
LoCoMo: no category marks changed statements, so no LoCoMo targets. Controls: 100 stratified over the other categories and four datasets incl. abstention.
Ids/categories only -> runs/vg2/sample.json."""
import json, random, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SEED = 20261111
rng = random.Random(SEED)
dr = json.load(open(ROOT / "runs/dr1/sample.json")); vg = json.load(open(ROOT / "runs/vg1/sample.json"))["questions"]
excl = {q["qa_id"] for q in dr["questions"] + dr["pilot"]} | {q["qa_id"] for q in vg}
b1m = set(dr["beam_1m_users"])
TG = {"beam_100k": {"knowledge_update", "contradiction_resolution"}, "beam_1m": {"knowledge_update", "contradiction_resolution"}, "longmemeval_s": {"knowledge-update"}}
QUOTA = {"locomo_refined": 20, "longmemeval_s": 24, "beam_100k": 28, "beam_1m": 28}
tg, ct = [], []
for ds in ("beam_100k", "beam_1m", "longmemeval_s", "locomo_refined"):
    qs = [json.loads(l) for l in open(ROOT / "data/prepared" / ds / "questions.jsonl")]
    qs = [q for q in qs if q["qa_id"] not in excl and (ds != "beam_1m" or q["user_id"] in b1m)]
    def row(q, role):
        return {"qa_id": q["qa_id"], "user_id": q["user_id"], "dataset": ds, "category": "abstention" if q.get("_abstention") else q["category"], "role": role}
    pool = {}
    for q in qs:
        is_t = ds in TG and q["category"] in TG[ds] and not q.get("_abstention")
        if is_t:
            tg.append(row(q, "target"))
        elif not (ds in TG and q["category"] in TG[ds]):  # KU/CR abstention questions are neither
            r = row(q, "control"); pool.setdefault(r["category"], []).append(r)
    for v in pool.values(): rng.shuffle(v)
    cats = sorted(pool); picked = []
    while len(picked) < QUOTA[ds]:
        for c in cats:
            if pool[c] and len(picked) < QUOTA[ds]: picked.append(pool[c].pop())
    ct += picked
rng.shuffle(tg); rng.shuffle(ct)
order, ci = [], iter(ct)
for i, t in enumerate(tg):  # 3 targets : 2 controls, so every prefix keeps the ratio
    order.append(t)
    if i % 3 in (0, 2):
        c = next(ci, None)
        if c: order.append(c)
order += list(ci)
(ROOT / "runs/vg2").mkdir(parents=True, exist_ok=True)
(ROOT / "runs/vg2/sample.json").write_text(json.dumps({"seed": SEED, "questions": order}))
print(len(tg), len(ct), collections.Counter((x["dataset"], x["role"]) for x in order)); print(collections.Counter((x["category"]) for x in ct))
