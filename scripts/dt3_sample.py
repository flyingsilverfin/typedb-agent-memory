"""DT3 sample: ~148 questions outside DR1's sample and pilot, seed 20261110, nested (round-robin over strata) run order.
    .venv/bin/python scripts/dt3_sample.py   -> runs/dt3/sample.json (ids and metadata only)"""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
s = json.load(open(ROOT / "runs/dr1/sample.json")); used = {q["qa_id"] for q in s["questions"] + s["pilot"]}
rng = random.Random(20261110)
# (dataset, abstention?, categories or None for all non-temporal answerable, n)
PLAN = [
 ("longmemeval_s", True, None, 14),
 ("longmemeval_s", False, ["temporal-reasoning"], 14),
 ("longmemeval_s", False, ["knowledge-update"], 10),
 ("longmemeval_s", False, ["multi-session"], 12),
 ("longmemeval_s", False, ["single-session-user", "single-session-assistant", "single-session-preference"], 16),
 ("beam_100k", True, None, 8), ("beam_1m", True, None, 8),
 ("locomo_refined", False, ["single-hop", "multi-hop", "open-domain"], 18),
 ("beam_100k", False, "NT", 14), ("beam_1m", False, "NT", 14),
 ("locomo_refined", False, ["temporal"], 12),
 ("beam_100k", False, ["temporal_reasoning"], 4), ("beam_1m", False, ["temporal_reasoning"], 4),
]
TEMPORAL = {"temporal", "temporal-reasoning", "temporal_reasoning"}
strata, out = [], []
for ds, ab, cats, n in PLAN:
    qs = [json.loads(l) for l in open(ROOT / f"data/prepared/{ds}/questions.jsonl")]
    pool = [q for q in qs if q["qa_id"] not in used and bool(q.get("_abstention")) == ab and
            (cats is None or (cats == "NT" and q["category"] not in TEMPORAL) or (isinstance(cats, list) and q["category"] in cats))]
    rng.shuffle(pool)
    # spread over users: take one per user first
    seen, first, rest = set(), [], []
    for q in pool:
        (rest if q["user_id"] in seen else first).append(q); seen.add(q["user_id"])
    pick = (first + rest)[:n]
    strata.append([{"qa_id": q["qa_id"], "dataset": ds, "category": q["category"], "user": q["user_id"], "abstention": ab,
                    "loco_temporal": ds == "locomo_refined" and q["category"] == "temporal"} for q in pick])
order = []
i = 0
while any(strata):
    for st in strata:
        if st:
            order.append(st.pop(0))
sample = {"seed": 20261110, "n": len(order), "questions": order,
          "budget": {"locomo_refined": 24000, "longmemeval_s": 30000, "beam_100k": 30000, "beam_1m": 30000}}
(ROOT / "runs/dt3/sample.json").write_text(json.dumps(sample, indent=1))
import collections
print(len(order), collections.Counter((q["dataset"], q["abstention"], q["loco_temporal"]) for q in order))
