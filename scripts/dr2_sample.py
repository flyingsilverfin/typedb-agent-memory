"""DR2 sample (seed 20261112): a fresh stratified sample, representative of each dataset's own category mix (largest-remainder
allocation of 45 questions per dataset over the dataset's categories, abstention its own category), drawn from questions not in DR1's
sample/pilot, VG1's or VG2's where possible (first unused; if a category has too few unused, VG1/VG2-used; DR1-used last).
BEAM 1M is restricted to the 12 users DR1 embedded for A1 (as VG2: A1 chunk embedding of the other 23 users would cost hours).
Order: nested; within a dataset category q's k-th question sits at (k+u)/quota, datasets interleaved at (rank+u)/n, so every prefix keeps
the mix. Ids and categories only -> runs/dr2/sample.json. No model."""
import json, random, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SEED, PER_DS = 20261112, 45
rng = random.Random(SEED)
dr = json.load(open(ROOT / "runs/dr1/sample.json"))
dr1 = {q["qa_id"] for q in dr["questions"] + dr["pilot"]}
vg1 = {q["qa_id"] for q in json.load(open(ROOT / "runs/vg1/sample.json"))["questions"]}
vg2 = {q["qa_id"] for q in json.load(open(ROOT / "runs/vg2/sample.json"))["questions"]}
b1m = set(dr["beam_1m_users"])
out, overlap, alloc_all = [], collections.Counter(), {}
for ds in ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"):
    qs = [json.loads(l) for l in open(ROOT / "data/prepared" / ds / "questions.jsonl")]
    if ds == "beam_1m":
        qs = [q for q in qs if q["user_id"] in b1m]
    cat = lambda q: "abstention" if q.get("_abstention") else q["category"]  # noqa: E731
    pools = collections.defaultdict(list)
    for q in qs: pools[cat(q)].append(q)
    tot = len(qs)
    raw = {c: PER_DS * len(v) / tot for c, v in pools.items()}
    alloc = {c: int(r) for c, r in raw.items()}
    for c in sorted(raw, key=lambda c: (-(raw[c] - alloc[c]), c))[:PER_DS - sum(alloc.values())]: alloc[c] += 1
    alloc_all[ds] = alloc
    picked = []
    for c, v in sorted(pools.items()):
        tier = lambda q: 0 if q["qa_id"] not in dr1 | vg1 | vg2 else (1 if q["qa_id"] not in dr1 else 2)  # noqa: E731
        rng.shuffle(v)
        v.sort(key=tier)   # stable: unused first, then VG-used, then DR1-used
        sel = v[:alloc[c]]
        for q in sel: overlap[(ds, "unused" if tier(q) == 0 else ("vg_used" if tier(q) == 1 else "dr1_used"))] += 1
        sel = list(sel); rng.shuffle(sel)
        for k, q in enumerate(sel):
            picked.append(((k + rng.random()) / max(alloc[c], 1), {"qa_id": q["qa_id"], "user_id": q["user_id"], "dataset": ds, "category": c}))
    picked.sort(key=lambda x: x[0])
    n = len(picked)
    out += [((i + rng.random()) / n, r) for i, (_, r) in enumerate(picked)]
out.sort(key=lambda x: x[0])
order = [r for _, r in out]
(ROOT / "runs/dr2/sample.json").write_text(json.dumps({"seed": SEED, "per_dataset": PER_DS, "allocation": alloc_all, "pilot": [], "questions": order,
                                                       "beam_1m_users": sorted(b1m)}))
print(len(order), collections.Counter(r["dataset"] for r in order)); print(dict(overlap)); print(alloc_all)
print("first 60 by dataset", collections.Counter(r["dataset"] for r in order[:60]))
