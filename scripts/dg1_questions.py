#!/usr/bin/env python
"""DG1 step 1: temporal question mix per dataset + 40-row self-check sheet (var/dg1, has question text)."""
import json, random, collections, sys
sys.path.insert(0, "/home/user/typedb-agent-memory")
from tam.dg1.classify import classify
ROOT = "/home/user/typedb-agent-memory"
TEMPORAL = {"locomo_refined": ["temporal"], "longmemeval_s": ["temporal-reasoning"], "beam_100k": ["temporal_reasoning", "event_ordering"], "beam_1m": ["temporal_reasoning", "event_ordering"]}
out = {}; rows = []
for ds, cats in TEMPORAL.items():
    for l in open(f"{ROOT}/data/prepared/{ds}/questions.jsonl"):
        q = json.loads(l)
        if q["category"] in cats:
            c = classify(q["query"]); rows.append(dict(qa_id=q["qa_id"], ds=ds, cat=q["category"], cls=c, query=q["query"], answer=q["answer"]))
for ds in TEMPORAL:
    for cat in sorted({r["cat"] for r in rows if r["ds"] == ds}):
        out[f"{ds}/{cat}"] = dict(collections.Counter(r["cls"] for r in rows if r["ds"] == ds and r["cat"] == cat))
        out[f"{ds}/{cat}"]["n"] = sum(1 for r in rows if r["ds"] == ds and r["cat"] == cat)
json.dump(out, open(f"{ROOT}/runs/dg1/question_mix.json", "w"), indent=1)
random.seed(20261109); sample = random.sample(rows, 40)
json.dump(rows, open(f"{ROOT}/var/dg1/temporal_questions.json", "w"))
json.dump(sample, open(f"{ROOT}/var/dg1/selfcheck_sample.json", "w"), indent=1)
print(json.dumps(out, indent=1))
for r in sample: print(r["cls"][:5].ljust(6), r["ds"][:6], r["query"][:130])
