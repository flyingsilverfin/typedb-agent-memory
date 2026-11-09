#!/usr/bin/env python
"""DG1 step 2: latest-message anchor proxy vs question_time. Only LongMemEval carries question_time; after_add_index is null everywhere."""
import json, sys, statistics, re, collections
from datetime import datetime, timezone
ROOT = "/home/user/typedb-agent-memory"
REL = re.compile(r"\b(ago|yesterday|last (week|month|year|weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|this (week|month|year)|recently|past (few|couple)|in the (last|past)|(days?|weeks?|months?) (since|before|after|passed))\b", re.I)
qs = [json.loads(l) for l in open(f"{ROOT}/data/prepared/longmemeval_s/questions.jsonl")]
qs = [q for q in qs if q["category"] == "temporal-reasoning"]
last = {}
for l in open(f"{ROOT}/data/prepared/longmemeval_s/adds.jsonl"):
    a = json.loads(l); u = a["user_id"]
    for m in a["messages"]:
        if m["role"] == "user": last[u] = max(last.get(u, 0), m["timestamp"])
res = []
for q in qs:
    qt = datetime.fromisoformat(q["question_time"].replace("Z", "+00:00")); lt = datetime.fromtimestamp(last[q["user_id"]] / 1000, timezone.utc)
    gap = (qt.date() - lt.date()).days
    res.append((gap, bool(REL.search(q["query"]))))
def stats(g):
    g = [x[0] for x in g]
    return dict(n=len(g), within0=sum(x == 0 for x in g) / len(g), le1=sum(abs(x) <= 1 for x in g) / len(g), le7=sum(abs(x) <= 7 for x in g) / len(g), median_gap_days=statistics.median(g), p90=sorted(g)[int(.9 * len(g))], min=min(g), max=max(g))
out = dict(longmemeval_s_temporal_all=stats(res), longmemeval_s_temporal_relative_wording=stats([r for r in res if r[1]]),
           note="locomo_refined, beam_100k, beam_1m have question_time=null and after_add_index=null: no question clock to compare; proxy unverifiable there. LME: proxy = latest user message of the haystack (after_add_index null so all messages precede the question).")
json.dump(out, open(f"{ROOT}/runs/dg1/anchor_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
