"""CO1: the pre-registered question sample (docs/CO1.md). No model, no answers read.

    .venv/bin/python scripts/co1_sample.py            # writes runs/co1/sample.json

Strata are (dataset, category). Quotas are fixed below (150 in all). Within a stratum the questions are a seeded draw
(random.Random on the string "<seed>:<stratum>", sha512-seeded, so identical across Python builds). The nested order
puts the j-th question of a stratum of size q at key (j + 0.5) / q and sorts all questions by key, so any prefix of the
order is close to proportional to the quotas: the analysis uses the longest prefix of whole chunks that finished.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261107
CHUNK = 6

QUOTAS = {
    "locomo_refined": {"single-hop": 16, "temporal": 14, "multi-hop": 12, "open-domain": 8},
    "longmemeval_s": {"temporal-reasoning": 12, "single-session-user": 8, "multi-session": 8, "knowledge-update": 5,
                      "single-session-assistant": 4, "single-session-preference": 3},
    "beam_100k": {"event_ordering": 16, "information_extraction": 8, "temporal_reasoning": 8,
                  "abstention": 4, "contradiction_resolution": 4, "instruction_following": 4,
                  "knowledge_update": 4, "multi_session_reasoning": 4, "preference_following": 4,
                  "summarization": 4},
}
# Groups used by the bars (pre-registered):
TEMPORAL = [("locomo_refined", "temporal"), ("longmemeval_s", "temporal-reasoning"), ("beam_100k", "event_ordering"),
            ("beam_100k", "temporal_reasoning")]
ORDERING = [("beam_100k", "event_ordering")]
RECALL = [("locomo_refined", "single-hop"), ("longmemeval_s", "single-session-user"),
          ("longmemeval_s", "single-session-assistant"), ("beam_100k", "information_extraction")]


def main() -> int:
    picked = []
    for ds, cats in QUOTAS.items():
        qs = [json.loads(l) for l in (ROOT / "data" / "prepared" / ds / "questions.jsonl").read_text().splitlines()
              if l.strip()]
        for cat, q in cats.items():
            pool = [x for x in qs if x["category"] == cat]
            assert len(pool) >= q, (ds, cat, len(pool), q)
            rng = random.Random("%d:%s|%s" % (SEED, ds, cat))
            chosen = rng.sample(pool, q)          # draw order is random; position j gives the nested key
            for j, x in enumerate(chosen):
                picked.append({"qa_id": x["qa_id"], "user_id": x["user_id"], "dataset": ds, "category": cat,
                               "key": (j + 0.5) / q, "stratum_size": q})
    picked.sort(key=lambda r: (r["key"], r["dataset"], r["category"], r["qa_id"]))
    for i, r in enumerate(picked):
        r["order"] = i
        r["chunk"] = i // CHUNK
        r["groups"] = [g for g, lst in (("temporal", TEMPORAL), ("ordering", ORDERING), ("recall", RECALL))
                       if (r["dataset"], r["category"]) in lst]
        r.pop("key")
    out = {"seed": SEED, "chunk": CHUNK, "n": len(picked), "quotas": QUOTAS,
           "groups": {"temporal": TEMPORAL, "ordering": ORDERING, "recall": RECALL}, "questions": picked}
    (ROOT / "runs" / "co1" / "sample.json").write_text(json.dumps(out, indent=1))
    # prefix composition for the record
    for n in (30, 60, 72, 90, 120, 150):
        sub = picked[:n]
        by = {}
        for r in sub:
            by[r["dataset"]] = by.get(r["dataset"], 0) + 1
        print(n, by, "temporal", sum("temporal" in r["groups"] for r in sub), "recall", sum("recall" in r["groups"] for r in sub),
              "event_ordering", sum("ordering" in r["groups"] for r in sub), "cats", len({(r['dataset'], r['category']) for r in sub}))
    print("users", len({r["user_id"] for r in picked}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
