"""DR1: the pre-registered question sample (docs/DR1.md). No model, no answers, no retrieval result looked at.

    .venv/bin/python scripts/dr1_sample.py            # writes runs/dr1/sample.json

Strata are (dataset, category), with abstention questions (`_abstention`) as their own category in every dataset. Quotas
are fixed below (137 in all). BEAM 1M draws only from 12 of its 35 users (a seeded draw), because InvMem's exact recipe
(arm A1) embeds every 320-token chunk of a user's history (about 21 chunks per second on the Mac). Within a stratum the
questions are a seeded draw (random.Random on "<seed>:<stratum>"), at most 4 per BEAM 1M user. The order puts the j-th
question of a stratum of size q at key (j + 0.5) / q and sorts all questions by key (ties by dataset, category and
qa_id), so any prefix is close to proportional to the quotas. Chunks of 6 questions in that order are the unit of
the run. Five pilot questions (timing only, answers never read) are drawn first and excluded from the sample.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261107
CHUNK = 8
BEAM1M_USERS = 12
MAX_PER_USER_B1M = 4

QUOTAS = {
    "locomo_refined": {"temporal": 28, "single-hop": 6, "multi-hop": 6, "open-domain": 4},
    "longmemeval_s": {"temporal-reasoning": 10, "knowledge-update": 4, "multi-session": 4, "single-session-user": 3,
                      "single-session-assistant": 2, "single-session-preference": 2, "abstention": 6},
    "beam_100k": {"temporal_reasoning": 5, "event_ordering": 5, "abstention": 4, "contradiction_resolution": 3,
                  "information_extraction": 3, "instruction_following": 2, "knowledge_update": 2,
                  "multi_session_reasoning": 2, "preference_following": 2, "summarization": 2},
    "beam_1m": {"abstention": 4, "temporal_reasoning": 4, "event_ordering": 3, "contradiction_resolution": 3,
                "information_extraction": 3, "instruction_following": 3, "knowledge_update": 3,
                "multi_session_reasoning": 3, "preference_following": 3, "summarization": 3},
}
# Service answer budget (TAM_ANSWER_BUDGET) and the reader's budget for the dataset, in o200k tokens. The local reader's context is
# 32,768 Qwen tokens; Qwen/o200k is about 1.05 (BEAM, LongMemEval-S) and 1.16 (LoCoMo-Refined), so 30,000 and 24,000 fit.
BUDGET = {"locomo_refined": 24000, "longmemeval_s": 30000, "beam_100k": 30000, "beam_1m": 30000}
PILOT = [("beam_1m", "information_extraction"), ("beam_1m", "knowledge_update"), ("beam_1m", "multi_session_reasoning"),
         ("locomo_refined", "temporal"), ("beam_100k", "summarization")]
# Pre-registered groups (a question can be in several). `abstention` is its own category in every dataset.
GROUPS = {
    "T": [("locomo_refined", "temporal"), ("longmemeval_s", "temporal-reasoning"), ("beam_100k", "temporal_reasoning"),
          ("beam_1m", "temporal_reasoning")],
    "O": [("beam_100k", "event_ordering"), ("beam_1m", "event_ordering")],
    "R": [("locomo_refined", "single-hop"), ("longmemeval_s", "single-session-user"),
          ("longmemeval_s", "single-session-assistant"), ("beam_100k", "information_extraction"),
          ("beam_1m", "information_extraction")],
    "ABS": [(d, "abstention") for d in QUOTAS],
}


def cat_of(q: dict) -> str:
    return "abstention" if q.get("_abstention") else q["category"]


def main() -> int:
    qs = {}
    for ds in QUOTAS:
        qs[ds] = [json.loads(l) for l in (ROOT / "data" / "prepared" / ds / "questions.jsonl").read_text().splitlines()
                  if l.strip()]
    users_b1m = sorted({q["user_id"] for q in qs["beam_1m"]})
    rng_u = random.Random("%d:beam_1m_users" % SEED)
    keep_users = set(rng_u.sample(users_b1m, BEAM1M_USERS))
    eligible = {}
    for ds, lst in qs.items():
        el = [q for q in lst if (q.get("_abstention") or q["evidence"])]
        if ds == "beam_1m":
            el = [q for q in el if q["user_id"] in keep_users]
        eligible[ds] = el
    # pilot first
    pilot = []
    for ds, cat in PILOT:
        pool = [q for q in eligible[ds] if cat_of(q) == cat]
        rng = random.Random("%d:pilot|%s|%s" % (SEED, ds, cat))
        q = rng.choice(pool)
        pilot.append({"qa_id": q["qa_id"], "user_id": q["user_id"], "dataset": ds, "category": cat})
    pilot_ids = {p["qa_id"] for p in pilot}
    picked = []
    for ds, cats in QUOTAS.items():
        for cat, n in cats.items():
            pool = [q for q in eligible[ds] if cat_of(q) == cat and q["qa_id"] not in pilot_ids]
            assert len(pool) >= n, (ds, cat, len(pool), n)
            rng = random.Random("%d:%s|%s" % (SEED, ds, cat))
            rng.shuffle(pool)
            chosen, per_user = [], {}
            for q in pool:
                if ds == "beam_1m" and per_user.get(q["user_id"], 0) >= MAX_PER_USER_B1M:
                    continue
                chosen.append(q)
                per_user[q["user_id"]] = per_user.get(q["user_id"], 0) + 1
                if len(chosen) == n:
                    break
            assert len(chosen) == n, (ds, cat)
            for j, x in enumerate(chosen):
                picked.append({"qa_id": x["qa_id"], "user_id": x["user_id"], "dataset": ds, "category": cat,
                               "key": (j + 0.5) / n, "stratum_size": n, "budget": BUDGET[ds],
                               "abstention": bool(x.get("_abstention")), "has_evidence": bool(x["evidence"])})
    picked.sort(key=lambda r: (r["key"], r["dataset"], r["category"], r["qa_id"]))
    for i, r in enumerate(picked):
        r["order"] = i
        r["chunk"] = i // CHUNK
        r["groups"] = [g for g, lst in GROUPS.items() if (r["dataset"], r["category"]) in lst]
        r.pop("key")
    out = {"seed": SEED, "chunk": CHUNK, "n": len(picked), "quotas": QUOTAS, "budget": BUDGET,
           "beam_1m_users": sorted(keep_users), "groups": GROUPS, "pilot": pilot, "questions": picked}
    (ROOT / "runs" / "dr1").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "dr1" / "sample.json").write_text(json.dumps(out, indent=1))
    for n in (32, 64, 96, 137):
        sub = picked[:n]
        by = {}
        for r in sub:
            by[r["dataset"]] = by.get(r["dataset"], 0) + 1
        print(n, by, {g: sum(g in r["groups"] for r in sub) for g in GROUPS})
    print("users", len({r["user_id"] for r in picked}), "per dataset",
          {ds: len({r["user_id"] for r in picked if r["dataset"] == ds}) for ds in QUOTAS})
    return 0


if __name__ == "__main__":
    sys.exit(main())
