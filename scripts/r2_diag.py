#!/usr/bin/env python
"""R2 exploratory (added after the freeze, no verdict): how the assembly fills the budget and why a larger pool alone
changes nothing. On BEAM 1M (all questions with evidence) at 32,768 tokens:

  * for pool n in 300, 500, 1000 (as-is assembly): the number of questions whose item list differs from pool 200's;
  * for the tail pack at pool 400 against the same pool without it: the questions where the pack acts, the messages and
    tokens it adds, the budget left unused by the unpacked list, and the share of the added messages that are labelled
    evidence against the share among the messages the unpacked list holds.

    .venv/bin/python scripts/r2_diag.py            # -> runs/r2/diag_pool.json (metrics only)
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import statistics  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.r2.arms import R2Expander, t0_params  # noqa: E402
from tam.r2.ctx import R2_RUNS, R2Context  # noqa: E402
from tam.tier0 import base_id  # noqa: E402
from tam.tier0v2 import FRAMING_TOKENS  # noqa: E402

B = 32_768


def contents(items):
    return [(it.content, tuple(sorted(it.message_ids))) for it in items]


def main():
    ctx = R2Context("beam_1m", log=lambda *a: None)
    p = t0_params(B)
    base = R2Expander(ctx, pool=200)
    ref = {q["qa_id"]: contents(base.search(q["user_id"], q["query"], p, 100, budget=B)) for q in ctx.questions}
    out = {"dataset": "beam_1m", "budget": B, "questions": len(ctx.questions), "pool_changes_the_list": {}}
    for n in (300, 500, 1000):
        ex = R2Expander(ctx, pool=n)
        diff = sum(1 for q in ctx.questions
                   if contents(ex.search(q["user_id"], q["query"], p, 100, budget=B)) != ref[q["qa_id"]])
        out["pool_changes_the_list"][str(n)] = {"questions_with_a_different_list": diff}
    plain, packed = R2Expander(ctx, pool=400), R2Expander(ctx, pool=400, pack=True)
    acted = []
    unused, added_msgs, added_tok, base_msgs = [], [], [], []
    ev_added = ev_base = n_added = n_base = 0
    n_items = []
    for q in ctx.questions:
        ev = {base_id(e) for e in q["evidence"]}
        a = plain.search(q["user_id"], q["query"], p, 100, budget=B)
        b = packed.search(q["user_id"], q["query"], p, 100, budget=B)
        tot = sum(ctx.tok(i.content) + FRAMING_TOKENS for i in a)
        n_items.append(len(a))
        unused.append(max(0, B - tot) if tot <= B else 0)
        held = set().union(*[i.message_ids for i in a]) if a else set()
        base_msgs.append(len(held))
        ev_base += len(held & ev)
        n_base += len(held)
        if contents(a) != contents(b):
            new = b[-1].message_ids - a[-1].message_ids
            acted.append(q["qa_id"])
            added_msgs.append(len(new))
            added_tok.append(sum(ctx.tok(i.content) + FRAMING_TOKENS for i in b) - tot)
            ev_added += len(new & ev)
            n_added += len(new)
    k = len(ctx.questions)
    out["tail_pack_at_pool_400"] = {
        "questions_where_the_pack_acts": len(acted),
        "share_of_questions": round(100 * len(acted) / k, 1),
        "median_items_in_unpacked_list": statistics.median(n_items),
        "median_unused_budget_tokens_unpacked": int(statistics.median(unused)),
        "mean_unused_budget_tokens_unpacked": int(statistics.fmean(unused)),
        "median_messages_added": statistics.median(added_msgs) if added_msgs else 0,
        "median_tokens_added": int(statistics.median(added_tok)) if added_tok else 0,
        "evidence_share_of_added_messages_pct": round(100 * ev_added / max(n_added, 1), 2),
        "evidence_share_of_messages_in_unpacked_list_pct": round(100 * ev_base / max(n_base, 1), 2),
        "median_messages_in_unpacked_list": statistics.median(base_msgs),
    }
    (R2_RUNS / "diag_pool.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
