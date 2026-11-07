#!/usr/bin/env python
"""R2 exploratory (added after the review, no verdict): the small checks the write-up cites that no other script saved.

  * the cost of the offline tail pack per Search (BEAM 1M, pool 400, first 60 questions, warm token cache);
  * the five questions whose served pack differs from the offline one: tied cosines in the top 430 and at the pool-400
    boundary;
  * the size of a LoCoMo-Refined user's whole history in o200k tokens, content only and rendered as the reader sees it
    ('[date] content' plus 4 framing tokens per message);
  * the token count of the served lists (var/r2/lat/<name>.replies.jsonl): how many exceed 32,768 and the median.

    .venv/bin/python scripts/r2_diag2.py            # -> runs/r2/diag_misc.json (metrics only)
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
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.r2 import arms  # noqa: E402
from tam.r2.arms import R2Expander, t0_params  # noqa: E402
from tam.r2.ctx import R2_RUNS, R2Context  # noqa: E402
from tam.service.core import truncate_tokens  # noqa: E402
from tam.tier0v2 import FRAMING_TOKENS, TokenCounter  # noqa: E402

LAT = Path(config.REPO_ROOT) / "var" / "r2" / "lat"


def main():
    out = {}
    ctx = R2Context("beam_1m", log=lambda *a: None)
    # (1) pack cost
    ex = R2Expander(ctx, pool=400, pack=True)
    qs = ctx.questions[:60]
    for q in qs:
        ex.search(q["user_id"], q["query"], t0_params(32768), 100, budget=32768)
    acc = [0.0, 0, 0]
    orig = arms.pack_tail

    def timed(items, R, budget, top_k, tok, encode, framing=FRAMING_TOKENS):
        n = [0]

        def enc(s):
            n[0] += 1
            return encode(s)
        t = time.perf_counter()
        r = orig(items, R, budget, top_k, tok, enc, framing)
        acc[0] += time.perf_counter() - t
        acc[1] += n[0]
        acc[2] += 1
        return r
    arms.pack_tail = timed
    ex2 = R2Expander(ctx, pool=400, pack=True)
    t0 = time.perf_counter()
    for q in qs:
        ex2.search(q["user_id"], q["query"], t0_params(32768), 100, budget=32768)
    tot = time.perf_counter() - t0
    arms.pack_tail = orig
    out["pack_cost_offline_beam_1m_pool_400"] = {"questions": len(qs), "ms_per_search_total": round(1000 * tot / len(qs), 1),
                                                 "ms_per_search_in_pack_tail": round(1000 * acc[0] / acc[2], 1),
                                                 "exact_encodes_per_search": round(acc[1] / acc[2], 1)}
    # (2) the questions where the served pack differed from the offline one
    by = {q["qa_id"]: q for q in ctx.questions}
    rows = []
    for x in json.loads((R2_RUNS / "parity_pk400_1.json").read_text())["differences"]:
        q = by[x["qa_id"]]
        ms, mat, _ = ctx.ix.users[q["user_id"]]
        qv = np.asarray(ctx.ix.query_vec(truncate_tokens(q["query"], 8192) or " "), dtype=np.float32)
        srt = np.sort(mat @ qv)[::-1][:430]
        rows.append({"qa_id": x["qa_id"], "first_difference_index": x["first_difference"], "same_ids": x["same_ids"],
                     "same_set_of_contents": x["same_set_of_contents"],
                     "tied_neighbours_in_top_430": int(np.sum(np.isclose(srt[1:], srt[:-1], rtol=0, atol=2e-7))),
                     "tie_at_the_400_boundary": bool(abs(srt[399] - srt[400]) < 2e-7)})
    out["pk400_parity_differences"] = rows
    # (3) LoCoMo whole histories
    lc = R2Context("locomo_refined", log=lambda *a: None)
    tok = TokenCounter()
    content, rendered = [], []
    for uid, ms in lc.data.by_user.items():
        content.append(sum(tok(m.content) for m in ms))
        rendered.append(sum(tok(m.rendered) + FRAMING_TOKENS for m in ms))
    out["locomo_whole_history_tokens"] = {"users": len(content), "content_only_median": int(statistics.median(content)),
                                          "content_only_range": [min(content), max(content)],
                                          "rendered_with_date_and_framing_median": int(statistics.median(rendered)),
                                          "rendered_range": [min(rendered), max(rendered)]}
    # (4) served lists
    served = {}
    for name in ("today_1", "pk200_1", "pk400_1", "p400_2"):
        p = LAT / (name + ".replies.jsonl")
        if not p.exists():
            continue
        t = []
        for line in open(p):
            r = json.loads(line)
            t.append(sum(tok(c) + FRAMING_TOKENS for _, c in r["items"]))
        served[name] = {"lists": len(t), "median_tokens": int(statistics.median(t)), "max_tokens": max(t),
                        "lists_over_32768": sum(1 for x in t if x > 32768)}
    out["served_list_tokens"] = served
    (R2_RUNS / "diag_misc.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
