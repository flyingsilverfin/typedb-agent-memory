#!/usr/bin/env python
"""EL1 rows: arms T, E, C (tam/el1/design.txt) scored with Tier 0 v2. Writes var/el1/rows_<ds>.jsonl.
    .venv/bin/python scripts/el1_run.py --dataset beam_100k --stores runs/typed/p2/stores
    .venv/bin/python scripts/el1_run.py --dataset beam_1m --stores runs/e2c/stores/change"""
from __future__ import annotations

import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tam import config  # noqa: E402
from tam.el1 import arms as A  # noqa: E402
from tam.graph.expand import Expander, Params  # noqa: E402
from tam.graph.runner import Context  # noqa: E402
from tam.service.prior import params_for_budget  # noqa: E402
from tam.tier0 import base_id  # noqa: E402
from tam.tier0v2 import FRAMING_TOKENS, _budget_sets, score_items  # noqa: E402

BUDGETS = (8192, 32768)
SLICES = (2000, 4000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.stores)
    dumps = {}
    for p in sorted(root.glob(a.dataset + "_*/store.json")):
        d = json.loads(p.read_text())
        dumps[d["user_id"]] = d
    users = sorted(dumps)
    print("users with store:", len(users), flush=True)
    ctx = Context(a.dataset, source="none", users=users, max_uncached=200)
    ex = Expander(ctx)
    tok = ctx.tok
    regs = {u: A.Registry(dumps[u]) for u in ctx.users}
    out = config.REPO_ROOT / "var" / "el1"
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / ("rows_%s.jsonl" % a.dataset), "w")
    qs = [q for q in ctx.questions if q["evidence"] and q["user_id"] in regs]
    if a.limit:
        qs = qs[:a.limit]
    print("questions:", len(qs), "users:", len(ctx.users), flush=True)
    for qi, q in enumerate(qs):
        uid, query = q["user_id"], q["query"]
        parts = ex.parts(uid)
        evid = {base_id(e) for e in q["evidence"]}
        role = {b: parts[b][0].role for b in evid if b in parts}
        ranked = ctx.ix.vector_ranked(uid, query, 100, n=len(ctx.ix.users[uid][0]))
        cos: dict = {}
        order = []
        for m, s in ranked:
            if m.base not in cos:
                cos[m.base] = s
                order.append(m.base)
        reg = regs[uid]
        matched = reg.match(query)
        targets = set()
        for c, _ in matched:
            for fs in reg.forms[c]:
                targets |= fs
        cand = {}
        for c, idf in matched:
            for b in reg.subj_msgs[c]:
                if b in parts:
                    cand[b] = cand.get(b, 0.0) + idf
        e_rank = sorted(cand, key=lambda b: (-(cand[b] + cos.get(b, 0.0)), b))[:300]
        qtok = A.content_toks(query)
        for B in BUDGETS:
            w = params_for_budget(B)
            T = ex.search(uid, query, Params("userturn", w=w.w, cap=w.cap), 100, budget=B)
            tp = ex.prefix_set(T, B)
            c_rank = [b for b in order[:200] if b not in tp]
            arms = {"T": (T, None)}
            for S in SLICES:
                for name, rk, tg in (("E", e_rank, targets), ("C", c_rank, qtok)):
                    lines = []
                    used = 0
                    for b in rk:
                        if used > S - 12:
                            break
                        line, tr = A.render_line(tok, parts[b], tg)
                        t = tok(line) + FRAMING_TOKENS
                        if used + t > S:
                            continue
                        used += t
                        text = " ".join(" ".join(p.content for p in parts[b]).split())
                        lines.append((b, line, tr, parts[b], text))
                    lines.sort(key=lambda r: (r[3][0].timestamp or 0, r[3][0].upos))
                    arms["%s%d" % (name, S)] = (A.combine(lines, T), lines)
                    arms["%ss%d" % (name, S)] = (A.combine(lines, T, strict=True), lines)
            for arm, (items, lines) in arms.items():
                r = score_items(q, items, budgets=(B,), tok=tok)
                inside, _, _, _ = _budget_sets(evid, items, B, FRAMING_TOKENS, tok)
                r.update(arm=arm, budget=B, rec=r["budget%d" % B], allin=r["budget%d_all" % B])
                for k in list(r):
                    if k.startswith(("budget", "cut", "recall")) and k not in ("budget",):
                        del r[k]
                r["ev_user"] = sum(1 for b in evid if role.get(b) == "user")
                r["ev_asst"] = sum(1 for b in evid if role.get(b) == "assistant")
                r["in_user"] = sum(1 for b in inside if role.get(b) == "user")
                r["in_asst"] = sum(1 for b in inside if role.get(b) == "assistant")
                if lines is not None:
                    lb = {x[0]: x for x in lines}
                    r["n_lines"] = len(lines)
                    r["line_tokens"] = sum(tok(x[1]) + FRAMING_TOKENS for x in lines)
                    r["ev_lines"] = sum(1 for b in evid if b in lb)
                    r["ev_lines_trunc"] = sum(1 for b in evid if b in lb and lb[b][2])
                    r["ev_lines_keep"] = sum(1 for b in evid if b in lb and A.retains(lb[b][1], lb[b][4]))
                    r["ev_not_in_T"] = sum(1 for b in evid if b in lb and b not in tp)
                r["n_matched"] = len(matched)
                r["n_cand"] = len(cand)
                f.write(json.dumps(r) + "\n")
        if (qi + 1) % 50 == 0:
            print(qi + 1, flush=True)
            f.flush()
    f.close()


if __name__ == "__main__":
    main()
