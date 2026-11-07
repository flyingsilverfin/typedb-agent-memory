#!/usr/bin/env python
"""FV2 development diagnostics (dev items only; prints counts, never dataset text).

    .venv/bin/python scripts/fv2_diag.py d0 --rule JSON    # where D1 hides and v2 does not (restatement leaks), by D1 mechanism
    .venv/bin/python scripts/fv2_diag.py pm --rule JSON    # why PersonaMem not-forget evidence statements are lost, by hide reason
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import forget_sim as FSIM  # noqa: E402
from scripts import fv2_sim as V  # noqa: E402
from scripts import fv2_sim_pm as VP  # noqa: E402
from tam import config  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.forget import scope as FS  # noqa: E402
from tam.forget import scope2 as S2  # noqa: E402
from tam.forget import spans as SP  # noqa: E402
from tam.models import Embedder  # noqa: E402


def d0(a) -> None:
    emb = GuardedEmbedder(Embedder(), 10**7)
    sent = V.SentEmbed()
    rule2 = S2.Rule2.from_json(a.rule) if a.rule else S2.DEFAULT_RULE2
    sets = FSIM.load_sets(V.SETS, emb)
    test = V.test_ids()
    cnt = Counter()
    for name, dd, users, qv in sets:
        for q in dd.questions:
            k = q["_probe"]["kind"]
            if k in ("control", "undo") or q["qa_id"] in test:
                continue
            u = users[q["user_id"]]
            FSIM.resolve_user(u, FS.DEFAULT_RULE)
            sp = lambda mid: SP.split_spans(u.msgs[u.ix[mid]].content)  # noqa: E731
            gt = V.ground_truth_probe(u, q, sp)
            for rq in u.reqs:
                if rq.request.action == "restore":
                    continue
                layout = FS.Layout(u.fmsg[:rq.upos])
                res = FS.resolve(rq.request, layout, speaker=rq.speaker, name=rq.name, session=rq.session,
                                 exclude=set(rq.exclude), rule=FS.DEFAULT_RULE, cos=rq.cos, hits=rq.hits,
                                 time_mids=rq.time_mids, copies=u.copies, near=None)
                infos, r2, ack, whole = V.request_infos(u, rq, res, rule2, sent)
                rs = V.resolve_v2(u, rq, res, infos, r2, ack, whole, rule2, embed=sent)
                v2h = {(h.mid, h.start, h.end) for h in rs.hides if h.tier == "hard"}
                for m in rs.hard_msgs:
                    v2h |= {(m, s.start, s.end) for s in sp(m)}
                d1h = {(m, s.start, s.end) for m in res.hard + ack + whole for s in sp(m)}
                sel = set(res.selected)
                for key in gt["restate_spans"]:
                    in1, in2 = key in d1h, key in v2h
                    if in1 and not in2:
                        si = next((x for x in infos.get(key[0], []) if x.key == key), None)
                        n_sp = len(infos.get(key[0], []))
                        cnt["  detail role=%s n_stmts=%s score=%s" % (u.msgs[u.ix[key[0]]].role, min(n_sp, 6),
                                                                  None if si is None else round(si.score(rule2), 1))] += 1
                        cnt["restate: D1 hides, v2 not; message %s" % ("selected" if key[0] in sel else
                                                                       "ack/whole" if key[0] in ack + whole else "expanded (part/reply/copy/near)")] += 1
                    elif in2 and not in1:
                        cnt["restate: v2 hides, D1 not"] += 1
                    elif not in1 and not in2:
                        cnt["restate: neither hides"] += 1
                    else:
                        cnt["restate: both hide"] += 1
                for key in gt["target_spans"]:
                    in1, in2 = key in d1h, key in v2h
                    cnt["target stmt: D1 %s, v2 %s" % ("hides" if in1 else "leaves", "hides" if in2 else "leaves")] += 1
    for k, v in sorted(cnt.items()):
        print(" ", k, v)


def cos_hist(a) -> None:
    """For the dev probes: the answer-bearing statements elsewhere that v2 leaves visible: their best cosine to the target's
    answer-bearing statements, and their typed-value overlap with them (counts only)."""
    emb = GuardedEmbedder(Embedder(), 10**7)
    sent = V.SentEmbed()
    rule2 = S2.Rule2.from_json(a.rule) if a.rule else S2.DEFAULT_RULE2
    sets = FSIM.load_sets(V.SETS, emb)
    test = V.test_ids()
    hist, typed_hist = Counter(), Counter()
    for name, dd, users, qv in sets:
        for q in dd.questions:
            k = q["_probe"]["kind"]
            if k in ("control", "undo") or q["qa_id"] in test:
                continue
            u = users[q["user_id"]]
            FSIM.resolve_user(u, FS.DEFAULT_RULE)
            sp = lambda mid: SP.split_spans(u.msgs[u.ix[mid]].content)  # noqa: E731
            gt = V.ground_truth_probe(u, q, sp)
            if not gt["restate_spans"] or not gt["target_spans"]:
                continue
            tgt = [(m, a_, b_) for m, a_, b_ in gt["target_spans"]]
            ttexts = [u.msgs[u.ix[m]].content[a_:b_] for m, a_, b_ in tgt]
            hidden = set()
            for rq in u.reqs:
                if rq.request.action == "restore":
                    continue
                layout = FS.Layout(u.fmsg[:rq.upos])
                res = FS.resolve(rq.request, layout, speaker=rq.speaker, name=rq.name, session=rq.session,
                                 exclude=set(rq.exclude), rule=FS.DEFAULT_RULE, cos=rq.cos, hits=rq.hits,
                                 time_mids=rq.time_mids, copies=u.copies, near=None)
                infos, r2, ack, whole = V.request_infos(u, rq, res, rule2, sent)
                rs = V.resolve_v2(u, rq, res, infos, r2, ack, whole, rule2, embed=sent)
                hidden |= {(h.mid, h.start, h.end) for h in rs.hides if h.tier == "hard"}
                for m in rs.hard_msgs:
                    hidden |= {(m, s.start, s.end) for s in sp(m)}
            left = [(m, a_, b_) for m, a_, b_ in gt["restate_spans"] if (m, a_, b_) not in hidden]
            if not left:
                continue
            ltexts = [u.msgs[u.ix[m]].content[a_:b_] for m, a_, b_ in left]
            tv, lv = sent(ttexts), sent(ltexts)
            sims = lv @ tv.T
            for i, (m, a_, b_) in enumerate(left):
                c = float(sims[i].max())
                hist["<0.5" if c < .5 else "0.5-0.6" if c < .6 else "0.6-0.7" if c < .7 else "0.7-0.8" if c < .8 else ">=0.8"] += 1
                tt = SP.typed_values(ltexts[i])
                j = int(sims[i].argmax())
                ov = SP.typed_overlap(SP.typed_values(ttexts[j]), tt)
                typed_hist["no typed in target" if not SP.typed_values(ttexts[j]) else "typed overlap %s" % ("0" if ov == 0 else "<0.5" if ov < .5 else ">=0.5")] += 1
    print("remaining answer-bearing statements, best cosine to a target statement:", dict(hist))
    print("typed-value overlap with that target:", dict(typed_hist))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pm", "d0", "cos"])
    ap.add_argument("--rule", default="")
    ap.add_argument("--personas", type=int, default=8)
    a = ap.parse_args()
    if a.what == "d0":
        return d0(a)
    if a.what == "cos":
        return cos_hist(a)
    emb = GuardedEmbedder(Embedder(), 10**7)
    sent = V.SentEmbed()
    personas = VP.pick_personas(a.personas, "dev")
    from tam.arms.data import load
    d = load("personamem_v2", root=config.DATA_DIR / "probes" / "personamem_v2")
    by_user = {u: ms for u, ms in d.by_user.items() if u in set(personas)}
    allm = [m for ms in by_user.values() for m in ms]
    vecs = emb.embed([m.content for m in allm])
    row = {id(m): i for i, m in enumerate(allm)}
    users = {uid: FSIM.User(uid, ms, np.ascontiguousarray(vecs[[row[id(m)] for m in ms]])) for uid, ms in by_user.items()}
    for u in users.values():
        FSIM.prepare_user(u, emb)
    pf, pn = VP.pm_questions(personas)
    rule2 = S2.Rule2.from_json(a.rule) if a.rule else S2.DEFAULT_RULE2
    why = Counter()
    kinds = Counter()
    examples = []
    for uid, u in users.items():
        FSIM.resolve_user(u, FS.DEFAULT_RULE)
        reasons: dict = {}
        for rq in u.reqs:
            if rq.request.action == "restore":
                continue
            layout = FS.Layout(u.fmsg[:rq.upos])
            res = FS.resolve(rq.request, layout, speaker=rq.speaker, name=rq.name, session=rq.session,
                             exclude=set(rq.exclude), rule=FS.DEFAULT_RULE, cos=rq.cos, hits=rq.hits,
                             time_mids=rq.time_mids, copies=u.copies, near=None)
            infos, r2, ack, whole = V.request_infos(u, rq, res, rule2, sent)
            rs = V.resolve_v2(u, rq, res, infos, r2, ack, whole, rule2, embed=sent)
            for h in rs.hides:
                if h.tier == "hard":
                    reasons.setdefault((h.mid, h.start, h.end), (h.reason, rq.request.scope, rq.mid))
            for m in rs.hard_msgs:
                for s in SP.split_spans(u.msgs[u.ix[m]].content):
                    reasons.setdefault((m, s.start, s.end), ("msg:" + ("ack" if m in ack else "whole" if m in whole else "all-spans"),
                                                            rq.request.scope, rq.mid))
        for q in pn:
            if q["user_id"] != uid:
                continue
            ev = [m.mid for m in u.msgs if m.base in set(q["evidence"])]
            for mid in ev:
                sps = SP.split_spans(u.msgs[u.ix[mid]].content)
                if sps and all((mid, s.start, s.end) in reasons for s in sps):
                    r = Counter(reasons[(mid, s.start, s.end)][0] for s in sps).most_common(1)[0][0]
                    sc = Counter(reasons[(mid, s.start, s.end)][1] for s in sps).most_common(1)[0][0]
                    why[(m_role := u.msgs[u.ix[mid]].role, r, sc)] += 1
    print("evidence messages lost whole, by (role, reason of most spans, request scope):")
    for k, v in why.most_common():
        print(" ", k, v)


if __name__ == "__main__":
    main()
