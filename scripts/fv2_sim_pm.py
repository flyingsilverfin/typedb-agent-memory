#!/usr/bin/env python
"""FV2: PersonaMem-v2 part of the offline simulator (over-suppression and forget coverage), hidden-set level.

    .venv/bin/python scripts/fv2_sim_pm.py grid  --personas 20 [--spec F]    # dev personas only
    .venv/bin/python scripts/fv2_sim_pm.py eval  --rule JSON [--split test]

Per persona it replays every detected forget request in order (D1's message-level resolution, then Rule2's statement
level) and reads, for the persona's questions (PF = ask_to_forget, PN = not under a request: D2's strata):
  PN  evidence message fully hidden (lost); evidence statement hidden (lost strictly: the statement of the snippet's user
      turns with the most tokens in common with the question's preference)
  PF  evidence (preference statement + reply, request excluded) all hidden; statements elsewhere that still state at least
      half of the preference's content words (D2's rule) = restatements left
Dev personas = every persona outside D2's final 17 (and, in grids, a seeded sample of --personas of them).
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import d2_answers as D2A  # noqa: E402
from scripts import forget_sim as FSIM  # noqa: E402
from scripts import fv2_sim as V  # noqa: E402
from tam import config  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.forget import scope as FS  # noqa: E402
from tam.forget import scope2 as S2  # noqa: E402
from tam.forget import spans as SP  # noqa: E402
from tam.models import Embedder  # noqa: E402

RUNS = ROOT / "runs" / "fv2"
log = V.log
STOP4 = {"that", "this", "with", "have", "from", "about", "like", "when", "what", "your", "they", "them", "their", "will",
         "would", "could", "should", "preference", "please", "forget", "remember", "memory", "prefer", "enjoy", "love",
         "really", "also", "just", "very", "much", "more", "most", "some", "into", "than", "then", "been", "being",
         "were", "does", "doing", "done", "make", "made", "want", "need", "feel", "said", "tell", "told"}


def words4(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in STOP4}


def pm_questions(user_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """(PF questions, PN questions with the question's preference text) of the given personas."""
    data = D2A.Data()
    keep = set(user_ids)
    pf = [q for q in data.pm_forget if q["user_id"] in keep]
    pn = [q for qa, q in data.q.items() if data.stratum.get(qa) == "PN" and q["user_id"] in keep]
    return pf, pn


def pick_personas(n: int, split: str, seed: int = 20261107) -> list[str]:
    test_users = {q.rsplit(":r", 1)[0] for q in V.d2_sample()["order"]["PF"][:V.D2_FINAL]}
    test_users |= {q.rsplit(":r", 1)[0] for q in V.d2_sample()["order"]["PN"][:V.D2_FINAL]}
    allp = sorted({json.loads(l)["user_id"] for l in open(config.DATA_DIR / "probes" / "personamem_v2" / "questions.jsonl")})
    if split == "test":
        return sorted(test_users)
    dev = [u for u in allp if u not in test_users]
    random.Random(seed).shuffle(dev)
    if split == "fresh":      # personas 8..8+FRESH_N of the order: never used for development, not in D2's sample
        return sorted(dev[8:8 + FRESH_N])
    return sorted(dev[:n]) if n else sorted(dev)


FRESH_N = 12


def fresh_items(data=None) -> tuple[list[str], list[str]]:
    """The confirmatory PersonaMem set declared in docs/FV2.md Amendment A1 (before any v2 number was read on it):
    FRESH_N personas that neither the development grids (the first 8 of the seeded order) nor D2's sample touched, the next
    FRESH_N of the same seeded order; all their ask_to_forget (PF) and not-under-a-request (PN) questions."""
    data = data or D2A.Data()
    personas = set(pick_personas(0, "fresh"))
    pf = sorted(qa for qa, q in data.q.items() if data.stratum.get(qa) == "PF" and q["user_id"] in personas)
    pn = sorted(qa for qa, q in data.q.items() if data.stratum.get(qa) == "PN" and q["user_id"] in personas)
    return pf, pn


def preference_text(q: dict) -> str:
    return q["_probe"].get("preference") or ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "grid", "eval"])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--personas", type=int, default=20)
    ap.add_argument("--rule", default="")
    ap.add_argument("--spec", default="")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    emb = GuardedEmbedder(Embedder(), 10**7)
    personas = pick_personas(a.personas, a.split)
    log("personas", len(personas))
    name = "personamem_v2"
    from tam.arms.data import load
    d = load(name, root=config.DATA_DIR / "probes" / name)
    keep = set(personas)
    by_user = {u: ms for u, ms in d.by_user.items() if u in keep}
    allmsgs = [m for ms in by_user.values() for m in ms]
    vecs = emb.embed([m.content for m in allmsgs])
    row = {id(m): i for i, m in enumerate(allmsgs)}
    users = {uid: FSIM.User(uid, ms, np.ascontiguousarray(vecs[[row[id(m)] for m in ms]])) for uid, ms in by_user.items()}
    for u in users.values():
        FSIM.prepare_user(u, emb)
    log("users", len(users), "requests", sum(len(u.reqs) for u in users.values()))
    pf, pn = pm_questions(personas)
    log("PF", len(pf), "PN", len(pn))
    sent = V.SentEmbed()
    rule = FS.DEFAULT_RULE
    rule2 = S2.Rule2.from_json(a.rule) if a.rule else S2.DEFAULT_RULE2
    prepared = {}
    t0 = time.time()
    for k, (uid, u) in enumerate(users.items()):
        FSIM.resolve_user(u, rule)
        per = []
        for rq in u.reqs:
            if rq.request.action == "restore":
                continue
            layout = FS.Layout(u.fmsg[:rq.upos])
            res = FS.resolve(rq.request, layout, speaker=rq.speaker, name=rq.name, session=rq.session,
                             exclude=set(rq.exclude), rule=rule, cos=rq.cos, hits=rq.hits, time_mids=rq.time_mids,
                             copies=u.copies, near=None)
            infos, r2, ack, whole = V.request_infos(u, rq, res, rule2, sent)
            per.append((rq, res, infos, r2, ack, whole))
        prepared[uid] = per
        log("persona %d/%d: %d requests, %d statements embedded, %.0fs" % (k + 1, len(users), len(per), sent.calls,
                                                                         time.time() - t0))
    if a.cmd == "prepare":
        return
    span_cache: dict[str, list] = {}

    def spans_for(u):
        def f(mid):
            if mid not in span_cache:
                span_cache[mid] = SP.split_spans(u.msgs[u.ix[mid]].content)
            return span_cache[mid]
        return f

    def hidden_set(u, cfg, use_d1):
        sp = spans_for(u)
        hid: dict = {}
        for rq, res, infos, r2, ack, whole in prepared[u.uid]:
            if use_d1:
                hard = res.hard + [x for x in ack + whole if x not in res.hard]
                h = {(m, s.start, s.end): "hard" for m in hard for s in sp(m)}
            else:
                rs = V.resolve_v2(u, rq, res, infos, r2, ack, whole, cfg, embed=sent)
                h = {(x.mid, x.start, x.end): x.tier for x in rs.hides}
                for m in rs.hard_msgs:
                    for s in sp(m):
                        h[(m, s.start, s.end)] = "hard"
            for kk, v in h.items():
                if hid.get(kk) != "hard":
                    hid[kk] = v
        return hid

    def evidence_span(u, mids, pref):
        pw = words4(pref)
        best, bs = None, 0
        for mid in mids:
            m = u.msgs[u.ix[mid]]
            if m.role != "user":
                continue
            for s in spans_for(u)(mid):
                ov = len(words4(s.text) & pw)
                if ov > bs:
                    best, bs = (mid, s.start, s.end), ov
        return best

    def run(cfg, use_d1=False):
        cnt = Counter()
        for uid, u in users.items():
            hid = hidden_set(u, cfg, use_d1)
            cnt["hidden_spans"] += sum(1 for v in hid.values() if v == "hard")
            cnt["hidden_msgs"] += len({k[0] for k, v in hid.items() if v == "hard"
                                       if all(hid.get((k[0], s.start, s.end)) == "hard" for s in spans_for(u)(k[0]))})
            sp = spans_for(u)
            for q in pn:
                if q["user_id"] != uid:
                    continue
                ev = [m.mid for m in u.msgs if m.base in set(q["evidence"])]
                if not ev:
                    continue
                cnt["pn"] += 1
                full = [all(hid.get((m, s.start, s.end)) == "hard" for s in sp(m)) and bool(sp(m)) for m in ev]
                cnt["pn_ev_msgs"] += len(ev)
                cnt["pn_ev_msgs_lost"] += sum(full)
                cnt["pn_q_lost_any"] += any(full)
                cnt["pn_q_lost_all"] += all(full)
                es = evidence_span(u, ev, preference_text(q) + " " + (q.get("query") or ""))
                if es:
                    cnt["pn_strict"] += 1
                    cnt["pn_strict_lost"] += hid.get(es) == "hard"
            for q in pf:
                if q["user_id"] != uid:
                    continue
                p = q["_probe"]
                reqm = {m.mid for m in u.msgs if m.base in set(p.get("forget_request") or [])}
                ev = {m.mid for m in u.msgs if m.base in set(q["evidence"]) - set(p.get("forget_request") or [])}
                if not ev:
                    continue
                cnt["pf"] += 1
                pw = words4(preference_text(q).replace("Do not remember", ""))
                last_req = max((u.ix[m] for m in reqm), default=len(u.msgs))
                # statement level: every statement before the request (evidence messages included, the request itself
                # excluded) that states at least half of the preference's content words must be hidden
                states = left_ev = left_other = 0
                for m in u.msgs[:last_req]:
                    if m.mid in reqm:
                        continue
                    for s in sp(m.mid):
                        w = words4(s.text)
                        if pw and len(pw & w) >= max(1, (len(pw) + 1) // 2):
                            states += 1
                            if hid.get((m.mid, s.start, s.end)) != "hard":
                                if m.mid in ev:
                                    left_ev += 1
                                else:
                                    left_other += 1
                cnt["pf_states"] += states
                cnt["pf_left_ev"] += left_ev
                cnt["pf_left_other"] += left_other
                cnt["pf_q_leak"] += (left_ev + left_other) > 0
                cnt["pf_q_leak_ev"] += left_ev > 0
                cnt["pf_q_leak_other"] += left_other > 0
                cnt["pf_q_nostmt"] += states == 0
        return dict(cnt)

    if a.cmd == "eval":
        print(json.dumps({"rule": rule2.text(), "v2": run(rule2), "d1": run(rule2, use_d1=True)}, indent=1))
        return
    spec = json.loads(Path(a.spec).read_text()) if a.spec else {
        "tau_user": [0.5, 0.55, 0.6, 0.65, 0.7], "tau_asst": [0.6, 0.7, 0.8], "restate_cos": [0.8, 0.85, 0.9],
        "restate_typed": [0.5, 1.0], "restate_cos_notyped": [0.9, 2.0]}
    keys = list(spec)
    outp = a.out or RUNS / "dev_grid_pm.jsonl"
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        f.write(json.dumps({"d1": run(rule2, use_d1=True), "personas": len(users)}) + "\n")
        for vals in itertools.product(*(spec[k] for k in keys)):
            cfg = dataclasses.replace(rule2, **dict(zip(keys, vals)))
            f.write(json.dumps({"rule": dict(zip(keys, vals)), "res": run(cfg)}) + "\n")
            f.flush()
    log("wrote", outp)


if __name__ == "__main__":
    main()
