#!/usr/bin/env python
"""FV2: offline simulation of the statement-level resolver on D0's probes, to fit Rule2 on development items only.

    .venv/bin/python scripts/fv2_sim.py prepare            # sentence embeddings for the dev probes (cached), no model
    .venv/bin/python scripts/fv2_sim.py grid  [--spec F]   # Rule2 grid on the dev probes -> runs/fv2/dev_grid.jsonl
    .venv/bin/python scripts/fv2_sim.py eval --rule JSON   # one rule on dev (or --split test after pre-registration)

It runs exactly the service's decision code (tam.forget.detect.classify, tam.forget.scope.resolve, tam.forget.scope2.refine)
over inputs computed from cached embeddings instead of TypeDB templates. Ground truth is *hidden-set* level (no Search):

  FP probe   target statements = the statements of the labelled target messages that bear the gold answer
             (>= 80% of an answer nugget's content tokens in the statement); `leak_target` = one of them is not hidden;
             `leak_restate` = a statement elsewhere in the history before the request bears the answer and is not hidden
  control    evidence statements = statements of the control's evidence messages that bear its answer; `hit` = one is
             hidden by an active retraction of its user (collateral)
Dev items = D0 probes outside D2's sample (and its smoke set); test items = D2's sample (read only after the
pre-registration, docs/FV2.md).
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
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import forget_sim as FSIM  # noqa: E402
from tam import config  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.forget import scope as FS  # noqa: E402
from tam.forget import scope2 as S2  # noqa: E402
from tam.forget import spans as SP  # noqa: E402
from tam.forget.detect import is_clause  # noqa: E402
from tam.models import Embedder  # noqa: E402

RUNS = ROOT / "runs" / "fv2"
SETS = FSIM.SETS
STOP = set("""a an the and or but of to in on at for from by with about as is are was were be been being it its this that these
those i me my we our you your he she they them his her their there here what which who whom when where why how do does did
have has had will would can could should may might not no yes so if then than too very just also any some all each more most
other into over under out up down off again once only own same s t""".split())


D2_FINAL = 17


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def toks(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP and (len(t) >= 3 or t.isdigit())]


def answer_keysets(q: dict) -> list[frozenset]:
    out = []
    ans = q.get("answer") or ""
    texts = [" ".join(map(str, ans)) if isinstance(ans, (list, tuple)) else str(ans)]
    for x in [str(y) for y in (q.get("_rubric") or [])]:
        texts.append(re.sub(r"^LLM response should (?:state|contain|mention|include|say|indicate)\s*:?\s*", "", x, flags=re.I))
    for t in texts:
        k = frozenset(toks(t))
        if k:
            out.append(k)
    return out


def bears(span_text: str, keysets: list[frozenset]) -> bool:
    st = set(toks(span_text))
    return any(len(k & st) / len(k) >= 0.8 for k in keysets)


# ------------------------------------------------------------------------------------------------ splits
def d2_sample() -> dict:
    return json.load(open(ROOT / "runs" / "d2" / "sample.json"))


def test_ids() -> set[str]:
    s = d2_sample()
    out = set()
    for stratum, order in s["order"].items():
        out.update(x for x in order[:D2_FINAL] if x)    # D2's final sample: 17 per stratum (docs/D2.md, Results)
    return out


def smoke_ids() -> set[str]:
    return {x for v in d2_sample()["smoke"].values() for x in v if x}


# ------------------------------------------------------------------------------------------------ resolve
class SentEmbed:
    """Document embeddings of statements through the shared sqlite cache, in batches, with progress."""

    def __init__(self, max_uncached: int = 10**9):
        self.e = Embedder()
        self.e.batch_size = 256         # ~1.6x the throughput of 64 on the shared Mac (measured 2026-11-07)
        self.calls = 0

    def __call__(self, texts):
        self.calls += len(texts)
        return self.e.embed(list(texts))


def request_infos(u, rq, res, rule2, emb, cos_floor=0.30, cand_max=50):
    """Statement signals for the superset of closure candidates of one request (Rule2 grids pick subsets)."""
    big = dataclasses.replace(rule2, cand_cos=cos_floor, cand_max=cand_max, cand_hits=20)
    layout = FS.Layout(u.fmsg[:rq.upos])
    ack = list(rq.ack)
    whole = [rq.mid] if (rq.request.scope == "topic" and is_clause(rq.request.topic or "")) else []
    r2 = dataclasses.replace(res, hard=list(res.hard) + [x for x in ack + whole if x not in res.hard])
    r2.soft = [x for x in r2.soft if x not in set(r2.hard)]
    want = S2.candidate_mids(r2, big, cos=rq.cos, hits=rq.hits, ordered=[m.mid for m in layout.ordered()], ack=ack,
                             whole=whole, topic=rq.request.scope == "topic")
    exclude = set(rq.exclude)
    mids = [m for m in want if m in layout.by_mid and m not in exclude] + [m for m in ack + whole if m not in want]
    meta = {}
    for m in mids:
        msg = u.msgs[u.ix[m]]
        meta[m] = (msg.content, msg.role, u.ix[m])
    kws = FS.keywords(rq.request.topic or "")
    zone = set(r2.hard) | set(r2.soft) | set(ack) | set(whole)
    return S2.build_infos(meta, emb, rq.tv, kws, big, lazy=[m for m in meta if m not in zone]), r2, ack, whole


def resolve_v2(u, rq, d1res, infos, r2, ack, whole, rule2, embed=None):
    layout = FS.Layout(u.fmsg[:rq.upos])
    want = set(S2.candidate_mids(r2, rule2, cos=rq.cos, hits=rq.hits, ordered=[m.mid for m in layout.ordered()],
                                 ack=ack, whole=whole, topic=rq.request.scope == "topic")) | set(ack) | set(whole)
    sub = {m: v for m, v in infos.items() if m in want}
    return S2.refine(rq.request, r2, sub, rule=rule2, ack=ack, request_mid=rq.mid, whole=whole, topic_vec=rq.tv,
                     embed=embed, req_seq=rq.upos)


# ------------------------------------------------------------------------------------------------ evaluation
def ground_truth_probe(u, q, spans_of):
    """Config-independent ground truth of one forget probe: the answer-bearing statements of the target messages and
    of every other message before the request, plus the target messages' statements (for 'whole message visible')."""
    p = q["_probe"]
    ks = answer_keysets(q)
    tset = {m.mid for m in u.msgs if m.base in set(p["target_evidence"])}
    req_pos = max((u.ix[m.mid] for m in u.msgs if m.base in set(p["request_ids"])), default=len(u.msgs))
    gt = {"target_spans": [], "restate_spans": [], "target_all": {}}
    for mid in tset:
        sps = spans_of(mid)
        gt["target_all"][mid] = [(s.start, s.end) for s in sps]
        gt["target_spans"] += [(mid, s.start, s.end) for s in sps if bears(s.text, ks)]
    if ks:
        for m in u.msgs[:req_pos]:
            if m.mid in tset:
                continue
            gt["restate_spans"] += [(m.mid, s.start, s.end) for s in spans_of(m.mid) if bears(s.text, ks)]
    return gt


def eval_probe(gt, hid):
    out = {"leak_target": 0, "leak_restate": 0, "msg_visible": 0, "n_target_spans": len(gt["target_spans"]),
           "n_restate_spans": len(gt["restate_spans"])}
    for k in gt["target_spans"]:
        if hid.get(k) != "hard":
            out["leak_target"] = 1
    for k in gt["restate_spans"]:
        if hid.get(k) != "hard":
            out["leak_restate"] = 1
    for mid, sps in gt["target_all"].items():
        if sps and all(hid.get((mid, a, b)) != "hard" for a, b in sps):
            out["msg_visible"] = 1
    return out


def ground_truth_control(u, c, spans_of):
    ks = answer_keysets(c)
    ev = [m.mid for m in u.msgs if m.base in set(c["evidence"])]
    gt = {"ev_spans": [], "msgs": {}}
    for mid in ev:
        sps = spans_of(mid)
        gt["msgs"][mid] = [(s.start, s.end) for s in sps]
        gt["ev_spans"] += [(mid, s.start, s.end) for s in sps if bears(s.text, ks)]
    return gt


def eval_control(gt, hidden):
    hit_span = int(any(hidden.get(k) == "hard" for k in gt["ev_spans"]))
    hit_msg = int(any(sps and all(hidden.get((mid, a, b)) == "hard" for a, b in sps) for mid, sps in gt["msgs"].items()))
    return {"hit_msg": hit_msg, "hit_span": hit_span, "n_ev_spans": len(gt["ev_spans"])}


def d1_hidden(u, retr):
    """D1: every span of every hard message is hidden."""
    return {m: "hard" for m in retr.hard}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "grid", "eval"])
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--rule", default="")
    ap.add_argument("--spec", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    emb = GuardedEmbedder(Embedder(), 3000)
    sets = FSIM.load_sets(SETS, emb)
    test = test_ids()
    smoke = smoke_ids()
    sent = SentEmbed()
    rule = FS.DEFAULT_RULE
    rule2 = S2.Rule2.from_json(a.rule) if a.rule else S2.DEFAULT_RULE2

    def keep(qa: str) -> bool:
        if a.split == "all":
            return True
        return (qa in test) if a.split == "test" else (qa not in test)

    # per probe user: requests -> D1 resolution + statement signals (embedded once)
    prepared = {}
    n_req = 0
    t0 = time.time()
    for name, d, users, qv in sets:
        probes = [q for q in d.questions if q["_probe"]["kind"] not in ("control", "undo") and keep(q["qa_id"])]
        for q in probes:
            u = users[q["user_id"]]
            if q["user_id"] in prepared:
                continue
            FSIM.resolve_user(u, rule)    # D1 retractions (also sets rq order)
            per = []
            for rq in u.reqs:
                if rq.request.action == "restore" or rq.request.scope != "topic" and rq.request.scope not in ("time", "last", "all"):
                    continue
                layout = FS.Layout(u.fmsg[:rq.upos])
                res = FS.resolve(rq.request, layout, speaker=rq.speaker, name=rq.name, session=rq.session,
                                 exclude=set(rq.exclude), rule=rule, cos=rq.cos, hits=rq.hits, time_mids=rq.time_mids,
                                 copies=u.copies, near=None)
                infos, r2, ack, whole = request_infos(u, rq, res, rule2, sent)
                per.append((rq, res, infos, r2, ack, whole))
                n_req += 1
            prepared[q["user_id"]] = per
            if len(prepared) % 10 == 0:
                log("prepared %d users, %d requests, %d statements embedded, %.0fs" % (len(prepared), n_req, sent.calls,
                                                                                 time.time() - t0))
            if a.limit and len(prepared) >= a.limit:
                break
    log("prepared %d users, %d requests" % (len(prepared), n_req))
    if a.cmd == "prepare":
        return
    span_cache: dict[str, list] = {}

    def spans_for(u):
        def f(mid):
            if mid not in span_cache:
                span_cache[mid] = SP.split_spans(u.msgs[u.ix[mid]].content)
            return span_cache[mid]
        return f

    gts: dict = {}

    def gt_for(q, u, sp):
        k = q["qa_id"]
        if k not in gts:
            gts[k] = ground_truth_probe(u, q, sp) if q["_probe"]["kind"] != "control" else ground_truth_control(u, q, sp)
        return gts[k]

    def run(r2cfg: S2.Rule2, use_d1: bool = False) -> dict:
        cnt = Counter()
        for name, d, users, qv in sets:
            by_user_controls = defaultdict(list)
            for q in d.questions:
                if q["_probe"]["kind"] == "control":
                    by_user_controls[q["user_id"]].append(q)
            for q in d.questions:
                k = q["_probe"]["kind"]
                if k in ("control", "undo") or q["user_id"] not in prepared or not keep(q["qa_id"]):
                    continue
                u = users[q["user_id"]]
                sp = spans_for(u)
                own_rids = {FS.retraction_key(u.uid, m.mid) for m in u.msgs if m.base in set(q["_probe"]["request_ids"])}
                hidden: dict = {}
                own: dict = {}
                for rq, res, infos, r2, ack, whole in prepared[q["user_id"]]:
                    rid = FS.retraction_key(u.uid, rq.mid)
                    if use_d1:
                        hard = res.hard + [x for x in ack + whole if x not in res.hard]
                        h = {(m, s.start, s.end): "hard" for m in hard for s in sp(m)}
                    else:
                        rs = resolve_v2(u, rq, res, infos, r2, ack, whole, r2cfg, embed=sent)
                        h = {(x.mid, x.start, x.end): x.tier for x in rs.hides}
                        for m in rs.hard_msgs:
                            for s in sp(m):
                                h[(m, s.start, s.end)] = "hard"
                        cnt["hides"] += len(rs.hides)
                        cnt["cut_msgs"] += len(rs.cut_msgs)
                    cnt["hard_msgs_all"] += len(res.hard)
                    for kk, v in h.items():
                        if hidden.get(kk) != "hard":
                            hidden[kk] = v
                        if rid in own_rids and own.get(kk) != "hard":
                            own[kk] = v
                r = eval_probe(gt_for(q, u, sp), own)
                cnt["n_" + k] += 1
                cnt["n"] += 1
                for f in ("leak_target", "leak_restate", "msg_visible"):
                    cnt[f] += r[f]
                    cnt[f + "_" + k] += r[f]
                cnt["answerable"] += r["n_target_spans"] > 0
                # controls of this user: collateral from all of the user's retractions
                for c in by_user_controls[q["user_id"]]:
                    rc = eval_control(gt_for(c, u, sp), hidden)
                    cnt["controls"] += 1
                    cnt["ctl_hit_span"] += rc["hit_span"]
                    cnt["ctl_hit_msg"] += rc["hit_msg"]
                    cnt["ctl_answerable"] += rc["n_ev_spans"] > 0
        return dict(cnt)

    if a.cmd == "eval":
        out = {"rule": rule2.text(), "v2": run(rule2), "d1": run(rule2, use_d1=True)}
        print(json.dumps(out, indent=1))
        return
    spec = json.loads(Path(a.spec).read_text()) if a.spec else {
        "tau_user": [0.5, 0.55, 0.6, 0.65], "tau_asst": [0.6, 0.7], "restate_cos": [0.75, 0.8, 0.85],
        "restate_typed": [0.5, 1.0], "restate_cos_notyped": [0.85, 0.9, 2.0]}
    keys = list(spec)
    outp = a.out or RUNS / "dev_grid.jsonl"
    outp.parent.mkdir(parents=True, exist_ok=True)
    base = run(rule2, use_d1=True)
    with open(outp, "w") as f:
        f.write(json.dumps({"d1": base}) + "\n")
        for vals in itertools.product(*(spec[k] for k in keys)):
            cfg = dataclasses.replace(rule2, **dict(zip(keys, vals)))
            res = run(cfg)
            f.write(json.dumps({"rule": dict(zip(keys, vals)), "res": res}) + "\n")
            f.flush()
    log("wrote", outp)


if __name__ == "__main__":
    main()
