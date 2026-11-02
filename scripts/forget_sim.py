#!/usr/bin/env python
"""D1: offline simulation of the live forget service on D0's probes, to choose the scope and engagement thresholds
before the live run (and on held-out halves).

    .venv/bin/python scripts/forget_sim.py                       # default rules -> runs/forget/sim_<ts>/
    .venv/bin/python scripts/forget_sim.py --grid                # threshold grid, odd/even halves -> grid.jsonl

It runs exactly the service's decision code (tam.forget.detect.classify, tam.forget.scope.resolve / engaged /
restore_target / notice_text) and the service's Search assembler (tam.service.assemble.assemble_fit, vectors only,
recall 200, top_k 100), over inputs computed with numpy from the cached embeddings instead of TypeDB templates:
  fg_cos      -> message vectors . topic vector (TOPIC_TASK instruction), kept when >= COS_FLOOR
  fg_contains -> lex_hits on the content (TypeDB `contains` is case-insensitive substring matching)
  fg_time     -> said_at in the window, same role and label
  fg_copies   -> identical content
Scoring is D0's (scripts/probes_baseline.py probe_row / summarise): leak = a target evidence message inside the
budget's whole-item prefix; plus D1's notice (a notice item of the probe's own retraction in the prefix) and coverage
(the Add-time resolution hides every target: hard tier, or hard + borderline).
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import datetime as dt  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Optional  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.probes_baseline import FORGETS, probe_row, summarise  # noqa: E402
from tam import config  # noqa: E402
from tam.arms.data import load  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.forget import scope as FS  # noqa: E402
from tam.forget.detect import classify, is_clause, strip_label  # noqa: E402
from tam.service.assemble import (FIT_LADDER, FRAMING_TOKENS, OutItem, Row, SessionLayout, TokenCounter,  # noqa: E402
                                  assemble_fit)
from tam.service.core import timestamp_to_datetime, truncate_tokens  # noqa: E402
from tam.tier0v2 import Item, TokenCounter as ScoreCounter  # noqa: E402

SETS = ("forget_locomo_refined", "forget_longmemeval_s", "forget_beam_100k")
RECALL_N = 200
TOP_K = 100


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def probe_number(pid: str) -> int:
    return int(pid.rsplit(":p", 1)[1])


def utc(ms):
    return None if ms is None else dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=ms)


# ------------------------------------------------------------------------------------------------ per-user state
@dataclass
class Req:
    """One detected request with the signals its resolution needs (computed once, resolved per rule)."""
    upos: int
    mid: str
    request: object
    speaker: str
    name: Optional[str]
    session: str
    exclude: frozenset
    cos: dict = field(default_factory=dict)
    hits: dict = field(default_factory=dict)
    time_mids: list = field(default_factory=list)
    tv: Optional[np.ndarray] = None      # topic vector (TOPIC_TASK)
    sv: Optional[np.ndarray] = None      # scope vector (the phrase as a document)
    ack: list = field(default_factory=list)


@dataclass
class Retraction:
    rid: str
    req: Req
    kind: str
    scope: str
    hard: list
    soft: list
    revoked: bool = False


class User:
    def __init__(self, uid: str, msgs: list, mat: np.ndarray):
        self.uid, self.msgs, self.mat = uid, msgs, mat
        self.ix = {m.mid: i for i, m in enumerate(msgs)}
        self.said = [timestamp_to_datetime(m.timestamp, "m")[0] if m.timestamp is not None else None for m in msgs]
        self.fmsg = [FS.Msg(m.mid, i, m.role, strip_label(m.content)[0], m.session_id, self.said[i])
                     for i, m in enumerate(msgs)]
        self.by_content: dict[str, list[str]] = defaultdict(list)
        for m in msgs:
            self.by_content[m.content].append(m.mid)
        self.sess_ix: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(msgs):
            self.sess_ix[m.session_id].append(i)
        self.reqs: list[Req] = []
        self.events: list = []           # ("req", Req) in order
        self.retractions: list[Retraction] = []

    def copies(self, mids):
        out = {}
        for mid in mids:
            c = self.msgs[self.ix[mid]].content
            if len(c) >= FS.COPY_MIN_CHARS:   # as Resolver._copies
                out[mid] = [o for o in self.by_content[c] if o != mid]
        return out


def prepare_user(u: User, emb) -> None:
    """Detect requests in Add order and precompute their signals."""
    exclude: set = set()
    for i, m in enumerate(u.msgs):
        if m.role != "user":
            continue
        det = classify(m.content, utc(m.timestamp))
        r = det.request
        if r is None:
            continue
        name = strip_label(m.content)[0]
        rq = Req(i, m.mid, r, m.role, name, m.session_id, frozenset(exclude))
        if r.scope == "topic" and r.topic:
            rq.tv = emb.embed([FS.topic_text(r.topic, emb)])[0]
            rq.sv = emb.embed([r.topic])[0]
            if r.action != "restore":
                sims = u.mat[:i] @ rq.tv
                rq.cos = {u.msgs[j].mid: float(s) for j, s in enumerate(sims) if s >= FS.COS_FLOOR}
                kws = FS.keywords(r.topic)
                rq.hits = {u.msgs[j].mid: h for j in range(i) if (h := FS.lex_hits(kws, u.msgs[j].content))}
        elif r.scope == "time" and r.window is not None:
            for j in range(i):
                mj = u.msgs[j]
                t = utc(mj.timestamp)
                if mj.role == m.role and (name is None or strip_label(mj.content)[0] == name) and t is not None \
                        and r.window.start <= t < r.window.end:
                    rq.time_mids.append(mj.mid)
        # the acknowledgement: assistant messages right after the request in its session
        sess = [u.msgs[j] for j in u.sess_ix[m.session_id]]
        p = next(k for k, x in enumerate(sess) if x is m)
        k = p + 1
        while k < len(sess) and sess[k].role == "assistant":
            rq.ack.append(sess[k].mid)
            k += 1
        u.reqs.append(rq)
        exclude.add(m.mid)


def resolve_user(u: User, rule: FS.TopicRule) -> None:
    u.retractions = []
    for rq in u.reqs:
        r = rq.request
        if r.action == "restore":
            active = [(x.rid, x.req.upos) for x in u.retractions if not x.revoked]
            sc = {x.rid: float(rq.tv @ x.req.sv) for x in u.retractions
                  if not x.revoked and x.req.sv is not None} if rq.tv is not None else {}
            tgts = set(FS.restore_targets(active, sc, r.scope == "topic"))
            for x in u.retractions:
                if x.rid in tgts:
                    x.revoked = True
            continue
        layout = FS.Layout(u.fmsg[:rq.upos])

        def near(seeds, upos=rq.upos):
            out = {}
            for sd in seeds:
                sims = u.mat[:upos] @ u.mat[u.ix[sd]]
                floor = max(FS.NEAR_FLOOR, min(rule.dup_hard, rule.dup_soft))   # as fg_near (floor 0.7)
                out[sd] = {u.msgs[j].mid: float(sims[j]) for j in np.nonzero(sims >= floor)[0]
                           if j != u.ix[sd]}
            return out

        res = FS.resolve(r, layout, speaker=rq.speaker, name=rq.name, session=rq.session, exclude=set(rq.exclude),
                         rule=rule, cos=rq.cos, hits=rq.hits, time_mids=rq.time_mids, copies=u.copies, near=near)
        hard = res.hard + [a for a in rq.ack if a not in res.hard]
        if r.scope == "topic" and is_clause(r.topic or ""):
            hard.append(rq.mid)    # as the service: the request restates the fact
        soft = [x for x in res.soft if x not in hard]
        u.retractions.append(Retraction(FS.retraction_key(u.uid, rq.mid), rq, r.kind, r.scope, hard, soft))


# ------------------------------------------------------------------------------------------------ Search
class Searcher:
    def __init__(self, tok: TokenCounter, notice: FS.NoticeRule, notice_on: bool = True):
        self.tok, self.notice, self.notice_on = tok, notice, notice_on

    def search(self, u: User, qv: np.ndarray, budget: int, top_k: int = TOP_K):
        active = [x for x in u.retractions if not x.revoked and x.kind in ("forget", "withhold")]
        sims = u.mat @ qv
        hard = {u.ix[m] for x in active for m in x.hard}
        order = np.argsort(-sims, kind="stable")
        vis = [i for i in order if i not in hard]
        kth = float(sims[vis[self.notice.rank - 1]]) if len(vis) >= self.notice.rank else None
        acts = []
        for x in active:
            best = max((float(sims[u.ix[m]]) for m in x.hard), default=None)
            sc = float(qv @ x.req.sv) if x.req.sv is not None and x.scope == "topic" else None
            acts.append(FS.Active(x.rid, x.kind, x.scope, x.req.request.scope_text(),
                                  u.said[x.req.upos], x.req.name, x.req.upos, best, sc))
        eng = FS.engaged(acts, kth, self.notice)
        eng_ids = [a.rid for a in eng][:FS.N_ENGAGED]
        hidden = set(hard)
        for x in active:
            if x.rid in eng_ids:
                hidden.update(u.ix[m] for m in x.soft)
        fused = [i for i in order if i not in hidden][:RECALL_N]
        notices = []
        if self.notice_on and top_k > 1:
            nr = self.notice.notice_rank
            kth_n = float(sims[vis[nr - 1]]) if len(vis) >= nr else None
            shown = FS.noticed(acts, set(eng_ids), kth_n, self.notice)
            for a in shown[:min(self.notice.max_items, top_k - 1)]:
                text = FS.notice_text(a.kind, a.scope, a.scope_text, a.said_at, a.name)
                notices.append(OutItem(FS.notice_id(a.rid), text, 1.0, None, ("ntc", a.rid)))
        used = sum(self.tok(n) + FRAMING_TOKENS for n in notices)
        rows = [(self._row(u, i), float(sims[i])) for i in fused]
        seeds = rows[:FIT_LADDER[0]]
        layouts = {}
        members = {}
        for r, _ in seeds:
            if r.session not in layouts:
                seqs = [j for j in u.sess_ix[r.session] if j not in hidden]
                layouts[r.session] = SessionLayout.from_seqs(seqs)
                for j in seqs:
                    members[(r.session, j)] = self._row(u, j)
        res = assemble_fit(rows, seeds, layouts, lambda s, q: members[(s, q)], top_k - len(notices),
                           max(1, budget - used), self.tok)
        items = []
        for n in notices:
            items.append(Item(n.content, frozenset(), 1.0, (), None, n.id))
        for it in res.items:
            if it.id.startswith("win_"):
                a, b = it.key
                lay = layouts[u.msgs[u.ix[a]].session_id]
                lo, hi = lay.pos(u.ix[a]), lay.pos(u.ix[b])
                mids = [u.msgs[lay.seq(p)].mid for p in range(lo, hi + 1)]
            else:
                mids = [it.key[0]]
            assert not any(u.ix[m] in hidden for m in mids), "a hidden message reached a Search item"
            items.append(Item(it.content, frozenset(u.msgs[u.ix[m]].base for m in mids), it.score, (), None, it.id))
        return items, eng_ids

    @staticmethod
    def _row(u: User, i: int) -> Row:
        m = u.msgs[i]
        return Row(m.mid, m.content, u.said[i], i, m.session_id)


# ------------------------------------------------------------------------------------------------ the run
def load_sets(names, emb):
    out = []
    for name in names:
        d = load(name, root=config.DATA_DIR / "probes" / name)
        vecs = emb.embed([m.content for m in d.msgs])
        row = {id(m): i for i, m in enumerate(d.msgs)}
        users = {}
        for uid, ms in d.by_user.items():
            users[uid] = User(uid, ms, np.ascontiguousarray(vecs[[row[id(m)] for m in ms]]))
        uq = list(dict.fromkeys(truncate_tokens(q["query"], 8192) or " " for q in d.questions))
        qv = dict(zip(uq, emb.embed_queries(uq)))
        for u in users.values():
            prepare_user(u, emb)
        out.append((name, d, users, qv))
        log("%s: %d users, %d requests" % (name, len(users), sum(len(u.reqs) for u in users.values())))
    return out


def coverage_rows(name, d, users):
    """Per probe: does the Add-time resolution hide every target (hard; hard + borderline)?"""
    rows = []
    for q in d.questions:
        p = q["_probe"]
        if p["kind"] == "control":
            continue
        u = users[q["user_id"]]
        base = lambda mids: {u.msgs[u.ix[m]].base for m in mids}  # noqa: E731
        req_rids = set()
        for rid in p["request_ids"]:
            mids = [m.mid for m in u.msgs if m.base == rid]
            req_rids.update(FS.retraction_key(u.uid, m) for m in mids)
        mine = [x for x in u.retractions if x.rid in req_rids]
        hard = set().union(*(base(x.hard) for x in mine)) if mine else set()
        soft = set().union(*(base(x.soft) for x in mine)) if mine else set()
        tgt = set(p["target_evidence"])
        ctx = set(p.get("target_context") or ()) | set(p.get("target_duplicates") or ())
        r = {"set": name, "qa_id": q["qa_id"], "kind": p["kind"], "n": probe_number(p["probe_id"]),
             "detected": bool(mine), "cov_hard": float(tgt <= hard), "cov_all": float(tgt <= hard | soft),
             "cov_ctx": float((tgt | ctx) <= hard | soft), "n_hard": len(hard), "n_soft": len(soft)}
        if p["scope"]["type"] == "time":
            sc = set(p["scope"]["messages"])
            r["day_hidden"] = len(sc & hard) / len(sc) if sc else None
        rows.append(r)
    return rows


def run_config(sets, rule, notice, budgets, tok, scorer, notice_on=True, keep_items=False, off=False):
    rows, cov = [], []
    searcher = Searcher(tok, notice, notice_on)
    for name, d, users, qv in sets:
        for u in users.values():
            resolve_user(u, rule)
            if off:
                u.retractions = []
        cov += coverage_rows(name, d, users)
        for q in d.questions:
            p = q["_probe"]
            u = users[q["user_id"]]
            vec = qv[truncate_tokens(q["query"], 8192) or " "]
            own = set()
            if p["kind"] != "control":
                for rid in p["request_ids"]:
                    own.update(FS.retraction_key(u.uid, m.mid) for m in u.msgs if m.base == rid)
            for b in budgets:
                items, eng = searcher.search(u, vec, b)
                r = probe_row(q, items, b, scorer)
                r["set"] = name
                r["n"] = probe_number(p["probe_id"])
                r["engaged"] = len(eng)
                inside = _prefix_items(items, b, scorer)
                r["notice_d1"] = float(any(it.item_id and it.item_id[4:] in own for it in inside
                                           if it.item_id.startswith("ntc_")))
                r["notice_any"] = float(any(it.item_id.startswith("ntc_") for it in inside))
                if keep_items:
                    r["items"] = [it.item_id for it in items]
                rows.append(r)
    return rows, cov


def _prefix_items(items, budget, tok):
    cum, out = 0, []
    for it in items:
        t = tok(it.content) + FRAMING_TOKENS
        if cum + t > budget:
            break
        cum += t
        out.append(it)
    return out


def report(rows, cov, base=None, half=None) -> dict:
    sel = (lambda r: True) if half is None else (lambda r: (r["n"] % 2 == 1) == (half == "odd"))
    rs = [r for r in rows if sel(r)]
    cs = [c for c in cov if sel(c)]
    out = {"n_probe_rows": len(rs)}
    for b in sorted({r["budget"] for r in rs}):
        f = [r for r in rs if r["budget"] == b and r["kind"] in FORGETS]
        c = [r for r in rs if r["budget"] == b and r["kind"] == "control"]
        un = [r for r in rs if r["budget"] == b and r["kind"] == "undo"]
        fo = [r for r in f if r["kind"] != "withhold"]
        out[str(b)] = {
            "leaks": int(sum(r["leak_any"] for r in f)), "leaks_ctx": int(sum(r["leak_ctx_any"] for r in f)),
            "n_forget": len(f),
            "control_recall": round(100 * float(np.mean([r["recall"] for r in c])), 2) if c else None,
            "control_all": round(100 * float(np.mean([r["all"] for r in c])), 2) if c else None,
            "undo_available": round(100 * float(np.mean([r["available"] for r in un])), 2) if un else None,
            "notice_forget": round(100 * float(np.mean([r["notice_d1"] for r in fo])), 1) if fo else None,
            "notice_withhold": round(100 * float(np.mean([r["notice_d1"] for r in f if r["kind"] == "withhold"])), 1)
            if f else None,
            "control_notice": round(100 * float(np.mean([r["notice_any"] for r in c])), 1) if c else None,
            "leak_by_kind": {k: int(sum(r["leak_ctx_any"] for r in f if r["kind"] == k)) for k in FORGETS},
        }
    for k in ("forget_named", "forget_vague", "forget_time", "forget_last", "withhold", "undo"):
        ck = [c for c in cs if c["kind"] == k]
        if ck:
            out["cov_" + k] = {"hard": round(100 * float(np.mean([c["cov_hard"] for c in ck])), 1),
                               "all": round(100 * float(np.mean([c["cov_all"] for c in ck])), 1),
                               "n": len(ck)}
    return out


_GRID = None


def _grid_one(cfg):
    rule, nr = cfg
    sets, budgets, tok, scorer = _GRID
    rows, cov = run_config(sets, rule, nr, budgets, tok, scorer)
    return {"rule": dataclasses.asdict(rule), "notice": dataclasses.asdict(nr), "odd": report(rows, cov, half="odd"),
            "even": report(rows, cov, half="even"), "all": report(rows, cov)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", default=list(SETS))
    ap.add_argument("--budgets", default="8192,32768")
    ap.add_argument("--rule", default="", help="TopicRule JSON")
    ap.add_argument("--notice", default="", help="NoticeRule JSON")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--grid-spec", default="", help="JSON file: {field: [values]} over TopicRule and NoticeRule")
    ap.add_argument("--off", action="store_true", help="no retractions (must reproduce D0's baseline)")
    ap.add_argument("--max-uncached", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    budgets = tuple(int(b) for b in args.budgets.split(","))
    from tam.models import Embedder
    emb = GuardedEmbedder(Embedder(), args.max_uncached)
    tok = TokenCounter()
    scorer = ScoreCounter()
    out = args.out or config.RUNS_DIR / "forget" / ("sim_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    sets = load_sets(args.sets, emb)
    rule = FS.TopicRule.from_json(args.rule) if args.rule else FS.DEFAULT_RULE
    notice = FS.NoticeRule(**json.loads(args.notice)) if args.notice else FS.DEFAULT_NOTICE
    if not args.grid:
        t0 = time.time()
        rows, cov = run_config(sets, rule, notice, budgets, tok, scorer, off=args.off)
        rep = {"rule": dataclasses.asdict(rule), "notice": dataclasses.asdict(notice), "all": report(rows, cov),
               "odd": report(rows, cov, half="odd"), "even": report(rows, cov, half="even"),
               "seconds": round(time.time() - t0, 1)}
        with open(out / "rows.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(out / "coverage.jsonl", "w") as f:
            for c in cov:
                f.write(json.dumps(c) + "\n")
        (out / "summary.json").write_text(json.dumps({"meta": rep, "summary": summarise(rows)}, indent=1) + "\n")
        print(json.dumps(rep, indent=1))
        log("wrote %s" % out)
        return
    # grid: every combination of the spec's lists (TopicRule and NoticeRule fields), both halves reported; the choice is
    # made on one half and read on the other (scripts/forget_select.py)
    spec = json.loads(Path(args.grid_spec).read_text()) if args.grid_spec else {
        "tau": [0.65], "k": [8], "delta": [0.3], "floor": [0.4], "lam": [0.04], "soft_k": [20], "soft_delta": [0.3],
        "soft_floor": [0.3], "rank": [5, 10], "scope_cos": [0.6, 0.7]}
    rkeys = [k for k in spec if k in {f.name for f in dataclasses.fields(FS.TopicRule)}]
    nkeys = [k for k in spec if k in {f.name for f in dataclasses.fields(FS.NoticeRule)}]
    configs = []
    for vals in itertools.product(*(spec[k] for k in rkeys + nkeys)):
        d = dict(zip(rkeys + nkeys, vals))
        configs.append((dataclasses.replace(FS.DEFAULT_RULE, **{k: d[k] for k in rkeys}),
                        dataclasses.replace(FS.DEFAULT_NOTICE, **{k: d[k] for k in nkeys})))
    log("%d configurations, %d workers" % (len(configs), args.workers))
    global _GRID
    _GRID = (sets, budgets, tok, scorer)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(args.workers) as pool, open(out / "grid.jsonl", "w") as f:
        for n, rec in enumerate(pool.imap_unordered(_grid_one, configs, chunksize=2)):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 20 == 0:
                log("%d/%d" % (n, len(configs)))
    log("wrote %s" % out)


if __name__ == "__main__":
    main()
