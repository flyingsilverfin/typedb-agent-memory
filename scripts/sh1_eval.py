#!/usr/bin/env python
"""SH1: the tail pack (TAM_TAIL_PACK) and resolved dates (TAM_DATES) in the served Search (docs/SH1.md). Parity with the
offline arms, flags-off byte identity, recall, latency. The question set, the database and the method are S0's
(runs/s0/sample.json, docs/S0.md); the database is a copy of S0's, under var/sh1 (TAM_VAR_DIR).

    export TAM_VAR_DIR=$PWD/var/sh1 TAM_TYPEDB_GRPC=127.0.0.1:52629 TAM_TYPEDB_HTTP=http://127.0.0.1:53629
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/s0_service.py --port 8311 --admin --db s0 &
    .venv/bin/python scripts/sh1_eval.py verify --url http://127.0.0.1:8311      # the copied database holds S0's Adds
    .venv/bin/python scripts/sh1_eval.py cachecheck
    var/sh1/run_all.sh                                                           # captures (s0_eval.py capture)
    .venv/bin/python scripts/sh1_eval.py analyze --budgets 32768,8192            # runs/sh1/analysis_<B>.json
    .venv/bin/python scripts/sh1_eval.py latency --budgets 32768,8192 --mode warm
    .venv/bin/python scripts/sh1_eval.py triggercheck                           # annotator = annotate_item on every message
    .venv/bin/python scripts/sh1_eval.py summary

No chat model is called; embeddings come from the cache (scripts/s0_service.py refuses a miss).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from tam import config  # noqa: E402
import s0_eval as S0  # noqa: E402  (sample, capture, latency summaries: the S0 harness, unchanged)

DATASETS = S0.DATASETS
ARMS = ("off", "tail", "dates", "both")
FLAGS = {"off": (False, False), "tail": (True, False), "dates": (False, True), "both": (True, True)}
VAR = Path(config.VAR_DIR)
CAP_DIR = S0.CAP_DIR
OUT_DIR = config.RUNS_DIR / "sh1"
S0_CAP_DIR = config.REPO_ROOT / "var" / "s0" / "captures"
log = S0.log


# ------------------------------------------------------------------------------------------------ database / cache
def cmd_verify(args) -> int:
    """Every sampled user in the (copied) database holds exactly the Adds of the sample: stored message count and
    content digest, as S0's replay checked them."""
    import httpx
    sample = S0.load_sample()
    by_user = S0._payloads(sample)
    c = httpx.Client(base_url=args.url, timeout=600)
    bad, n_msgs = [], 0
    for uid, adds in by_user.items():
        want = [m["content"] for a in adds for m in a["messages"]]
        st = c.post("/admin/user_stats", json={"user_id": uid}).json()
        n_msgs += len(want)
        if st.get("messages") != len(want) or st.get("content_digest") != S0._digest(want):
            bad.append({"user_id": uid, "stored": st.get("messages"), "want": len(want)})
    rep = {"users": len(by_user), "adds": sum(len(v) for v in by_user.values()), "messages": n_msgs,
           "mismatched_users": bad}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "verify.json").write_text(json.dumps(rep, indent=1))
    log("verify:", json.dumps({k: v for k, v in rep.items() if k != "mismatched_users"}), "mismatched", len(bad))
    return 1 if bad else 0


def cmd_cachecheck(args) -> int:
    """Every message and query text of the sample is in the embedding cache (S0's check; metrics only)."""
    from tam.models import Embedder, EmbeddingCache
    from tam.service.core import truncate_tokens
    emb = Embedder()
    sample = S0.load_sample()
    res = {}
    for ds in DATASETS:
        users = set(sample["datasets"][ds]["users"])
        texts = []
        with open(S0.prepared(ds) / "adds.jsonl") as f:
            for line in f:
                a = json.loads(line)
                if a["user_id"] in users:
                    texts += [m["content"] for m in a["messages"]]
        qs = [q for q in S0.load_questions(ds) if q["qa_id"] in set(sample["datasets"][ds]["qa_ids"])]
        qtexts = ["Instruct: %s\nQuery:%s" % (emb.query_task, truncate_tokens(q["query"], 8192) or " ") for q in qs]
        keys = list({EmbeddingCache.key(emb.model, emb.dims, t) for t in texts + qtexts})
        have = emb._cache.get_many(keys)
        res[ds] = {"messages": len(texts), "queries": len(qs), "distinct_texts": len(keys),
                   "missing": len(keys) - len(have)}
        log(ds, res[ds])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cachecheck.json").write_text(json.dumps(res, indent=1))
    return 0 if all(r["missing"] == 0 for r in res.values()) else 1


# ------------------------------------------------------------------------------------------------ analysis
def reply_norm(data: list) -> list:
    """A reply with the id of a packed item replaced by the id of the item it extends (the offline arm keeps that id)."""
    from tam.service.assemble import parse_pack
    out = []
    for d in data:
        if d["id"].startswith("pack_"):
            base, _ = parse_pack(d["id"])
            d = dict(d, id=("msg_" + base[0]) if len(base) == 1 else "win_%s_%s" % tuple(base))
        out.append(d)
    return out


def served_items(ix, by_mid: dict, data: list) -> list:
    """A reply as Tier 0 items: the content Search returned, the evidence ids of every message the item holds (a packed
    item: its base item's messages and the appended ones)."""
    from tam.arms.parity import reply_members
    from tam.service.assemble import parse_pack
    from tam.tier0v2 import Item
    out = []
    for d in data:
        pid = d["id"]
        if pid.startswith("pack_"):
            base, extras = parse_pack(pid)
            bid = ("msg_" + base[0]) if len(base) == 1 else "win_%s_%s" % tuple(base)
            ms = reply_members(ix, bid) + [by_mid[e] for e in extras]
        else:
            ms = reply_members(ix, pid)
        out.append(Item(d.get("content", ""), frozenset(m.base for m in ms), float(d.get("score", 0.0)), item_id=pid))
    return out


def load_caps(b: int) -> dict:
    caps = {k: S0.load_capture("%s_%d" % (k, b)) for k in ("pre",) + ARMS}
    p = S0_CAP_DIR / ("on_%d.jsonl" % b)
    s0on = {}
    if p.exists():
        for line in open(p):
            x = json.loads(line)
            s0on[x["qa_id"]] = x
    caps["s0_on"] = s0on
    return caps


def cmd_analyze(args) -> int:
    from tam.arms.parity import compare_lists
    from tam.graph.expand import Params
    from tam.graph.runner import Context
    from tam.service import prior as P
    from tam.sh1.arms import Sh1Expander
    from tam.tier0v2 import FRAMING_TOKENS, paired_diff, score_items
    sample = S0.load_sample()
    budgets = [int(b) for b in args.budgets.split(",")]
    qs_all = S0.sample_questions(sample)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    caps = {b: load_caps(b) for b in budgets}
    keys = ("n", "identical", "ties", "input-ties", "split-turn", "different")
    res: dict = {b: {a: {"by": {ds: {k: 0 for k in keys} for ds in DATASETS}, "cases": [], "packed": 0,
                         "members_mismatch": 0, "score_mismatch": 0} for a in ARMS} for b in budgets}
    ident: dict = {b: {"off_vs_pre": {"n": 0, "identical": 0, "cases": []},
                       "pre_vs_s0_on": {"n": 0, "identical": 0, "cases": []}} for b in budgets}
    rows: dict = {b: {ds: {} for ds in DATASETS} for b in budgets}
    lists: dict = {b: {a: [] for a in ARMS} for b in budgets}
    unshifted: dict = {}
    sv = S0.ServiceVector()
    for ds in DATASETS:
        users = sample["datasets"][ds]["users"]
        log("loading the offline arms for %s (%d users, cache-only embeddings)" % (ds, len(users)))
        ctx = Context(ds, source="none", users=users, max_uncached=0)
        exps = {a: Sh1Expander(ctx, pack=t, dates=d) for a, (t, d) in FLAGS.items()}
        unshifted[ds] = exps["off"].unshifted()
        by_mid = {m.service_id[4:]: m for m in ctx.ix.data.msgs}
        qs = [q for q in qs_all if q["dataset"] == ds]
        for b in budgets:
            p = P.params_for_budget(b)
            params = Params("userturn", w=p.w, cap=p.cap)
            rr = {f"{kind}_{a}": [] for kind in ("served", "offline") for a in ARMS}
            rr["served_pre"] = []
            sane = 0
            for q in qs:
                uid, qa = q["user_id"], q["qa_id"]
                for k in ("pre",) + ARMS:
                    if caps[b][k][qa]["status"] != 200:
                        raise SystemExit("capture %s_%d: %s failed with %s" % (k, b, qa, caps[b][k][qa]["status"]))
                # flags off: byte identity with the pre-SH1 service, and with S0's own capture
                for key, x, y in (("off_vs_pre", caps[b]["off"][qa], caps[b]["pre"][qa]),
                                  ("pre_vs_s0_on", caps[b]["pre"][qa], caps[b]["s0_on"].get(qa))):
                    d = ident[b][key]
                    d["n"] += 1
                    if y is not None and x["response"] == y["response"]:
                        d["identical"] += 1
                    else:
                        d["cases"].append(qa)
                for a in ARMS:
                    ex = exps[a]
                    want = ex.search(uid, q["query"], params, 100, budget=b)
                    got = caps[b][a][qa]["response"]["data"]
                    if sane < 8:   # the written-out pipeline (run_on) equals the arm's own search
                        V = ex.ix.fused(uid, q["query"], 0.0, 100)
                        mine = ex.run_on(V, params, b)
                        assert [(i.item_id, i.content) for i in mine] == [(i.item_id, i.content) for i in want]
                    norm = reply_norm(got)
                    r = compare_lists(want, norm, top_k=100)
                    if r["status"] not in ("identical", "ties"):
                        V = [(by_mid[mid], 1.0 / (61 + i)) for i, mid in enumerate(sv.order(uid, q["query"]))]
                        aligned = ex.run_on(V, params, b)
                        r2 = compare_lists(aligned, norm, top_k=100)
                        if r2["status"] in ("identical", "ties"):
                            r = dict(r2, status="input-ties", first_diff=r["first_diff"])
                        else:
                            saved = [(m.mid, m.base) for m in ctx.ix.data.msgs]
                            for m in ctx.ix.data.msgs:   # every stored message its own unit (no folded split parts)
                                m.mid = m.mid.replace("#p", "~p")
                                m.base = m.mid
                            try:
                                aligned = ex.run_on(V, params, b)
                            finally:
                                for m, (mid0, base0) in zip(ctx.ix.data.msgs, saved):
                                    m.mid, m.base = mid0, base0
                            r3 = compare_lists(aligned, norm, top_k=100)
                            if r3["status"] in ("identical", "ties"):
                                r = dict(r3, status="split-turn", first_diff=r["first_diff"])
                    d = res[b][a]
                    d["by"][ds]["n"] += 1
                    d["by"][ds][r["status"]] += 1
                    d["score_mismatch"] += r["score_mismatch"]
                    if r["status"] != "identical":
                        d["cases"].append({"qa_id": qa, "status": r["status"], "first_diff": r["first_diff"],
                                           "n_service": r["n_service"], "n_expected": r["n_expected"]})
                    sit = served_items(ctx.ix, by_mid, got)
                    if got and got[-1]["id"].startswith("pack_"):
                        d["packed"] += 1
                        if r["status"] == "identical" and sit[-1].message_ids != want[-1].message_ids:
                            d["members_mismatch"] += 1
                    rr["served_" + a].append(score_items(q, sit, budgets=(b,), framing=FRAMING_TOKENS, tok=ctx.tok,
                                                         budget_items={b: sit}))
                    rr["offline_" + a].append(score_items(q, want, budgets=(b,), framing=FRAMING_TOKENS, tok=ctx.tok,
                                                          budget_items={b: want}))
                    toks = sum(ctx.tok(i.content) + FRAMING_TOKENS for i in sit)
                    lists[b][a].append({"tokens": toks, "items": len(sit),
                                        "packed": int(bool(got and got[-1]["id"].startswith("pack_"))),
                                        "added": (len(got[-1]["id"].split("+")) - 1) if got and got[-1]["id"].startswith("pack_") else 0,
                                        "annotations": sum(i.content.count(" [= ") for i in sit)})
                sane += 1
                pit = served_items(ctx.ix, by_mid, caps[b]["pre"][qa]["response"]["data"])
                rr["served_pre"].append(score_items(q, pit, budgets=(b,), framing=FRAMING_TOKENS, tok=ctx.tok,
                                                    budget_items={b: pit}))
            rows[b][ds] = rr
            log("%s @%d: parity %s" % (ds, b, {a: {k: v for k, v in res[b][a]["by"][ds].items() if k != "n"} for a in ARMS}))
        ctx.close()
    sv.close()
    for b in budgets:
        key = "budget%d" % b
        rec: dict = {"budget": b, "params": P.params_for_budget(b).as_dict(), "unshifted_users": unshifted,
                     "flags_off": {k: {"n": v["n"], "identical": v["identical"], "different": v["n"] - v["identical"],
                                       "different_cases": v["cases"][:20]} for k, v in ident[b].items()},
                     "parity": {}, "recall": {"by_dataset": {}, "all": {}}, "lists": {}}
        for a in ARMS:
            d = res[b][a]
            tot = {k: sum(d["by"][ds][k] for ds in DATASETS) for k in keys}
            rec["parity"][a] = {"total": tot, "by_dataset": d["by"], "packed_lists": d["packed"],
                                "pack_members_mismatch": d["members_mismatch"],
                                "score_mismatch": d["score_mismatch"], "non_identical": d["cases"][:60]}
            ls = lists[b][a]
            rec["lists"][a] = {"tokens_mean": round(statistics.mean(x["tokens"] for x in ls), 1),
                               "tokens_median": statistics.median(x["tokens"] for x in ls),
                               "items_mean": round(statistics.mean(x["items"] for x in ls), 2),
                               "packed_share": round(statistics.mean(x["packed"] for x in ls), 4),
                               "added_mean_when_packed": round(statistics.mean([x["added"] for x in ls if x["packed"]] or [0]), 1),
                               "annotations_mean": round(statistics.mean(x["annotations"] for x in ls), 2)}
        # recall
        allrows = {k: [r for ds in DATASETS for r in rows[b][ds][k]] for k in rows[b][DATASETS[0]]}
        rec["recall"]["all"] = {k: round(100 * statistics.mean(r[key] for r in v), 2) for k, v in allrows.items()}
        rec["recall"]["all"]["n"] = len(allrows["served_off"])
        rec["recall"]["all"]["paired_vs_off"] = {a: paired_diff(allrows["served_" + a], allrows["served_off"], key)
                                                 for a in ARMS if a != "off"}
        for ds in DATASETS:
            rr = rows[b][ds]
            rec["recall"]["by_dataset"][ds] = {"n": len(rr["served_off"])}
            for k, v in rr.items():
                rec["recall"]["by_dataset"][ds][k] = round(100 * statistics.mean(r[key] for r in v), 2)
            rec["recall"]["by_dataset"][ds]["paired_vs_off"] = {a: paired_diff(rr["served_" + a], rr["served_off"], key)
                                                                for a in ARMS if a != "off"}
        (OUT_DIR / ("analysis_%d.json" % b)).write_text(json.dumps(rec, indent=1))
        # per-row metrics (numbers only) for the user-cluster intervals
        (VAR / ("rows_%d.json" % b)).write_text(json.dumps({ds: rows[b][ds] for ds in DATASETS}))
    return 0


# ------------------------------------------------------------------------------------------------ latency
def cmd_latency(args) -> int:
    """In-process paired latency: one MemoryService on the sampled database searches every sampled question under all
    four configurations, the order rotating over questions (a Latin square), so load drift hits each alike.
    `search()` only (embedding from the cache, TypeDB, assembly), not HTTP.

    mode warm: an untimed Search of the question first (its pages are cached for every timed one), the user's date
    anchor learnt, and the annotated-token store emptied before each timed Search of a dates configuration, so the
    annotation of the question's items is paid in full (the upper bound of the annotation's cost per Search).
    mode warm-store: every timed Search is preceded by an untimed identical one, so its pages and its annotated token
    counts are cached (the lower bound: items the service has annotated before).
    mode cold: no warm-up at all (the first Search of a user also scans its timestamps)."""
    sys.path.insert(0, str(HERE))
    import s0_service
    from tam.service.core import MemoryService, ServiceConfig
    from tam.typedb import TypeDB
    sample = S0.load_sample()
    qs = S0.sample_questions(sample)[::args.every]
    out: dict = {"mode": args.mode, "every": args.every, "questions": len(qs), "load_avg_start": list(os.getloadavg()),
                 "budgets": {}}
    for b in [int(x) for x in args.budgets.split(",")]:
        cfg = ServiceConfig(database="s0", admin=False, answer_budget=b)
        svc = MemoryService(cfg, embedder=s0_service.CacheOnlyEmbedder(base_url="http://127.0.0.1:9/v1"),
                            db=TypeDB(timeout=cfg.typedb_timeout_s))
        svc.start()
        times: dict = {a: [] for a in ARMS}
        seen: set = set()

        def run(arm: str, q: dict, timed: bool):
            cfg.tail_pack, cfg.dates = FLAGS[arm]
            if timed and args.mode == "warm" and cfg.dates:
                svc._dated_tokens.clear()
            if timed and args.mode == "warm-store":
                svc.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100}, {})   # untimed, same flags
            t0 = time.perf_counter()
            svc.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100}, {})
            return (time.perf_counter() - t0) * 1000

        for q in qs[:args.warmup]:
            for a in ARMS:
                run(a, q, False)
        for i, q in enumerate(qs):
            if args.mode == "warm":
                cfg.tail_pack, cfg.dates = False, False
                svc.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100}, {})   # untimed
                cfg.dates = True
                svc._shifted(q["user_id"], {})   # the user's anchor learnt outside the timing
            order = ARMS[i % 4:] + ARMS[:i % 4]
            for a in order:
                times[a].append(run(a, q, True))
        svc.close()
        res = {a: S0.lat_summary(times[a]) for a in ARMS}
        base = times["off"]
        res["paired_minus_off_ms"] = {a: {"mean": round(statistics.mean(x - y for x, y in zip(times[a], base)), 1),
                                          "median": round(statistics.median(x - y for x, y in zip(times[a], base)), 1),
                                          "p90": round(S0._pct([x - y for x, y in zip(times[a], base)], 0.9), 1)}
                                      for a in ARMS if a != "off"}
        out["budgets"][str(b)] = res
        log("latency %s @%d: %s" % (args.mode, b, {a: (res[a]["p50"], res[a]["p99"]) for a in ARMS}))
    out["load_avg_end"] = list(os.getloadavg())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / ("latency_inprocess_%s.json" % args.mode)).write_text(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ trigger test
def cmd_triggercheck(args) -> int:
    """The service's annotator (trigger words first, then DT1's resolver on the lines that have one) against DT1's
    `annotate_item` itself, on every message of the four prepared datasets (not only the sample), as the service renders
    it ('[YYYY-MM-DD HH:MM] ' prefix, UTC) and as six-message windows. Metrics only."""
    from tam.dt1 import resolver as RS
    from tam.service.assemble import render_time
    from tam.service.core import timestamp_to_datetime
    from tam.service.dates import RELATIVE_KINDS, Annotator
    ann = Annotator(False)
    kinds = set(RELATIVE_KINDS)
    out: dict = {}
    for ds in DATASETS:
        n = n_ann = n_marks = n_diff = n_win = n_win_diff = 0
        t_fast = t_full = 0.0
        block: list = []
        with open(S0.prepared(ds) / "adds.jsonl") as f:
            for line in f:
                a = json.loads(line)
                for m in a["messages"]:
                    ts = m.get("timestamp")
                    pre = render_time(timestamp_to_datetime(ts, "m")[0])[0] if ts is not None else ""
                    text = pre + m["content"]
                    t0 = time.perf_counter()
                    got = ann(text)
                    t1 = time.perf_counter()
                    want = RS.annotate_item(text, kinds=kinds)[0]
                    t2 = time.perf_counter()
                    t_fast += t1 - t0
                    t_full += t2 - t1
                    n += 1
                    n_diff += got != want
                    if want != text:
                        n_ann += 1
                        n_marks += want.count(" [= ") - text.count(" [= ")
                    block.append(text)
                    if len(block) == 6:
                        joined = "\n".join(block)
                        n_win += 1
                        n_win_diff += ann(joined) != RS.annotate_item(joined, kinds=kinds)[0]
                        block = []
        out[ds] = {"messages": n, "messages_annotated": n_ann, "annotations": n_marks, "different": n_diff,
                   "windows_checked": n_win, "windows_different": n_win_diff,
                   "seconds_service_annotator": round(t_fast, 1), "seconds_annotate_item": round(t_full, 1)}
        log(ds, out[ds])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "triggercheck.json").write_text(json.dumps(out, indent=1))
    return 1 if any(v["different"] or v["windows_different"] for v in out.values()) else 0


# ------------------------------------------------------------------------------------------------ summary
def cmd_summary(args) -> int:
    out: dict = {"verify": json.loads((OUT_DIR / "verify.json").read_text()),
                 "cachecheck": json.loads((OUT_DIR / "cachecheck.json").read_text()),
                 "cache_misses_logged": (VAR / "s0_cache_misses.log").exists(), "budgets": {}, "latency_http": {}}
    for b in [int(x) for x in args.budgets.split(",")]:
        out["budgets"][str(b)] = json.loads((OUT_DIR / ("analysis_%d.json" % b)).read_text())
        for k in ("pre",) + ARMS:
            m = json.loads((CAP_DIR / ("%s_%d.meta.json" % (k, b))).read_text())
            out["latency_http"]["%s_%d" % (k, b)] = {
                "client_ms": m["client_ms"],
                "service_ms": {x: m["service_ms"][x] for x in ("ms", "vector_ms", "meta_ms", "windows_ms", "assemble_ms")
                               if m["service_ms"].get(x, {}).get("n")},
                "load_avg_before_after": m["load_avg_before_after"], "seconds": m["seconds"]}
    for mode in ("warm", "warm-store", "cold"):
        p = OUT_DIR / ("latency_inprocess_%s.json" % mode)
        if p.exists():
            out["latency_inprocess_%s" % mode] = json.loads(p.read_text())
    (OUT_DIR / "summary.json").write_text(json.dumps(out, indent=1))
    log("wrote", OUT_DIR / "summary.json")
    return 0


COMMANDS = {"verify": cmd_verify, "cachecheck": cmd_cachecheck, "analyze": cmd_analyze, "latency": cmd_latency,
            "triggercheck": cmd_triggercheck, "summary": cmd_summary}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        sp = sub.add_parser(name)
        sp.add_argument("--url", default="http://127.0.0.1:8311")
        sp.add_argument("--budgets", default="32768,8192")
        sp.add_argument("--every", type=int, default=3, help="latency: every Nth sampled question")
        sp.add_argument("--warmup", type=int, default=3)
        sp.add_argument("--mode", default="warm", choices=["warm", "warm-store", "cold"])
    args = ap.parse_args()
    return COMMANDS[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
