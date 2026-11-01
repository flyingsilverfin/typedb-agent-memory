"""Stage 3, experiment T1: tag sets instead of one free-text key, measured offline on B1's stores (no new calls).

    .venv/bin/python scripts/tags_eval.py [--seeds 10] [--out runs/tags] [--stores runs/typed/b1/sample]

Reads (read-only) B1's 20 BEAM 100K stores (runs/typed/b1/sample), BEAM's labelled pairs, the judged links of
Phase A / B0 / B0.2 and their stores, and the O1 pilot metrics; embeds tag strings and memory texts with the cached
Embedder (documents) and the 80 questions (queries). Writes runs/tags/results.json (every number), report.md (the
tables) and examples.md (pairs found and missed).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.onto import metrics as OM                                          # noqa: E402
from tam.tags import derive as D, score as S, evaluate as EV               # noqa: E402

B1 = ROOT / "runs/typed/b1/sample"
TAUS = (0.7, 0.8, 0.9)
ALPHAS = (0.5, 0.75)
BETA = 0.5
WEIGHTINGS = ("user", "global")
KS = (1, 5, 10)
T_THRESHOLDS = (0.70, 0.75, 0.80, 0.85, 0.90)
TAG_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
EXAMPLE_CONFIGS = ("T", "K/slot+T", "E/key/user", "E/text/user", "S0.8/text/user", "C0.5@0.8/text/user",
                   "H0.5:E/text/user", "H0.5:S0.8/text/user", "S0.8/key/user")


def conv_no(uid: str) -> int:
    return int(uid.rsplit("-", 1)[1])


def live(dump: dict) -> list[dict]:
    dead = {x for r in dump.get("retractions", []) for x in r["memories"]}
    return [m for m in dump["memories"] if m["mid"] not in dead]


def variant_key(m: dict) -> str:
    return m["key"] if m["card"] == "one" else m["slot"]          # as tam.onto.metrics.memories(keying="variant")


# ------------------------------------------------------------------------------------------------ per-user context
class UserCtx:
    def __init__(self, uid: str, dump: dict):
        self.uid = uid
        self.dump = dump
        self.mems = live(dump)
        self.mids = [m["mid"] for m in self.mems]
        self.idx = {m: i for i, m in enumerate(self.mids)}
        self.by_mid = {m["mid"]: m for m in self.mems}
        self.tags = {v: D.user_tag_sets(dump, v) for v in D.VARIANTS}

    def tag_lists(self, variant: str) -> list[list[str]]:
        return [self.tags[variant][m] for m in self.mids]


def score_matrices(u: UserCtx, tag_vecs: dict, text_vecs: dict, gidf: dict) -> dict[str, np.ndarray]:
    """Every configuration's n x n score for one user."""
    out: dict[str, np.ndarray] = {}
    T = S.text_cosine([u.by_mid[m]["text"] for m in u.mids], text_vecs)
    out["T"] = T
    K = S.same_key([u.by_mid[m]["slot"] for m in u.mids])
    Kv = S.same_key([variant_key(u.by_mid[m]) for m in u.mids])
    out["K/slot"] = K
    out["K/variant"] = Kv
    out["K/slot+T"] = 2.0 * K + T                       # today's slot first, text cosine inside and after it
    for v in D.VARIANTS:
        tl = u.tag_lists(v)
        for wname in WEIGHTINGS:
            w = S.idf(tl) if wname == "user" else gidf[v]
            ut = S.UserTags(u.uid, u.mids, tl, w)
            E = S.exact(ut)
            out[f"E/{v}/{wname}"] = E
            G = S.tag_similarity(ut, tag_vecs)
            for tau in TAUS:
                Sm = S.soft(ut, G, tau)
                out[f"S{tau}/{v}/{wname}"] = Sm
                for a in ALPHAS:
                    out[f"C{a}@{tau}/{v}/{wname}"] = S.combined(E, Sm, a)
            if wname == "user":
                out[f"H{BETA}:E/{v}/user"] = BETA * E + (1 - BETA) * T
                out[f"H{BETA}:S0.8/{v}/user"] = BETA * out[f"S0.8/{v}/user"] + (1 - BETA) * T
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "runs/tags"))
    ap.add_argument("--stores", default=str(B1), help="a directory of <user>/store.json dumps (BEAM 100K users)")
    a = ap.parse_args(argv)
    stores = Path(a.stores)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    from tam.models import Embedder
    emb = Embedder()
    t0 = time.time()

    users = sorted((p.name.replace("beam_100k_", "beam_100k:") for p in stores.iterdir()
                    if p.is_dir() and p.name.startswith("beam_100k_") and (p / "store.json").exists()), key=conv_no)
    ctx = {uid: UserCtx(uid, json.loads((stores / uid.replace(":", "_") / "store.json").read_text()))
           for uid in users}
    n_mem = sum(len(c.mids) for c in ctx.values())
    print(f"{len(users)} users, {n_mem} memories", flush=True)

    # ---------------------------------------------------------------- 1. tag statistics
    stats: dict = {}
    for v in D.VARIANTS:
        sizes = [len(ts) for c in ctx.values() for ts in c.tag_lists(v)]
        freq = Counter(t for c in ctx.values() for ts in c.tag_lists(v) for t in ts)
        nusers = Counter(t for c in ctx.values() for t in {t for ts in c.tag_lists(v) for t in ts})
        hist = Counter(min(s, 15) for s in sizes)
        stats[v] = {"memories": len(sizes), "distinct_tags": len(freq), "mean": round(float(np.mean(sizes)), 2),
                    "median": float(np.median(sizes)), "p10": float(np.percentile(sizes, 10)),
                    "p90": float(np.percentile(sizes, 90)), "max": max(sizes), "empty": sizes.count(0),
                    "hist": {str(k) if k < 15 else "15+": hist[k] for k in sorted(hist)},
                    "singletons": sum(1 for t, c in freq.items() if c == 1),
                    "top": [(t, c, nusers[t]) for t, c in freq.most_common(30)]}
        print(v, {k: stats[v][k] for k in ("distinct_tags", "mean", "median", "p90", "max", "empty")}, flush=True)

    # ---------------------------------------------------------------- 2. weights
    gidf = {v: S.idf([ts for c in ctx.values() for ts in c.tag_lists(v)]) for v in D.VARIANTS}
    weights: dict = {"per_user": {}, "quantiles": {}}
    for uid, c in ctx.items():
        tl = c.tag_lists("key")
        w = S.idf(tl)
        df = Counter(t for ts in tl for t in set(ts))
        top = df.most_common(6)
        weights["per_user"][uid] = [{"tag": t, "share": round(n / len(tl), 3), "idf_user": round(w[t], 2),
                                     "idf_global": round(gidf["key"][t], 2)} for t, n in top]
    allw = [w for c in ctx.values() for w in S.idf(c.tag_lists("key")).values()]
    weights["quantiles"] = {q: round(float(np.percentile(allw, q)), 2) for q in (5, 25, 50, 75, 95)}
    weights["max_possible_mean"] = round(float(np.mean([math.log(len(c.mids)) for c in ctx.values()])), 2)
    # tags generic for one user but rare globally: the case per-user IDF exists for
    contrast = []
    for uid, c in ctx.items():
        tl = c.tag_lists("key")
        w = S.idf(tl)
        df = Counter(t for ts in tl for t in set(ts))
        for t, n in df.items():
            if n / len(tl) >= 0.25 and t != "user":
                contrast.append({"user": uid, "tag": t, "share": round(n / len(tl), 3), "idf_user": round(w[t], 2),
                                 "idf_global": round(gidf["key"][t], 2)})
    weights["generic_per_user"] = sorted(contrast, key=lambda r: -r["share"])

    # ---------------------------------------------------------------- embeddings
    all_tags = sorted({t for c in ctx.values() for v in D.VARIANTS for ts in c.tag_lists(v) for t in ts})
    judged = EV.load_judged_links(ROOT)
    jstores: dict[tuple, UserCtx] = {}
    for x in judged:
        k = (x.store, x.user)
        if k not in jstores:
            jstores[k] = UserCtx(x.user, json.loads((ROOT / x.store / x.user.replace(":", "_") /
                                                     "store.json").read_text()))
    all_tags = sorted(set(all_tags) | {t for c in jstores.values() for v in D.VARIANTS
                                       for ts in c.tag_lists(v) for t in ts})
    print(f"embedding {len(all_tags)} tags", flush=True)
    tv = emb.embed(all_tags, progress=True)
    tag_vecs = {t: tv[i] for i, t in enumerate(all_tags)}
    texts = sorted({m["text"] for c in list(ctx.values()) + list(jstores.values()) for m in c.mems})
    xv = emb.embed(texts, progress=True)
    text_vecs = {t: xv[i] for i, t in enumerate(texts)}

    # ---------------------------------------------------------------- 3-4. pair recall
    pairs = OM.beam_pairs("beam_100k", users)
    qv = emb.embed_queries([p.question for p in pairs])
    qvecs = {p.qa_id: qv[i] for i, p in enumerate(pairs)}
    rows_meta = []
    ranks: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))     # config -> mode -> per pair list
    by_user = defaultdict(list)
    for p in pairs:
        by_user[p.user_id].append(p)
    k_any = {"K/slot": [], "K/variant": []}
    neighbour_dump = {}
    mem_info: dict = {}
    for uid in users:
        c = ctx[uid]
        mats = score_matrices(c, tag_vecs, text_vecs, gidf)
        n = len(c.mids)
        tiebreaks = [np.random.default_rng(1000 * s + conv_no(uid)).permutation(n) for s in range(a.seeds)]
        for p in by_user[uid]:
            A = [c.idx[m.mid] for m in OM.citing(c_mems(c), p.side_a)]
            B = [c.idx[m.mid] for m in OM.citing(c_mems(c), p.side_b)]
            mapped = bool(p.side_a) and bool(p.side_b)
            covered = bool(A) and bool(B)
            merged = bool(set(A) & set(B))
            meta = {"qa_id": p.qa_id, "user": uid, "kind": p.kind, "mapped": mapped, "covered": covered,
                    "n_a": len(A), "n_b": len(B), "merged_memory": merged, "question": p.question}
            if covered:
                q = qvecs[p.qa_id]
                tv_ = np.stack([text_vecs[c.by_mid[c.mids[i]]["text"]] for i in range(n)])
                sims = tv_ @ q
                a_star = max(A, key=lambda i: sims[i])
                b_star = max(B, key=lambda i: sims[i])
                meta["a_star"], meta["b_star"] = c.mids[a_star], c.mids[b_star]
                meta["A"], meta["B"] = [c.mids[i] for i in A], [c.mids[i] for i in B]
                for key in ("K/slot", "K/variant"):
                    M = mats[key]
                    k_any[key].append(any(M[i, j] > 0 and i != j for i in A for j in B))
                meta["k_any_slot"] = k_any["K/slot"][-1]
                meta["k_any_variant"] = k_any["K/variant"][-1]
            else:
                for key in ("K/slot", "K/variant"):
                    k_any[key].append(False)
                meta["k_any_slot"] = meta["k_any_variant"] = False
            rows_meta.append(meta)
            for name, M in mats.items():
                per_seed_any, per_seed_anch = [], []
                for tb in tiebreaks:
                    if not covered:
                        per_seed_any.append(math.inf)
                        per_seed_anch.append(math.inf)
                        continue
                    cache: dict = {}
                    per_seed_any.append(EV.pair_rank(M, A, B, tb, cache))
                    per_seed_anch.append(min(EV.side_rank(M, [a_star], B, tb, cache),
                                             EV.side_rank(M, [b_star], A, tb, cache)))
                ranks[name]["any"].append(per_seed_any)
                ranks[name]["anchored"].append(per_seed_anch)
            if covered:
                # the best cross-side link under a few configurations (seed 0), for the examples
                for name in EXAMPLE_CONFIGS:
                    M = mats[name]
                    cache = {}
                    best = (math.inf, None, None)
                    for src, dst in ((A, B), (B, A)):
                        for i in src:
                            rk = EV.ranks(M, i, tiebreaks[0])
                            for j in dst:
                                if j != i and rk[j] < best[0]:
                                    best = (rk[j], i, j)
                    if best[1] is not None:
                        i, j = best[1], best[2]
                        top1 = S.neighbours(M, i, 1, tiebreaks[0])
                        neighbour_dump.setdefault(p.qa_id, {})[name] = {
                            "rank": best[0], "from": c.mids[i], "to": c.mids[j], "score": round(float(M[i, j]), 3),
                            "top1": c.mids[top1[0]] if top1 else None,
                            "top1_score": round(float(M[i, top1[0]]), 3) if top1 else None}
                for i in set(A) | set(B):
                    mem_info[(uid, c.mids[i])] = None
        print(f"  {uid}: {len(by_user[uid])} pairs, {len(mats)} configs ({time.time() - t0:.0f} s)", flush=True)

    def table(sel=None):
        res = {}
        idx = [i for i, m in enumerate(rows_meta) if sel is None or sel(m)]
        for name, modes in ranks.items():
            res[name] = {}
            for mode, per_pair in modes.items():
                per_seed = []
                for s in range(a.seeds):
                    per_seed.append(EV.summarise([per_pair[i][s] for i in idx], KS, nd=None))
                res[name][mode] = EV.mean_summaries(per_seed)
        return res

    pr = {"all": table(), "covered": table(lambda m: m["covered"]),
          "knowledge_update": table(lambda m: m["kind"] == "knowledge_update"),
          "contradiction": table(lambda m: m["kind"] == "contradiction"),
          "dev_odd": table(lambda m: conv_no(m["user"]) % 2 == 1),
          "test_even": table(lambda m: conv_no(m["user"]) % 2 == 0),
          "conv3": table(lambda m: m["user"] == "beam_100k:conv-3")}
    counts = {"pairs": len(rows_meta), "mapped": sum(m["mapped"] for m in rows_meta),
              "covered": sum(m["covered"] for m in rows_meta),
              "merged_memory": sum(m["merged_memory"] for m in rows_meta),
              "by_kind": {k: {"n": sum(m["kind"] == k for m in rows_meta),
                              "covered": sum(m["covered"] for m in rows_meta if m["kind"] == k)}
                          for k in ("knowledge_update", "contradiction")},
              "k_any": {k: {"all": sum(v), "ku": sum(x for x, m in zip(v, rows_meta) if m["kind"] == "knowledge_update"),
                            "cr": sum(x for x, m in zip(v, rows_meta) if m["kind"] == "contradiction"),
                            "conv3": sum(x for x, m in zip(v, rows_meta) if m["user"] == "beam_100k:conv-3")}
                        for k, v in k_any.items()}}
    # per pair and configuration: median rank, and the seed means of hit@k and 1/rank (for paired bootstraps)
    per_pair = {}
    for i, m in enumerate(rows_meta):
        per_pair[m["qa_id"]] = {}
        for name, modes in ranks.items():
            d = {}
            for mode in ("any", "anchored"):
                rs = modes[mode][i]
                d[mode] = {"median_rank": float(np.median(rs)),
                           **{f"hit@{k}": float(np.mean([r <= k for r in rs])) for k in KS},
                           "rr": float(np.mean([1.0 / r if math.isfinite(r) else 0.0 for r in rs]))}
            per_pair[m["qa_id"]][name] = d
    # memories behind the pairs and the example links, for the report
    for qa, cfgs in neighbour_dump.items():
        uid = qa.rsplit(":", 2)[0]
        for v in cfgs.values():
            for k in ("from", "to", "top1"):
                if v.get(k):
                    mem_info[(uid, v[k])] = None
    mems_out = {}
    for (uid, mid) in mem_info:
        m = ctx[uid].by_mid[mid]
        mems_out[f"{uid}/{mid}"] = {"text": m["text"], "slot": m["slot"], "key": m["key"], "value": m["value"],
                                    "stated": m.get("stated"), "evidence": m["evidence"],
                                    "tags": {v: ctx[uid].tags[v][mid] for v in D.VARIANTS}}
    # dev/test selection among tag configurations (E, S, C, H), by MRR of the any-side mode
    tag_names = [n for n in ranks if n[0] in "ESCH"]
    best_dev = max(tag_names, key=lambda n: (pr["dev_odd"][n]["any"]["mrr"], pr["dev_odd"][n]["any"]["r@10"]))
    best_dev_anch = max(tag_names, key=lambda n: (pr["dev_odd"][n]["anchored"]["mrr"],
                                                  pr["dev_odd"][n]["anchored"]["r@10"]))
    best_all = max(tag_names, key=lambda n: (pr["all"][n]["any"]["mrr"], pr["all"][n]["any"]["r@10"]))
    selection = {"best_dev_any": best_dev, "best_dev_anchored": best_dev_anch, "best_all_any_in_sample": best_all}

    # O1 baseline (conv-3 pilot, a different extraction pass)
    onto = {}
    om = ROOT / "runs/onto/pilot/metrics.json"
    if om.exists():
        d = json.loads(om.read_text())
        for k, v in d["keyings"].items():
            r = v["pair_recall"]["all"]
            onto[k] = {kk: r.get(kk) for kk in ("n", "covered", "top", "near", "any")}

    # ---------------------------------------------------------------- precision proxy on judged links
    jg = {v: S.idf([ts for c in jstores.values() for ts in c.tag_lists(v)]) for v in D.VARIANTS}
    jvals: dict[str, list] = defaultdict(list)
    jtop1: dict[str, list] = defaultdict(list)
    jrank: dict[str, list] = defaultdict(list)
    for (store, uid), c in jstores.items():
        mats = score_matrices(c, tag_vecs, text_vecs, jg)
        n = len(c.mids)
        tbs = [np.random.default_rng(7000 + s).permutation(n) for s in range(a.seeds)]
        for li, x in enumerate(judged):
            if (x.store, x.user) != (store, uid):
                continue
            i, j = c.idx[x.a], c.idx[x.b]
            for name, M in mats.items():
                jvals[name].append((li, float(M[i, j])))
                t1 = []
                rk = []
                for tb in tbs:
                    ri, rj = EV.ranks(M, i, tb), EV.ranks(M, j, tb)
                    t1.append(ri[j] == 1 or rj[i] == 1)
                    rk.append(min(ri[j], rj[i]))
                jtop1[name].append((li, float(np.mean(t1))))
                jrank[name].append((li, float(np.median(rk))))
    prec = {}
    subsets = {"all": lambda x: True, "phaseA": lambda x: x.source == "phaseA",
               "b0_b02": lambda x: x.source != "phaseA"}
    for name in jvals:
        prec[name] = {}
        for sname, f in subsets.items():
            vals = [(judged[li], v) for li, v in jvals[name] if f(judged[li])]
            pos = [v for x, v in vals if x.same]
            neg = [v for x, v in vals if not x.same]
            thr = T_THRESHOLDS if name in ("T",) else (TAG_THRESHOLDS if name[0] in "ESCH" else (0.5,))
            if name == "K/slot+T":
                thr = (2.7, 2.8)
            t1 = [(judged[li], v) for li, v in jtop1[name] if f(judged[li])]
            n_same = sum(1 for x, _ in t1 if x.same)
            t1_kept = sum(v for _, v in t1)
            t1_tp = sum(v for x, v in t1 if x.same)
            prec[name][sname] = {
                "n": len(vals), "same": len(pos), "auc": EV.auc(pos, neg),
                "thresholds": EV.threshold_table([v for _, v in vals], [x.same for x, _ in vals], thr),
                "best_f1_in_sample": EV.best_f1([v for _, v in vals], [x.same for x, _ in vals]),
                "top1": {"kept": round(t1_kept, 2), "precision": round(t1_tp / t1_kept, 3) if t1_kept else None,
                         "recall": round(t1_tp / n_same, 3) if n_same else None},
                "mean_same": round(float(np.mean(pos)), 3) if pos else None,
                "mean_diff": round(float(np.mean(neg)), 3) if neg else None}
    jcounts = {"links": len(judged), "same": sum(x.same for x in judged),
               "by_source": {s: {"n": sum(x.source == s for x in judged),
                                 "same": sum(x.same for x in judged if x.source == s)}
                             for s in ("phaseA", "b0", "b02")},
               "share_slot": sum(1 for li, v in jvals["K/slot"] if v > 0),
               "t_ge_080": {s: sum(1 for li, v in jvals["T"] if v >= 0.8 and judged[li].source == s)
                            for s in ("phaseA", "b0", "b02")}}
    judged_rows = []
    for li, x in enumerate(judged):
        c = jstores[(x.store, x.user)]
        judged_rows.append({"source": x.source, "user": x.user, "a": x.a, "b": x.b, "kind": x.kind,
                            "verdict": x.verdict, "tag": x.tag, "same": x.same,
                            "text_a": c.by_mid[x.a]["text"], "text_b": c.by_mid[x.b]["text"],
                            "slot_a": c.by_mid[x.a]["slot"], "slot_b": c.by_mid[x.b]["slot"],
                            "tags_a": c.tags["phrase"][x.a], "tags_b": c.tags["phrase"][x.b],
                            "scores": {name: round(v, 3) for name in ("T", "E/key/user", "E/phrase/user",
                                                                       "S0.8/phrase/user", "C0.5@0.8/phrase/user",
                                                                       "E/all/user", "S0.8/all/user")
                                       for l2, v in jvals[name] if l2 == li}})

    results = {"users": users, "memories": n_mem, "seeds": a.seeds, "tag_stats": stats, "weights": weights,
               "pairs": {"counts": counts, "recall": pr, "selection": selection, "rows": rows_meta,
                         "per_pair": per_pair, "onto_conv3": onto, "memories": mems_out},
               "precision_proxy": {"counts": jcounts, "scores": prec, "rows": judged_rows},
               "neighbours_seed0": neighbour_dump, "seconds": round(time.time() - t0, 1)}
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"wrote {out_dir / 'results.json'} ({time.time() - t0:.0f} s)", flush=True)
    return 0


def c_mems(c: UserCtx) -> list:
    """The user's memories in tam.onto.metrics form (evidence ids incl. base ids), cached on the context."""
    if not hasattr(c, "_om"):
        c._om = OM.memories(c.dump, "slot")
        assert [m.mid for m in c._om] == c.mids
    return c._om


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
