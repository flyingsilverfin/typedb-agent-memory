"""SM1 Phase 1 analysis from row files (var/sm1/rows/p1_<task>_<think>.jsonl). Writes runs/sm1/phase1_metrics.json.
Intervals: percentile bootstrap, users resampled (10,000, seed 20261201); VF1 uses Wilson (pooled counts).
    .venv/bin/python scripts/sm1_analyse.py [--check]"""
import json, sys, math
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.sm1 import lib, link as L, tasks as T
from tam.tier1.items import Item
from tam.tier1.reader import count_tokens
from tam.tier1.run import evidence_in_context

VAR, RUNS = lib.VAR, lib.RUNS
cfg = json.loads((RUNS / "config.json").read_text())
SEED, NB = 20261201, 10000


def rows(task):
    th = cfg["think"][task]
    return lib.jsonl_load(VAR / "rows" / f"p1_{task}_{th}.jsonl")


def boot_ratio(num, den, users, nb=NB):
    """ratio of sums, users resampled"""
    num, den, users = np.asarray(num, float), np.asarray(den, float), np.asarray(users)
    if len(num) == 0: return None
    u, inv = np.unique(users, return_inverse=True)
    sn, sd = np.bincount(inv, weights=num, minlength=len(u)), np.bincount(inv, weights=den, minlength=len(u))
    rng = np.random.default_rng(SEED); idx = rng.integers(0, len(u), size=(nb, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sn[idx].sum(1) / sd[idx].sum(1)
    r = r[np.isfinite(r)]
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"est": round(float(num.sum() / den.sum()), 4) if den.sum() else None, "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "n": int(len(num)), "n_users": int(len(u))}


def wilson(k, n, z=1.96):
    if not n: return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def secs(rs):
    w = [c["work_s"] for r in rs.values() for c in r["calls"] if not c["cached"]]
    ct = sum(c["completion_tokens"] for r in rs.values() for c in r["calls"])
    return {"calls": sum(len(r["calls"]) for r in rs.values()), "work_s": round(sum(w), 1),
            "mean_s_per_call": round(float(np.mean(w)), 1) if w else None, "completion_tokens": ct}


def linkj():
    tr = L.blind_truth(); rs = rows("linkj")
    links = [k for k in rs if tr[k]["stratum"] == "link"]
    acc = [k for k in links if rs[k]["label"] in ("update", "contradiction")]
    right = [k for k in acc if tr[k]["strict_right"]]
    allright = [k for k in links if tr[k]["strict_right"]]
    out = {"n_links": len(links), "accepted": len(acc), "accepted_right": len(right), "right_in_processed": len(allright),
           "precision": round(len(right) / len(acc), 3) if acc else None, "precision_wilson": wilson(len(right), len(acc)),
           "recall_of_right": round(len(right) / len(allright), 3) if allright else None,
           "baseline_accept_all": round(len(allright) / len(links), 3) if links else None, "unparsed": sum(rs[k]["label"] is None for k in rs)}
    # user-resampled interval for precision (ratio right / accepted)
    if acc:
        out["precision_boot"] = boot_ratio([tr[k]["strict_right"] for k in links if k in acc] , [1] * len(acc), [tr[k]["user"] for k in acc])
    ctl = [k for k in rs if tr[k]["stratum"] == "control"]
    out["controls"] = {"n": len(ctl), "label_matches_known": sum(rs[k]["label"] == tr[k]["known_label"] for k in ctl)}
    out["compute"] = secs(rs)
    return out


def linkr():
    pools = {r["id"]: r for r in json.loads((VAR / "inputs/link_pools.json").read_text())}
    rs = rows("linkr")
    ids = list(rs)
    mr = [L.pair_rank(pools[i], rs[i]["rankings"]) for i in ids]
    cr = [L.pair_rank(pools[i], None) for i in ids]
    # the 80 pairs include 6 uncovered (always misses); report on all 80 by adding them as misses to both
    unc = [r for r in pools.values() if not r["covered"]]
    n_all = len(pools)
    def summ(r, extra):
        r = np.array(list(r) + [float("inf")] * extra, float)
        return {"n": len(r), "r_at_1": round(float((r <= 1).mean()), 3), "mrr": round(float(np.where(np.isfinite(r), 1 / r, 0).mean()), 3)}
    users = [pools[i]["user"] for i in ids]
    def boot(r):
        r = np.array(r, float); v = (r <= 1).astype(float); m = np.where(np.isfinite(r), 1 / r, 0)
        return {"r1": boot_ratio(v, np.ones(len(v)), users), "mrr": boot_ratio(m, np.ones(len(v)), users)}
    out = {"pairs_processed": len(ids), "pairs_total": n_all, "uncovered_total": len(unc),
           "strong_covered_only": summ(mr, 0), "cosine_same_pool_covered_only": summ(cr, 0), "boot_strong": boot(mr), "boot_cosine": boot(cr),
           "strong_scaled_to_80": None}
    if len(ids) < len([r for r in pools.values() if r["covered"]]):
        out["note"] = "partial: cap reached; covered pairs processed only"
    out["scaled_to_all_80"] = {"r_at_1": round(out["strong_covered_only"]["r_at_1"] * (len(pools) - len(unc)) / n_all, 3),
                               "mrr": round(out["strong_covered_only"]["mrr"] * (len(pools) - len(unc)) / n_all, 3),
                               "basis": "covered-pair rate x 74/80 (6 pairs have no memory on a side: always misses, as in E0)"}
    out["compute"] = secs(rs)
    return out


def pr1():
    q = json.loads((VAR / "inputs/pr1.json").read_text()); rs = rows("pr1")
    kept, avail, tok_sel, tok_all, users, ds = [], [], [], [], [], []
    for i, r in rs.items():
        d = q[i]; items = [Item(**x) for x in d["items"]]
        ids = r["ids"] if r["ids"] is not None else []
        from tam.pr1 import lib as P
        sel = P.selected(items, ids)
        ev = {e.split("#p", 1)[0] for e in d["evidence"]}
        top = {m.split("#p", 1)[0] for it in items[:P.TOP_N] for m in it.message_ids}
        got = {m.split("#p", 1)[0] for it in sel for m in it.message_ids}
        kept.append(len(ev & got)); avail.append(len(ev & top))
        tok_sel.append(sum(count_tokens(it.content) for it in sel)); tok_all.append(sum(count_tokens(it.content) for it in items))
        users.append(d["user"]); ds.append(d["dataset"])
    out = {"n": len(rs), "unparsed": sum(not r["parsed"] for r in rs.values()),
           "kept_over_available": boot_ratio(kept, avail, users),
           "kept_over_gold": boot_ratio(kept, [len({e.split('#p',1)[0] for e in q[i]['evidence']}) for i in rs], users),
           "available_over_gold": boot_ratio(avail, [len({e.split('#p',1)[0] for e in q[i]['evidence']}) for i in rs], users),
           "tokens_cut_vs_folder": boot_ratio([a - b for a, b in zip(tok_all, tok_sel)], tok_all, users)}
    beam = [k for k, d in enumerate(ds) if d.startswith("beam")]
    if beam:
        out["beam_kept_over_available"] = boot_ratio([kept[k] for k in beam], [avail[k] for k in beam], [users[k] for k in beam])
    out["compute"] = secs(rs)
    return out


def vf1():
    q = json.loads((VAR / "inputs/vf1.json").read_text()); rs = rows("vf1")
    fl = [i for i, r in rs.items() if r["verdict"] == "not covered"]
    tp = [i for i in fl if q[i]["kind"] == "abstention"]
    ab = [i for i in rs if q[i]["kind"] == "abstention"]
    out = {"n": len(rs), "abstention_n": len(ab), "flagged": len(fl), "flagged_abstention": len(tp),
           "precision": round(len(tp) / len(fl), 3) if fl else None, "precision_wilson": wilson(len(tp), len(fl)),
           "recall": round(len(tp) / len(ab), 3) if ab else None, "recall_wilson": wilson(len(tp), len(ab)),
           "unparsed": sum(r["verdict"] is None for r in rs.values()), "compute": secs(rs)}
    for ds in ("longmemeval_s", "beam_100k", "beam_1m"):
        f = [i for i in fl if q[i]["dataset"] == ds]
        out["flag_" + ds] = {"abst": sum(q[i]["kind"] == "abstention" for i in f), "ctrl": sum(q[i]["kind"] == "control" for i in f)}
    return out


def dg():
    q = json.loads((VAR / "inputs/dg.json").read_text()); rs = rows("dg")
    users = [q[i]["user"] for i in rs]
    m = [1.0 if r["match"].get("pm1") else 0.0 for r in rs.values()]
    d = [1.0 if r["direct"].get("pm1") else 0.0 for r in rs.values()]
    ex = [1.0 if r["match"].get("exact") else 0.0 for r in rs.values()]
    out = {"n": len(rs), "computed_pm1": boot_ratio(m, np.ones(len(m)), users), "computed_exact": boot_ratio(ex, np.ones(len(m)), users),
           "direct_pm1_reference": boot_ratio(d, np.ones(len(d)), users),
           "match_status": {s: sum(r["match"]["status"] == s for r in rs.values()) for s in {r["match"]["status"] for r in rs.values()}},
           "dg1_rule_baseline": 0.478, "dg2_embedding_baseline": 0.335, "compute": secs(rs)}
    for ds in sorted({q[i]["ds"] for i in rs}):
        k = [j for j, i in enumerate(rs) if q[i]["ds"] == ds]
        out["by_" + ds] = {"n": len(k), "computed_pm1": round(float(np.mean([m[j] for j in k])), 3)}
    return out


def vf1_pooled():
    """Exploratory extension (docs/SM1.md section 3b): Phase 1 rows plus the p2 rows, same prompt."""
    q = json.loads((VAR / "inputs/vf1.json").read_text())
    rs = lib.jsonl_load(VAR / "rows" / "p1_vf1_on.jsonl"); ext = lib.jsonl_load(VAR / "rows" / "p2_vf1_on.jsonl"); rs.update(ext)
    fl = [i for i, r in rs.items() if r["verdict"] == "not covered"]; tp = [i for i in fl if q[i]["kind"] == "abstention"]
    ab = [i for i in rs if q[i]["kind"] == "abstention"]
    out = {"n": len(rs), "n_extension": len(ext), "abstention_n": len(ab), "flagged": len(fl), "flagged_abstention": len(tp),
           "precision": round(len(tp) / len(fl), 3) if fl else None, "precision_wilson": wilson(len(tp), len(fl)),
           "recall": round(len(tp) / len(ab), 3) if ab else None, "recall_wilson": wilson(len(tp), len(ab)),
           "unparsed": sum(r["verdict"] is None for r in rs.values()),
           "false_flags_controls": len(fl) - len(tp), "controls_n": len(rs) - len(ab)}
    for ds in ("longmemeval_s", "beam_100k", "beam_1m"):
        f = [i for i in fl if q[i]["dataset"] == ds]
        out["flag_" + ds] = {"abst": sum(q[i]["kind"] == "abstention" for i in f), "ctrl": sum(q[i]["kind"] == "control" for i in f),
                              "abst_n": sum(q[i]["dataset"] == ds and q[i]["kind"] == "abstention" for i in rs)}
    out["work_s_extension"] = round(sum(c["work_s"] for r in ext.values() for c in r["calls"] if not c["cached"]), 1)
    return out


BARS = {"linkj": ("precision", 0.75), "linkr": ("r_at_1", 0.55), "pr1": ("kept_over_available", 0.90), "vf1": ("precision", 0.85), "dg": ("computed_pm1", 0.70)}
if __name__ == "__main__":
    out = {}
    for t, fn in (("linkj", linkj), ("linkr", linkr), ("pr1", pr1), ("vf1", vf1), ("dg", dg)):
        try:
            out[t] = fn()
        except FileNotFoundError:
            out[t] = None
    try:
        out["vf1_pooled_exploratory"] = vf1_pooled()
    except FileNotFoundError:
        out["vf1_pooled_exploratory"] = None
    comp = json.loads((RUNS / "compute.json").read_text()) if (RUNS / "compute.json").exists() else {}
    out["compute_total_s"] = round(sum(v["work_s"] for v in comp.values()), 1)
    p = RUNS / "phase1_metrics.json"
    if "--check" in sys.argv:
        print("MATCH" if json.loads(p.read_text()) == json.loads(json.dumps(out)) else "MISMATCH")
    else:
        p.write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float)[:3000])
