#!/usr/bin/env python
"""R1 report: cross-fit the grids (fit on one user fold, report on the other), paired bootstrap intervals against the
baseline `fitw0+userturn`, category splits, tokens read, and the registered verdicts (docs/R1.md).

    .venv/bin/python scripts/r1_report.py                 # reads runs/r1/rows/*, writes runs/r1/results.json and .md

Metrics only. Intervals are tam.tier0v2.paired_diff (10,000 paired bootstrap resamples over questions, seed 0); the
user-cluster interval resamples users (10,000, seed 0). Folds: parity of the user's trailing number.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.r1.ctx import R1_RUNS, fold_of  # noqa: E402
from tam.r1.grids import labels as grid_labels  # noqa: E402
from tam.tier0v2 import bootstrap_ci, mcnemar, paired_diff  # noqa: E402

DATASETS = ("beam_100k", "beam_1m", "locomo_refined", "longmemeval_s")
BUDGETS = (8_192, 32_768)
KEYS = ["budget8192", "budget32768", "budget8192_all", "budget32768_all", "read8192", "read32768", "nitems8192",
        "nitems32768"]
# the registered rule (docs/R1.md, as amended before any arm was scored)
PRIMARY = {"dataset": "beam_1m", "budget": 32_768, "min_gain": 2.0}
SECONDARY_DATASETS = ("beam_100k", "beam_1m")
NO_HARM = -0.5
TOKEN_TOLERANCE = 1.01
LATENCY_P99_S = 2.0

# arm families: (name, grid labels in grid order, scored on the cross-encoder subsample only?)
ARMS = [("C", grid_labels("c"), True), ("C+S", grid_labels("cs"), True), ("A1", grid_labels("a1"), False),
        ("A2", grid_labels("a2"), False), ("A3", grid_labels("a3"), False)]
REFERENCE = [("C-noprior", grid_labels("c0"), True)]


def load(ds: str, rows_dir: Path):
    d = rows_dir / ds
    meta = json.loads((d / "_meta.json").read_text())
    keys = meta["row_keys"]
    rows = {}
    for p in sorted(d.glob("*.json")):
        if p.name == "_meta.json":
            continue
        j = json.loads(p.read_text())
        rows[j["label"]] = {qa: dict(zip(keys, v)) for qa, v in j["rows"].items()}
    return meta["questions"], rows, meta.get("uncached_embeddings", 0)


def with_ids(rows_by_qa: dict, qids: list, meta: dict) -> list:
    return [dict(qa_id=q, category=meta[q]["category"], user_id=meta[q]["user_id"], **rows_by_qa[q]) for q in qids]


def crossfit(labels: list, rows: dict, meta: dict, qids: list, B: int):
    """Two folds by user. For each fold, choose the configuration with the best mean budget-B recall on the OTHER
    fold's questions (ties: first in grid order) and take its rows for this fold's questions."""
    key = "budget%d" % B
    out, chosen = {}, {}
    for f in (0, 1):
        fit = [q for q in qids if fold_of(meta[q]["user_id"]) != f]
        mine = [q for q in qids if fold_of(meta[q]["user_id"]) == f]
        if not mine:
            continue
        best, best_v = None, -1.0
        for lab in labels:
            v = statistics.fmean(rows[lab][q][key] for q in fit) if fit else 0.0
            if v > best_v + 1e-12:
                best, best_v = lab, v
        chosen[f] = {"label": best, "fit_mean": round(100 * best_v, 2), "n_fit": len(fit), "n_report": len(mine)}
        for q in mine:
            out[q] = rows[best][q]
    return out, chosen


def cluster_ci(d: np.ndarray, users: list, n_boot: int = 10_000, seed: int = 0):
    """Percentile interval of the mean of d resampling USERS (all of a user's questions together)."""
    uniq = sorted(set(users))
    idx = {u: i for i, u in enumerate(uniq)}
    s = np.zeros(len(uniq))
    c = np.zeros(len(uniq))
    for x, u in zip(d, users):
        s[idx[u]] += x
        c[idx[u]] += 1
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = s[pick].sum(axis=1) / c[pick].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def compare(arm_rows: list, base_rows: list, ref_rows: list, B: int, cluster: bool = True) -> dict:
    """Arm against the baseline (and against plain fitw0 for scale) at budget B."""
    k, ka, kr = "budget%d" % B, "budget%d_all" % B, "read%d" % B
    pd = paired_diff(arm_rows, base_rows, k)
    out = {"n": pd["n"], "arm": pd["a"], "baseline": pd["b"], "diff": pd["diff"], "lo": pd["lo"], "hi": pd["hi"]}
    if cluster:
        d = np.array([a[k] - b[k] for a, b in zip(arm_rows, base_rows)])
        lo, hi = cluster_ci(d, [a["user_id"] for a in arm_rows])
        out["cluster_lo"], out["cluster_hi"] = round(100 * lo, 2), round(100 * hi, 2)
    pa = paired_diff(arm_rows, base_rows, ka)
    mc = mcnemar(arm_rows, base_rows, ka)
    out.update({"all_arm": pa["a"], "all_baseline": pa["b"], "all_diff": pa["diff"], "all_lo": pa["lo"],
                "all_hi": pa["hi"], "all_arm_only": mc["a_only"], "all_base_only": mc["b_only"], "all_p": mc["p"]})
    out["median_read_arm"] = int(statistics.median(r[kr] for r in arm_rows))
    out["median_read_baseline"] = int(statistics.median(r[kr] for r in base_rows))
    out["median_read_fitw0"] = int(statistics.median(r[kr] for r in ref_rows))
    out["median_items_arm"] = statistics.median(r["nitems%d" % B] for r in arm_rows)
    out["median_items_fitw0"] = statistics.median(r["nitems%d" % B] for r in ref_rows)
    rd = paired_diff(arm_rows, ref_rows, k)
    out["vs_fitw0"] = {"diff": rd["diff"], "lo": rd["lo"], "hi": rd["hi"], "fitw0": rd["b"]}
    return out


def by_category(arm_rows: list, base_rows: list, B: int) -> dict:
    k = "budget%d" % B
    cats = defaultdict(list)
    for i, r in enumerate(arm_rows):
        cats[r["category"]].append(i)
    out = {}
    for c, idx in sorted(cats.items(), key=lambda x: str(x[0])):
        a = [arm_rows[i] for i in idx]
        b = [base_rows[i] for i in idx]
        pd = paired_diff(a, b, k)
        out[str(c)] = {"n": pd["n"], "baseline": pd["b"], "arm": pd["a"], "diff": pd["diff"], "lo": pd["lo"],
                       "hi": pd["hi"]}
    return out


def build(rows_dir: Path, sub: dict) -> dict:
    res = {"datasets": {}, "chosen": {}}
    for ds in DATASETS:
        if not (rows_dir / ds / "_meta.json").exists():
            continue
        meta, rows, unc = load(ds, rows_dir)
        all_q = sorted(meta)
        sub_q = sorted(set(sub.get(ds, [])) & set(meta))
        entry = {"n_questions": len(all_q), "n_subsample": len(sub_q), "uncached_embeddings": unc, "arms": {}}
        res["datasets"][ds] = entry
        fam = list(ARMS) + REFERENCE
        groups = defaultdict(list)          # combinations: row files named c+<inner label>
        for lab in rows:
            if lab.startswith("c+"):
                groups[lab[2:].split("_")[0]].append(lab)
        for inner, labs in sorted(groups.items()):
            order = [("c+" + l) for l in grid_labels(inner)]
            fam.append(("C+" + inner.upper(), [l for l in order if l in labs], True))
        for name, labels, is_sub in fam:
            labels = [l for l in labels if l in rows]
            if not labels:
                continue
            qids = sub_q if is_sub else all_q
            if not qids or any(q not in rows[l] for l in labels for q in qids):
                continue
            base_rows = with_ids(rows["fitw0+userturn"], qids, meta)
            ref_rows = with_ids(rows["fitw0"], qids, meta)
            arm_entry = {"labels": labels, "subsample": is_sub, "n": len(qids), "budgets": {}}
            for B in BUDGETS:
                if len(labels) > 1:
                    sel, chosen = crossfit(labels, rows, meta, qids, B)
                    res["chosen"].setdefault(ds, {}).setdefault(name, {})[str(B)] = chosen
                else:
                    sel = {q: rows[labels[0]][q] for q in qids}
                arm_rows = with_ids(sel, qids, meta)
                arm_entry["budgets"][str(B)] = {"overall": compare(arm_rows, base_rows, ref_rows, B),
                                                "by_category": by_category(arm_rows, base_rows, B)}
            entry["arms"][name] = arm_entry
        # baselines for the table
        b = {}
        for lab in ("fitw0", "fitw0+userturn"):
            for qset, nm in ((all_q, "all"), (sub_q, "subsample")):
                if qset:
                    b.setdefault(lab, {})[nm] = {
                        str(B): {"recall": round(100 * statistics.fmean(rows[lab][q]["budget%d" % B] for q in qset), 2),
                                 "all_evidence": round(100 * statistics.fmean(rows[lab][q]["budget%d_all" % B]
                                                                              for q in qset), 2),
                                 "median_read": int(statistics.median(rows[lab][q]["read%d" % B] for q in qset)),
                                 "median_items": statistics.median(rows[lab][q]["nitems%d" % B] for q in qset)}
                        for B in BUDGETS}
        entry["baselines"] = b
        by_cat_n = defaultdict(int)
        for q in all_q:
            by_cat_n[meta[q]["category"]] += 1
        entry["category_counts"] = dict(by_cat_n)
    return res


def verdicts(res: dict, latency: dict | None) -> dict:
    """The registered rule (docs/R1.md). Primary: gain >= +2.0 at 32k on BEAM 1M with the question-bootstrap interval
    above 0, and no dataset down by more than 0.5 (point estimate) at 32k. Secondary (original): the same at 8k on
    BEAM 100K or BEAM 1M. Cross-encoder arms also need median tokens read no higher than fitw0's (1% rounding
    allowance) on BEAM 1M at both budgets, and Search p99 <= 2 s with 16 reranks in flight."""
    out = {}
    dss = res["datasets"]
    names = sorted({a for d in dss.values() for a in d["arms"]})
    for arm in names:
        v = {"notes": []}
        g32 = {ds: d["arms"][arm]["budgets"]["32768"]["overall"] for ds, d in dss.items() if arm in d["arms"]}
        g8 = {ds: d["arms"][arm]["budgets"]["8192"]["overall"] for ds, d in dss.items() if arm in d["arms"]}
        missing = [ds for ds in DATASETS if ds in dss and arm not in dss[ds]["arms"]]
        p = g32.get(PRIMARY["dataset"])
        gain_rule = bool(p is not None and p["diff"] >= PRIMARY["min_gain"] and p["lo"] > 0)
        harm32 = sorted(ds for ds, g in g32.items() if g["diff"] < NO_HARM)
        v["primary"] = {"beam_1m_32k_gain": None if p is None else p["diff"],
                        "interval": None if p is None else [p["lo"], p["hi"]],
                        "user_cluster_interval": None if p is None else [p.get("cluster_lo"), p.get("cluster_hi")],
                        "gain_rule_met": gain_rule, "datasets_down_more_than_0.5": harm32,
                        "datasets_not_evaluated": missing}
        recall_rule = bool(gain_rule and not harm32 and not missing)
        v["primary"]["recall_rule_met"] = recall_rule
        if gain_rule and p.get("cluster_lo") is not None and not p["cluster_lo"] > 0:
            v["notes"].append("interval above 0 by the registered question bootstrap but not by the user-cluster one")
        sec = {}
        for ds in SECONDARY_DATASETS:
            if ds in g8:
                sec[ds] = {"gain": g8[ds]["diff"], "interval": [g8[ds]["lo"], g8[ds]["hi"]],
                           "rule": bool(g8[ds]["diff"] >= 2.0 and g8[ds]["lo"] > 0)}
        harm8 = sorted(ds for ds, g in g8.items() if g["diff"] < NO_HARM)
        sec_rule = bool(any(x["rule"] for x in sec.values()) and not harm8 and not missing)
        v["secondary_8k"] = {"datasets": sec, "datasets_down_more_than_0.5": harm8, "rule_met": sec_rule}
        gates_ok = True
        if arm.startswith("C"):
            tk = {}
            for B, g in (("32768", g32), ("8192", g8)):
                x = g.get(PRIMARY["dataset"])
                if x:
                    tk[B] = {"median_read_arm": x["median_read_arm"], "median_read_fitw0": x["median_read_fitw0"],
                             "ok": bool(x["median_read_arm"] <= TOKEN_TOLERANCE * x["median_read_fitw0"])}
            v["tokens"] = tk
            tokens_ok = bool(tk) and all(t["ok"] for t in tk.values())
            lat = None if latency is None else latency.get("p99_s")
            latency_ok = None if lat is None else bool(lat <= LATENCY_P99_S)
            v["latency"] = {"p99_s_at_16_in_flight": lat, "budget_s": LATENCY_P99_S, "ok": latency_ok}
            gates_ok = bool(tokens_ok and latency_ok)
            v["tokens_ok"], v["latency_ok"] = tokens_ok, latency_ok
        if recall_rule and gates_ok:
            status = "PASS"
        elif recall_rule:
            status = "RECALL-PASS, GATE-FAIL"
        elif sec_rule:
            status = "SECONDARY-ONLY (8k rule met, 32k rule not)"
        else:
            status = "KILLED"
        v["status"] = status
        out[arm] = v
    return out


def md_tables(res: dict, ver: dict, latency) -> str:
    L = []
    L.append("# R1 results (generated by scripts/r1_report.py; metrics only)\n")
    for ds, d in res["datasets"].items():
        L.append("## %s  (%d questions with evidence; cache misses %d)\n" % (ds, d["n_questions"],
                                                                         d["uncached_embeddings"]))
        b = d["baselines"]
        for B in BUDGETS:
            row = []
            for lab in ("fitw0", "fitw0+userturn"):
                x = b[lab]["all"][str(B)]
                row.append("%s %.1f / all-ev %.1f / median read %d" % (lab, x["recall"], x["all_evidence"], x["median_read"]))
            L.append("- %d tokens (all questions): %s" % (B, "; ".join(row)))
        L.append("")
        for B in (32_768, 8_192):
            L.append("### %s at %d tokens: arm against `fitw0+userturn`, paired, [95%% interval over questions] "
                     "{interval over users}\n" % (ds, B))
            L.append("| arm | n | baseline | arm | diff [CI] {user CI} | vs fitw0 | all-ev base / arm, arm-only / base-only (p) "
                     "| median read: arm / base / fitw0 | median items arm / fitw0 |")
            L.append("|---|---:|---:|---:|---|---:|---|---|---|")
            for name, a in d["arms"].items():
                o = a["budgets"][str(B)]["overall"]
                L.append("| %s%s | %d | %.1f | %.1f | %+.2f [%+.2f, %+.2f] {%+.2f, %+.2f} | %+.2f | %.1f / %.1f, %d / %d (%.3g) "
                         "| %d / %d / %d | %g / %g |" % (
                             name, " (subsample)" if a["subsample"] else "", o["n"], o["baseline"], o["arm"], o["diff"],
                             o["lo"], o["hi"], o["cluster_lo"], o["cluster_hi"], o["vs_fitw0"]["diff"],
                             o["all_baseline"], o["all_arm"], o["all_arm_only"], o["all_base_only"], o["all_p"],
                             o["median_read_arm"], o["median_read_baseline"], o["median_read_fitw0"],
                             o["median_items_arm"], o["median_items_fitw0"]))
            L.append("")
        for B in (32_768, 8_192):
            cats = sorted({c for a in d["arms"].values() for c in a["budgets"][str(B)]["by_category"]})
            L.append("### %s by category at %d tokens: diff against `fitw0+userturn` [CI] (n)\n" % (ds, B))
            L.append("| arm | " + " | ".join(cats) + " |")
            L.append("|---|" + "---|" * len(cats))
            for name, a in d["arms"].items():
                cells = []
                for c in cats:
                    x = a["budgets"][str(B)]["by_category"].get(c)
                    cells.append("%+.1f [%+.1f, %+.1f] (%d)" % (x["diff"], x["lo"], x["hi"], x["n"]) if x else "-")
                L.append("| %s | " % name + " | ".join(cells) + " |")
            L.append("")
    L.append("## Cross-fit choices (fit on the other user fold)\n")
    for ds, arms in res["chosen"].items():
        for arm, bs in arms.items():
            for B, ch in bs.items():
                L.append("- %s %s %s: %s" % (ds, arm, B, "; ".join("report fold %s <- %s (fit mean %.2f on %d q, reports %d q)" % (
                    f, c["label"], c["fit_mean"], c["n_fit"], c["n_report"]) for f, c in sorted(ch.items()))))
    L.append("\n## Verdicts\n")
    L.append("```json\n" + json.dumps(ver, indent=1) + "\n```")
    if latency:
        L.append("\n## Latency gate\n\n```json\n" + json.dumps(latency, indent=1) + "\n```")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(R1_RUNS / "rows"))
    ap.add_argument("--out", default=str(R1_RUNS))
    args = ap.parse_args()
    sub = json.loads((R1_RUNS / "subsample.json").read_text())["datasets"] if (R1_RUNS / "subsample.json").exists() else {}
    lat_path = R1_RUNS / "latency.json"
    latency = json.loads(lat_path.read_text()) if lat_path.exists() else None
    res = build(Path(args.rows), sub)
    ver = verdicts(res, latency.get("gate") if latency else None)
    res["verdicts"] = ver
    out = Path(args.out)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "results.md").write_text(md_tables(res, ver, latency))
    print("wrote", out / "results.json", out / "results.md")


if __name__ == "__main__":
    main()
