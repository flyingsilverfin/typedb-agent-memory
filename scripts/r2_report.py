#!/usr/bin/env python
"""R2 report: cross-fit the grids (fit on one user fold, report on the other), paired bootstrap intervals against `T0`
(the service as it ships), tokens read, category splits, the reproduction gates and the registered verdicts (docs/R2.md).

    .venv/bin/python scripts/r2_report.py          # reads runs/r2/rows/*, writes runs/r2/results.json and results.md

Metrics only. Intervals are tam.tier0v2.paired_diff (10,000 paired bootstrap resamples over questions, seed 0) and the
user-cluster interval (resampling users, 10,000, seed 0). Folds: parity of the user's trailing number.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import r1_report as R1R  # noqa: E402  (cluster_ci, by_category helpers; reads nothing at import)
from tam.r2 import choose, grids  # noqa: E402
from tam.r2.ctx import R2_RUNS  # noqa: E402
from tam.tier0v2 import mcnemar, paired_diff  # noqa: E402

DATASETS = grids.DATASETS
BUDGETS = (8_192, 32_768)
PRIMARY = {"dataset": "beam_1m", "budget": 32_768, "min_gain": 2.0}
NO_HARM = -0.5
P99_RATIO = 1.5
VERDICT_ARMS = ("P", "P-pack", "H", "P+H")
R1_ROWS = R2_RUNS.parent / "r1" / "rows"
S0_SAMPLE = R2_RUNS.parent / "s0" / "sample.json"


def with_ids(rows_by_qa: dict, qids: list, meta: dict) -> list:
    return [dict(qa_id=q, category=meta[q]["category"], user_id=meta[q]["user_id"], **rows_by_qa[q]) for q in qids]


def compare(arm_rows: list, base_rows: list, B: int) -> dict:
    k, ka, kr, kn = "budget%d" % B, "budget%d_all" % B, "read%d" % B, "nitems%d" % B
    pd = paired_diff(arm_rows, base_rows, k)
    out = {"n": pd["n"], "arm": pd["a"], "baseline": pd["b"], "diff": pd["diff"], "lo": pd["lo"], "hi": pd["hi"]}
    d = np.array([a[k] - b[k] for a, b in zip(arm_rows, base_rows)])
    lo, hi = R1R.cluster_ci(d, [a["user_id"] for a in arm_rows])
    out["cluster_lo"], out["cluster_hi"] = round(100 * lo, 2), round(100 * hi, 2)
    pa = paired_diff(arm_rows, base_rows, ka)
    mc = mcnemar(arm_rows, base_rows, ka)
    out.update({"all_arm": pa["a"], "all_baseline": pa["b"], "all_diff": pa["diff"], "all_arm_only": mc["a_only"],
                "all_base_only": mc["b_only"], "all_p": mc["p"]})
    out["median_read_arm"] = int(statistics.median(r[kr] for r in arm_rows))
    out["median_read_baseline"] = int(statistics.median(r[kr] for r in base_rows))
    out["mean_read_arm"] = int(statistics.fmean(r[kr] for r in arm_rows))
    out["mean_read_baseline"] = int(statistics.fmean(r[kr] for r in base_rows))
    out["median_items_arm"] = statistics.median(r[kn] for r in arm_rows)
    out["median_items_baseline"] = statistics.median(r[kn] for r in base_rows)
    return out


def a2c_select(ds: str, rows: dict, meta: dict, qids: list, B: int):
    """A2-confirm: for each report fold, the (tau, rmax) with the best mean recall at B on the OTHER fold's questions,
    under the pipeline that fold's report uses. -> (rows by qa_id, chosen, rows of the pipelines alone)."""
    ch_path = R2_RUNS / ("stage3_choice_%s.json" % ds)
    if not ch_path.exists():
        return None
    pipes = json.loads(ch_path.read_text())["pipelines"]
    key = "budget%d" % B
    out, pipe_rows, chosen = {}, {}, {}
    from tam.r2.ctx import fold_of
    for f in (0, 1):
        labs = [l for l in grids.a2_labels(f) if l in rows and all(q in rows[l] for q in qids)]
        if len(labs) != len(grids.a2_labels(f)):
            return None
        fit = [q for q in qids if fold_of(meta[q]["user_id"]) != f]
        mine = [q for q in qids if fold_of(meta[q]["user_id"]) == f]
        if not mine:
            continue
        best, best_v = None, -1.0
        for lab in labs:
            v = statistics.fmean(rows[lab][q][key] for q in fit) if fit else 0.0
            if v > best_v + 1e-12:
                best, best_v = lab, v
        chosen[f] = {"label": best, "pipeline": pipes[str(f)], "fit_mean": round(100 * best_v, 2),
                     "n_fit": len(fit), "n_report": len(mine)}
        for q in mine:
            out[q] = rows[best][q]
            pipe_rows[q] = rows[pipes[str(f)]][q]
    return out, chosen, pipe_rows


def build(rows_dir: Path, fam: str) -> dict:
    res = {"family": fam, "datasets": {}, "chosen": {}, "singles": {}, "gates": {}}
    all_rows = {}
    for ds in DATASETS:
        if not (rows_dir / ds / "_meta.json").exists():
            continue
        meta, rows = choose.load(ds, rows_dir)
        all_rows[ds] = (meta, rows)
        qids = sorted(meta)
        entry = {"n_questions": len(qids), "arms": {}, "baseline": {}}
        res["datasets"][ds] = entry
        base = with_ids(rows["t0"], qids, meta)
        for B in BUDGETS:
            entry["baseline"][str(B)] = {
                "recall": round(100 * statistics.fmean(r["budget%d" % B] for r in base), 2),
                "all_evidence": round(100 * statistics.fmean(r["budget%d_all" % B] for r in base), 2),
                "median_read": int(statistics.median(r["read%d" % B] for r in base))}
        fams = [("P", grids.grid_labels("P")), ("P-pack", grids.grid_labels("P-pack")), ("H", grids.grid_labels("H")),
                ("P+H", grids.grid_labels("P+H", fam))]
        for name, labels in fams:
            if not choose.available(labels, rows, qids) == labels:
                continue
            arm_entry = {"labels": labels, "n": len(qids), "budgets": {}}
            for B in BUDGETS:
                sel, chosen = choose.crossfit(labels, rows, meta, qids, B)
                res["chosen"].setdefault(ds, {}).setdefault(name, {})[str(B)] = chosen
                arm_rows = with_ids(sel, qids, meta)
                arm_entry["budgets"][str(B)] = {"overall": compare(arm_rows, base, B),
                                                "by_category": R1R.by_category(arm_rows, base, B)}
            entry["arms"][name] = arm_entry
        # A2-confirm (post hoc)
        arm_entry = {"labels": grids.a2_labels(0) + grids.a2_labels(1), "n": len(qids), "budgets": {}, "post_hoc": True}
        ok = True
        for B in BUDGETS:
            sel = a2c_select(ds, rows, meta, qids, B)
            if sel is None:
                ok = False
                break
            s_rows, chosen, pipe_rows = sel
            res["chosen"].setdefault(ds, {}).setdefault("A2-confirm", {})[str(B)] = chosen
            arm_rows = with_ids(s_rows, qids, meta)
            pipe = with_ids(pipe_rows, qids, meta)
            arm_entry["budgets"][str(B)] = {"overall": compare(arm_rows, base, B),
                                            "vs_pipeline": compare(arm_rows, pipe, B),
                                            "by_category": R1R.by_category(arm_rows, base, B)}
        if ok:
            entry["arms"]["A2-confirm"] = arm_entry
        # E1 diagnostic (BEAM 100K)
        e1 = [l for l in ("e1_km%d_we%g" % (km, we) for km in grids.E1_KM for we in grids.E1_WE)]
        if all(l in rows for l in e1):
            arm_entry = {"labels": e1, "n": len(qids), "budgets": {}, "diagnostic": True}
            for B in BUDGETS:
                sel, chosen = choose.crossfit(e1, rows, meta, qids, B)
                res["chosen"].setdefault(ds, {}).setdefault("E1-diagnostic", {})[str(B)] = chosen
                arm_rows = with_ids(sel, qids, meta)
                arm_entry["budgets"][str(B)] = {"overall": compare(arm_rows, base, B),
                                                "by_category": R1R.by_category(arm_rows, base, B)}
            entry["arms"]["E1-diagnostic"] = arm_entry
        # every single configuration against T0 (descriptive, not cross-fitted: the pool-size curve and the H grid)
        singles = {}
        for lab in sorted(rows):
            if lab in ("t0",) or lab.startswith("a2c_") or lab.startswith("e1_") or not all(q in rows[lab] for q in qids):
                continue
            singles[lab] = {str(B): {k: v for k, v in compare(with_ids(rows[lab], qids, meta), base, B).items()
                                     if k in ("diff", "lo", "hi", "cluster_lo", "cluster_hi", "arm", "baseline",
                                              "median_read_arm", "median_read_baseline", "median_items_arm")}
                            for B in BUDGETS}
        res["singles"][ds] = singles
    res["gates"] = gates(all_rows)
    return res


def gates(all_rows: dict) -> dict:
    out = {}
    # G1: t0w1 equals R1's fitw0+userturn rows
    g1 = {}
    for ds, (meta, rows) in all_rows.items():
        p = R1_ROWS / ds / "fitw0+userturn.json"
        if "t0w1" not in rows or not p.exists():
            continue
        r1 = json.loads(p.read_text())["rows"]
        keys = json.loads((R1_ROWS / ds / "_meta.json").read_text())["row_keys"]
        diff = 0
        for q, v in r1.items():
            mine = rows["t0w1"].get(q)
            if mine is None or [mine[k] for k in keys] != v:
                diff += 1
        g1[ds] = {"questions": len(r1), "differing": diff}
    out["G1_t0w1_equals_R1_baseline"] = {"per_dataset": g1, "ok": bool(g1) and all(x["differing"] == 0 for x in g1.values())}
    # G2: T0 on BEAM 100K = the served numbers of docs/S0.md
    if "beam_100k" in all_rows:
        meta, rows = all_rows["beam_100k"]
        r8 = round(100 * statistics.fmean(rows["t0"][q]["budget8192"] for q in meta), 2)
        r32 = round(100 * statistics.fmean(rows["t0"][q]["budget32768"] for q in meta), 2)
        out["G2_t0_beam_100k_equals_served"] = {"t0": [r8, r32], "served": [84.41, 91.51], "ok": [r8, r32] == [84.41, 91.51]}
    # G3: T0 on the eight BEAM 1M users of the S0 sample
    if "beam_1m" in all_rows and S0_SAMPLE.exists():
        meta, rows = all_rows["beam_1m"]
        qa = set(json.loads(S0_SAMPLE.read_text())["datasets"]["beam_1m"]["qa_ids"]) & set(meta)
        if qa:
            r8 = round(100 * statistics.fmean(rows["t0"][q]["budget8192"] for q in qa), 2)
            r32 = round(100 * statistics.fmean(rows["t0"][q]["budget32768"] for q in qa), 2)
            out["G3_t0_beam_1m_s0_sample"] = {"n": len(qa), "t0": [r8, r32], "served": [70.46, 72.69],
                                              "ok": [r8, r32] == [70.46, 72.69]}
    return out


def verdicts(res: dict, latency) -> dict:
    out = {}
    dss = res["datasets"]
    for arm in VERDICT_ARMS + ("A2-confirm",):
        post = arm == "A2-confirm"
        v = {"notes": []}
        g32 = {ds: d["arms"][arm]["budgets"]["32768"]["overall"] for ds, d in dss.items() if arm in d["arms"]}
        g8 = {ds: d["arms"][arm]["budgets"]["8192"]["overall"] for ds, d in dss.items() if arm in d["arms"]}
        missing = [ds for ds in DATASETS if ds in dss and arm not in dss[ds]["arms"]]
        p = g32.get(PRIMARY["dataset"])
        gain_rule = bool(p is not None and p["diff"] >= PRIMARY["min_gain"] and p["lo"] > 0 and p["cluster_lo"] > 0)
        harm32 = sorted(ds for ds, g in g32.items() if g["diff"] < NO_HARM)
        harm8 = sorted(ds for ds, g in g8.items() if g["diff"] < NO_HARM)
        v["primary"] = {"beam_1m_32k_gain": None if p is None else p["diff"],
                        "interval": None if p is None else [p["lo"], p["hi"]],
                        "user_cluster_interval": None if p is None else [p["cluster_lo"], p["cluster_hi"]],
                        "gain_rule_met": gain_rule, "datasets_down_more_than_0.5_at_32k": harm32,
                        "datasets_not_evaluated": missing}
        recall_rule = bool(gain_rule and not harm32 and not missing)
        v["primary"]["recall_rule_met"] = recall_rule
        v["secondary_8k"] = {"datasets_down_more_than_0.5": harm8,
                             "beam_1m_gain": None if "beam_1m" not in g8 else g8["beam_1m"]["diff"],
                             "beam_100k_gain": None if "beam_100k" not in g8 else g8["beam_100k"]["diff"]}
        lat = (latency or {}).get("arms", {}).get(arm)
        lat_ok = None
        if lat:
            ratios = [lat.get("p99_ratio_c1"), lat.get("p99_ratio_c16")]
            lat_ok = bool(all(r is not None and r <= P99_RATIO for r in ratios))
        v["latency"] = {"measured": bool(lat), "p99_ratio_c1_c16": None if not lat else [lat.get("p99_ratio_c1"), lat.get("p99_ratio_c16")],
                        "budget_ratio": P99_RATIO, "ok": lat_ok}
        if post:
            status = ("POST-HOC-PASS (recall arithmetic only; needs a fresh split)" if recall_rule
                      else "POST-HOC-FAIL")
        elif recall_rule and lat_ok:
            status = "PASS" + (" with an 8k flag: " + ", ".join(harm8) if harm8 else "")
            if lat.get("note"):
                status += " (" + lat["note"] + ")"
        elif recall_rule and lat_ok is False:
            status = "RECALL-PASS, LATENCY-FAIL"
        elif recall_rule:
            status = "RECALL-PASS, LATENCY NOT YET MEASURED"
        else:
            status = "KILLED"
        v["status"] = status
        out[arm] = v
    return out


def md_tables(res: dict, ver: dict, latency, ceiling) -> str:
    L = ["# R2 results (generated by scripts/r2_report.py; metrics only)\n"]
    L.append("P+H assembler family: %s\n" % grids.FAMILIES[res["family"]])
    L.append("## Reproduction gates\n\n```json\n" + json.dumps(res["gates"], indent=1) + "\n```\n")
    L.append("## Verdicts\n")
    L.append("| arm | BEAM 1M 32k gain [CI] {user CI} | no-harm at 32k (down > 0.5) | 8k flags | latency p99 ratio (1, 16) | status |")
    L.append("|---|---|---|---|---|---|")
    for arm, v in ver.items():
        p = v["primary"]
        if p["beam_1m_32k_gain"] is None:
            L.append("| %s | not scored | | | | %s |" % (arm, v["status"]))
            continue
        lat = v["latency"]["p99_ratio_c1_c16"]
        L.append("| %s | %+.2f [%+.2f, %+.2f] {%+.2f, %+.2f} | %s | %s | %s | %s |" % (
            arm, p["beam_1m_32k_gain"], p["interval"][0], p["interval"][1], p["user_cluster_interval"][0],
            p["user_cluster_interval"][1], ", ".join(p["datasets_down_more_than_0.5_at_32k"]) or "none",
            ", ".join(v["secondary_8k"]["datasets_down_more_than_0.5"]) or "none",
            "-" if not lat else "%s / %s" % tuple(lat), v["status"]))
    L.append("")
    for ds, d in res["datasets"].items():
        L.append("## %s (%d questions with evidence)\n" % (ds, d["n_questions"]))
        for B in BUDGETS:
            b = d["baseline"][str(B)]
            L.append("- T0 at %d: recall %.2f, all-evidence %.2f, median read %d" % (B, b["recall"], b["all_evidence"],
                                                                                      b["median_read"]))
        L.append("")
        for B in (32_768, 8_192):
            L.append("### %s at %d tokens: arm against `T0`, paired [95%% CI over questions] {CI over users}\n" % (ds, B))
            L.append("| arm | baseline | arm | diff [CI] {user CI} | all-ev base -> arm (arm only / base only, p) "
                     "| median read arm / T0 | mean read arm / T0 | median items arm / T0 |")
            L.append("|---|---:|---:|---|---|---|---|---|")
            for name, a in d["arms"].items():
                o = a["budgets"][str(B)]["overall"]
                tag = " (post hoc)" if a.get("post_hoc") else (" (diagnostic)" if a.get("diagnostic") else "")
                L.append("| %s%s | %.2f | %.2f | %+.2f [%+.2f, %+.2f] {%+.2f, %+.2f} | %.1f -> %.1f (%d / %d, %.3g) "
                         "| %d / %d | %d / %d | %g / %g |" % (
                             name, tag, o["baseline"], o["arm"], o["diff"], o["lo"], o["hi"], o["cluster_lo"],
                             o["cluster_hi"], o["all_baseline"], o["all_arm"], o["all_arm_only"], o["all_base_only"],
                             o["all_p"], o["median_read_arm"], o["median_read_baseline"], o["mean_read_arm"],
                             o["mean_read_baseline"], o["median_items_arm"], o["median_items_baseline"]))
            L.append("")
        if "A2-confirm" in d["arms"]:
            L.append("A2-confirm against its own upstream pipeline (the increment of R1's segment unit):\n")
            for B in (32_768, 8_192):
                o = d["arms"]["A2-confirm"]["budgets"][str(B)]["vs_pipeline"]
                L.append("- %d: %+.2f [%+.2f, %+.2f] {%+.2f, %+.2f}" % (B, o["diff"], o["lo"], o["hi"], o["cluster_lo"],
                                                                      o["cluster_hi"]))
            L.append("")
    L.append("## Every single configuration against T0 (descriptive, not cross-fitted): diff [CI]\n")
    for ds, singles in res["singles"].items():
        L.append("### %s\n" % ds)
        L.append("| configuration | 32k diff [CI] | 8k diff [CI] | median read 32k (T0 %s) |" % (
            res["datasets"][ds]["baseline"]["32768"]["median_read"]))
        L.append("|---|---|---|---|")
        for lab, x in singles.items():
            a, b = x["32768"], x["8192"]
            L.append("| %s | %+.2f [%+.2f, %+.2f] | %+.2f [%+.2f, %+.2f] | %d |" % (
                lab, a["diff"], a["lo"], a["hi"], b["diff"], b["lo"], b["hi"], a["median_read_arm"]))
        L.append("")
    L.append("## BEAM 1M at 32,768 tokens, by category: diff against T0 [CI]\n")
    d = res["datasets"].get("beam_1m")
    if d:
        arms = [n for n in d["arms"]]
        cats = sorted({c for a in d["arms"].values() for c in a["budgets"]["32768"]["by_category"]})
        L.append("| arm | " + " | ".join(cats) + " |")
        L.append("|---|" + "---|" * len(cats))
        for n in arms:
            cells = []
            for c in cats:
                x = d["arms"][n]["budgets"]["32768"]["by_category"].get(c)
                cells.append("%+.1f [%+.1f, %+.1f]" % (x["diff"], x["lo"], x["hi"]) if x else "-")
            L.append("| %s | " % n + " | ".join(cells) + " |")
        L.append("")
    L.append("## Cross-fit choices (fit on the other user fold)\n")
    for ds, arms in res["chosen"].items():
        for arm, bs in arms.items():
            for B, ch in bs.items():
                L.append("- %s %s %s: %s" % (ds, arm, B, "; ".join(
                    "report fold %s <- %s%s (fit mean %.2f on %d q, reports %d q)" % (
                        f, c["label"], (" on " + c["pipeline"]) if "pipeline" in c else "", c["fit_mean"], c["n_fit"],
                        c["n_report"]) for f, c in sorted(ch.items()))))
    if ceiling:
        L.append("\n## Candidate-pool ceiling (descriptive)\n\n```json\n" + json.dumps(ceiling, indent=1) + "\n```")
    if latency:
        L.append("\n## Latency (served path)\n\n```json\n" + json.dumps(latency, indent=1) + "\n```")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(R2_RUNS / "rows"))
    ap.add_argument("--out", default=str(R2_RUNS))
    ap.add_argument("--gates-only", action="store_true", help="print the reproduction gates; exit 3 if one fails")
    args = ap.parse_args()
    out = Path(args.out)
    if args.gates_only:
        all_rows = {ds: choose.load(ds, Path(args.rows)) for ds in DATASETS
                    if (Path(args.rows) / ds / "_meta.json").exists()}
        g = gates(all_rows)
        print(json.dumps(g, indent=1))
        (out / "gates.json").write_text(json.dumps(g, indent=1))
        raise SystemExit(0 if g and all(x["ok"] for x in g.values()) else 3)
    fam_path = R2_RUNS / "stage2_choice.json"
    fam = json.loads(fam_path.read_text())["family"] if fam_path.exists() else choose.family(Path(args.rows))
    lat_path = R2_RUNS / "latency.json"
    latency = json.loads(lat_path.read_text()) if lat_path.exists() else None
    ceil_path = R2_RUNS / "candidate_ceiling.json"
    ceiling = json.loads(ceil_path.read_text()) if ceil_path.exists() else None
    res = build(Path(args.rows), fam)
    ver = verdicts(res, latency)
    res["verdicts"] = ver
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "results.md").write_text(md_tables(res, ver, latency, ceiling))
    print("wrote", out / "results.json", out / "results.md")


if __name__ == "__main__":
    main()
