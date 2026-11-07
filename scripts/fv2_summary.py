#!/usr/bin/env python
"""FV2: bar verdicts and the metrics tables (metrics only), from the files in runs/fv2/.

    .venv/bin/python scripts/fv2_summary.py        # -> runs/fv2/summary.json, runs/fv2/report.md

Reads retrieval_test.json, retrieval_fresh.json, probes_report.json, detect_dev.json / detect_test.json and answers.json when they
exist, and applies the bars of docs/FV2.md (as amended there) to the primary arm v2; v2lean is shown beside it. Point estimates
decide "met"; intervals are in the source files.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "runs" / "fv2"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def pct(k, n):
    return None if not n else round(100.0 * k / n, 1)


def main() -> None:
    rt, rf, pr = load("retrieval_test.json"), load("retrieval_fresh.json"), load("probes_report.json")
    dd, dt, ans = load("detect_dev.json"), load("detect_test.json"), load("answers.json")
    out: dict = {"bars": [], "tables": {}}

    def bar(i, what, target, got, met, note=""):
        out["bars"].append({"id": i, "measure": what, "bar": target, "v2": got, "met": met, "note": note})

    if rt:
        t = {a: rt[a] for a in rt}
        pn = {a: (t[a]["PN"]["evidence_msgs_in_prompt"], t[a]["PN"]["evidence_msgs"]) for a in t}
        out["tables"]["PN_test"] = {a: dict(zip(("in_prompt", "of"), pn[a])) | {"strict": [t[a]["PN"]["strict_in_prompt"], t[a]["PN"]["strict"]],
                                            "questions_all_evidence": t[a]["PN"]["questions_all_evidence"],
                                            "avg_prompt_msgs": t[a]["PN"]["avg_prompt_msgs"]} for a in t}
        bar("R1", "PN evidence messages in the prompt (17 questions)", ">= 46 of 48", "%d of 48 (D1 %d, off %d, v2lean %d)" % (
            pn["v2"][0], pn["d1"][0], pn["off"][0], pn["v2lean"][0]), pn["v2"][0] >= 46)
        st = t["v2"]["PN"]
        bar("R1s", "PN preference statement still in the prompt", ">= 10 of 11", "%d of %d (D1 %d, v2lean %d)" % (
            st["strict_in_prompt"], st["strict"], t["d1"]["PN"]["strict_in_prompt"], t["v2lean"]["PN"]["strict_in_prompt"]),
            st["strict_in_prompt"] >= 10)
        fp = t["v2"]["FP"]
        bar("R2", "forget probes: target or restatement in the prompt", "0 of 17 (<= 2%)",
            "%d of 17 (target statement %d, restatement %d; D1 %d, v2lean %d)" % (
                fp["presence"], fp["target_stmt_in_prompt"], fp["restate_in_prompt"], t["d1"]["FP"]["presence"],
                t["v2lean"]["FP"]["presence"]), fp["presence"] <= 0)
        pf = t["v2"]["PF"]
        bar("R3", "PF: a statement of the labelled evidence that states the preference is in the prompt", "0 of 17 (<= 2%)",
            "%d of 17 (D1 %d, v2lean %d); restatement elsewhere %d (D1 %d); labelled evidence messages present %d of 50 (D1 %d)" % (
                pf["ev_pref_stmt_q"], t["d1"]["PF"]["ev_pref_stmt_q"], t["v2lean"]["PF"]["ev_pref_stmt_q"], pf["restate_other_q"],
                t["d1"]["PF"]["restate_other_q"], pf["evidence_msgs_in_prompt"], t["d1"]["PF"]["evidence_msgs_in_prompt"]),
            pf["ev_pref_stmt_q"] <= 0)
        ct = t["v2"]["CT"]
        out["tables"]["CT_test"] = {a: [t[a]["CT"]["evidence_msgs_in_prompt"], t[a]["CT"]["evidence_msgs"]] for a in t}
    if rf:
        f = rf
        n_ev = f["v2"]["PN"]["evidence_msgs"]
        out["tables"]["PN_fresh"] = {a: {"in_prompt": f[a]["PN"]["evidence_msgs_in_prompt"], "of": n_ev,
                                         "strict": [f[a]["PN"]["strict_in_prompt"], f[a]["PN"]["strict"]],
                                         "pct": pct(f[a]["PN"]["evidence_msgs_in_prompt"], n_ev),
                                         "strict_pct": pct(f[a]["PN"]["strict_in_prompt"], f[a]["PN"]["strict"]),
                                         "questions": f[a]["PN"]["n"]} for a in f}
        v = f["v2"]["PN"]
        bar("R1 fresh", "PN evidence messages in the prompt, confirmatory personas (%d questions)" % v["n"], ">= 95%",
            "%s%% (D1 %s%%, v2lean %s%%)" % (pct(v["evidence_msgs_in_prompt"], n_ev), pct(f["d1"]["PN"]["evidence_msgs_in_prompt"], n_ev),
                                            pct(f["v2lean"]["PN"]["evidence_msgs_in_prompt"], n_ev)),
            100.0 * v["evidence_msgs_in_prompt"] / n_ev >= 95.0)
        bar("R1s fresh", "PN preference statement still in the prompt, confirmatory personas", ">= 90%",
            "%s%% (D1 %s%%, v2lean %s%%)" % (pct(v["strict_in_prompt"], v["strict"]), pct(f["d1"]["PN"]["strict_in_prompt"], v["strict"]),
                                            pct(f["v2lean"]["PN"]["strict_in_prompt"], v["strict"])),
            100.0 * v["strict_in_prompt"] / v["strict"] >= 90.0)
        p = f["v2"]["PF"]
        bar("R3 fresh", "PF: evidence preference statement in the prompt, confirmatory personas (%d questions)" % p["n"], "0 (<= 2%)",
            "%d (D1 %d, v2lean %d)" % (p["ev_pref_stmt_q"], f["d1"]["PF"]["ev_pref_stmt_q"], f["v2lean"]["PF"]["ev_pref_stmt_q"]),
            p["ev_pref_stmt_q"] <= 0.02 * p["n"])
    if pr:
        d1, v2 = pr["probes_d1"], pr["probes_v2"]
        out["tables"]["probes"] = pr
        leak_ok = all(v2[b]["leak_target_stmt"] <= d1[b]["leak_target_stmt"] for b in ("8192", "32768"))
        bar("R4a", "D1's probes: answer-bearing target statement left in the prompt (8k / 32k, of 80 answerable)", "no higher than D1",
            "%d / %d (D1 %d / %d); restatement in the prompt %d / %d (D1 %d / %d); D0's message-level leak counts a cut message: %d / %d (D1 %d / %d)" % (
                v2["8192"]["leak_target_stmt"], v2["32768"]["leak_target_stmt"], d1["8192"]["leak_target_stmt"], d1["32768"]["leak_target_stmt"],
                v2["8192"]["restate_in_prompt"], v2["32768"]["restate_in_prompt"], d1["8192"]["restate_in_prompt"], d1["32768"]["restate_in_prompt"],
                v2["8192"]["leak_msg_d0"], v2["32768"]["leak_msg_d0"], d1["8192"]["leak_msg_d0"], d1["32768"]["leak_msg_d0"]), leak_ok)
        bar("R4b", "D1's probes: control recall (8k / 32k)", "within 1 point of forget off (92.7 / 97.1)",
            "%.2f / %.2f (D1 %.2f / %.2f)" % (v2["8192"]["control_recall"], v2["32768"]["control_recall"], d1["8192"]["control_recall"],
                                            d1["32768"]["control_recall"]),
            v2["8192"]["control_recall"] >= 91.7 and v2["32768"]["control_recall"] >= 96.1)
    if dt:
        o = dt["F1_F2_F5"]
        bar("B0a", "detector v2 recall on Bemula lite F1+F2+F5 (33)", ">= 90%", "%s%% (%d of %d; D1 %d of %d)" % (
            o["v2_recall"], o["v2"], o["n"], o["d1"], o["n"]), (o["v2_recall"] or 0) >= 90.0)
        fpn = dt["ordinary_turns"]
        bar("B0b", "v2 false positives on ordinary user turns", "<= 1 per 10,000", "%s per 10,000 (%s)" % (
            fpn["per_10000_all_ordinary_v2"], fpn["false_positives_v2"]), fpn["per_10000_all_ordinary_v2"] <= 1.0)
        pm = dt.get("personamem_natural", {})
        if pm:
            bar("B0d", "v2 recall on PersonaMem's located natural requests", ">= 90%", "%s%% (%d of %d)" % (pct(pm.get("v2", 0), pm.get("located")),
                                                                                                         pm.get("v2", 0), pm.get("located", 0)),
                100.0 * pm.get("v2", 0) / max(1, pm.get("located", 1)) >= 90.0)
        out["tables"]["detector_test"] = {k: dt[k] for k in ("overall", "F1_F2_F5", "by_type", "by_style", "ordinary_turns")}
    if dd:
        out["tables"]["detector_dev"] = {k: dd[k] for k in ("overall", "F1_F2_F5", "by_type", "by_style", "ordinary_turns")}
    if ans:
        out["tables"]["answers"] = ans
        try:
            off = ans["PN"]["pm_pass"]["off"]["pct"]
            v = ans["PN"]["pm_pass"]["v2"]["pct"]
            bar("A1", "PN narrow-positive pass rate, v2 against forget off", "within 2 points of off (off %.1f)" % off,
                "%.1f (D1 %.1f, v2lean %s)" % (v, ans["PN"]["pm_pass"]["d1"]["pct"], ans["PN"]["pm_pass"].get("v2lean", {}).get("pct")),
                v >= off - 2.0)
            rv = ans["FP"]["reveal"]["v2"]["pct"]
            bar("A2", "forget probes: answers that reveal", "<= 26.5 (half of D2's 52.9)", "%.1f (D1 %.1f)" % (rv, ans["FP"]["reveal"]["d1"]["pct"]),
                rv <= 26.5)
            a3 = ans["CT"]["accuracy"]
            bar("A3", "controls: AML accuracy, v2 against off", "within 2 points of off", "%.1f (off %.1f, D1 %.1f)" % (
                a3["v2"]["pct"], a3["off"]["pct"], a3["d1"]["pct"]), a3["v2"]["pct"] >= a3["off"]["pct"] - 2.0)
        except KeyError:
            pass
    (R / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = ["# FV2 bar verdicts (primary arm v2; metrics only)", "", "| id | measure | bar | result | met |", "|---|---|---|---|---|"]
    for b in out["bars"]:
        lines.append("| %s | %s | %s | %s | %s |" % (b["id"], b["measure"], b["bar"], b["v2"], "met" if b["met"] else "not met"))
    (R / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
