"""DR1 analysis (docs/DR1.md): paired, user-clustered bootstrap of judged accuracy by arm. Metrics only.

    .venv/bin/python scripts/dr1_analyse.py [--answers var/dr1/work/answers] [--out runs/dr1]

Analysis set: the questions of the whole primary chunks finished (every primary arm has a row), in the pre-registered
nested order. Score s_i is the Tier 1 score (binary CORRECT for LoCoMo-Refined and LongMemEval-S; BEAM rubric mean, event
ordering by final_score), x100. Differences are arm A minus arm B, paired by question. The bootstrap resamples USERS (a
LoCoMo conversation, a LongMemEval haystack, a BEAM conversation) with replacement, 10,000 times, seed 20261107; each
replicate is the mean difference over all questions of the drawn users. Secondary arms use the questions of the analysis
set they ran on.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
B = 10_000
SEED = 20261107
PRIMARY = ("S0", "BOTH", "A1")
MIN_N_GATE = 8
POINT_HARM = -5.0
DS = ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m")


def load(answers: Path, dataset: str, arm: str) -> dict:
    p = answers / ("%s_%s.jsonl" % (dataset, arm))
    rows = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["qa_id"]] = r
    return rows


def boot_ci(diffs: np.ndarray, users: np.ndarray, n_boot: int = B) -> dict:
    if len(diffs) == 0:
        return {"n": 0, "n_users": 0, "mean": None, "lo": None, "hi": None, "se": None}
    rng = np.random.default_rng(SEED)
    uniq, inv = np.unique(users, return_inverse=True)
    s = np.bincount(inv, weights=diffs, minlength=len(uniq))
    c = np.bincount(inv, minlength=len(uniq)).astype(float)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(diffs)), "n_users": int(len(uniq)), "mean": round(100 * float(diffs.mean()), 2),
            "lo": round(100 * float(lo), 2), "hi": round(100 * float(hi), 2), "se": round(100 * float(means.std()), 2)}


def sign_test(d: np.ndarray) -> dict:
    pos, neg = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    n = pos + neg
    if n == 0:
        return {"better": 0, "worse": 0, "same": int(len(d)), "p": None}
    k = min(pos, neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"better": pos, "worse": neg, "same": int(len(d) - n), "p": round(p, 4)}


def stratum_masks(meta: list) -> dict:
    m = {"overall": np.ones(len(meta), bool)}
    for ds in DS:
        m["dataset:" + ds] = np.array([x["dataset"] == ds for x in meta])
    for g in ("T", "O", "R", "ABS"):
        m["group:" + g] = np.array([g in x["groups"] for x in meta])
    for ds, c in sorted({(x["dataset"], x["category"]) for x in meta}):
        m["cat:%s/%s" % (ds, c)] = np.array([x["dataset"] == ds and x["category"] == c for x in meta])
    return m


def contrast(sa: np.ndarray, sb: np.ndarray, meta: list, users: np.ndarray, same_prompt: np.ndarray) -> dict:
    d = sa - sb
    out = {}
    for name, mask in stratum_masks(meta).items():
        if mask.sum() == 0:
            continue
        ci = boot_ci(d[mask], users[mask])
        ci["mean_a"] = round(100 * float(sa[mask].mean()), 2)
        ci["mean_b"] = round(100 * float(sb[mask].mean()), 2)
        ci["prompt_identical"] = int(same_prompt[mask].sum())
        ci.update(sign_test(d[mask]))
        if ci["se"] is not None:
            ci["mde80"] = round(2.8 * ci["se"], 1)
        out[name] = ci
    return out


def harm_signals(con: dict) -> tuple:
    gated = {k: v for k, v in con.items() if v["n"] >= MIN_N_GATE and not k.startswith("group:O")}
    gated = {k: v for k, v in gated.items() if k == "overall" or k.startswith(("dataset:", "group:", "cat:"))}
    credible = {k: v["mean"] for k, v in gated.items() if v["hi"] is not None and v["hi"] < 0}
    point = {k: v["mean"] for k, v in gated.items() if k != "overall" and v["mean"] is not None and v["mean"] < POINT_HARM}
    return sorted(gated), credible, point


def flag_verdict(con: dict, stratum: str, bar: float) -> dict:
    g = con.get(stratum)
    gated, credible, point = harm_signals(con)
    if g is None or g["n"] == 0:
        return {"label": "NOT RUN", "stratum": stratum}
    met = g["mean"] >= bar and g["lo"] > 0
    directional = g["mean"] >= bar
    harm = bool(credible)          # only a credible harm (95% interval entirely below 0) changes the label
    if met and not harm:
        label = "WIN"
    elif met:
        label = "BAR MET BUT HARM CHECK FAILS"
    elif directional and not harm:
        label = "DIRECTIONAL (interval includes 0)"
    elif directional:
        label = "DIRECTIONAL BUT HARM SIGNAL"
    elif g["hi"] < 0:
        label = "HARM (stratum interval below 0)"
    elif credible:
        label = "NO EFFECT RESOLVED, CREDIBLE HARM ELSEWHERE"
    else:
        label = "NO EFFECT RESOLVED"
    return {"label": label, "stratum": stratum, "bar": bar, "bar_met": met, "n": g["n"], "mean": g["mean"],
            "lo": g["lo"], "hi": g["hi"], "gated_strata": gated, "credible_harm": credible, "point_estimate_watch_list_below_-5": point}


def a1_verdict(con: dict, stratum: str, margin: float = 5.0) -> dict:
    g = con.get(stratum)
    if g is None or g["n"] == 0:
        return {"label": "NOT RUN", "stratum": stratum}
    if g["lo"] > 0:
        label = "AHEAD OF A1"
    elif g["hi"] < 0:
        label = "BEHIND A1"
    elif g["lo"] > -margin:
        label = "NON-INFERIOR TO A1 (margin %g, no lead resolved)" % margin
    else:
        label = "UNRESOLVED"
    return {"label": label, "stratum": stratum, "n": g["n"], "mean": g["mean"], "lo": g["lo"], "hi": g["hi"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, default=ROOT / "var" / "dr1" / "work" / "answers")
    ap.add_argument("--sample", type=Path, default=ROOT / "runs" / "dr1" / "sample.json")
    ap.add_argument("--state", type=Path, default=ROOT / "var" / "dr1" / "work" / "state.json")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "dr1")
    a = ap.parse_args()
    sample = json.loads(a.sample.read_text())
    state = json.loads(a.state.read_text())
    done = {int(c) for c in state["chunks"]}
    qs = [q for q in sample["questions"] if q["chunk"] in done]
    arms_all = ["S0", "BOTH", "A1", "PACK", "CTRL", "DATES"]
    rows = {arm: {} for arm in arms_all}
    for ds in DS:
        for arm in arms_all:
            rows[arm].update(load(a.answers, ds, arm))
    meta = [q for q in qs if all(q["qa_id"] in rows[arm] for arm in PRIMARY)]
    missing = [q["qa_id"] for q in qs if q not in meta]
    out = {"seed": SEED, "bootstrap": B, "n_analysis": len(meta), "chunks_done": sorted(done),
           "missing_primary_rows": missing, "compute_seconds_state": state.get("model_seconds"),
           "composition": {"by_dataset": {ds: sum(1 for q in meta if q["dataset"] == ds) for ds in DS},
                           **{"group_" + g: sum(g in q["groups"] for q in meta) for g in ("T", "O", "R", "ABS")},
                           "users": len({q["user_id"] for q in meta})}}

    def err_kind(r):
        return (r.get("error") or "").split(":")[0]

    def subset(arm_a, arm_b):
        m = [q for q in meta if q["qa_id"] in rows[arm_a] and q["qa_id"] in rows[arm_b]]
        return m

    def arm_summary(arm, m):
        rr = [rows[arm][q["qa_id"]] for q in m]
        return {"n": len(m), "errors_scored_zero": sum(1 for r in rr if err_kind(r) in ("reader", "judge")),
                "judge_parse_scored_zero": sum(1 for r in rr if (r.get("error") or "").startswith("judge-parse")),
                "context_fallbacks": sum(1 for r in rr if r.get("context_fallback")),
                "prompt_tokens_o200k_mean": round(float(np.mean([r.get("prompt_tokens_o200k") or 0 for r in rr])), 1),
                "items_kept_mean": round(float(np.mean([r.get("n_kept") or 0 for r in rr])), 1),
                "evidence_in_context_mean": (round(float(np.mean([r["evidence_in_context"] for r in rr
                                                                   if r.get("evidence_in_context") is not None])), 4)
                                             if any(r.get("evidence_in_context") is not None for r in rr) else None)}

    out["arms"] = {arm: arm_summary(arm, [q for q in meta if q["qa_id"] in rows[arm]]) for arm in arms_all
                   if any(q["qa_id"] in rows[arm] for q in meta)}
    # one table of arm means by stratum on the analysis set (each arm on the questions it ran on)
    out["arm_means"] = {}
    for arm in out["arms"]:
        m = [q for q in meta if q["qa_id"] in rows[arm]]
        sc = np.array([rows[arm][q["qa_id"]]["score"] for q in m], float)
        out["arm_means"][arm] = {name: round(100 * float(sc[mask].mean()), 2) for name, mask in stratum_masks(m).items()
                                 if mask.sum()}
    contrasts = {}
    for name, (x, y) in {"BOTH_minus_S0": ("BOTH", "S0"), "S0_minus_A1": ("S0", "A1"), "BOTH_minus_A1": ("BOTH", "A1"),
                         "PACK_minus_S0": ("PACK", "S0"), "CTRL_minus_S0": ("CTRL", "S0"), "PACK_minus_CTRL": ("PACK", "CTRL"),
                         "DATES_minus_S0": ("DATES", "S0"), "BOTH_minus_PACK": ("BOTH", "PACK"),
                         "BOTH_minus_DATES": ("BOTH", "DATES")}.items():
        m = subset(x, y)
        if not m:
            continue
        users = np.array([q["user_id"] for q in m])
        sx = np.array([rows[x][q["qa_id"]]["score"] for q in m], float)
        sy = np.array([rows[y][q["qa_id"]]["score"] for q in m], float)
        same = np.array([rows[x][q["qa_id"]].get("prompt_sha256") == rows[y][q["qa_id"]].get("prompt_sha256") for q in m])
        con = contrast(sx, sy, m, users, same)
        entry = {"strata": con, "n_questions": len(m), "prompt_identical": int(same.sum())}
        # the effect among the questions whose prompt changed (identical prompts give identical answers by construction)
        ch = ~same
        if ch.any() and name in ("BOTH_minus_S0", "PACK_minus_S0", "DATES_minus_S0"):
            entry["among_changed_prompts"] = {**boot_ci((sx - sy)[ch], users[ch]), "share_of_questions": round(float(ch.mean()), 3)}
        # exploratory: the effect by what the arm did to the evidence inside the reader's prompt (labelled questions only)
        ex = np.array([rows[x][q["qa_id"]].get("evidence_in_context") for q in m], dtype=object)
        ey = np.array([rows[y][q["qa_id"]].get("evidence_in_context") for q in m], dtype=object)
        lab = np.array([a_ is not None and b_ is not None for a_, b_ in zip(ex, ey)])
        if lab.any():
            dv = np.array([(a_ - b_) if (a_ is not None and b_ is not None) else 0.0 for a_, b_ in zip(ex, ey)], float)
            entry["by_evidence_change"] = {
                "gained": {**boot_ci((sx - sy)[lab & (dv > 1e-9)], users[lab & (dv > 1e-9)])},
                "lost": {**boot_ci((sx - sy)[lab & (dv < -1e-9)], users[lab & (dv < -1e-9)])},
                "unchanged": {**boot_ci((sx - sy)[lab & (np.abs(dv) <= 1e-9)], users[lab & (np.abs(dv) <= 1e-9)])},
                "unlabelled_or_abstention": {**boot_ci((sx - sy)[~lab], users[~lab])}}
        contrasts[name] = entry
    # verdicts, as pre-registered
    v = {}
    if "BOTH_minus_S0" in contrasts:
        c = contrasts["BOTH_minus_S0"]["strata"]
        v["both_overall"] = flag_verdict(c, "overall", 3.0)
        v["dates_via_both_groupT"] = flag_verdict(c, "group:T", 8.0)
        v["pack_via_both_beam_1m"] = flag_verdict(c, "dataset:beam_1m", 3.0)
    if "DATES_minus_S0" in contrasts:
        v["dates_single_flag_groupT"] = flag_verdict(contrasts["DATES_minus_S0"]["strata"], "group:T", 8.0)
    if "PACK_minus_S0" in contrasts:
        v["pack_single_flag_beam_1m"] = flag_verdict(contrasts["PACK_minus_S0"]["strata"], "dataset:beam_1m", 3.0)
    if "BOTH_minus_S0" in contrasts:
        v["dates_locomo_temporal_via_both"] = flag_verdict(contrasts["BOTH_minus_S0"]["strata"], "cat:locomo_refined/temporal", 8.0)
    if "DATES_minus_S0" in contrasts:
        v["dates_locomo_temporal_single_flag"] = flag_verdict(contrasts["DATES_minus_S0"]["strata"], "cat:locomo_refined/temporal", 8.0)
    # recommendation rule (pre-registered, docs/DR1.md 1.7): the single-flag contrast decides when its arm covers enough questions
    def rec(label_d: dict) -> str:
        lab = label_d["label"]
        if lab == "WIN":
            return "ON"
        if lab.startswith("HARM") or "CREDIBLE HARM" in lab or "HARM SIGNAL" in lab or "HARM CHECK" in lab:
            return "OFF"
        return "HOLD"
    cover_t = contrasts.get("DATES_minus_S0", {}).get("strata", {}).get("group:T", {}).get("n", 0)
    cover_b = contrasts.get("PACK_minus_S0", {}).get("strata", {}).get("dataset:beam_1m", {}).get("n", 0)
    dsrc = "dates_single_flag_groupT" if cover_t >= 25 and "dates_single_flag_groupT" in v else "dates_via_both_groupT"
    psrc = "pack_single_flag_beam_1m" if cover_b >= 20 and "pack_single_flag_beam_1m" in v else "pack_via_both_beam_1m"
    if dsrc in v and psrc in v:
        out["recommendation"] = {"dates": {"source": dsrc, "label": v[dsrc]["label"], "recommendation": rec(v[dsrc])},
                                 "pack": {"source": psrc, "label": v[psrc]["label"], "recommendation": rec(v[psrc])}}
    if "S0_minus_A1" in contrasts:
        c = contrasts["S0_minus_A1"]["strata"]
        v["s0_vs_a1"] = {k: a1_verdict(c, k) for k in ["overall"] + ["dataset:" + d for d in DS] + ["group:T", "group:R", "group:ABS", "group:O"]
                         if k in c}
    out["contrasts"] = contrasts
    out["verdicts"] = v
    # sensitivity: drop every question with a reader or judge error in any primary arm
    ok = np.array([all(err_kind(rows[arm][q["qa_id"]]) not in ("reader", "judge") for arm in PRIMARY) for q in meta])
    if (~ok).any():
        users = np.array([q["user_id"] for q in meta])
        sc = {arm: np.array([rows[arm][q["qa_id"]]["score"] for q in meta], float) for arm in PRIMARY}
        out["sensitivity_without_error_questions"] = {
            "dropped": int((~ok).sum()),
            "BOTH_minus_S0": boot_ci((sc["BOTH"] - sc["S0"])[ok], users[ok]),
            "S0_minus_A1": boot_ci((sc["S0"] - sc["A1"])[ok], users[ok])}
    # compute per uncached call, by arm and dataset (the cost model)
    cost = {}
    for arm in arms_all:
        for q in meta:
            r = rows[arm].get(q["qa_id"])
            if r is None:
                continue
            k = "%s/%s" % (arm, q["dataset"])
            e = cost.setdefault(k, {"questions": 0, "reader_s": 0.0, "judge_s": 0.0, "reader_cached": 0})
            e["questions"] += 1
            rc = r.get("reader_call") or {}
            if rc.get("cached"):
                e["reader_cached"] += 1
            else:
                m = rc.get("meta") or {}
                e["reader_s"] += m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)
            for c in (r.get("judge") or {}).get("calls", []):
                if c and not c.get("cached"):
                    m = c.get("meta") or {}
                    e["judge_s"] += m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)
    out["compute_by_arm_dataset"] = {k: {"questions": e["questions"], "reader_cached": e["reader_cached"],
                                         "reader_s": round(e["reader_s"], 1), "judge_s": round(e["judge_s"], 1),
                                         "per_question_s": round((e["reader_s"] + e["judge_s"]) / e["questions"], 1)}
                                     for k, e in sorted(cost.items())}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "metrics.json").write_text(json.dumps(out, indent=1))
    print("analysis set: %d questions; wrote %s" % (len(meta), a.out / "metrics.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
