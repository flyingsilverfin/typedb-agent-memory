"""CO1 analysis (docs/CO1.md): paired, user-clustered bootstrap of judged accuracy by arm. Metrics only.

    .venv/bin/python scripts/co1_analyse.py [--answers var/co1/work/answers] [--out runs/co1]

Analysis set: the questions of the whole primary chunks finished (every primary arm has a row), in the pre-registered
nested order. Score s_i is the Tier 1 score (binary CORRECT for LoCoMo and LongMemEval-S; BEAM rubric mean, event
ordering by final_score), x100. Differences are arm minus `today`, paired by question. The bootstrap resamples USERS
(a LoCoMo conversation, a LongMemEval haystack, a BEAM conversation) with replacement, 10,000 times, seed 20261107;
each replicate is the mean difference over all questions of the drawn users.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
B = 10_000
SEED = 20261107
PRIMARY = ("chrono", "session")          # contrasts against `today`
MIN_N_GATE = 8                            # a stratum is gated by the harm check from this many questions


def load(answers: Path, dataset: str, arm: str) -> dict[str, dict]:
    p = answers / ("%s_%s.jsonl" % (dataset, arm))
    rows = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["qa_id"]] = r          # the last row per question wins (a retry appends)
    return rows


def boot_ci(diffs: np.ndarray, users: np.ndarray, rng: np.random.Generator, n_boot: int = B) -> dict:
    """Mean of diffs with a user-clustered percentile interval (x100)."""
    if len(diffs) == 0:
        return {"n": 0, "n_users": 0, "mean": None, "lo": None, "hi": None, "se": None}
    uniq, inv = np.unique(users, return_inverse=True)
    s = np.bincount(inv, weights=diffs, minlength=len(uniq))
    c = np.bincount(inv, minlength=len(uniq)).astype(float)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(diffs)), "n_users": int(len(uniq)), "mean": round(100 * float(diffs.mean()), 2),
            "lo": round(100 * float(lo), 2), "hi": round(100 * float(hi), 2), "se": round(100 * float(means.std()), 2)}


def sign_test(d: np.ndarray) -> dict:
    """Exact two-sided sign test on the questions whose scores differ."""
    pos, neg = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    n = pos + neg
    if n == 0:
        return {"better": 0, "worse": 0, "same": int(len(d)), "p": None}
    k = min(pos, neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"better": pos, "worse": neg, "same": int(len(d) - n), "p": round(p, 4)}


def stratum_masks(meta: list[dict]) -> dict[str, np.ndarray]:
    m = {"overall": np.ones(len(meta), bool)}
    for ds in ("locomo_refined", "longmemeval_s", "beam_100k"):
        m["dataset:" + ds] = np.array([x["dataset"] == ds for x in meta])
    for g in ("temporal", "ordering", "recall"):
        m["group:" + g] = np.array([g in x["groups"] for x in meta])
    cats = sorted({(x["dataset"], x["category"]) for x in meta})
    for ds, c in cats:
        m["cat:%s/%s" % (ds, c)] = np.array([x["dataset"] == ds and x["category"] == c for x in meta])
    return m


def contrast(scores: dict[str, np.ndarray], a: str, b: str, meta: list[dict], users: np.ndarray, rng) -> dict:
    """arm a minus arm b, per stratum."""
    d = scores[a] - scores[b]
    out = {}
    for name, mask in stratum_masks(meta).items():
        if mask.sum() == 0:
            continue
        ci = boot_ci(d[mask], users[mask], np.random.default_rng(SEED))
        ci["mean_a"] = round(100 * float(scores[a][mask].mean()), 2)
        ci["mean_b"] = round(100 * float(scores[b][mask].mean()), 2)
        ci.update(sign_test(d[mask]))
        out[name] = ci
    return out


def verdict(con: dict) -> dict:
    """The pre-registered bars (docs/CO1.md section 4) applied to one contrast against `today`."""
    ov, tg = con["overall"], con.get("group:temporal")
    overall_bar = ov["mean"] is not None and ov["mean"] >= 3 and ov["lo"] > 0
    temporal_bar = tg is not None and tg["mean"] >= 8 and tg["lo"] > 0
    gated = {k: v for k, v in con.items() if v["n"] >= MIN_N_GATE and not k.startswith("group:ordering")}
    harmed = {k: v["mean"] for k, v in gated.items() if k != "overall" and v["mean"] < -2}
    credible = {k: v["mean"] for k, v in gated.items() if k != "overall" and v["hi"] < 0}
    directional = (ov["mean"] is not None and ov["mean"] >= 3) or (tg is not None and tg["mean"] >= 8)
    if (overall_bar or temporal_bar) and not harmed:
        label = "WIN"
    elif overall_bar or temporal_bar:
        label = "BAR MET BUT HARM CHECK FAILS"
    elif directional:
        label = "DIRECTIONAL (interval includes 0)"
    elif ov["mean"] is not None and ov["hi"] < 0:
        label = "HARM (overall interval below 0)"
    else:
        label = "NO EFFECT RESOLVED"
    return {"label": label, "overall_bar": overall_bar, "temporal_bar": temporal_bar,
            "gated_strata": sorted(gated), "strata_below_minus_2": harmed, "strata_credibly_below_0": credible}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, default=ROOT / "var" / "co1" / "work" / "answers")
    ap.add_argument("--sample", type=Path, default=ROOT / "runs" / "co1" / "sample.json")
    ap.add_argument("--state", type=Path, default=ROOT / "var" / "co1" / "work" / "state.json")
    ap.add_argument("--items-meta", type=Path, default=ROOT / "runs" / "co1" / "items_meta.json")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "co1")
    ap.add_argument("--arms", default="today,chrono,session")
    ap.add_argument("--secondary", default="mm")
    a = ap.parse_args()
    sample = json.loads(a.sample.read_text())
    state = json.loads(a.state.read_text()) if a.state.exists() else {"chunks": {}, "sec": {}, "model_seconds": None}
    arms = a.arms.split(",")
    done = {int(c) for c in state["chunks"]}
    qs = [q for q in sample["questions"] if q["chunk"] in done]
    rows = {arm: {} for arm in arms + [a.secondary]}
    for ds in ("locomo_refined", "longmemeval_s", "beam_100k"):
        for arm in rows:
            rows[arm].update(load(a.answers, ds, arm))
    meta = [q for q in qs if all(q["qa_id"] in rows[arm] for arm in arms)]
    missing = [q["qa_id"] for q in qs if q not in meta]
    users = np.array([q["user_id"] for q in meta])
    scores = {arm: np.array([rows[arm][q["qa_id"]]["score"] for q in meta], float) for arm in arms}
    errs = {arm: sum(1 for q in meta if (rows[arm][q["qa_id"]].get("error") or "").split(":")[0] in ("reader", "judge"))
            for arm in arms}
    perr = {arm: sum(1 for q in meta if (rows[arm][q["qa_id"]].get("error") or "").startswith("judge-parse")) for arm in arms}
    same_prompt = {arm: sum(1 for q in meta if rows[arm][q["qa_id"]].get("prompt_sha256") == rows["today"][q["qa_id"]].get("prompt_sha256"))
                   for arm in arms}
    out = {"seed": SEED, "bootstrap": B, "n_analysis": len(meta), "chunks_done": sorted(done),
           "missing_rows": missing, "model_seconds": state.get("model_seconds"),
           "errors_scored_zero": errs, "judge_parse_scored_zero": perr,
           "questions_with_prompt_identical_to_today": same_prompt,
           "composition": {"by_dataset": {ds: sum(1 for q in meta if q["dataset"] == ds)
                                          for ds in ("locomo_refined", "longmemeval_s", "beam_100k")},
                           "temporal_group": sum("temporal" in q["groups"] for q in meta),
                           "event_ordering": sum("ordering" in q["groups"] for q in meta),
                           "recall_group": sum("recall" in q["groups"] for q in meta),
                           "users": len(set(users.tolist()))}}
    out["arm_means"] = {arm: {name: round(100 * float(scores[arm][m].mean()), 2) for name, m in stratum_masks(meta).items()
                              if m.sum()} for arm in arms}
    out["contrasts"] = {}
    for arm in PRIMARY:
        if arm in scores:
            c = contrast(scores, arm, "today", meta, users, None)
            out["contrasts"][arm + "_minus_today"] = {"strata": c, "verdict": verdict(c)}
    if "session" in scores and "chrono" in scores:
        out["contrasts"]["session_minus_chrono"] = {"strata": contrast(scores, "session", "chrono", meta, users, None)}
    # sensitivity: drop every question with a reader/judge error in any arm
    ok = np.array([all(not (rows[arm][q["qa_id"]].get("error") or "").split(":")[0] in ("reader", "judge") for arm in arms) for q in meta])
    if (~ok).any():
        out["sensitivity_without_error_questions"] = {
            arm + "_minus_today": boot_ci((scores[arm] - scores["today"])[ok], users[ok], np.random.default_rng(SEED))
            for arm in PRIMARY if arm in scores}
    # planning numbers: what this n resolves
    d = {arm: float(np.mean(np.abs(scores[arm] - scores["today"]) > 1e-9)) for arm in PRIMARY if arm in scores}
    out["discordance_vs_today"] = {k: round(v, 3) for k, v in d.items()}
    plan = {}
    for arm, dv in d.items():
        ci = out["contrasts"][arm + "_minus_today"]["strata"]["overall"]
        se = ci["se"]
        plan[arm] = {"observed_se_points": se, "ci_half_width_points": round(1.96 * se, 2) if se else None,
                     "min_detectable_effect_80pct_power": round(2.8 * se, 2) if se else None,
                     "n_questions_for_plus3_at_this_discordance": int(math.ceil(7.84 * dv / 0.03 ** 2)) if dv else None,
                     "n_questions_for_plus8_at_this_discordance": int(math.ceil(7.84 * dv / 0.08 ** 2)) if dv else None}
    out["resolution"] = plan
    # secondary arm (exploratory): LoCoMo and LongMemEval questions with a row in every one of: chrono, today, mm
    sec = a.secondary
    smeta = [q for q in meta if q["qa_id"] in rows[sec]]
    if smeta:
        su = np.array([q["user_id"] for q in smeta])
        sc = {arm: np.array([rows[arm][q["qa_id"]]["score"] for q in smeta], float) for arm in ["today", "chrono", sec]}
        out["secondary_mm"] = {"n": len(smeta),
                               "tokens_note": "mm prompts carry a long date on every line",
                               "arm_means": {arm: round(100 * float(sc[arm].mean()), 2) for arm in sc},
                               "mm_minus_chrono": {**boot_ci(sc[sec] - sc["chrono"], su, np.random.default_rng(SEED)), **sign_test(sc[sec] - sc["chrono"])},
                               "mm_minus_today": {**boot_ci(sc[sec] - sc["today"], su, np.random.default_rng(SEED)), **sign_test(sc[sec] - sc["today"])},
                               "chrono_minus_today_same_questions": {**boot_ci(sc["chrono"] - sc["today"], su, np.random.default_rng(SEED)), **sign_test(sc["chrono"] - sc["today"])}}
    # prompt sizes per arm (o200k tokens of the whole prompt) and reader token counts
    out["prompt_tokens_o200k_mean"] = {arm: round(float(np.mean([rows[arm][q["qa_id"]]["prompt_tokens_o200k"] for q in meta])), 1) for arm in arms}
    out["context_fallbacks"] = {arm: sum(1 for q in meta if rows[arm][q["qa_id"]].get("context_fallback")) for arm in arms}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_analysis", "arm_means") if k in out}, indent=1)[:3000])
    for k, v in out["contrasts"].items():
        if "verdict" in v:
            print(k, v["strata"]["overall"], v["verdict"]["label"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
