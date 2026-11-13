"""DR2 analysis (pre-registered in docs/DR2.md; runs/dr2/prereg.json).  .venv/bin/python scripts/dr2_analyse.py [--check] -> runs/dr2/metrics.json (metrics only, no dataset text)
Paired arm differences x100 by question; user-clustered percentile bootstrap (10,000 resamples, seed 20261112); MDE = 2.8 x bootstrap SE (80% power, two-sided 5%).
Main set = the finished prefix of the sample order (every question before the first one an arm lacks). Big set = the same rule on the 30,000 subset
(questions whose two prompts are identical count as exact 0 inside the prefix)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3.common import load_rows
VAR, RUNS = ROOT / "var/dr2", ROOT / "runs/dr2"
SEED, NBOOT = 20261112, 10000
sample = json.load(open(RUNS / "sample.json"))["questions"]
meta = {s["qa_id"]: s for s in sample}
NORM = {"temporal": "temporal_reasoning", "temporal-reasoning": "temporal_reasoning", "knowledge-update": "knowledge_update", "single-session-user": "single_session",
        "single-session-assistant": "single_session", "single-session-preference": "preference", "preference_following": "preference", "single-hop": "single_hop_or_extraction",
        "information_extraction": "single_hop_or_extraction", "multi-hop": "multi_session", "multi_session_reasoning": "multi_session", "multi-session": "multi_session", "open-domain": "open_domain"}
cat_of = lambda q: NORM.get(meta[q]["category"], meta[q]["category"])  # noqa: E731


def boot(d, users):
    d, users = np.asarray(d, float), np.asarray(users)
    if len(d) == 0: return {"n": 0, "n_users": 0, "mean": None, "lo": None, "hi": None, "se": None, "mde": None, "up": 0, "down": 0}
    rng = np.random.default_rng(SEED)
    uniq, inv = np.unique(users, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(uniq)); c = np.bincount(inv, minlength=len(uniq)).astype(float)
    idx = rng.integers(0, len(uniq), size=(NBOOT, len(uniq)))
    m = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(m, [2.5, 97.5]); se = float(m.std())
    return {"n": int(len(d)), "n_users": int(len(uniq)), "mean": round(100 * float(d.mean()), 2), "lo": round(100 * float(lo), 2), "hi": round(100 * float(hi), 2),
            "se": round(100 * se, 2), "mde": round(100 * 2.8 * se, 2), "up": int((d > 0).sum()), "down": int((d < 0).sum())}


def prefix(order, arms, rows, must):
    stop = len(order)
    for i, q in enumerate(order):
        if q in must and not all(q in rows[a] for a in arms): stop = i; break
    return order[:stop]


def strata(ids):
    S = {"overall": list(ids)}
    for ds in ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"):
        S["ds:" + ds] = [q for q in ids if meta[q]["dataset"] == ds]
        for c in sorted({meta[q]["category"] for q in S["ds:" + ds]}):
            S["cell:%s:%s" % (ds, c)] = [q for q in S["ds:" + ds] if meta[q]["category"] == c]
    for c in sorted({cat_of(q) for q in ids}):
        S["cat:" + c] = [q for q in ids if cat_of(q) == c]
    return S


def contrast(rows, ids, a, b):
    return boot([rows[a][q]["score"] - rows[b][q]["score"] if (q in rows[a] and q in rows[b]) else 0.0 for q in ids], [meta[q]["user_id"] for q in ids])


def labels(res):
    bo, ba = res["BEST-OLD"]["overall"], res["BEST-A1"]["overall"]
    l1 = "GAIN" if (bo["mean"] is not None and bo["mean"] >= 3 and bo["lo"] > 0) else "NO RESOLVED GAIN"
    l2 = "AHEAD" if ba["lo"] > 0 else ("BEHIND" if ba["hi"] < 0 else "UNRESOLVED")
    harm = [k for k, v in res["BEST-OLD"].items() if k != "overall" and v["n"] >= 15 and v["hi"] is not None and v["hi"] < 0]
    return {"BEST-OLD": l1, "BEST-A1": l2, "harm_watch_n>=15": harm or "none"}


out = {}
ch = RUNS / "changed_main.json"
if ch.exists():
    arms = ["OLD", "DATES", "BEST", "A1"]
    rows = {a: load_rows(VAR / "main/answers" / f"{a}.jsonl") for a in arms}
    order = json.load(open(ch))["order"]
    ids = prefix(order, arms, rows, set(order))
    S = strata(ids)
    cons = [("BEST", "OLD"), ("DATES", "OLD"), ("BEST", "DATES"), ("BEST", "A1"), ("DATES", "A1"), ("OLD", "A1")]
    res = {"%s-%s" % (a, b): {k: contrast(rows, v, a, b) for k, v in S.items() if v} for a, b in cons}
    errs = {a: sum(1 for q in ids if rows[a][q].get("error") and not rows[a][q]["error"].startswith("judge-parse")) for a in arms}
    perr = {a: sum(1 for q in ids if (rows[a][q].get("error") or "").startswith("judge-parse")) for a in arms}
    bad = {q for q in ids if any(rows[a][q].get("error") for a in arms)}
    sens = {c: boot([rows[c.split("-")[0]][q]["score"] - rows[c.split("-")[1]][q]["score"] for q in ids if q not in bad], [meta[q]["user_id"] for q in ids if q not in bad]) for c in ("BEST-OLD", "BEST-A1", "DATES-OLD", "BEST-DATES")}
    same = {"%s==%s" % (a, b): sum(1 for q in ids if rows[a][q].get("answer") == rows[b][q].get("answer")) for a, b in (("DATES", "OLD"), ("BEST", "DATES"), ("BEST", "OLD"))}
    out["main"] = {"n_prefix": len(ids), "n_order": len(order), "n": {k: len(v) for k, v in S.items()}, "contrasts": res, "labels": labels(res),
                   "arm_means": {a: {k: round(100 * float(np.mean([rows[a][q]["score"] for q in v])), 1) for k, v in S.items() if v and (k == "overall" or k.startswith("ds:"))} for a in arms},
                   "reader_errors": errs, "judge_parse_failures": perr, "sensitivity_dropping_error_rows": {"n_dropped": len(bad), **sens}, "answers_identical_to_other_arm": same}
cb = RUNS / "changed_big.json"
if cb.exists():
    arms = ["DATES_BIG", "BEST_BIG"]
    rows = {a: load_rows(VAR / "big/answers" / f"{a}.jsonl") for a in arms}
    j = json.load(open(cb)); order, chs = j["order"], set(j["changed"])
    ids = prefix(order, arms, rows, chs)
    S = {"all": ids}
    for ds in ("longmemeval_s", "beam_100k", "beam_1m"): S["ds:" + ds] = [q for q in ids if meta[q]["dataset"] == ds]
    res = {"BEST_BIG-DATES_BIG": {k: boot([(rows["BEST_BIG"][q]["score"] - rows["DATES_BIG"][q]["score"]) if q in chs else 0.0 for q in v], [meta[q]["user_id"] for q in v]) for k, v in S.items() if v}}
    out["big"] = {"n_prefix": len(ids), "n_order": len(order), "n_changed_run": sum(1 for q in ids if q in chs), "contrasts": res,
                  "arm_means_changed_prompt_questions": {a: round(100 * float(np.mean([rows[a][q]["score"] for q in ids if q in chs])), 1) for a in arms} if any(q in chs for q in ids) else {}}
comp = {}
for tag in ("main", "big"):
    p = RUNS / tag / "compute.json"
    if p.exists(): comp[tag] = json.loads(p.read_text())
out["compute"] = comp
if "--check" in sys.argv:
    old = json.loads((RUNS / "metrics.json").read_text())
    new = json.loads(json.dumps(out))
    print("CHECK", "OK" if all(old.get(k) == new.get(k) for k in ("main", "big")) else "MISMATCH")
else:
    (RUNS / "metrics.json").write_text(json.dumps(out, indent=1))
    for tag in ("main", "big"):
        if tag not in out: continue
        o = out[tag]; print(tag, o["n_prefix"], o.get("labels", ""))
        for k, v in o["contrasts"].items():
            for s in ("overall", "all", "ds:locomo_refined", "ds:longmemeval_s", "ds:beam_100k", "ds:beam_1m"):
                if s in v: print(" ", k, s, {x: v[s][x] for x in ("n", "mean", "lo", "hi", "mde", "up", "down")})
