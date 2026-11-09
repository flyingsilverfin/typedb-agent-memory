#!/usr/bin/env python
"""EL1 analysis: paired differences with user-clustered bootstrap. Writes runs/el1/results.json (metrics only)."""
import json, sys, collections
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent
TARGET = {"event_ordering", "summarization", "multi_session_reasoning"}
rows = []
for ds in ("beam_100k", "beam_1m"):
    p = R / ("var/el1/rows_%s.jsonl" % ds)
    if p.exists():
        for l in open(p):
            x = json.loads(l); x["ds"] = ds; rows.append(x)
by = collections.defaultdict(dict)
for x in rows:
    by[(x["ds"], x["budget"], x["arm"])][x["qa_id"]] = x
def boot(d, users, n=10000, seed=0):
    ul = sorted(set(users)); idx = {u: i for i, u in enumerate(ul)}
    s = np.zeros(len(ul)); c = np.zeros(len(ul))
    for v, u in zip(d, users): s[idx[u]] += v; c[idx[u]] += 1
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(ul), size=(n, len(ul)))
    m = s[k].sum(1) / np.maximum(c[k].sum(1), 1)
    return float(100 * d.mean()), float(100 * np.quantile(m, .025)), float(100 * np.quantile(m, .975))
def diff(dss, B, a, b, grp, key="rec"):
    d, u = [], []
    for ds in dss:
        A, Bm = by.get((ds, B, a), {}), by.get((ds, B, b), {})
        for q, x in A.items():
            if q in Bm and ((x["category"] in TARGET) == (grp == "target")):
                d.append(x[key] - Bm[q][key]); u.append(x["user_id"])
    if not d: return None
    m, lo, hi = boot(np.array(d), u)
    return dict(n=len(d), diff=round(m, 2), lo=round(lo, 2), hi=round(hi, 2))
def mean(dss, B, a, grp, key="rec"):
    v = [x[key] for ds in dss for x in by.get((ds, B, a), {}).values() if (x["category"] in TARGET) == (grp == "target")]
    return round(100 * np.mean(v), 1) if v else None
out = {}
dsets = {"pooled": ["beam_100k", "beam_1m"], "beam_100k": ["beam_100k"], "beam_1m": ["beam_1m"]}
for name, dss in dsets.items():
    for B in (8192, 32768):
        for S in (2000, 4000):
            for grp in ("target", "other"):
                k = "%s|B%d|S%d|%s" % (name, B, S, grp)
                out[k] = {"T": mean(dss, B, "T", grp), "E": mean(dss, B, "E%d" % S, grp), "C": mean(dss, B, "C%d" % S, grp),
                          "Es": mean(dss, B, "Es%d" % S, grp), "Cs": mean(dss, B, "Cs%d" % S, grp),
                          "E-T": diff(dss, B, "E%d" % S, "T", grp), "C-T": diff(dss, B, "C%d" % S, "T", grp),
                          "E-C": diff(dss, B, "E%d" % S, "C%d" % S, grp), "Es-T": diff(dss, B, "Es%d" % S, "T", grp)}
# extras
ex = {}
for ds in ("beam_100k", "beam_1m"):
    for B in (8192, 32768):
        for arm in ("T", "E2000", "E4000", "C2000", "C4000"):
            xs = list(by.get((ds, B, arm), {}).values())
            if not xs: continue
            e = {"ev_user": sum(x["ev_user"] for x in xs), "ev_asst": sum(x["ev_asst"] for x in xs),
                 "in_user": sum(x["in_user"] for x in xs), "in_asst": sum(x["in_asst"] for x in xs)}
            if "n_lines" in xs[0]:
                el = sum(x["ev_lines"] for x in xs)
                e.update(mean_lines=round(float(np.mean([x["n_lines"] for x in xs])), 1), ev_lines=el,
                         trunc_share=round(sum(x["ev_lines_trunc"] for x in xs) / max(el, 1), 3),
                         keep_share=round(sum(x["ev_lines_keep"] for x in xs) / max(el, 1), 3),
                         ev_lines_not_in_T=sum(x["ev_not_in_T"] for x in xs),
                         q_no_match=sum(1 for x in xs if x["n_matched"] == 0))
            ex["%s|B%d|%s" % (ds, B, arm)] = e
out["extras"] = ex
(R / "runs/el1").mkdir(exist_ok=True)
(R / "runs/el1/results.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if k != "extras": print(k, v["T"], v["E"], v["C"], v["E-T"], v["C-T"], v["E-C"])
