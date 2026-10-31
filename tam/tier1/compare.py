"""Paired comparison of two Tier 1 runs (arm X vs arm Y, same questions, same budget).

* Paired bootstrap: resample questions with replacement, recompute mean(s_X - s_Y); the 2.5th and 97.5th
  percentiles are the 95% CI. Pairing removes the between-question variance that dominates these datasets.
* McNemar (binary datasets only): b = X right & Y wrong, c = X wrong & Y right; exact two-sided binomial p
  (min(1, 2 * P[Bin(b+c, 1/2) <= min(b, c)])), plus the continuity-corrected chi-square p for reference.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from tam.tier1.reader import DATASET_KIND


def load_run(path: str | Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["qa_id"]] = r  # last row wins (resumed runs append)
    return rows


def bootstrap_ci(diff: np.ndarray, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    if len(diff) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    chunk = max(1, 2_000_000 // max(len(diff), 1))
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, len(diff), size=(e - s, len(diff)))
        means[s:e] = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def mcnemar(b: int, c: int) -> dict:
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_exact": 1.0, "p_chi2_cc": 1.0}
    k = min(b, c)
    tail = Fraction(sum(math.comb(n, i) for i in range(k + 1)), 2 ** n)
    p_exact = float(min(Fraction(1), 2 * tail))
    chi2 = max(0, abs(b - c) - 1) ** 2 / n
    p_chi2 = math.erfc(math.sqrt(chi2 / 2))  # survival function of chi-square with 1 dof
    return {"b": b, "c": c, "p_exact": p_exact, "p_chi2_cc": p_chi2}


def compare(path_x: str | Path, path_y: str | Path, n_boot: int = 10_000, seed: int = 0) -> dict:
    x, y = load_run(path_x), load_run(path_y)
    common = sorted(set(x) & set(y))
    warnings = []
    if len(common) < max(len(x), len(y)):
        warnings.append(f"only {len(common)} common questions (X has {len(x)}, Y has {len(y)})")
    for field in ("dataset", "budget"):
        vx = {r.get(field) for r in x.values()}
        vy = {r.get(field) for r in y.values()}
        if vx != vy:
            warnings.append(f"{field} differs: X {sorted(map(str, vx))} vs Y {sorted(map(str, vy))}")
    sx = np.array([x[k]["score"] for k in common], dtype=float)
    sy = np.array([y[k]["score"] for k in common], dtype=float)
    diff = sx - sy
    lo, hi = bootstrap_ci(diff, n_boot, seed)
    out = {"x": str(path_x), "y": str(path_y), "n": len(common),
           "arm_x": next(iter({r.get("arm") for r in x.values()}), None),
           "arm_y": next(iter({r.get("arm") for r in y.values()}), None),
           "mean_x": float(sx.mean()) if len(common) else None, "mean_y": float(sy.mean()) if len(common) else None,
           "diff": float(diff.mean()) if len(common) else None, "ci95": [lo, hi], "n_boot": n_boot,
           "ci_excludes_zero": bool(len(common) and (lo > 0 or hi < 0)),
           "errors_x": sum(1 for k in common if x[k].get("error")),
           "errors_y": sum(1 for k in common if y[k].get("error")), "warnings": warnings}
    datasets = {r.get("dataset") for r in x.values()} | {r.get("dataset") for r in y.values()}
    binary = len(common) > 0 and all(DATASET_KIND.get(d) == "binary" for d in datasets)
    if binary:
        b = int(np.sum((sx == 1) & (sy == 0)))
        c = int(np.sum((sx == 0) & (sy == 1)))
        out["mcnemar"] = mcnemar(b, c)
    by_cat = defaultdict(list)
    for i, k in enumerate(common):
        by_cat[str(x[k].get("category"))].append(i)
    out["by_category"] = {cat: {"n": len(ix), "diff": float(diff[ix].mean()),
                                "ci95": list(bootstrap_ci(diff[ix], min(n_boot, 5_000), seed))}
                          for cat, ix in sorted(by_cat.items())}
    return out


def format_report(r: dict) -> str:
    if not r["n"]:
        return "no common questions\n" + "\n".join("WARNING: " + w for w in r["warnings"])
    lines = [f"X = {r['arm_x']} ({r['x']})", f"Y = {r['arm_y']} ({r['y']})",
             f"n = {r['n']}  mean X = {r['mean_x']:.4f}  mean Y = {r['mean_y']:.4f}",
             (f"diff X-Y = {r['diff']:+.4f}  95% paired bootstrap CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
              f"{'  (excludes 0)' if r['ci_excludes_zero'] else ''}")]
    if "mcnemar" in r:
        m = r["mcnemar"]
        lines.append(f"McNemar: X-only right {m['b']}, Y-only right {m['c']}, exact p = {m['p_exact']:.4g} "
                     f"(chi2 cc p = {m['p_chi2_cc']:.4g})")
    for cat, d in r["by_category"].items():
        lines.append(f"  {cat:28s} n={d['n']:4d} diff={d['diff']:+.4f} CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
    for w in r["warnings"]:
        lines.append("WARNING: " + w)
    return "\n".join(lines)
