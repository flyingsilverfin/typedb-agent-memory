"""Cross-fitting and the registered selection steps of R2 (docs/R2.md), shared by the runner and the report.

Rows are read from runs/r2/rows/<dataset>/<label>.json (metrics only, written by scripts/r2_run.py). `p200` is `t0`.
Folds are the parity of the user's trailing number (as R1). For a report fold and budget the configuration with the best
mean recall on the OTHER fold's questions is chosen (ties: first in grid order) and its rows are used for this fold.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Optional

from tam.r2 import grids
from tam.r2.ctx import R2_RUNS, fold_of

ROWS = R2_RUNS / "rows"
PRIMARY = {"dataset": "beam_1m", "budget": 32_768}


def load(ds: str, rows_dir: Path = ROWS):
    """(meta by qa_id, {label: {qa_id: {row key: value}}}). p200 is t0."""
    d = Path(rows_dir) / ds
    meta = json.loads((d / "_meta.json").read_text())
    keys = meta["row_keys"]
    rows = {}
    for p in sorted(d.glob("*.json")):
        if p.name == "_meta.json":
            continue
        j = json.loads(p.read_text())
        rows[j["label"]] = {qa: dict(zip(keys, v)) for qa, v in j["rows"].items()}
    for alias, target in grids.ALIAS.items():
        if target in rows:
            rows[alias] = rows[target]
    return meta["questions"], rows


def crossfit(labels: list, rows: dict, meta: dict, qids: list, B: int):
    """-> (rows by qa_id for every question, {fold: {"label", "fit_mean", "n_fit", "n_report"}})."""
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


def available(labels: list, rows: dict, qids: list) -> list:
    return [l for l in labels if l in rows and all(q in rows[l] for q in qids)]


def gain(labels: list, rows: dict, meta: dict, qids: list, B: int = PRIMARY["budget"]) -> tuple[float, dict]:
    """Cross-fitted mean recall at budget B minus t0's, in points, and the fold choices."""
    sel, chosen = crossfit(labels, rows, meta, qids, B)
    key = "budget%d" % B
    d = statistics.fmean(sel[q][key] - rows["t0"][q][key] for q in qids)
    return round(100 * d, 4), chosen


def family_gains(root: Path = ROWS) -> tuple[float, float]:
    """(P, P-pack) cross-fitted 32k gain on BEAM 1M, in points."""
    meta, rows = load(PRIMARY["dataset"], root)
    qids = sorted(meta)
    gp, _ = gain(grids.grid_labels("P"), rows, meta, qids)
    gk, _ = gain(grids.grid_labels("P-pack"), rows, meta, qids)
    return gp, gk


def family(root: Path = ROWS) -> str:
    """The assembler family of the P+H grid: 'k' (P-pack) when its cross-fitted 32k gain on BEAM 1M is larger than P's,
    else 'p' (ties: P)."""
    gp, gk = family_gains(root)
    return "k" if gk > gp + 1e-9 else "p"


def arm_gains(fam: str, root: Path = ROWS) -> dict:
    """Cross-fitted 32k gain on BEAM 1M of P, P-pack, H and P+H, and each arm's fold choices."""
    meta, rows = load(PRIMARY["dataset"], root)
    qids = sorted(meta)
    out = {}
    for arm in ("P", "P-pack", "H", "P+H"):
        labs = grids.grid_labels(arm, fam)
        if not all(l in rows for l in labs):
            continue
        g, ch = gain(labs, rows, meta, qids)
        out[arm] = {"gain": g, "chosen": ch}
    return out


def best_arm(fam: str, root: Path = ROWS) -> Optional[str]:
    """The arm with the largest cross-fitted 32k gain on BEAM 1M, or None when none is above 0 (A2-confirm then sits on
    T0)."""
    g = arm_gains(fam, root)
    if not g:
        return None
    arm = max(g, key=lambda a: g[a]["gain"])      # ties: first in P, P-pack, H, P+H order
    return arm if g[arm]["gain"] > 0 else None


def pipeline(arm: Optional[str], fam: str, ds: str, fold: int, root: Path = ROWS) -> dict:
    """The spec of the upstream pipeline for report fold `fold` of dataset `ds`: what `arm` chose for that fold at 32k
    on that dataset (T0 when arm is None)."""
    if arm is None:
        return grids.spec_of("t0")
    meta, rows = load(ds, root)
    qids = sorted(meta)
    _, chosen = crossfit(grids.grid_labels(arm, fam), rows, meta, qids, PRIMARY["budget"])
    return grids.spec_of(chosen[fold]["label"])
