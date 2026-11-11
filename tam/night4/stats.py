"""Paired differences with unchanged-prompt questions counted as exact zeros (same prompt, cached answer), user-clustered bootstrap."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tam.night3.common import boot_ci, load_rows


def diffs(var: Path, runs: Path, arm: str, base: str, qids: list, user: dict):
    """-> (ids_used, diff array, n_changed_used, n_changed_unfinished). qids: the analysed questions."""
    ch = json.loads((runs / "changed.json").read_text())
    changed, unchanged = set(ch["changed"]), set(ch["unchanged"])
    a, b = load_rows(var / "answers" / f"{arm}.jsonl"), load_rows(var / "answers" / f"{base}.jsonl")
    ids, d, nc, nu = [], [], 0, 0
    for q in qids:
        if q in unchanged:
            ids.append(q); d.append(0.0)
        elif q in changed:
            if q in a and q in b:
                ids.append(q); d.append(a[q]["score"] - b[q]["score"]); nc += 1
            else:
                nu += 1
    return ids, np.array(d), nc, nu


def ci(var, runs, arm, base, qids, user):
    ids, d, nc, nu = diffs(var, runs, arm, base, qids, user)
    r = boot_ci(d, np.array([user[i] for i in ids]))
    r.update(n_changed_run=nc, n_changed_unfinished=nu)
    return r


def label(prim: dict, ctrl: dict, bar_prim: float, bar_ctrl: float = -3.0):
    """Harm clause first. prim/ctrl: boot_ci dicts."""
    if prim["n"] == 0:
        return "NO DATA"
    if prim["hi"] < 0 or (ctrl["n"] and ctrl["mean"] < bar_ctrl and ctrl["hi"] < 0):
        return "HARM"
    ctrl_bad = ctrl["n"] and ctrl["mean"] < bar_ctrl
    if prim["mean"] >= bar_prim and prim["lo"] > 0 and not ctrl_bad:
        return "WIN"
    if prim["mean"] >= bar_prim or ctrl_bad and prim["mean"] > 0:
        return "DIRECTIONAL"
    if prim["lo"] > 0:
        return "DIRECTIONAL"
    return "NO EFFECT"
