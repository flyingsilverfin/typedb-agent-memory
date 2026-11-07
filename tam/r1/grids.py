"""The registered grids of R1 (docs/R1.md). Grid order is the tie-break order of the cross-fit."""
from __future__ import annotations

import itertools

A1_LAMBDAS = (0.25, 0.5, 1.0, 2.0)
A2_TAUS = (0.10, 0.20, 0.30, 0.50, 0.80, 1.20)
A2_RMAX = (1, 3)
A3_SIZES = (8, 16, 32)
A3_NTOP = (1, 2, 3)
A3_W = (0.5, 1.0)
CS_LAMBDAS = (0.25, 0.5, 1.0, 2.0)

CE_ARMS = ("c", "c0", "cs")


def is_ce(arm: str) -> bool:
    return arm in CE_ARMS or arm.startswith("combo:")


def configs(arm: str) -> list[dict]:
    if arm == "base":
        return [{"arm": "base", "label": "fitw0"}]
    if arm == "ut":
        return [{"arm": "ut", "label": "fitw0+userturn"}]
    if arm == "a1":
        return [{"arm": "a1", "lam": l, "label": "a1_lam%g" % l} for l in A1_LAMBDAS]
    if arm == "a2":
        return [{"arm": "a2", "tau": t, "rmax": r, "label": "a2_tau%g_r%d" % (t, r)}
                for t, r in itertools.product(A2_TAUS, A2_RMAX)]
    if arm == "a3":
        return [{"arm": "a3", "size": s, "ntop": n, "w": w, "label": "a3_s%d_n%d_w%g" % (s, n, w)}
                for s, n, w in itertools.product(A3_SIZES, A3_NTOP, A3_W)]
    if arm == "c":
        return [{"arm": "c", "label": "c"}]
    if arm == "c0":
        return [{"arm": "c0", "label": "c_noprior"}]
    if arm == "cs":
        return [{"arm": "cs", "lam": l, "label": "cs_lam%g" % l} for l in CS_LAMBDAS]
    if arm.startswith("combo:"):
        return [{"arm": "combo", "inner": c, "label": "c+" + c["label"]} for c in configs(arm.split(":", 1)[1])]
    raise ValueError(arm)


def labels(arm: str) -> list[str]:
    return [c["label"] for c in configs(arm)]
