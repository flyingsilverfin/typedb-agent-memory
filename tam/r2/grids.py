"""The registered grids of R2 (docs/R2.md). Grid order is the tie-break order of the cross-fit.

Every configuration is a spec dict: {"arm", "label", ...}. Spec fields:

  pool   dense candidates (top n by cosine)
  pack   True: the tail pack tops the last item up to the budget
  wb     BM25 weight in the hybrid fusion (0: no BM25), scope "all" | "user"
  tau, rmax   R1's segment unit (A2-confirm)
  km, we      E1 memory keys (diagnostic)
  desc   True: descriptive configuration, never part of a cross-fit grid
"""
from __future__ import annotations

import itertools

from tam.r1.grids import A2_RMAX, A2_TAUS

POOLS = (100, 200, 300, 500)
POOLS_DESC = (400, 1000)
H_WB = (0.25, 0.5, 1.0)
H_SCOPES = ("all", "user")
PH_POOLS = (200, 300, 500)
E1_KM = (10, 20)
E1_WE = (0.5, 1.0)
BM25_DEPTH = 500          # BM25 hits kept per question (the largest pool)
DATASETS = ("beam_100k", "beam_1m", "locomo_refined", "longmemeval_s")

FAMILIES = {"p": "P", "k": "P-pack"}      # assembler family of a P+H configuration: as-is or tail pack


def h_label(wb: float, scope: str) -> str:
    return "h_%s%g" % (scope[0], wb)


def p_spec(n: int, pack: bool, desc: bool = False) -> dict:
    s = {"arm": "pk" if pack else "p", "pool": n, "pack": pack, "label": "%s%d" % ("pk" if pack else "p", n)}
    if desc:
        s["desc"] = True
    return s


def h_spec(wb: float, scope: str, pool: int = 200, pack: bool = False, family: str = "") -> dict:
    lab = h_label(wb, scope)
    if family:
        lab = "ph%s_n%d_%s" % (family, pool, lab)
    return {"arm": "ph" if family else "h", "pool": pool, "pack": pack, "wb": wb, "scope": scope, "label": lab}


def configs(arm: str, family: str = "p") -> list[dict]:
    """The configurations of an arm family in grid order."""
    if arm == "t0":
        return [{"arm": "t0", "pool": 200, "pack": False, "label": "t0"}]
    if arm == "t0w1":     # R1's baseline: w 1.0 at both budgets (reproduction gate G1)
        return [{"arm": "t0w1", "pool": 200, "pack": False, "label": "t0w1"}]
    if arm == "p":        # p200 is T0 itself: its rows are t0's (see ALIAS)
        return [p_spec(n, False) for n in POOLS if n != 200]
    if arm == "pk":
        return [p_spec(n, True) for n in POOLS]
    if arm == "desc":
        return [p_spec(n, False, True) for n in POOLS_DESC] + [p_spec(n, True, True) for n in POOLS_DESC]
    if arm == "h":
        return [h_spec(wb, sc) for sc in H_SCOPES for wb in H_WB]
    if arm == "ph":
        return [h_spec(wb, sc, n, family == "k", family) for n in PH_POOLS for sc in H_SCOPES for wb in H_WB]
    if arm == "e1":
        return [{"arm": "e1", "pool": 200, "pack": False, "km": km, "we": we, "label": "e1_km%d_we%g" % (km, we)}
                for km, we in itertools.product(E1_KM, E1_WE)]
    raise ValueError(arm)


# grid label lists per verdict-bearing arm, in grid order (labels in ALIAS map to another label's rows)
ALIAS = {"p200": "t0"}


def grid_labels(arm: str, family: str = "p") -> list[str]:
    if arm == "P":
        return [("p%d" % n) for n in POOLS]
    if arm == "P-pack":
        return [("pk%d" % n) for n in POOLS]
    if arm == "H":
        return [c["label"] for c in configs("h")]
    if arm == "P+H":
        return [c["label"] for c in configs("ph", family)]
    raise ValueError(arm)


def spec_of(label: str) -> dict:
    """The spec behind a stage 1 or 2 label (either family for P+H); t0 for p200."""
    label = ALIAS.get(label, label)
    for arm, fam in (("t0", "p"), ("t0w1", "p"), ("p", "p"), ("pk", "p"), ("desc", "p"), ("h", "p"), ("ph", "p"),
                     ("ph", "k")):
        for c in configs(arm, fam):
            if c["label"] == label:
                return c
    raise KeyError(label)


def a2_labels(fold: int) -> list[str]:
    return ["a2c_f%d_tau%g_r%d" % (fold, t, r) for t, r in itertools.product(A2_TAUS, A2_RMAX)]


def a2_specs(fold: int, pipeline: dict) -> list[dict]:
    out = []
    for t, r in itertools.product(A2_TAUS, A2_RMAX):
        s = dict(pipeline)
        s.update({"arm": "a2c", "tau": t, "rmax": r, "fold": fold, "pipeline": pipeline["label"],
                  "label": "a2c_f%d_tau%g_r%d" % (fold, t, r)})
        out.append(s)
    return out
