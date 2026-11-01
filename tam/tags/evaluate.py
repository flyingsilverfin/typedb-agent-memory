"""Evaluation of neighbour scores: pair recall@k / MRR on BEAM's labelled pairs, and a precision proxy on the judged
links of Stage 3 (Phase A, B0, B0.2).

Pair recall. A labelled pair is two message sets (knowledge_update: original_info / updated_info; contradiction:
first_statement / second_statement), mapped to memories by `tam.onto.metrics` (a memory is on a side when it cites
one of the side's messages, split parts included). The pair's **rank** under a score is the best rank, over every
memory a of one side, of a memory of the other side (other than a) in a's neighbour list (all other memories of the
same user by score descending; a memory scoring 0 is not a neighbour). recall@k = share of pairs with rank <= k,
MRR = mean 1 / rank (0 when none). Ties are broken by a fixed random order of the user's memories, averaged over
seeds. **Anchored** (stricter): only from the question's nearest memory on each side (query embedding), the
analogue of `metrics.pair_linked`'s "top".

Precision proxy. Each judged link (a, b) is "same thing" unless it was judged `different-things` or
`bad-extraction` (the definition B0's calibration used). Per score: AUC (same vs not), precision / recall of
"same" at thresholds, and top-1 agreement (b is a's top-1 neighbour or a is b's).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

DIFFERENT = {"different-things", "bad-extraction"}


def ranks(score: np.ndarray, i: int, tiebreak: np.ndarray, positive_only: bool = True) -> np.ndarray:
    """Rank (1 = best) of every memory in row i's neighbour list; self and non-positive scores get +inf."""
    row = score[i]
    order = np.lexsort((tiebreak, -row))
    valid = order != i
    if positive_only:
        valid &= row[order] > 0
    pos = np.cumsum(valid)
    rk = np.full(len(row), np.inf)
    rk[order[valid]] = pos[valid]
    return rk


def side_rank(score: np.ndarray, src: Sequence[int], dst: Sequence[int], tiebreak: np.ndarray,
              cache: Optional[dict] = None, positive_only: bool = True) -> float:
    """Best rank of a dst memory (other than the row itself) in the neighbour list of any src memory."""
    best = math.inf
    for a in src:
        if cache is not None and a in cache:
            rk = cache[a]
        else:
            rk = ranks(score, a, tiebreak, positive_only)
            if cache is not None:
                cache[a] = rk
        for b in dst:
            if b != a and rk[b] < best:
                best = rk[b]
    return best


def pair_rank(score: np.ndarray, A: Sequence[int], B: Sequence[int], tiebreak: np.ndarray,
              cache: Optional[dict] = None, positive_only: bool = True) -> float:
    """Best rank of an other-side memory in the neighbour list of any memory of either side."""
    return min(side_rank(score, A, B, tiebreak, cache, positive_only),
               side_rank(score, B, A, tiebreak, cache, positive_only))


def summarise(rank_rows: list[float], ks=(1, 5, 10), nd: Optional[int] = 3) -> dict:
    """recall@k and MRR of a list of pair ranks; nd=None keeps full precision (for averaging over seeds)."""
    n = len(rank_rows)
    rd = (lambda x: x) if nd is None else (lambda x: round(x, nd))
    out = {"n": n}
    for k in ks:
        out[f"r@{k}"] = rd(sum(r <= k for r in rank_rows) / n) if n else None
    out["mrr"] = rd(sum((1.0 / r) if math.isfinite(r) else 0.0 for r in rank_rows) / n) if n else None
    return out


def mean_summaries(per_seed: list[dict]) -> dict:
    keys = [k for k in per_seed[0] if k != "n"]
    out = {"n": per_seed[0]["n"]}
    for k in keys:
        vals = [d[k] for d in per_seed if d[k] is not None]
        out[k] = round(float(np.mean(vals)), 3) if vals else None
    return out


# ------------------------------------------------------------------------------------------------ precision proxy
@dataclass
class JudgedLink:
    source: str                  # phaseA | b0 | b02
    store: str                   # store directory (runs/typed/...)
    user: str
    a: str
    b: str
    kind: str
    verdict: str
    tag: str
    same: bool = field(init=False)

    def __post_init__(self):
        self.same = self.tag not in DIFFERENT


def _udir(user: str) -> str:
    return user.replace(":", "_")


def load_judged_links(root: Path) -> list[JudgedLink]:
    """Phase A's 43 judged links, B0's and B0.2's blind link labels mapped back through their keys; a link judged
    again as a blind control is kept once (the first judgement)."""
    out: list[JudgedLink] = []
    seen = set()

    def add(x: JudgedLink):
        k = (x.store, x.user, frozenset((x.a, x.b)))
        if k in seen:
            return
        seen.add(k)
        out.append(x)

    for x in json.loads((root / "runs/typed/sample/labels_links.json").read_text()):
        a, b = [s.strip() for s in x["link"].replace("<->", "->").split("->")]
        kind = "conflict" if "<->" in x["link"] else "supersession"
        add(JudgedLink("phaseA", "runs/typed/sample", x["user"], a, b, kind, x["verdict"], x.get("tag") or ""))
    stores = {"b0": {"new": "runs/typed/b0/sample", "old": "runs/typed/sample"},
              "b02": {"v3a": "runs/typed/b02/v3a", "v3b": "runs/typed/b02/v3b", "old": "runs/typed/b0/sample"}}
    for rnd in ("b0", "b02"):
        labels = json.loads((root / f"runs/typed/{rnd}/labels_blind.json").read_text())["links"]
        key = json.loads((root / f"runs/typed/{rnd}/blind/key.json").read_text())["links"]
        for lid, (verdict, tag) in sorted(labels.items()):
            k = key[lid]
            src = "phaseA" if (rnd == "b0" and k["version"] == "old") else (
                "b0" if rnd == "b0" or k["version"] == "old" else rnd)
            add(JudgedLink(src, stores[rnd][k["version"]], k["user"], k["a"], k["b"], k["kind"], verdict,
                           tag or ""))
    return out


def auc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    if not pos or not neg:
        return None
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return round(float((p > n).mean() + 0.5 * (p == n).mean()), 3)


def threshold_table(values: Sequence[float], same: Sequence[bool], thresholds: Sequence[float]) -> list[dict]:
    v, s = np.asarray(values), np.asarray(same, dtype=bool)
    rows = []
    for t in thresholds:
        kept = v >= t
        tp = int((kept & s).sum())
        rows.append({"threshold": float(t), "kept": int(kept.sum()),
                     "precision": round(tp / kept.sum(), 3) if kept.sum() else None,
                     "recall": round(tp / s.sum(), 3) if s.sum() else None})
    return rows


def best_f1(values: Sequence[float], same: Sequence[bool]) -> dict:
    """The in-sample best threshold (by F1 of "same thing"): chosen on the labels it is scored on."""
    v, s = np.asarray(values), np.asarray(same, dtype=bool)
    best = {"f1": -1.0}
    for t in sorted(set(np.round(v, 4))):
        kept = v >= t
        tp = (kept & s).sum()
        if not kept.sum() or not s.sum():
            continue
        p, r = tp / kept.sum(), tp / s.sum()
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if f1 > best["f1"]:
            best = {"threshold": float(t), "precision": round(float(p), 3), "recall": round(float(r), 3),
                    "f1": round(float(f1), 3), "kept": int(kept.sum())}
    return best
