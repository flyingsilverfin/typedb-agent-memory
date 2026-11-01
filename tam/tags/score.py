"""Tag weights and neighbour scores between the memories of one user (dense numpy; a user has at most a few hundred
memories and a few thousand distinct tags).

Weights: **IDF** w(t) = ln(N / df(t)), per user (N = the user's memories, df = those carrying t) or global (all
users pooled). A tag on every memory weighs 0; a tag on one memory weighs ln N.

Scores (all symmetric, in [0, 1]):

* **E, exact weighted overlap** = weighted Dice: 2 * sum of shared tags' weights / (A's weight mass + B's weight
  mass). It is rank-equivalent to weighted Jaccard (J = D / (2 - D)), 1 only for identical tag sets, and it is the
  tau = 1 limit of S below, so E and S share one scale and can be mixed. In TypeQL it needs a shared-tag join with a
  grouped sum plus each memory's weight mass.
* **S, soft overlap at tau**: every tag t of A is matched to its most similar tag of B (tag-embedding cosine,
  counted only when >= tau; an identical tag counts 1); A->B = sum_t w(t) * that cosine; S = (A->B + B->A) /
  (A's mass + B's mass). With only exact matches S = E; soft matches only add, so S >= E.
* **C, combined** = alpha * E + (1 - alpha) * S: soft matches discounted by (1 - alpha) (max(E, S) = S here).
* Baselines: **K** (same slot = today's key; also the "same thing?" variant key), **T** (cosine of the memory
  texts; T >= 0.80 is B0's "same thing?" check), and **H** = beta * tag score + (1 - beta) * T.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np


def idf(tag_lists: Iterable[Sequence[str]]) -> dict[str, float]:
    tag_lists = list(tag_lists)
    n = len(tag_lists)
    df = Counter(t for ts in tag_lists for t in set(ts))
    return {t: math.log(n / c) for t, c in df.items()}


@dataclass
class UserTags:
    """One user's memories as a binary memory x tag matrix with tag weights."""
    user_id: str
    mids: list[str]
    tags: list[list[str]]
    weights: dict[str, float]
    vocab: list[str] = field(default_factory=list)
    M: Optional[np.ndarray] = None
    w: Optional[np.ndarray] = None

    def __post_init__(self):
        self.vocab = sorted({t for ts in self.tags for t in ts})
        ix = {t: i for i, t in enumerate(self.vocab)}
        self.M = np.zeros((len(self.mids), len(self.vocab)), dtype=np.float64)
        for i, ts in enumerate(self.tags):
            for t in ts:
                self.M[i, ix[t]] = 1.0
        self.w = np.array([self.weights.get(t, 0.0) for t in self.vocab], dtype=np.float64)
        self.index = {m: i for i, m in enumerate(self.mids)}

    @property
    def mass(self) -> np.ndarray:
        return self.M @ self.w


def _dice(num: np.ndarray, mass: np.ndarray) -> np.ndarray:
    den = mass[:, None] + mass[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return out


def exact(u: UserTags) -> np.ndarray:
    """E: weighted Dice of the tag sets (n x n)."""
    shared = (u.M * u.w) @ u.M.T
    return _dice(2.0 * shared, u.mass)


def tag_similarity(u: UserTags, vecs: dict[str, np.ndarray]) -> np.ndarray:
    """Cosine between the user's distinct tags (unit vectors), V x V, identical tags = 1."""
    X = np.stack([vecs[t] for t in u.vocab]).astype(np.float64) if u.vocab else np.zeros((0, 1))
    G = X @ X.T
    np.fill_diagonal(G, 1.0)
    return G


def soft(u: UserTags, G: np.ndarray, tau: float) -> np.ndarray:
    """S at tau: soft weighted Dice (n x n)."""
    Gt = np.where(G >= tau, G, 0.0)
    np.fill_diagonal(Gt, 1.0)
    n, V = u.M.shape
    best = np.zeros((V, n))
    for j in range(n):
        idx = np.flatnonzero(u.M[j])
        if idx.size:
            best[:, j] = Gt[:, idx].max(axis=1)
    directed = (u.M * u.w) @ best            # [i, j] = sum_{t in i} w_t * best match of t among j's tags
    return _dice(directed + directed.T, u.mass)


def combined(E: np.ndarray, S: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * E + (1.0 - alpha) * S


def text_cosine(mids: Sequence[str], vecs: dict[str, np.ndarray]) -> np.ndarray:
    X = np.stack([vecs[m] for m in mids]).astype(np.float64)
    return X @ X.T


def same_key(keys: Sequence[str]) -> np.ndarray:
    k = np.array(keys, dtype=object)
    return (k[:, None] == k[None, :]).astype(np.float64)


# ------------------------------------------------------------------------------------------------ neighbours
def neighbours(score: np.ndarray, i: int, k: int = 10, tiebreak: Optional[np.ndarray] = None,
               positive_only: bool = True) -> list[int]:
    """Top-k other memories of row i, by score descending, ties by a fixed order (tiebreak ascending, else index);
    with positive_only a memory scoring 0 is not a neighbour."""
    row = score[i]
    order = tiebreak if tiebreak is not None else np.arange(len(row))
    cand = [j for j in range(len(row)) if j != i and (not positive_only or row[j] > 0)]
    cand.sort(key=lambda j: (-row[j], order[j]))
    return cand[:k]


def ranks_from(score: np.ndarray, i: int, tiebreak: np.ndarray, positive_only: bool = True) -> np.ndarray:
    """Rank (1 = best) of every memory in row i's neighbour list; self and zero scores get +inf."""
    row = score[i].copy()
    n = len(row)
    key = np.lexsort((tiebreak, -row))          # primary: -score, secondary: tiebreak
    rk = np.empty(n)
    pos = 0
    for j in key:
        if j == i or (positive_only and row[j] <= 0):
            rk[j] = np.inf
        else:
            pos += 1
            rk[j] = pos
    return rk
