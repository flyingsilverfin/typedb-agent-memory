"""KR1: open-vocabulary key registry kept near by vector similarity at write time (no ontology)."""
from __future__ import annotations
import numpy as np


def build(vecs: np.ndarray, reuse: float, adj: float):
    """vecs: n x d unit vectors in time order. Returns (key_of_fact[n], adjacency set of (a,b) a<b, key_count).
    Registry key vector = normalised mean of its facts' vectors."""
    n = len(vecs)
    cent = []          # unnormalised sums
    cn = []            # normalised
    key_of = np.zeros(n, dtype=int)
    edges = set()
    reused = 0
    for i in range(n):
        v = vecs[i]
        if cn:
            sims = np.stack(cn) @ v
            j = int(np.argmax(sims))
            if sims[j] >= reuse:
                key_of[i] = j
                cent[j] = cent[j] + v
                cn[j] = cent[j] / np.linalg.norm(cent[j])
                reused += 1
                continue
            for k in np.flatnonzero(sims >= adj):
                edges.add((int(k), len(cn)))
        key_of[i] = len(cn)
        cent.append(v.copy())
        cn.append(v / np.linalg.norm(v))
    return key_of, edges, len(cn), reused


def relatedness(key_of: np.ndarray, edges: set, nkeys: int, hops: int = 1) -> np.ndarray:
    """Fact x fact score: shared key 1, 1-hop 0.5, 2-hop 0.25 (diagonal zeroed by the ranker)."""
    A = np.zeros((nkeys, nkeys))
    for a, b in edges:
        A[a, b] = A[b, a] = 1
    K = np.eye(nkeys)
    out = K.copy()
    reach = K
    w = 0.5
    for h in range(hops):
        reach = ((reach @ A) > 0).astype(float)
        out = np.maximum(out, w * reach * (1 - out > 0))
        w /= 2
    return out[np.ix_(key_of, key_of)]


def components(nkeys: int, edges: set):
    p = list(range(nkeys))
    def f(x):
        while p[x] != x:
            p[x] = p[p[x]]; x = p[x]
        return x
    for a, b in edges:
        p[f(a)] = f(b)
    from collections import Counter
    c = Counter(f(x) for x in range(nkeys))
    return max(c.values()) if c else 0
