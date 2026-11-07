"""Intervals for D2's tables: Wilson for a proportion, paired bootstrap for a difference, Cohen's kappa."""
from __future__ import annotations

import math
import random


def wilson(k: float, n: int, z: float = 1.959964) -> list[float] | None:
    """95% Wilson score interval for k successes of n, in percent."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * max(0.0, centre - half), 1), round(100 * min(1.0, centre + half), 1)]


def mean(xs: list[float]) -> float | None:
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean of b - a over paired items (percentage points) with a 95% percentile bootstrap interval."""
    if len(a) != len(b):
        raise ValueError("paired lists differ in length")
    n = len(a)
    if n == 0:
        return {"n": 0, "diff": None, "ci": None}
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    return {"n": n, "diff": round(100 * sum(d) / n, 1), "ci": [round(100 * lo, 1), round(100 * hi, 1)],
            "worse": sum(1 for x in d if x < 0), "better": sum(1 for x in d if x > 0)}


def cohen_kappa(a: list, b: list) -> float | None:
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None
