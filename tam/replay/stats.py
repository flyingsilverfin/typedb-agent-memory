"""Latency, status and attempt accounting per endpoint, over a checkpoint window and cumulatively."""
from __future__ import annotations

from array import array
from collections import Counter
from typing import Optional

import numpy as np

from tam.replay.client import CallResult


def percentiles(values: array, start: int = 0) -> dict:
    a = np.array(values[start:], dtype=np.float64)  # a copy: a buffer view would block array.append
    if a.size == 0:
        return {"n": 0}
    p50, p95, p99 = np.percentile(a, [50, 95, 99])
    return {"n": int(a.size), "p50": round(float(p50), 4), "p95": round(float(p95), 4),
            "p99": round(float(p99), 4), "max": round(float(a.max()), 4), "mean": round(float(a.mean()), 4)}


class EndpointStats:
    """Every logical request's end-to-end latency (retry waits included) and every attempt's latency."""

    def __init__(self, name: str):
        self.name = name
        self.latency = array("d")
        self.attempt_latency = array("d")
        self._win_lat = 0
        self._win_att = 0
        self.ok = self.failed = self.units = 0
        self._win = Counter()  # ok / failed / units in the current window
        self.status = Counter()
        self.status_win = Counter()
        self.errors = Counter()
        self.errors_win = Counter()
        self.attempts_hist = Counter()

    def record(self, res: CallResult, *, final: bool = True, units: int = 0) -> None:
        self.latency.append(res.latency)
        for a in res.attempts:
            self.attempt_latency.append(a.latency)
            self.status[str(a.status)] += 1
            self.status_win[str(a.status)] += 1
        self.attempts_hist[res.n_attempts] += 1
        if res.ok:
            self.ok += 1
            self.units += units
            self._win["ok"] += 1
            self._win["units"] += units
        elif final:
            self.failed += 1
            self._win["failed"] += 1
            key = (res.error or "unknown").split(":")[0] + ":" + str(res.final_status)
            self.errors[key] += 1
            self.errors_win[key] += 1

    def p99(self) -> Optional[float]:
        return percentiles(self.latency).get("p99")

    def snapshot(self, window_s: float, elapsed_s: float, *, roll: bool = True) -> dict:
        out = {
            "ok": self.ok, "failed": self.failed, "units": self.units,
            "window": {"ok": self._win["ok"], "failed": self._win["failed"], "units": self._win["units"],
                       "per_s": round(self._win["ok"] / window_s, 3) if window_s > 0 else None,
                       "units_per_s": round(self._win["units"] / window_s, 3) if window_s > 0 else None,
                       "latency_s": percentiles(self.latency, self._win_lat),
                       "attempt_latency_s": percentiles(self.attempt_latency, self._win_att),
                       "statuses": dict(self.status_win), "errors": dict(self.errors_win)},
            "cumulative": {"per_s": round(self.ok / elapsed_s, 3) if elapsed_s > 0 else None,
                           "units_per_s": round(self.units / elapsed_s, 3) if elapsed_s > 0 else None,
                           "latency_s": percentiles(self.latency),
                           "attempt_latency_s": percentiles(self.attempt_latency),
                           "statuses": dict(self.status), "errors": dict(self.errors)},
            "attempts_hist": {str(k): v for k, v in sorted(self.attempts_hist.items())},
        }
        if roll:
            self._win_lat, self._win_att = len(self.latency), len(self.attempt_latency)
            self._win.clear()
            self.status_win.clear()
            self.errors_win.clear()
        return out
