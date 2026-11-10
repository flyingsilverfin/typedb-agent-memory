"""DG2: dated-sentence candidates, embedding match scores, date constraints, confidence gate. Pure functions; embeddings are passed in."""
from __future__ import annotations
import re
from datetime import date
import numpy as np
from tam.dg1.grammar import parse
from tam.dg1.events import split_events, compute, sentences
from tam.dt1.resolver import resolve as dt1_resolve

CAP = {"day": 366, "week": 104, "month": 48, "year": 15, "hour": 24 * 366, "minute": 1440 * 366}
GRID = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08]


def clean_phrase(p: str) -> str:
    p = p.strip(" ,.?")
    p = re.sub(r"(?i)^(?:the |a |an )?(?:time |day |date |moment )?(?:when |that )?", "", p)
    p = re.sub(r"(?i)^(?:did |do |does |have |had |was |were )?(?:I|we|you)\s+", "", p)
    return p.strip(" ,.?") or "event"


def sentence_mentions(s: str, anchor: date):
    """-> (day, lo, hi, source) or None. Grammar first (prefer day grain), DT1 as fallback."""
    ms = parse(s, anchor)
    if ms:
        m = next((x for x in ms if (x.end - x.start).days == 1), ms[0])
        return m.first_day, m.first_day, m.last_day, "grammar"
    try: rs = dt1_resolve(s, anchor)
    except Exception: rs = []
    if rs:
        r = rs[0]; return r.date_from, r.date_from, r.date_to, "dt1"
    return None


def make_candidates(mid: str, text: str, msg_day: date):
    out = []
    for s in sentences(text):
        s = s.strip()[:400]
        r = sentence_mentions(s, msg_day)
        if r: out.append(dict(mid=mid, text=s, day=r[0], lo=r[1], hi=r[2], kind="sent", src=r[3]))
    out.append(dict(mid=mid, text=text[:600], day=msg_day, lo=msg_day, hi=msg_day, kind="msg", src="ts"))
    return out


def question_period(q: str, anchor: date):
    ms = [m for m in parse(q, anchor) if m.expr.startswith(("month_of", "year_of"))]
    return (ms[0].first_day, ms[0].last_day) if len(ms) == 1 else None


def direction(q: str):
    m = re.search(r"\b(before|after)\b", q, re.I)
    return m.group(1).lower() if m else None


def _units(V, unit):
    f = {"day": 1, "week": 7, "month": 30.4375, "year": 365.25}.get(unit)
    if f is not None: return np.rint(V / f)
    return V * (24 if unit == "hour" else 1440)


def _margin(sc, idx, valid_idx, days):
    """best chosen idx score minus best score among valid candidates with a different date."""
    others = [sc[k] for k in valid_idx if days[k] != days[idx]]
    return float(sc[idx] - max(others)) if others else 9.0


def solve_pair(cands, sA, sB, kind, unit, qtext, period, anchor_day=None):
    """sA, sB: score arrays over cands (B None for single-event). -> dict(status, val, i, j, margin)."""
    n = len(cands)
    if n == 0: return dict(status="nocand")
    ords = np.array([c["day"].toordinal() for c in cands])
    key = [(c["mid"], c["text"]) for c in cands]
    per = None
    if period: per = np.array([(c["hi"] >= period[0] and c["lo"] <= period[1]) for c in cands])
    if sB is None:                                     # since / ago: event vs anchor
        if anchor_day is None: return dict(status="noanchor")
        d = anchor_day.toordinal() - ords
        ok = (d >= 0)
        if per is not None: ok &= per
        ok &= np.array([1 <= compute(int(x), unit) <= CAP[unit] if x >= 0 else False for x in d])
        if not ok.any(): return dict(status="nopair")
        idx = np.where(ok)[0]; i = int(idx[np.argmax(sA[idx])])
        return dict(status="ok", val=compute(int(d[i]), unit), i=i, j=None, margin=_margin(sA, i, idx, ords), margins=[_margin(sA, i, idx, ords)])
    D = ords[None, :] - ords[:, None]                  # D[i,j] = day(j) - day(i)
    if kind == "beforeafter":
        dr = direction(qtext)
        V = D if dr != "before" else -D                # after: B after A ; before: B before A
        ok = V >= 0
    elif kind == "or":
        V = np.abs(D); ok = V > 0
    else:
        V = np.abs(D); ok = np.ones_like(V, bool)
    if kind != "or":
        cu = _units(V, unit)
        ok = ok & (cu >= 1) & (cu <= CAP[unit])
    if per is not None: ok = ok & (per[:, None] | per[None, :])
    same = np.array([[key[a] == key[b] for b in range(n)] for a in range(n)]) if n <= 400 else np.eye(n, dtype=bool)
    ok = ok & ~same
    if not ok.any(): return dict(status="nopair")
    tot = np.where(ok, sA[:, None] + sB[None, :], -9)
    i, j = np.unravel_index(int(np.argmax(tot)), tot.shape)
    ia, jb = np.where(ok.any(1))[0], np.where(ok.any(0))[0]
    mA, mB = _margin(sA, int(i), ia, ords), _margin(sB, int(j), jb, ords)
    val = compute(int(V[i, j]), unit) if kind != "or" else None
    return dict(status="ok", val=val, i=int(i), j=int(j), margin=min(mA, mB), margins=[mA, mB], delta=int(D[i, j]))


def gate_stats(rows, tau):
    """rows: dicts with ok (computed), margin, right. -> coverage, precision."""
    g = [r for r in rows if r["ok"] and r["margin"] >= tau]
    return dict(n=len(rows), emitted=len(g), correct=sum(r["right"] for r in g), coverage=len(g) / max(1, len(rows)),
                precision=sum(r["right"] for r in g) / len(g) if g else None)


def pick_tau(dev_rows):
    for t in GRID:
        s = gate_stats(dev_rows, t)
        if s["precision"] is not None and s["precision"] >= 0.9: return t
    best = None
    for t in GRID:
        s = gate_stats(dev_rows, t)
        if s["precision"] is not None and s["coverage"] >= 0.1 and (best is None or s["precision"] > best[1]): best = (t, s["precision"])
    return best[0] if best else GRID[-1]
