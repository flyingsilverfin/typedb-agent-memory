"""Rule-only router for arm A3: is this a date/time question? A regex on the query, no model.

It decides only the order of what is returned (chronological for temporal questions), never what is retrieved.
`router_report` measures it against the datasets' own `temporal` governance labels.
"""
from __future__ import annotations

import re
from typing import Sequence

_MONTHS = ("january|february|march|april|june|july|august|september|october|november|december|"
           "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
_WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend"

TEMPORAL_PATTERNS = [
    r"\bwhen\b",
    r"\b(?:what|which) (?:date|day|time|year|month|week|season)\b",
    r"\bhow long\b",
    r"\bhow (?:many|much) (?:\w+ )?(?:days?|weeks?|months?|years?|hours?|minutes?)\b",
    r"\bhow (?:old|recently|soon)\b",
    r"\b(?:before|after|since|until|till|prior to|ago|later)\b",
    r"\b(?:first|last|earliest|latest|most recent(?:ly)?|recently|initially|originally)\b",
    r"\b(?:order|sequence|chronolog\w*|timeline)\b",
    r"\b(?:this|next|that|same|previous|past) (?:day|week|weekend|month|year|summer|winter|spring|autumn)\b",
    r"\b(?:yesterday|today|tomorrow|tonight)\b",
    r"\b(?:%s)\b" % _MONTHS,
    r"(?-i:\bMay\b)",                     # the month, not the modal verb
    r"\b(?:%s)s?\b" % _WEEKDAYS,
    r"\b(?:1[89]\d\d|20\d\d)\b",
    r"\b(?:date|dated|dates|deadline|anniversary)\b",
]
_RE = re.compile("|".join("(?:%s)" % p for p in TEMPORAL_PATTERNS), re.IGNORECASE)


def is_temporal(query: str) -> bool:
    return bool(_RE.search(query or ""))


def matched(query: str) -> list[str]:
    return [m.group(0) for m in _RE.finditer(query or "")]


def router_report(questions: Sequence[dict]) -> dict:
    """Confusion against governance == 'temporal' (the datasets' own labels), over scored questions."""
    tp = fp = fn = tn = 0
    for q in questions:
        pred = is_temporal(q["query"])
        gold = q.get("governance") == "temporal"
        tp += pred and gold
        fp += pred and not gold
        fn += gold and not pred
        tn += not pred and not gold
    n = tp + fp + fn + tn
    return {"n": n, "routed_temporal": tp + fp, "labelled_temporal": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None}
