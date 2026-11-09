"""EL1 arms E (entity lookup + one-line rendering) and C (cosine control, same rendering and slice); design in
tam/el1/design.txt. Pure Python over a graph Context (source "none") and the stores' subject fields."""
from __future__ import annotations

import datetime as dt
import json
import math
import re

import numpy as np

from tam.graph.store import canon_subject
from tam.tags import derive as D
from tam.tier0 import base_id
from tam.tier0v2 import FRAMING_TOKENS, Item

MAX_DF = 40
MAX_SUBJ = 5
LINE_CAP = 60
FALLBACK = 40
_W = re.compile(r"[a-z0-9][a-z0-9.+#\-]*")
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def toks(text: str) -> list:
    return [D.lemma(w.strip(".-")) for w in _W.findall(text.lower()) if w.strip(".-")]


def content_toks(text: str) -> set:
    return {t for t in toks(text) if t not in D.STOP and len(t) > 1}


class Registry:
    """One user's subjects from a store dump: canonical -> (aliases' token sets, cited message ids)."""

    def __init__(self, dump: dict):
        dead = {x for r in dump.get("retractions", []) for x in r.get("memories", [])}
        ut = D.user_tokens(dump.get("user_name"))
        self.subj_msgs: dict = {}
        self.subj_forms: dict = {}
        allm = set()
        for m in dump["memories"]:
            if m["mid"] in dead:
                continue
            ev = list(dict.fromkeys(base_id(e) for e in (m.get("evidence") or [])))
            allm.update(ev)
            for s in m.get("subjects") or []:
                if D._is_user_name(s, ut):
                    continue
                c = canon_subject(s)
                if not c:
                    continue
                self.subj_msgs.setdefault(c, set()).update(ev)
                self.subj_forms.setdefault(c, set()).update({c, s.lower()})
        self.M = len(allm)
        self.forms = {c: [frozenset(content_toks(f)) for f in fs if content_toks(f)]
                      for c, fs in self.subj_forms.items()}

    def idf(self, c: str) -> float:
        return math.log((self.M + 1) / (len(self.subj_msgs[c]) + 1))

    def match(self, question: str) -> list:
        q = content_toks(question)
        out = []
        for c, fs in self.forms.items():
            if len(self.subj_msgs[c]) > MAX_DF or not self.subj_msgs[c]:
                continue
            if any(f <= q for f in fs):
                out.append((c, self.idf(c)))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out[:MAX_SUBJ]


def date_of(m) -> str:
    return dt.datetime.fromtimestamp((m.timestamp or 0) / 1000, dt.timezone.utc).strftime("%Y-%m-%d")


def cut_tokens(tok, text: str, n: int) -> str:
    ids = tok.enc.encode(text, disallowed_special=())
    return text if len(ids) <= n else tok.enc.decode(ids[:n])


def render_line(tok, parts, targets: set) -> tuple:
    """(line, truncated). Sentence with the most `targets` tokens (>=1) else the first FALLBACK tokens."""
    text = " ".join(" ".join(p.content for p in parts).split())
    best, bs = None, 0
    for s in _SENT.split(text):
        s = s.strip()
        if not s:
            continue
        sc = len(content_toks(s) & targets)
        if sc > bs:
            best, bs = s, sc
    body = cut_tokens(tok, best, LINE_CAP) if best else cut_tokens(tok, text, FALLBACK)
    return "[%s] %s" % (date_of(parts[0]), body), len(body) < len(text)


_NUMCAP = re.compile(r"\b\d[\w.,:/-]*|(?<=[a-z,;] )[A-Z][\w-]+")


def retains(line: str, message: str) -> bool:
    keys = set(_NUMCAP.findall(message))
    if not keys:
        return True
    return sum(1 for k in keys if k in line) * 2 >= len(keys)


def slice_lines(tok, ranked: list, S: int) -> list:
    """ranked: [(base, line, truncated, parts, text)] in priority order -> those that fit S, chronological."""
    used, chosen = 0, []
    for r in ranked:
        t = tok(r[1]) + FRAMING_TOKENS
        if used + t > S:
            continue
        used += t
        chosen.append(r)
    chosen.sort(key=lambda r: (r[3][0].timestamp or 0, r[3][0].upos))
    return chosen


def combine(chosen: list, T: list, cap: int = 100, strict: bool = False):
    """Lines first, then T's items that still add a message. Returns (items, line_info)."""
    covered = {r[0] for r in chosen}
    items = []
    for b, line, trunc, parts, text in chosen:
        ok = retains(line, text) if strict else True
        it = Item.single(line, b)
        if not ok:
            it = Item(line, frozenset(), 0.0, ())
        items.append(it)
    for it in T:
        if it.message_ids and it.message_ids <= covered:
            continue
        items.append(it)
    return items[:cap]
