"""Current-state lines: the typed layer's contribution to a Search reply.

For a question, the user's current memories are ranked by cosine to the question and the top N (default 10)
become one item each, written so that a reader who sees only content strings can use them:

    [Memory, current since week of 2026-06-01] The user lives in Munich. Stated 2026-06-09.
        Earlier: The user lives in Berlin (stated 2026-03-03; replaced week of 2026-06-01).
    [Memory, CONFLICT: these statements disagree and neither is known to be newer] The user has never written
        Flask routes in this project (stated 2024-03-15). Versus: The user implemented a homepage route with
        Flask (stated 2024-03-15).

(one line each in the real output). `prepend` puts the lines in front of an arm's item list: the lines take their
tokens from the end of the list, the list keeps AML's 100-item cap, and items that hold a suppressed message
(evidence of something the user asked to forget) are dropped.

The renderer reads a store dump (TypedStore.dump(), the JSON written by scripts/typed_sample.py), so it runs
without the resolver's in-memory state.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from tam.tier1.items import TOP_K, Item

FRAMING_TOKENS = 4      # per item, as Tier 0 / Stage 2 count the reader's budget


class StoreView:
    """Read-only functions over a store dump (mirrors current_memories, superseded_chain, conflict_partners,
    suppressed_messages)."""

    def __init__(self, dump: dict):
        self.dump = dump
        self.mem = {m["mid"]: m for m in dump["memories"]}
        self.retracted = {mid for r in dump["retractions"] for mid in r["memories"]}
        self.corrections = [r for r in dump["retractions"] if r["reason"] == "correction"]
        self.links = [s for s in dump["supersessions"] if not s.get("void")]

    def current(self) -> list[dict]:
        return [m for m in self.dump["memories"] if m.get("current")]

    def chain(self, mid: str) -> list[dict]:
        out, seen, todo = [], {mid}, [mid]
        while todo:
            cur = todo.pop(0)
            for s in self.links:
                if s["successor"] == cur and s["superseded"] not in seen:
                    seen.add(s["superseded"])
                    if s["superseded"] not in self.retracted:       # pass through, never show, a retracted value
                        out.append(self.mem[s["superseded"]])
                    todo.append(s["superseded"])
        return out

    def partners(self, mid: str) -> list[dict]:
        out = []
        for c in self.dump["conflicts"]:
            other = c["b"] if c["a"] == mid else c["a"] if c["b"] == mid else None
            if other and other not in self.retracted and self.mem[other].get("current"):
                out.append(self.mem[other])
        return out

    def corrected(self, mid: str) -> list[dict]:
        return [self.mem[w] for w in self.mem[mid].get("corrects", [])]

    def suppressed(self) -> set:
        return set(self.dump.get("suppressed_messages", []))


def _stated(m: dict) -> str:
    st = m.get("stated") or []
    if not st:
        return ""
    if len(st) == 1:
        return f"stated {st[0]}"
    return f"stated {st[0]}, again {', '.join(st[1:4])}"


def _sentence(m: dict) -> str:
    return m["text"].strip().rstrip(".")


def render_memory(view: StoreView, m: dict, max_history: int = 3, conflict_style: str = "said-both") -> str:
    """conflict_style: "said-both" (B0.2) words a conflict as a contradiction in the user's own statements;
    "versus" is the Phase A / B0 wording."""
    start = m.get("start") or {}
    partners = view.partners(m["mid"])
    if partners and conflict_style == "said-both":
        sides = sorted([m] + partners[:2], key=lambda x: ((x.get("stated") or [""])[0], x.get("upos", 0)))
        head = "[Memory, CONTRADICTION: the user said both of these, and they cannot both be true]"
        parts = [head, f"The user said: \"{_sentence(sides[0])}\" ({_stated(sides[0])})."]
        for p in sides[1:]:
            parts.append(f"The user also said: \"{_sentence(p)}\" ({_stated(p)}).")
    elif partners:
        head = "[Memory, CONFLICT: these statements disagree and neither is known to be newer]"
        parts = [f"{head} {_sentence(m)} ({_stated(m)})."]
        for p in partners[:2]:
            parts.append(f"Versus: {_sentence(p)} ({_stated(p)}).")
    else:
        if m.get("tense") == "ever":
            head = "[Memory, current; a claim about the user's whole past]"
        elif start.get("source") == "explicit" and start.get("label"):
            head = f"[Memory, current since {start['label']}]"
        else:
            head = "[Memory, current]"
        parts = [f"{head} {_sentence(m)}. {_stated(m).capitalize()}."]
    hist = view.chain(m["mid"])[:max_history]
    for h in hist:
        span = _stated(h)
        if h.get("valid_to"):
            span += f"; {'replaced' if h.get('valid_to_kind') == 'successor' else 'ended'} {h['valid_to']}"
        parts.append(f"Earlier: {_sentence(h)} ({span}).")
    for w in view.corrected(m["mid"]):
        parts.append(f"Corrected: the earlier statement \"{_sentence(w)}\" ({_stated(w)}) was wrong.")
    return " ".join(parts)


@dataclass
class Line:
    mid: str
    score: float
    content: str


_ORDERING = re.compile(r"\b(?:order|ordered|sequence|chronolog\w*|timeline)\b", re.IGNORECASE)


def is_ordering(query: str) -> bool:
    """An event-ordering question ("list the order in which I brought up ..."): its lines go in date order."""
    return bool(_ORDERING.search(query or ""))


def current_state_lines(view: StoreView, query_vec: np.ndarray, mem_vecs: dict[str, np.ndarray],
                        n: int = 10, order: str = "score", conflict_style: str = "said-both") -> list[Line]:
    """Top-n current memories by cosine to the question, one line each. A conflict is one line: its partner,
    already shown inside it, is not repeated. order="date" puts the chosen lines in the order the user first
    stated them (for event-ordering questions); "omit" returns none."""
    if order == "omit":
        return []
    cur = [m for m in view.current() if m["mid"] in mem_vecs]
    if not cur:
        return []
    mat = np.stack([mem_vecs[m["mid"]] for m in cur])
    scores = mat @ query_vec
    rank = np.argsort(-scores, kind="stable")
    out: list[Line] = []
    shown: set = set()
    texts: set = set()
    for i in rank:
        m = cur[int(i)]
        t = " ".join(m["text"].lower().split())
        if m["mid"] in shown or t in texts:        # the same sentence stored twice (two keys) is one line
            continue
        shown.add(m["mid"])
        texts.add(t)
        shown.update(p["mid"] for p in view.partners(m["mid"]))
        out.append(Line(m["mid"], float(scores[i]), render_memory(view, m, conflict_style=conflict_style)))
        if len(out) >= n:
            break
    if order == "date":
        def first(mid):           # a conflict line is dated by its earliest statement
            ms = [view.mem[mid]] + view.partners(mid)
            return min(((m.get("stated") or [""])[0], m.get("upos", 0)) for m in ms)
        out.sort(key=lambda l: first(l.mid))
    return out


def prepend(lines: list[Line], items: list[Item], budget: Optional[int] = None, suppressed: set = frozenset(),
            top_k: int = TOP_K, count=None) -> list[Item]:
    """Current-state lines first, then the arm's items minus any that hold a suppressed message. The lines take
    their budget from the end of the list: arm items are dropped from the end until the list fits `budget`
    (o200k tokens of content plus FRAMING_TOKENS per item) and AML's top_k."""
    if count is None:
        from tam.tier1.reader import count_tokens as count
    head = [Item(l.content, [f"mem:{l.mid}"], round(l.score, 6)) for l in lines]
    tail = [it for it in items if not (set(it.message_ids) & suppressed)]
    out = (head + tail)[:top_k]
    if budget is not None:
        used, keep = 0, []
        for it in out:
            cost = count(it.content) + FRAMING_TOKENS
            if used + cost > budget:
                break
            keep.append(it)
            used += cost
        out = keep
    return out


# ------------------------------------------------------------------------------------------------ timelines (v3c)
_WEAK_VALUES = {"yes", "no", "never", "none", "true", "false", "not", ""}


def _label(slot: str) -> str:
    thing, _, attr = slot.partition("|")
    return f"{thing.replace('_', ' ')}: {attr.replace('_', ' ')}" if attr else thing.replace("_", " ")


def _entry(m: dict) -> str:
    """One value of a timeline: the value (or, for a never-claim, a yes/no value or a negation, the sentence),
    with when it was said and, for an explicit time, its start at its precision."""
    first = (m.get("nvalue", "").split() or [""])[0]
    if m["value"].strip().lower() in _WEAK_VALUES or first == "never" or m.get("tense") == "ever" or m.get("neg"):
        what = _sentence(m)
    else:
        what = m["value"].strip()
    when = []
    st = m.get("start") or {}
    if st.get("source") == "explicit" and st.get("label"):
        when.append(f"from {st['label']}")
    stated = m.get("stated") or []
    if stated:
        when.append("said " + stated[0] + (f", again {', '.join(stated[1:3])}" if len(stated) > 1 else ""))
    if m.get("tense") == "past":
        when.append("ended")
    return f"{what} ({'; '.join(when)})" if when else what


def timeline_lines(view: StoreView, query_vec: np.ndarray, mem_vecs: dict[str, np.ndarray], n: int = 10,
                   order: str = "score", pos: Optional[dict] = None, max_entries: int = 5) -> list[Line]:
    """v3c: one line per slot variant, listing every value the user gave it in the order they said it, with no
    supersession or conflict decision. Variants come from the resolver's "same thing?" grouping (key `slot#n`);
    a many-valued slot lists its items without an order. Groups are ranked by the best cosine of their memories
    to the question; order="date" puts the lines in the order their first value was said. Retracted memories are
    left out. pos maps a message id to (date, stream position), to order values by their latest mention."""
    groups: dict[str, list[dict]] = {}
    for m in view.dump["memories"]:
        if m["mid"] in view.retracted or m["mid"] not in mem_vecs:
            continue
        groups.setdefault(m["key"] if m["card"] == "one" else m["slot"], []).append(m)
    if not groups:
        return []

    def last_said(m):
        if pos:
            ps = [pos[e] for e in m["evidence"] if e in pos]
            if ps:
                return max(ps)
        return ((m.get("stated") or [""])[-1], m.get("upos", 0))

    def first_said(m):
        return ((m.get("stated") or [""])[0], m.get("upos", 0))

    scored = []
    for g, ms in groups.items():
        best = max(float(mem_vecs[m["mid"]] @ query_vec) for m in ms)
        scored.append((best, g, ms))
    scored.sort(key=lambda x: -x[0])
    out = []
    for best, g, ms in scored[:n]:
        ms = sorted(ms, key=last_said)
        many = ms[0]["card"] == "many"
        shown = ms[-max_entries:]
        entries = [_entry(m) for m in shown]
        if not many and len(entries) > 1:
            entries[-1] = entries[-1][:-1] + ", latest)" if entries[-1].endswith(")") else entries[-1] + " (latest)"
        body = ("; " if many else " → ").join(entries)
        if len(ms) > len(shown):
            body = f"({len(ms) - len(shown)} earlier values) " + body
        head = "[Memory timeline]" if not many else "[Memory, several values]"
        out.append((min(first_said(m) for m in ms), Line(ms[-1]["mid"], best, f"{head} {_label(ms[0]['slot'])}: {body}")))
    if order == "date":
        out.sort(key=lambda x: x[0])
    return [l for _, l in out]



# ------------------------------------------------------------------------------------------------ tag groups (v4t)
def _said_entry(m: dict) -> str:
    """One statement of a tag group: its sentence, with an explicit start, when it was said, and "ended" for a
    statement about the past (as a v3c timeline entry, but always the sentence: the group mixes keys)."""
    when = []
    st = m.get("start") or {}
    if st.get("source") == "explicit" and st.get("label"):
        when.append(f"from {st['label']}")
    stated = m.get("stated") or []
    if stated:
        when.append("said " + stated[0] + (f", again {', '.join(stated[1:3])}" if len(stated) > 1 else ""))
    if m.get("tense") == "past":
        when.append("ended")
    return f"{_sentence(m)} ({'; '.join(when)})" if when else _sentence(m)


def tag_group_lines(view: StoreView, query_vec: np.ndarray, mem_vecs: dict[str, np.ndarray], nbh, n: int = 10,
                    k: int = 3, floor: float = 0.5, order: str = "score", pos: Optional[dict] = None,
                    max_label_tags: int = 3) -> list[Line]:
    """v4t (P2): for the memories most similar to the question, one line per memory holding it and its top-k
    neighbours by H (tam/typed/tagged.py: 0.5 tag overlap + 0.5 text cosine) at or above `floor`, in the order the
    user said them (latest mention last, marked latest), labelled by the tags they share. A memory already shown in
    an earlier line is not repeated; identical sentences are one entry. No link decision: every statement stays
    visible with its date and the reader picks. order="date" puts the lines in the order their first statement was
    said (event-ordering questions). `nbh` is a tagged.Neighbourhood over the same store."""
    live = [m for m in view.dump["memories"] if m["mid"] not in view.retracted and m["mid"] in mem_vecs
            and m["mid"] in nbh.index]
    if not live:
        return []
    scores = np.array([float(mem_vecs[m["mid"]] @ query_vec) for m in live])
    rank = np.argsort(-scores, kind="stable")

    def last_said(m):
        if pos:
            ps = [pos[e] for e in m["evidence"] if e in pos]
            if ps:
                return max(ps)
        return ((m.get("stated") or [""])[-1], m.get("upos", 0))

    def first_said(m):
        return ((m.get("stated") or [""])[0], m.get("upos", 0))

    shown: set = set()
    out = []
    for i in rank:
        m = live[int(i)]
        if m["mid"] in shown:
            continue
        group = [m] + [view.mem[x] for x in nbh.neighbours(m["mid"], k, floor, exclude=shown | {m["mid"]})
                       if x not in view.retracted]
        seen_text, members = set(), []
        for g in group:
            t = " ".join(g["text"].lower().split())
            if t not in seen_text:
                seen_text.add(t)
                members.append(g)
        shown.update(g["mid"] for g in group)
        members.sort(key=last_said)
        counts: dict = {}
        for g in members:
            for t in nbh.tags.get(g["mid"], []):
                counts[t] = counts.get(t, 0) + 1
        top_tags = nbh.tags.get(m["mid"], [])
        shared = sorted((t for t, c in counts.items() if c >= 2 and len(members) > 1),
                        key=lambda t: (-counts[t], -nbh.idf.get(t, 0.0), t))
        label_tags = [t for t in shared if not any(t != o and t in o.split() for o in shared)][:max_label_tags]
        if not label_tags:
            label_tags = [t for t in (m.get("tags") or [])][:2] or [_label(m["slot"])]
        entries = [_said_entry(g) for g in members]
        if len(entries) > 1:
            entries[-1] = entries[-1][:-1] + ", latest)" if entries[-1].endswith(")") else entries[-1] + " (latest)"
            head = f"[Memory, related statements in the order said; {', '.join(label_tags)}]"
        else:
            head = f"[Memory; {', '.join(label_tags)}]"
        out.append((min(first_said(g) for g in members),
                    Line(m["mid"], float(scores[i]), f"{head} " + " → ".join(entries))))
        if len(out) >= n:
            break
    if order == "date":
        out.sort(key=lambda x: x[0])
    return [l for _, l in out]
