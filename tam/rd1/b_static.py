"""RD1 Part B: the model-free "what the reader is told" analysis (pure functions; numbers only).

For each labelled pair (E0: side_a older message ids, side_b newer) the older memory is the one citing a side_a
message, the newer the one citing a side_b message (if several, the highest cosine to the question). A link a line
asserts ("these two are versions of one thing") is RIGHT iff its older end cites side_a and its newer end cites
side_b of one labelled pair of that user; every other link is "unlabelled" (E0 did not label it; it is not claimed
to be wrong).
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable, Optional, Sequence

import numpy as np

from tam.rd1.render_links import base_id


def cited_ids(m: dict) -> set:
    return set(m.get("evidence") or []) | {base_id(e) for e in m.get("evidence") or []}


def citing(mems: Sequence[dict], ids: Iterable[str]) -> list[str]:
    """mids of the memories that cite any of the message ids (a `#p` suffix is ignored), in store order."""
    want = set(ids) | {base_id(i) for i in ids}
    return [m["mid"] for m in mems if cited_ids(m) & want]


def pick_pair_memories(mems: Sequence[dict], pair: dict, scores: dict) -> dict:
    """older = the memory citing side_a, newer = the one citing side_b; with several, the highest cosine to the
    question. `merged` when one memory is both."""
    A, B = citing(mems, pair["side_a"]), citing(mems, pair["side_b"])
    older = max(A, key=lambda x: (scores[x], -mems_index(mems, x))) if A else None
    newer = max(B, key=lambda x: (scores[x], -mems_index(mems, x))) if B else None
    return {"older": older, "newer": newer, "A": A, "B": B, "merged": bool(older and older == newer)}


def mems_index(mems: Sequence[dict], mid: str) -> int:
    for i, m in enumerate(mems):
        if m["mid"] == mid:
            return i
    return -1


def has_path(edges: Iterable[tuple[str, str]], src: str, dst: str) -> bool:
    """Directed path src -> dst over edges (a direct edge is a path of length 1)."""
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
    seen, todo = {src}, deque([src])
    while todo:
        x = todo.popleft()
        for y in adj[x]:
            if y == dst:
                return True
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return False


class Labels:
    """The labelled pairs of one user, as sets of memories on each side."""

    def __init__(self, mems: Sequence[dict], pairs: Sequence[dict]):
        self.rows = []
        for p in pairs:
            self.rows.append({"id": p["id"], "qa_id": p["qa_id"], "kind": p["kind"],
                              "A": set(citing(mems, p["side_a"])), "B": set(citing(mems, p["side_b"]))})

    def right(self, older: str, newer: str, qa_id: Optional[str] = None) -> bool:
        return any(older in r["A"] and newer in r["B"] and (qa_id is None or r["qa_id"] == qa_id)
                   for r in self.rows)

    def either(self, x: str, y: str) -> bool:
        return self.right(x, y) or self.right(y, x)

    def contradiction_labelled(self, x: str, y: str) -> bool:
        return any(r["kind"] == "contradiction" and ((x in r["A"] and y in r["B"]) or (y in r["A"] and x in r["B"]))
                   for r in self.rows)


def line_assertions(lines: Sequence[dict], labels: Labels, qa_id: str) -> dict:
    """Counts over the rendered lines of one question (line dicts as RLine.as_dict): link assertions
    (timeline joins / was-now chains), weak notes, contradiction lines; each split into labelled-right / unlabelled."""
    out = {"links": 0, "links_right": 0, "links_right_own": 0, "links_right_either": 0, "links_unlabelled": 0,
           "weak": 0, "weak_right": 0, "weak_unlabelled": 0, "contradictions": 0, "contradictions_labelled": 0,
           "lines": len(lines), "lines_with_link": 0}
    for l in lines:
        if l["links"]:
            out["lines_with_link"] += 1
        for older, newer in l["links"]:
            out["links"] += 1
            r = labels.right(older, newer)
            out["links_right"] += r
            out["links_right_own"] += labels.right(older, newer, qa_id)
            out["links_right_either"] += labels.either(older, newer)
            out["links_unlabelled"] += not labels.either(older, newer)
        for x, other, direction in l["weak"]:
            older, newer = (other, x) if direction == "earlier" else (x, other)
            out["weak"] += 1
            r = labels.right(older, newer)
            out["weak_right"] += r
            out["weak_unlabelled"] += not labels.either(older, newer)
        if l["kind"] == "contradiction":
            out["contradictions"] += 1
            out["contradictions_labelled"] += labels.contradiction_labelled(*l["members"])
    return out


def shown_memories(lines: Sequence[dict]) -> set:
    """Memories whose text a set of lines shows (line members, weak-note ends)."""
    s = set()
    for l in lines:
        s.update(l["members"])
        s.update(o for _, o, _ in l["weak"])
    return s


def joined_in_lines(lines: Sequence[dict], older: str, newer: str) -> dict:
    """How the reader is told that older and newer are related, per arm: both in one timeline/chain line, a weak
    note naming one on the other's line, or one CONTRADICTION line holding both."""
    same_line = any(older in l["members"] and newer in l["members"] and l["kind"] in ("timeline", "chain")
                    for l in lines)
    in_note = any((x == older and o == newer) or (x == newer and o == older) for l in lines for x, o, _ in l["weak"])
    contra = any(l["kind"] == "contradiction" and older in l["members"] and newer in l["members"] for l in lines)
    both_shown = older in shown_memories(lines) and newer in shown_memories(lines)
    return {"timeline_or_chain": same_line, "weak_note": in_note, "contradiction": contra, "both_shown": both_shown,
            "any": same_line or in_note or contra}


def rate(num: float, den: float) -> Optional[float]:
    return round(num / den, 4) if den else None


def mean(xs: Sequence[float]) -> Optional[float]:
    return round(float(np.mean(xs)), 4) if len(xs) else None


def tally(rows: Sequence[dict], keys: Sequence[str]) -> dict:
    return {k: int(sum(bool(r.get(k)) for r in rows)) for k in keys}
