"""RD1 Part B: three renderings of memory links in the reader's context, built from the same retrieval.

For a question the same TOP10 memories (cosine to the question over ALL of the user's memories, identical texts
dropped) are written as lines that are appended after the arm's items:

    N  no links     [Memory] {text} (said {date})
    T  all-timeline E1's supersessions joined into components; every member of a component oldest first, the newest
                    marked, nothing hidden: [Memory timeline, oldest first] t1 (said d1) -> t2 (said d2, latest)
    S  tri-state    E2b's retiring links make "was / then / now" chains; its weak links (successions) are only a
                    note on a retrieved memory ("Related earlier/later note, not replaced"), never a chain.

E1 conflicts are written identically in T and S as a CONTRADICTION line. Texts are exactly as stored.
Pure functions only: no model, no file, no embedder; `scripts/rd1_b.py` does the I/O.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Optional, Sequence

import numpy as np

CAP = 5                 # members of a timeline or chain shown (the newest ones)
MAX_WEAK_NOTES = 2      # weak notes appended to one line
TOP_N = 10
ARMS = ("N", "T", "S")

CONTRADICTION_HEAD = "[Memory, CONTRADICTION: the user said both of these, and they cannot both be true]"


# ------------------------------------------------------------------------------------------------ small helpers
def norm_text(t: str) -> str:
    return " ".join(t.lower().split())


def base_id(e: str) -> str:
    return e.split("#p", 1)[0]


_EVID = re.compile(r":b(\d+):m(\d+)")


def _numeric_evidence(e: str) -> int:
    """Fallback stream position from an evidence id `...:b<N>:m<M>` (batch, then message number)."""
    m = _EVID.search(e)
    return int(m.group(1)) * 100_000 + int(m.group(2)) if m else -1


def evidence_pos(m: dict, pos: Optional[dict]) -> tuple[int, bool]:
    """(max stream position of the memory's evidence messages, used_fallback). `pos` maps a message id (with or
    without a `#p` suffix) to its position in the user's message stream; a message not in `pos` falls back to the
    numeric order of its id (b<N>:m<M>)."""
    best, fb = -1, False
    for e in m.get("evidence") or []:
        p = None
        if pos:
            p = pos.get(e)
            if p is None:
                p = pos.get(base_id(e))
        if p is None:
            p, fb = _numeric_evidence(e), True
        best = max(best, p)
    return best, fb


def date_of(m: dict) -> str:
    return (m.get("recorded_at") or "")[:10]


def _when(m: dict) -> Optional[datetime]:
    s = (m.get("recorded_at") or "")[:19]
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def mem_no(mid: str) -> int:
    digits = re.findall(r"\d+", mid)
    return int(digits[-1]) if digits else 0


def union_find(edges: Iterable[tuple[str, str]]) -> dict[str, str]:
    """node -> root over undirected edges (only nodes that occur in an edge appear)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {x: find(x) for x in list(parent)}


# ------------------------------------------------------------------------------------------------ retrieval
def rank_memories(mat: np.ndarray, qvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(indices best first, scores of all rows). Ties keep the store order."""
    scores = np.asarray(mat, dtype=np.float32) @ np.asarray(qvec, dtype=np.float32)
    return np.argsort(-scores, kind="stable"), scores


def top_unique(mems: Sequence[dict], order: Sequence[int], scores: Sequence[float], n: int = TOP_N) -> tuple[list[str], int]:
    """The n best memories (all of the user's memories), then a memory whose normalized text equals an earlier one's
    is dropped; rank order kept. Returns (mids, number of duplicates dropped)."""
    out, seen, dropped = [], set(), 0
    for i in order[:n]:
        t = norm_text(mems[int(i)]["text"])
        if t in seen:
            dropped += 1
            continue
        seen.add(t)
        out.append(mems[int(i)]["mid"])
    return out, dropped


# ------------------------------------------------------------------------------------------------ the link view
@dataclass
class LinkView:
    """Memories of one user plus one arm's links. Built by `build_view`."""
    mem: dict
    key: dict                      # mid -> (recorded_at, max evidence stream position, mid number)
    comp: dict                     # mid -> tuple of the members of its supersession component, oldest first
    sup: list                      # (older, newer) retiring/supersession edges with both ends present
    weak_prev: dict = field(default_factory=dict)    # follower -> [predecessors]
    weak_next: dict = field(default_factory=dict)    # predecessor -> [followers]
    partners: dict = field(default_factory=dict)     # mid -> [conflict partners]
    pos_fallback: int = 0          # memories whose position fell back to the evidence id order
    dangling: int = 0              # links dropped because an end is not a memory of this user

    def members(self, mid: str) -> tuple:
        return self.comp.get(mid, (mid,))


def build_view(memories: Sequence[dict], supersessions: Iterable = (), successions: Iterable = (),
               conflicts: Iterable = (), pos: Optional[dict] = None) -> LinkView:
    """supersessions: dicts {superseded, successor} (E1's or E2b's confident links; `void` ones are skipped) or
    (older, newer) pairs; successions: dicts {predecessor, follower} or pairs (E2b's weak links); conflicts: dicts
    {a, b} or pairs. Components are over `supersessions` only."""
    mem = {m["mid"]: m for m in memories}
    key, fb = {}, 0
    for m in memories:
        p, used = evidence_pos(m, pos)
        fb += used
        key[m["mid"]] = (m.get("recorded_at") or "", p, mem_no(m["mid"]))
    dangling = 0

    def pairs(items, a, b, skip_void=False):
        nonlocal dangling
        out = []
        for it in items:
            if isinstance(it, dict):
                if skip_void and it.get("void"):
                    continue
                x, y = it[a], it[b]
            else:
                x, y = it
            if x in mem and y in mem and x != y:
                out.append((x, y))
            else:
                dangling += 1
        return out

    sup = pairs(supersessions, "superseded", "successor", skip_void=True)
    weak = pairs(successions, "predecessor", "follower")
    conf = pairs(conflicts, "a", "b")
    roots = union_find(sup)
    groups: dict[str, list[str]] = {}
    for x, r in roots.items():
        groups.setdefault(r, []).append(x)
    comp = {}
    for r, xs in groups.items():
        ordered = tuple(sorted(xs, key=lambda x: key[x]))
        for x in xs:
            comp[x] = ordered
    view = LinkView(mem=mem, key=key, comp=comp, sup=sup, pos_fallback=fb, dangling=dangling)
    for p, f in weak:
        view.weak_prev.setdefault(f, []).append(p)
        view.weak_next.setdefault(p, []).append(f)
    for a, b in conf:
        view.partners.setdefault(a, []).append(b)
        view.partners.setdefault(b, []).append(a)
    return view


# ------------------------------------------------------------------------------------------------ lines
@dataclass
class RLine:
    content: str
    mid: str                                   # the first TOP10 memory (rank order) that this line stands for
    score: float
    kind: str                                  # memory | timeline | chain | contradiction
    members: list = field(default_factory=list)    # memories whose text the line shows (oldest first)
    links: list = field(default_factory=list)      # store links (older, newer) with both ends shown
    weak: list = field(default_factory=list)       # (x, other, "earlier"|"later") notes appended
    covers: list = field(default_factory=list)     # TOP10 memories the line stands for

    def as_dict(self) -> dict:
        return {"content": self.content, "mid": self.mid, "score": self.score, "kind": self.kind,
                "members": list(self.members), "links": [list(x) for x in self.links],
                "weak": [list(x) for x in self.weak], "covers": list(self.covers)}


def _said(m: dict) -> str:
    return f"{m['text']} (said {date_of(m)})"


def line_n(view: LinkView, mid: str, score: float) -> RLine:
    m = view.mem[mid]
    return RLine(f"[Memory] {_said(m)}", mid, score, "memory", [mid], covers=[mid])


def render_n(view: LinkView, top: Sequence[str], scores: dict) -> list[RLine]:
    return [line_n(view, mid, scores[mid]) for mid in top]


def _shown(members: Sequence[str], cap: int = CAP) -> tuple[list[str], int]:
    shown = list(members)[-cap:]
    return shown, len(members) - len(shown)


def _links_among(view: LinkView, shown: Sequence[str]) -> list[tuple[str, str]]:
    s = set(shown)
    return sorted({(a, b) for a, b in view.sup if a in s and b in s}, key=lambda e: (view.key[e[0]], view.key[e[1]]))


def contradiction_line(view: LinkView, mid: str, partner: str, score: float) -> RLine:
    a, b = sorted((mid, partner), key=lambda x: view.key[x])
    ma, mb = view.mem[a], view.mem[b]
    content = f'{CONTRADICTION_HEAD} "{ma["text"]}" (said {date_of(ma)}); "{mb["text"]}" (said {date_of(mb)})'
    return RLine(content, mid, score, "contradiction", [a, b], covers=[mid, partner])


def timeline_line(view: LinkView, members: Sequence[str], mid: str, score: float, covers: Sequence[str]) -> RLine:
    shown, left = _shown(members)
    head = "[Memory timeline, oldest first" + (f"; {left} earlier left out" if left else "") + "]"
    entries = []
    for i, x in enumerate(shown):
        m = view.mem[x]
        last = i == len(shown) - 1
        entries.append(f"{m['text']} (said {date_of(m)}{', latest' if last else ''})")
    return RLine(f"{head} " + " -> ".join(entries), mid, score, "timeline", shown, _links_among(view, shown),
                 covers=list(covers))


def chain_line(view: LinkView, members: Sequence[str], mid: str, score: float, covers: Sequence[str]) -> RLine:
    shown, left = _shown(members)
    head = "[Memory update" + (f"; {left} earlier left out" if left else "") + "]"
    parts = []
    for i, x in enumerate(shown):
        m = view.mem[x]
        label = "now" if i == len(shown) - 1 else ("was" if i == 0 else "then")
        parts.append(f"{label}: {_said(m)}")
    return RLine(f"{head} " + "; ".join(parts), mid, score, "chain", shown, _links_among(view, shown),
                 covers=list(covers))


def _conflict_partner(view: LinkView, mid: str, covered: set) -> Optional[str]:
    for p in view.partners.get(mid, []):
        if p not in covered:
            return p
    return None


def render_t(view: LinkView, top: Sequence[str], scores: dict) -> list[RLine]:
    """All-timeline: a TOP10 memory in a supersession component gets one line (shared with the other TOP10 members
    of that component) listing ALL members, oldest first, the newest marked; a conflict partner of a TOP10 memory
    gets the CONTRADICTION line instead and is not repeated."""
    out: list[RLine] = []
    covered: set = set()
    for mid in top:
        if mid in covered:
            continue
        partner = _conflict_partner(view, mid, covered)
        if partner is not None:
            out.append(contradiction_line(view, mid, partner, scores[mid]))
            covered.update((mid, partner))
            continue
        members = view.members(mid)
        if len(members) == 1:
            out.append(line_n(view, mid, scores[mid]))
            covered.add(mid)
            continue
        cov = [x for x in top if x in set(members) and x not in covered]
        out.append(timeline_line(view, members, mid, scores[mid], cov))
        covered.update(members)
    return out


def _distance(view: LinkView, x: str, other: str) -> tuple:
    """How far `other` is from `x` in time (seconds), then in stream position, then by memory number."""
    tx, to = _when(view.mem[x]), _when(view.mem[other])
    secs = abs((tx - to).total_seconds()) if tx and to else float("inf")
    return (secs, abs(view.key[x][1] - view.key[other][1]), mem_no(other))


def weak_notes(view: LinkView, x: str, exclude: set) -> list[tuple[str, str, tuple]]:
    """Weak (succession) links attached to x: [(x, other, 'earlier'|'later', distance)] nearest in time first.
    `earlier` when the other end is older than x, `later` when it is newer; equal keys follow the link's roles
    (a predecessor is earlier, a follower is later)."""
    found: dict[str, str] = {}
    for p in view.weak_prev.get(x, []):          # x is the follower: the other end is its predecessor
        if p in exclude or p == x:
            continue
        found[p] = "later" if view.key[p] > view.key[x] else "earlier"
    for f in view.weak_next.get(x, []):          # x is the predecessor: the other end is its follower
        if f in exclude or f == x or f in found:
            continue
        found[f] = "earlier" if view.key[f] < view.key[x] else "later"
    notes = [(x, o, d, _distance(view, x, o)) for o, d in found.items()]
    notes.sort(key=lambda n: n[3])
    return [(a, b, c) for a, b, c, _ in notes]


def _append_notes(view: LinkView, line: RLine, retrieved: Sequence[str], exclude: set) -> RLine:
    cand = []
    for x in retrieved:
        for a, o, d in weak_notes(view, x, exclude):
            cand.append((_distance(view, a, o), a, o, d))
    cand.sort(key=lambda c: c[0])
    seen, picked = set(), []
    for dist, x, o, d in cand:
        if o in seen:
            continue
        seen.add(o)
        picked.append((x, o, d))
        if len(picked) == MAX_WEAK_NOTES:
            break
    text = line.content
    for x, o, d in picked:
        m = view.mem[o]
        text += f" Related {d} note, not replaced: {m['text']} (said {date_of(m)})."
    line.content = text
    line.weak = [tuple(p) for p in picked]
    return line


def render_s(view: LinkView, top: Sequence[str], scores: dict) -> list[RLine]:
    """Tri-state: a retiring-link component is a "was / then / now" chain (cap 5); a weak link never joins a chain,
    it is a note appended to the line of a retrieved memory at either end (at most 2, nearest in time first)."""
    out: list[RLine] = []
    covered: set = set()
    for mid in top:
        if mid in covered:
            continue
        partner = _conflict_partner(view, mid, covered)
        if partner is not None:
            out.append(contradiction_line(view, mid, partner, scores[mid]))
            covered.update((mid, partner))
            continue
        members = view.members(mid)
        if len(members) == 1:
            line = line_n(view, mid, scores[mid])
            retrieved = [mid]
            covered.add(mid)
        else:
            retrieved = [x for x in top if x in set(members) and x not in covered]
            line = chain_line(view, members, mid, scores[mid], retrieved)
            covered.update(members)
        out.append(_append_notes(view, line, retrieved, exclude=set(line.members)))
    return out


RENDERERS = {"N": render_n, "T": render_t, "S": render_s}


def render_arm(arm: str, view: LinkView, top: Sequence[str], scores: dict) -> list[RLine]:
    return RENDERERS[arm](view, top, scores)


def contents(lines: Sequence[RLine]) -> list[str]:
    return [l.content for l in lines]
