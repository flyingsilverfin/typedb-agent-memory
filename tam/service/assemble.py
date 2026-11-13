"""Search assembly: how the fused ranking becomes Search items.

Two modes (`ServiceConfig.assembly`, env TAM_ASSEMBLY):

* `msg`: one item per message in fused order (Stage 1, the soak's configuration).
* `fit` (default): the Stage 2 budget-aware window assembler, the offline arm A2 `fit` (tam/arms/backbone.py,
  docs/STAGE2.md). Each of the top-N fused seeds brings its +-1 neighbours of the same session; windows that overlap
  or touch in a session merge into one span, which keeps the earlier seed's rank and score; every span is ONE item;
  the list is then filled with single messages in fused order (skipping messages a span already holds) up to top_k.
  N is the widest rung of FIT_LADDER (100, 50, 20, 10, 5, 0) whose whole list fits the reader's budget: o200k_base
  tokens of every item's content (special-token text counted as plain text) plus FRAMING_TOKENS per item, at most
  the answer budget (AML's reader keeps 117,760 tokens). Seeds 0 is the single-message list.

Positions are positions inside a session: a session's messages in `seq` order (the order the service committed them,
which is the platform's order when one Add per user is in flight). `SessionLayout` maps seq to position and back, so
sessions that were written interleaved with other sessions still get their true neighbours.

This module is pure (no TypeDB): the service fetches rows and layouts, the functions here decide the items. Content
of a multi-message item puts one message per line, with the "[YYYY-MM-DD HH:MM] " prefix on the first line and again
whenever the day changes. Item ids: "msg_<message_id>" for one message, "win_<first message_id>_<last message_id>"
for a window (stable: a window's members are fixed once its last message exists, since seq only grows).
"""
from __future__ import annotations

import bisect
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

FIT_LADDER = (100, 50, 20, 10, 5, 0)   # seed counts tried, widest first (as tam/arms/backbone.py)
WINDOW_RADIUS = 1                      # +-1 same-session neighbours per seed
FRAMING_TOKENS = 4                     # per-item allowance, as tam/tier0v2.py
AML_ANSWER_BUDGET = 117_760            # AML's answer-context input budget (the reader's hard limit)
DEFAULT_ANSWER_BUDGET = 32_768         # what Search fills: gpt-4o-mini answers worse at ~100k tokens (docs/P1.md)
ASSEMBLIES = ("msg", "fit")


# ------------------------------------------------------------------------------------------------ ids and rendering
def render_time(said_at: Optional[str]) -> tuple[str, Optional[str]]:
    """TypeDB datetime text ('2023-05-20T02:21:00.123000000') -> ('[2023-05-20 02:21] ', '2023-05-20T02:21:00.123Z')."""
    if not said_at:
        return "", None
    day, _, rest = said_at.partition("T")
    hhmmss, _, frac = rest.partition(".")
    prefix = "[%s %s] " % (day, hhmmss[:5])
    ms = (frac + "000")[:3] if frac else "000"
    iso = "%sT%s%sZ" % (day, hhmmss, "" if ms == "000" else "." + ms)
    return prefix, iso


def public_id(mid: str) -> str:
    return "msg_" + mid


def window_id(first_mid: str, last_mid: str) -> str:
    return "win_%s_%s" % (first_mid, last_mid)


PACK_PREFIX = "pack_"
PACK_SEP = "+"


def pack_id(base_id: str, extras: Sequence[str]) -> str:
    """The id of a packed item (SH1 tail pack): the last item of the list (its own id, `msg_<m>` or `win_<a>_<b>`)
    followed by every message appended to it, in the order they were appended: pack_<m>+<e1>+<e2> or
    pack_<a>_<b>+<e1>+... Like a window id it names the messages the item holds, so the replay's owner check
    (`/admin/owner`) and the hidden-message guard see all of them."""
    if not base_id.startswith(("msg_", "win_")):
        raise ValueError("a packed item extends a msg_ or win_ item, not %r" % base_id)
    return PACK_PREFIX + PACK_SEP.join([base_id[4:], *extras])


def parse_pack(pid: str) -> tuple[list[str], list[str]]:
    """pack_<base>+<e1>+... -> ([base message ids: one, or the window's first and last], [appended message ids])."""
    if not pid.startswith(PACK_PREFIX):
        raise ValueError("not a packed item id: %r" % pid)
    base, *extras = pid[len(PACK_PREFIX):].split(PACK_SEP)
    return base.split("_") if "_" in base else [base], extras


def item_message_ids(pid: str) -> list[str]:
    """The internal message ids an item id names: msg_<m> -> [m]; win_<a>_<b> -> [a, b] (first and last member);
    pack_<base>+<e>... -> the base's ids, then every appended message. Anything else is returned as is (ids without
    a prefix are internal ids)."""
    if pid.startswith("msg_"):
        return [pid[4:]]
    if pid.startswith("win_"):
        a, sep, b = pid[4:].partition("_")
        if sep and a and b:
            return [a, b]
    if pid.startswith(PACK_PREFIX):
        base, extras = parse_pack(pid)
        return base + extras
    if pid.startswith("vg_"):   # a version-group block (tam/service/vg.py): vg_<message_id>+<message_id>...
        return [m for m in pid[3:].split("+") if m]
    return [pid]


@dataclass(frozen=True)
class Row:
    """One stored message as Search sees it."""
    mid: str
    content: str
    said_at: Optional[str]     # TypeDB datetime text, None when the Add had no timestamp
    seq: int
    session: str               # session_key
    speaker: str = ""          # role of the speaker ("user", "assistant", ...); set only where the prior needs it (S0)

    @property
    def prefix(self) -> str:
        return render_time(self.said_at)[0]

    @property
    def rendered(self) -> str:
        return self.prefix + self.content


def render_block(rows: Sequence[Row]) -> str:
    """Several messages as one item's content (tam/arms/backbone.py render_block)."""
    parts = []
    prev = None
    for r in rows:
        pre = r.prefix
        day = pre[:11]
        parts.append((pre if day != prev else "") + r.content)
        prev = day
    return "\n".join(parts)


@dataclass
class OutItem:
    id: str
    content: str
    score: float
    created_at: Optional[str]
    key: tuple                 # token-count cache key: (mid,) or (first mid, last mid)
    n_messages: int = 1

    def reply(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "content": self.content, "score": round(self.score, 6)}
        if self.created_at:
            d["created_at"] = self.created_at
        return d


def single_item(row: Row, score: float) -> OutItem:
    prefix, iso = render_time(row.said_at)
    return OutItem(public_id(row.mid), prefix + row.content, score, iso, (row.mid,))


def window_item(rows: Sequence[Row], score: float) -> OutItem:
    if len(rows) == 1:
        return single_item(rows[0], score)
    times = [r.said_at for r in rows if r.said_at]
    return OutItem(window_id(rows[0].mid, rows[-1].mid), render_block(rows), score,
                   render_time(min(times))[1] if times else None, (rows[0].mid, rows[-1].mid), len(rows))


# ------------------------------------------------------------------------------------------------ sessions
class SessionLayout:
    """One session's messages in seq order. Contiguous sessions (seqs lo..lo+n-1, the usual case) need only (lo, n);
    otherwise the sorted seq list."""

    __slots__ = ("lo", "n", "seqs")

    def __init__(self, lo: int, n: int, seqs: Optional[Sequence[int]] = None):
        self.lo, self.n = lo, n
        self.seqs = list(seqs) if seqs is not None else None
        if self.seqs is not None and (len(self.seqs) != n or self.seqs != sorted(self.seqs)):
            raise ValueError("seqs must be sorted and n long")

    @classmethod
    def from_seqs(cls, seqs: Iterable[int]) -> "SessionLayout":
        ss = sorted(seqs)
        if not ss:
            raise ValueError("empty session")
        if ss[-1] - ss[0] + 1 == len(ss):
            return cls(ss[0], len(ss))
        return cls(ss[0], len(ss), ss)

    def pos(self, seq: int) -> int:
        if self.seqs is None:
            p = seq - self.lo
            if not 0 <= p < self.n:
                raise KeyError(seq)
            return p
        p = bisect.bisect_left(self.seqs, seq)
        if p == self.n or self.seqs[p] != seq:
            raise KeyError(seq)
        return p

    def seq(self, pos: int) -> int:
        if not 0 <= pos < self.n:
            raise IndexError(pos)
        return self.lo + pos if self.seqs is None else self.seqs[pos]

    def seq_range(self, lo: int, hi: int) -> tuple[int, int]:
        """The seq bounds of positions lo..hi (inclusive)."""
        return self.seq(lo), self.seq(hi)


@dataclass
class Span:
    session: str
    lo: int          # positions in the session, inclusive
    hi: int
    score: float


def build_spans(seeds: Sequence[tuple[str, int, float]], layouts: Mapping[str, SessionLayout], top_k: int,
                radius: int = WINDOW_RADIUS) -> list[Span]:
    """Seeds (session, position, score) in fused order -> merged spans, exactly as the arm's `_windows`: each seed's
    window [pos - radius, pos + radius] clipped to its session joins the first span of the same session it overlaps or
    touches (and then folds in any later span the grown span now touches), otherwise opens a new span unless top_k
    spans exist already."""
    spans: list[Span] = []
    for sess, pos, score in seeds:
        n = layouts[sess].n
        lo, hi = max(0, pos - radius), min(n - 1, pos + radius)
        target = None
        for sp in spans:
            if sp.session == sess and lo <= sp.hi + 1 and hi >= sp.lo - 1:
                target = sp
                break
        if target is None:
            if len(spans) >= top_k:
                continue
            spans.append(Span(sess, lo, hi, score))
            continue
        target.lo, target.hi = min(target.lo, lo), max(target.hi, hi)
        changed = True
        while changed:
            changed = False
            for sp in spans:
                if sp is not target and sp.session == sess and sp.lo <= target.hi + 1 and sp.hi >= target.lo - 1:
                    target.lo, target.hi = min(target.lo, sp.lo), max(target.hi, sp.hi)
                    spans.remove(sp)
                    changed = True
                    break
    return spans


# ------------------------------------------------------------------------------------------------ tokens
class TokenCounter:
    """o200k_base token counts as tam/tier0v2.py counts them (special-token text is plain text), cached by item key
    (a message id, or a window's first and last message id: their content never changes)."""

    def __init__(self, max_entries: int = 500_000):
        import tiktoken  # loaded at service start in fit mode: a missing vocabulary fails fast, never approximates
        self.enc = tiktoken.get_encoding("o200k_base")
        self._cache: dict[tuple, int] = {}
        self._max = max_entries
        self._mu = threading.Lock()
        self.hits = self.misses = 0

    def count_text(self, text: str) -> int:
        return len(self.enc.encode(text, disallowed_special=()))

    def __call__(self, item: OutItem) -> int:
        n = self._cache.get(item.key)
        if n is not None:
            self.hits += 1
            return n
        self.misses += 1
        n = self.count_text(item.content)
        with self._mu:
            if len(self._cache) >= self._max:
                self._cache.clear()
            self._cache[item.key] = n
        return n


# ------------------------------------------------------------------------------------------------ assembly
@dataclass
class FitResult:
    items: list[OutItem]
    seeds: int           # the ladder rung chosen
    tokens: int          # tokens of the whole list, with framing (as the budget check counts them)
    fits: bool           # False when even single messages exceed the budget (the reader keeps a prefix)
    tried: int           # rungs tried


def assemble_messages(rows: Iterable[tuple[Row, float]], top_k: int) -> list[OutItem]:
    out: list[OutItem] = []
    for row, score in rows:
        if len(out) >= top_k:
            break
        out.append(single_item(row, score))
    return out


def assemble_fit(rows: Iterable[tuple[Row, float]], seeds: Sequence[tuple[Row, float]],
                 layouts: Mapping[str, SessionLayout], member: Callable[[str, int], Row], top_k: int, budget: int,
                 tok: Callable[[OutItem], int], *, framing: int = FRAMING_TOKENS,
                 ladder: Sequence[int] = FIT_LADDER, radius: int = WINDOW_RADIUS) -> FitResult:
    """The arm's `_fit`. `rows` iterates the fused candidates (owned messages, fused order) and may fetch lazily;
    `seeds` is its head (at least max(ladder) long, or all of it); `member(session, seq)` returns a stored message of
    a span (the caller fetched every member of the widest rung's spans, which hold every narrower rung's spans)."""
    seed_pos = [(r.session, layouts[r.session].pos(r.seq), s) for r, s in seeds]
    items: list[OutItem] = []
    total = 0
    for k, n in enumerate(ladder):
        spans = build_spans(seed_pos[:n], layouts, top_k, radius)
        items = []
        covered: set = set()
        for sp in spans:
            lay = layouts[sp.session]
            members = [member(sp.session, lay.seq(p)) for p in range(sp.lo, sp.hi + 1)]
            items.append(window_item(members, sp.score))
            covered.update((sp.session, m.seq) for m in members)
        if len(items) < top_k:
            for row, score in rows:
                if len(items) >= top_k:
                    break
                key = (row.session, row.seq)
                if key not in covered:
                    covered.add(key)
                    items.append(single_item(row, score))
        total = 0
        for it in items:
            total += tok(it) + framing
            if total > budget:
                break
        if total <= budget:
            return FitResult(items, n, total, True, k + 1)
    total = sum(tok(it) + framing for it in items)
    return FitResult(items, ladder[-1], total, total <= budget, len(ladder))


def weighted_rrf(lists: Sequence[Sequence[str]], weights: Sequence[float], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion with a weight per list: score(id) = sum of w / (k + rank), rank from 1. Ties keep the
    order of first appearance (vector list first). Weights (1, 1) give exactly the service's Stage 1 `rrf`."""
    score: dict[str, float] = {}
    order: dict[str, int] = {}
    for lst, w in zip(lists, weights):
        for rank, mid in enumerate(lst, start=1):
            score[mid] = score.get(mid, 0.0) + w / (k + rank)
            order.setdefault(mid, len(order))
    return sorted(score.items(), key=lambda kv: (-kv[1], order[kv[0]]))
