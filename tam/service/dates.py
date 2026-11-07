"""SH1: resolved dates in the served Search (docs/SH1.md, docs/DT1.md).

DT1 (`tam/dt1/resolver.py`) resolves relative time expressions ("yesterday", "two weeks ago", "last Saturday") against
the date of the message that holds them and writes the answer right after the phrase: `" [= <resolved>]"`. Relative
rules only (the answer-run set `RELATIVE_KINDS`; the "completion" rule that dates a bare "May 3" stays off). The anchor
is the date in the item's own `[YYYY-MM-DD HH:MM]` prefix, which is the UTC date of the stored timestamp, which is the
dataset's wall-clock date for LoCoMo and LongMemEval. Date-only sources read at UTC+8 (every timestamp at exactly
16:00:00 UTC, `date_only_shifted`) get the wall-clock date, one day later; the test is per user over all the user's
timestamps (`AnchorTracker`).

Three pieces, all pure but the template:

* `Annotator`: `tam.dt1.resolver.annotate_item` for the service's rendering, with the shifted anchor, a cheap trigger test
  so that lines without a trigger word never reach the resolver's big regex, and a line-by-line interface (`run`) for
  the tail pack, which counts the growing last item as annotated. Equal to `annotate_item(content, kinds=RELATIVE_KINDS)`
  when `shifted` is False (tested, and run over every message of the four datasets).
* `AnnotatedCounter`: the token counter the assembler uses while the flag is on. The assembler picks its ladder rung,
  the baseline prefix and the cap's token bound from the tokens of the annotated text, because that is what the reader
  gets (DT1 recommendation 1). Counts are cached by item key in a store the service owns.
* `AnchorTracker`: whether a user's timestamps are all 16:00:00 UTC. Learnt from one grouped TypeDB query per user
  (`user_said_at`) the first time a Search needs it, kept up to date by the Adds this process commits.
"""
from __future__ import annotations

import dataclasses
import re
import threading
from bisect import bisect_right
from itertools import accumulate
from datetime import date, timedelta
from typing import Any, Iterable, Optional, Sequence

from tam.dt1 import resolver as R
from tam.service import queries as Q
from tam.service.assemble import OutItem

# the answer-run set of scripts/dt1_answers.py: every resolver kind except "completion"
RELATIVE_KINDS = frozenset({
    "yesterday", "tomorrow", "last_night", "day_before_yesterday", "day_after_tomorrow", "last_weekday",
    "last_weekend", "this_weekend", "last_week", "next_week", "last_month", "next_month", "last_year",
    "next_year", "last_month_name", "last_season", "vague_ago", "n_days_ago", "n_weeks_ago", "n_months_ago",
    "n_years_ago"})

# A text can hold a relative expression of RELATIVE_KINDS only if it holds one of these words: every phrase of the
# resolver's pattern contains "yesterday", "tomorrow", "last", "next", "this past", "this weekend" or "ago". Tested on
# case-folded text with plain substring searches (a superset of the resolver's word-bounded, case-insensitive matches,
# and much faster than a regex over every line of every item).
_TRIGGERS = ("yesterday", "tomorrow", "last", "next", "this past", "this weekend", "ago")


def trigger_lines(text: str) -> set:
    """Indexes (in `text.split("\\n")`) of the lines that hold a trigger word. Case-folding keeps the number of
    newlines, so the folded text's lines are the text's lines."""
    low = text.casefold()
    hits = []
    for w in _TRIGGERS:
        i = low.find(w)
        while i != -1:
            hits.append(i)
            i = low.find(w, i + 1)
    if not hits:
        return set()
    starts = list(accumulate((len(x) + 1 for x in low.split("\n")), initial=0))
    return {bisect_right(starts, h) - 1 for h in hits}


_SHIFT_HOURS = 8


def _anchor(m: "re.Match", shifted: bool) -> Optional[date]:
    try:
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    if shifted and int(m.group(4)) + _SHIFT_HOURS >= 24:   # + 8 hours crosses midnight
        d += timedelta(days=1)
    return d


class Annotator:
    """`annotate_item` with an optional +8 hours anchor shift (`shifted`) and a line interface."""

    __slots__ = ("shifted",)

    def __init__(self, shifted: bool = False):
        self.shifted = bool(shifted)

    def run(self, text: str, anchor: Optional[date] = None) -> tuple[str, Optional[date]]:
        """Annotate `text` line by line, as `annotate_item` does: a line that starts with `[YYYY-MM-DD HH:MM] ` sets
        the anchor, every line after it belongs to that date, lines before any prefix are left alone. `anchor` is the
        date in force before the first line (None for a whole item). Returns the new text and the date in force after
        the last line (what a following line without a prefix would be dated with)."""
        return self._run(text, anchor, trigger_lines(text))

    def _run(self, text: str, anchor: Optional[date], trig: set) -> tuple[str, Optional[date]]:
        # only the lines holding a trigger word reach the resolver (a trigger never spans a newline: the resolver's
        # phrases are joined by single spaces)
        out = []
        for k, line in enumerate(text.split("\n")):
            m = R._PREFIX.match(line)
            head = ""
            if m:
                a = _anchor(m, self.shifted)
                if a is not None:
                    anchor = a
                    head, line = line[:m.end()], line[m.end():]
            if k in trig and anchor is not None:
                line = R.annotate(line, anchor, kinds=RELATIVE_KINDS)[0]
            out.append(head + line)
        return "\n".join(out), anchor

    def __call__(self, text: str) -> str:
        trig = trigger_lines(text)
        if not trig:     # nothing to annotate: the text as it is (most items)
            return text
        return self._run(text, None, trig)[0]


def annotate_items(items: Sequence[OutItem], annotator: Annotator) -> list[OutItem]:
    """The items with annotated content (ids, scores, times and keys unchanged). Notice items are not message text and
    are left alone."""
    out = []
    for it in items:
        if it.id.startswith("ntc_"):
            out.append(it)
            continue
        text = annotator(it.content)
        out.append(it if text == it.content else dataclasses.replace(it, content=text))
    return out


class AnnotatedCounter:
    """The assembler's token counter while TAM_DATES is on: `counter(item)` is the o200k_base token count of the item's
    content as annotated, cached in `store` (a dict the service keeps across Searches) by (shifted, item key);
    `count_text(text)` counts text as given (callers hand it text that is already annotated)."""

    def __init__(self, base: Any, annotator: Annotator, store: dict, max_entries: int = 500_000):
        self.base, self.annotator, self.store, self._max = base, annotator, store, max_entries
        self.enc = base.enc
        self.hits = self.misses = 0

    def count_text(self, text: str) -> int:
        return self.base.count_text(text)

    def __call__(self, item: OutItem) -> int:
        k = (self.annotator.shifted, *item.key)
        n = self.store.get(k)
        if n is not None:
            self.hits += 1
            return n
        self.misses += 1
        n = self.base.count_text(self.annotator(item.content))
        if len(self.store) >= self._max:
            self.store.clear()
        self.store[k] = n
        return n


# ------------------------------------------------------------------------------------------------ anchors per user
def at_16_utc(said_at: str) -> bool:
    """TypeDB datetime text ('2023-05-20T16:00:00.000000000') -> is it exactly 16:00:00 UTC (the signature of midnight
    read at UTC+8)? The test of `tam.dt1.resolver.date_only_shifted` on one timestamp."""
    return said_at[11:19] == "16:00:00" and not said_at[19:].strip(".0")


class AnchorTracker:
    """Per user: how many timestamps are stored and whether they are all at 16:00:00 UTC (`date_only_shifted`).
    Unknown until `learn` (the first Search that needs it); then `note_add` keeps it current. An Add that lands while
    a scan is running makes that scan's answer stale, and `learn` refuses it (the next Search scans again)."""

    def __init__(self, max_users: int = 200_000):
        self._mu = threading.Lock()
        self._state: dict[str, tuple[int, bool]] = {}
        self._gen: dict[str, int] = {}
        self._max = max_users

    def shifted(self, uid: str) -> Optional[bool]:
        """True / False when known, None when the user has not been scanned."""
        with self._mu:
            st = self._state.get(uid)
        return None if st is None else (st[0] > 0 and st[1])

    def generation(self, uid: str) -> int:
        with self._mu:
            return self._gen.get(uid, 0)

    def learn(self, uid: str, rows: Iterable[tuple[str, int]], generation: int) -> bool:
        """(time text, number of messages at that time) for all of the user's timed messages, scanned when the
        generation was `generation`. Returns False when an Add landed meanwhile (nothing is stored)."""
        n, all16 = 0, True
        for t, c in rows:
            n += c
            all16 = all16 and at_16_utc(t)
        with self._mu:
            if self._gen.get(uid, 0) != generation:
                return False
            if len(self._state) >= self._max:
                self._state.clear()
                self._gen.clear()
            self._state[uid] = (n, all16)
        return True

    def note_add(self, uid: str, said_ats: Iterable[Optional[str]], fresh: bool = False) -> None:
        """A committed Add's timestamps (TypeDB datetime text, None for a message without one). `fresh`: this Add
        created the user's space, so these are all the user's timestamps and nothing needs scanning."""
        ts = [t for t in said_ats if t]
        all16 = all(at_16_utc(t) for t in ts)
        with self._mu:
            self._gen[uid] = self._gen.get(uid, 0) + 1
            st = self._state.get(uid)
            if fresh:
                if len(self._state) >= self._max:
                    self._state.clear()
                    self._gen.clear()
                self._state[uid] = (len(ts), all16)
            elif st is not None and ts:
                self._state[uid] = (st[0] + len(ts), st[1] and all16)


# ------------------------------------------------------------------------------------------------ TypeDB
USER_TIMES = Q.define_template(
    "user_said_at", "read", "$u: string",
    "match " + Q.SPACE + " $_ isa ownership, links (owner: $sp, owned: $m); $m isa chat_source, has said_at $t; "
    "reduce $n = count groupby $t;",
    "the distinct timestamps of a user's messages with how many messages carry each (the date-anchor test)")
Q.DRY_RUN_EXTRA.append(lambda u, sk, rec: [("user_said_at", [{"u": u}], None, None)])


def read_times(rows: Iterable[dict]) -> list[tuple[str, int]]:
    return [(r["t"], int(r["n"])) for r in rows if r.get("t")]
