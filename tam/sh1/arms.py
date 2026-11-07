"""SH1 offline arms: the references the served Search is compared with (docs/SH1.md).

  off    `T0` = `fitw0 + userturn`, the service as S0 left it (tam.r2.arms.R2Expander with its defaults)
  tail   T0 + the R2 tail pack at pool 200 (R2's `P-pack` arm; `tam.r2.arms.pack_tail`, unchanged)
  dates  T0 whose every token count is that of the annotated text (DT1's `annotate_item`, relative kinds), and whose
         items carry the annotation: the assembler picks its rung, the baseline prefix and the cap's token bound from
         the text the reader will see (DT1 recommendation 1)
  both   the tail pack on top of that: the pack counts annotated tokens, then the list is annotated

The annotation here is `tam.dt1.resolver.annotate_item` itself, a different code path from the service's line-by-line
`tam.service.dates.Annotator`; their equality is tested. Anchors are the UTC dates of the prefixes; `unshifted` checks
that no user of the context is a date-only source read at UTC+8 (none of the four datasets is; the shifted anchor is
tested separately).
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Callable, Optional

from tam.dt1 import resolver as RS
from tam.dt1.resolver import date_only_shifted
from tam.r2.arms import R2Expander, pack_tail
from tam.service.dates import RELATIVE_KINDS
from tam.tier0v2 import FRAMING_TOKENS


def annotate_text(text: str) -> str:
    return RS.annotate_item(text, kinds=set(RELATIVE_KINDS))[0]


class AnnotatedTok:
    """tam.tier0v2.TokenCounter whose count is that of the annotated text."""

    def __init__(self, base):
        self.base = base
        self.enc = base.enc
        self._cache: dict = {}

    def __call__(self, text: str) -> int:
        n = self._cache.get(text)
        if n is None:
            n = self.base(annotate_text(text))
            if len(self._cache) > 200_000:
                self._cache.clear()
            self._cache[text] = n
        return n

    def exact(self, text: str) -> int:
        """Tokens of the annotated text, not cached (the pack's growing last item)."""
        return len(self.enc.encode(annotate_text(text), disallowed_special=()))


class Sh1Expander(R2Expander):
    """T0, optionally with the tail pack and the annotation."""

    def __init__(self, ctx, *, pack: bool = False, dates: bool = False):
        a2 = None
        if dates:
            a2 = copy.copy(ctx.a2)             # ctx.a2 is shared with other expanders on this context
        super().__init__(ctx, pool=200, pack=pack, a2=a2)
        self.dates = dates
        if dates:
            self.tok = AnnotatedTok(ctx.tok)
            self.a2.tok = self.tok
            self._encode: Callable[[str], int] = self.tok.exact
        else:
            self._encode = lambda s: len(self.tok.enc.encode(s, disallowed_special=()))

    def unshifted(self) -> bool:
        """No user of this context is a date-only source read at UTC+8 (so the UTC anchors are the right ones)."""
        by: dict = {}
        for m in self.ctx.data.msgs:
            by.setdefault(m.user_id, []).append(m.timestamp)
        return not any(date_only_shifted(ts) for ts in by.values())

    def assemble_with(self, uid: str, query: str, p, budget: int, X, top_k: int = 100) -> list:
        if p.strategy != "userturn":
            raise ValueError("SH1 arms run the user-turn strategy only")
        V, base, bp, blocking = self.base_for(uid, query, budget, top_k)
        R = self.capped(self.fused(V, X, [p.w]), bp, p, budget, blocking)
        return self.finish(R, budget, top_k)

    def finish(self, R: list, budget: int, top_k: int = 100) -> list:
        """The capped fused list R -> the list served: fit, the tail pack, the annotation."""
        items = self.a2._fit(R, top_k, budget)
        if self.pack:
            items = pack_tail(items, R, budget, top_k, self.tok, self._encode)
        if self.dates:
            items = [dataclasses.replace(it, content=annotate_text(it.content)) for it in items]
        return items

    def run_on(self, V: list, p, budget: int, top_k: int = 100) -> list:
        """The whole arm on a given vector list V = [(Msg, score)] (so that V can be the service's own candidate
        order, which settles ties in cosine): baseline prefix, user-turn fusion, cap, then `finish`."""
        base = self.a2._fit(V, top_k, budget)
        cum = n = 0
        bp: set = set()
        for it in base:
            t = self.tok(it.content) + FRAMING_TOKENS
            if cum + t > budget:
                break
            cum += t
            n += 1
            bp |= it.message_ids
        blocking = frozenset(base[n].message_ids) if n < len(base) else frozenset()
        X = [[(m, s) for m, s in V if m.role == "user"]]
        R = self.capped(self.fused(V, X, [p.w]), frozenset(bp), p, budget, blocking)
        return self.finish(R, budget, top_k)
