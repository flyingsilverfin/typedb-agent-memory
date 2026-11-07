"""S0: the "user turns first" prior in the served Search (docs/S0.md).

The offline arm is A2 `fitw0` + the no-graph `userturn` control of docs/NIGHT_GRAPH.md (tam/graph/expand.py,
`Expander.userturn`, `merge`, `capped`, `search`). Given the vector candidates V (exact cosine, top 200, in cosine
order), it:

1. builds the baseline list the service serves without the prior (the fit assembler on V) and takes its reading
   prefix: the items that fit the reader's budget, the messages they hold (`base_prefix`), and the first item that
   did not fit (`blocking`);
2. fuses V with U, the same list restricted to the user's own turns, by weighted reciprocal rank fusion
   (weights 1 and `w`, k = 60, ties in order of first appearance, V first);
3. keeps at most `cap` messages outside the baseline prefix in the place fusion gave them (and only while their
   tokens, with framing, stay within `cap_frac` of the budget); moves the others behind the last prefix message,
   with the blocking item right after the prefix block (`cap_new`);
4. runs the fit assembler on that list.

`w` and `cap` are the cross-fitted choices per reader budget of docs/NIGHT_GRAPH.md (BEAM 100K and 1M): w 1 / cap 100
at 8,192 tokens, w 0.5 / cap 100 at 32,768, w 0.25 / cap 20 at 117,760 (`USERTURN_BY_BUDGET`: the first row whose
budget bound is at least the reader's budget). TAM_USERTURN_W and TAM_USERTURN_CAP override both.

One deliberate difference from the arm: "in the baseline prefix" is decided per stored message. The arm decides it per
evidence id, where the parts of a long turn that the benchmark loaders split share one id; the service stores the parts
as separate messages and has no such id (docs/S0.md, "split turns").

This module is pure (no TypeDB, no tokenizer of its own): core.py fetches rows and runs the assembler. It also
registers `<name>_spk` copies of the fetch_messages_meta templates that return the speaker as well, because the
prior needs the role of every vector candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

from tam.forget import scope as FS   # noqa: F401  (registers the live templates this module derives from)
from tam.service import queries as Q
from tam.service.assemble import (FIT_LADDER, FitResult, OutItem, Row, SessionLayout, assemble_fit, pack_id,
                                  single_item, weighted_rrf)

USER = "user"
# (largest reader budget the row applies to, w, cap), widest budget last; None = no bound
USERTURN_BY_BUDGET: tuple[tuple[Optional[int], float, int], ...] = (
    (16_384, 1.0, 100),
    (65_536, 0.5, 100),
    (None, 0.25, 20),
)


@dataclass(frozen=True)
class UserTurnParams:
    w: float            # RRF weight of the user-turn list (the vector list has weight 1)
    cap: int            # new messages (outside the baseline prefix) that may keep their fused place
    cap_frac: float = 1.0   # ... while their tokens stay within this share of the reader's budget

    def as_dict(self) -> dict:
        return {"w": self.w, "cap": self.cap, "cap_frac": self.cap_frac}


def params_for_budget(budget: int, w: Optional[float] = None, cap: Optional[int] = None) -> UserTurnParams:
    """The offline arm's parameters for a reader's budget (USERTURN_BY_BUDGET), with optional overrides."""
    for bound, bw, bcap in USERTURN_BY_BUDGET:
        if bound is None or budget <= bound:
            return UserTurnParams(bw if w is None else w, bcap if cap is None else cap)
    raise AssertionError("unreachable")


# ------------------------------------------------------------------------------------------------ ranking
def merge_user_turns(cands: Sequence[tuple[Row, float]], p: UserTurnParams, k: int = 60) \
        -> list[tuple[Row, float]]:
    """V (cands, vector order) fused with its user turns: weighted RRF of [V, U] with weights (1, w). Scores are the
    fused scores. Ties keep V's order, as the arm's `Expander.fused`."""
    by = {r.mid: r for r, _ in cands}
    fused = weighted_rrf([[r.mid for r, _ in cands], [r.mid for r, _ in cands if r.speaker == USER]],
                         (1.0, p.w), k)
    return [(by[mid], s) for mid, s in fused]


def baseline_prefix(items: Sequence[OutItem], budget: int, tok: Callable[[OutItem], int], framing: int,
                    members: Callable[[OutItem], Sequence[str]]) -> tuple[frozenset, frozenset]:
    """(messages of the items that fit the reader's budget, messages of the first item that did not): the arm's
    `base_for`. Items are taken in order while the running tokens, with framing, stay within the budget."""
    cum = n = 0
    prefix: set = set()
    for it in items:
        t = tok(it) + framing
        if cum + t > budget:
            break
        cum += t
        n += 1
        prefix.update(members(it))
    blocking = frozenset(members(items[n])) if n < len(items) else frozenset()
    return frozenset(prefix), blocking


def cap_new(R: Sequence[tuple[Row, float]], base_prefix: frozenset, blocking: frozenset, p: UserTurnParams,
            budget: int, tok_row: Callable[[Row], int], framing: int) -> tuple[list[tuple[Row, float]], dict]:
    """The arm's `Expander.capped`. Returns (the reordered list, counts {"new": kept, "moved": n})."""
    keep, moved = [], []
    n_new = tok_new = 0
    last_base = max((r for r, (m, _) in enumerate(R) if m.mid in base_prefix), default=-1)
    for r, (m, s) in enumerate(R):
        if m.mid in base_prefix or r > last_base:
            keep.append((m, s))
            continue
        t = tok_row(m) + framing
        if m.mid not in blocking and n_new < p.cap and tok_new + t <= p.cap_frac * budget:
            n_new += 1
            tok_new += t
            keep.append((m, s))
        else:
            moved.append((m, s))
    counts = {"new": n_new, "moved": len(moved)}
    idx = max((i for i, (m, _) in enumerate(keep) if m.mid in base_prefix), default=-1)
    head, tail = keep[:idx + 1], keep[idx + 1:]
    if not moved and not any(m.mid in blocking for m, _ in tail):
        return keep, counts
    blk = [x for x in moved + tail if x[0].mid in blocking]
    return (head + blk + [x for x in moved if x[0].mid not in blocking]
            + [x for x in tail if x[0].mid not in blocking]), counts


@dataclass
class PriorResult:
    fit: FitResult           # the list to serve
    base: FitResult          # the list the service serves without the prior (its reading prefix is the cap's anchor)
    top_score: float         # the best fused score (what a notice item carries)
    counts: dict             # cap_new's {"new": kept, "moved": n}
    user_turns: int          # candidates that are the user's own turns
    ranked: Optional[list] = None   # the capped fused list the fit ran on: what the tail pack walks (SH1)


def rank_with_prior(cands: Sequence[tuple[Row, float]], p: UserTurnParams, *, rrf_k: int, top_k: int, budget: int,
                    tok: Callable[[OutItem], int], framing: int,
                    prepare: Callable[..., None], layouts: Mapping[str, SessionLayout],
                    member: Callable[[str, int], Row], item_mids: Callable[[OutItem], Sequence[str]]) -> PriorResult:
    """The arm end to end over the vector candidates (V, in vector order, speakers set). `prepare(*seed_lists)` must
    make `layouts` and `member` ready for the windows of those seeds (the caller fetches); `item_mids(item)` names the
    messages an assembled item holds. Everything else is pure."""
    merged = merge_user_turns(cands, p, rrf_k)
    top = FIT_LADDER[0]
    base_seeds = list(cands[:top])
    prepare(base_seeds, merged[:top])
    base = assemble_fit(cands, base_seeds, layouts, member, top_k, budget, tok, framing=framing)
    prefix, blocking = baseline_prefix(base.items, budget, tok, framing, item_mids)
    ranked, counts = cap_new(merged, prefix, blocking, p, budget, lambda r: tok(single_item(r, 0.0)), framing)
    seeds = ranked[:top]
    prepare(seeds)   # a no-op unless the capped order brought in a seed neither earlier list had
    fit = assemble_fit(ranked, seeds, layouts, member, top_k, budget, tok, framing=framing)
    return PriorResult(fit, base, merged[0][1] if merged else 0.0, counts,
                       sum(1 for r, _ in cands if r.speaker == USER), ranked)


# ------------------------------------------------------------------------------------------------ tail pack (SH1)
def pack_tail(items: Sequence[OutItem], ranked: Sequence[tuple[Row, float]], budget: int, top_k: int, tok,
              framing: int, item_mids: Callable[[OutItem], Sequence[str]], annotate=None) \
        -> tuple[list[OutItem], int, Optional[int]]:
    """The R2 "P-pack" top-up (docs/R2.md; offline `tam.r2.arms.pack_tail`, which this reproduces): when the list holds
    `top_k` items and its whole token count (with `framing` per item) is within `budget`, the last item is extended
    with the next-ranked messages of `ranked` (the capped fused list) that no item holds yet, each rendered as
    `[date] content` on its own line, greedily in that order, a message being skipped when it does not fit, until the
    budget is used. The item count and the earlier items are unchanged and the list stays within the budget (the
    last item's tokens are counted exactly). The extended item gets the id `pack_<base>+<message>+...`
    (assemble.pack_id), keeps the score and time of the item it extends, and holds `n_messages` more.

    `tok` is the assembler's token counter (callable on an OutItem, `count_text` on text). With `annotate` (a
    dates.Annotator) every token count is that of the annotated text, the text the reader will see; the returned item
    holds the raw text and the caller annotates the list as it does for any other item.
    Returns (items, messages appended, tokens of the whole list with framing or None when nothing was appended)."""
    items = list(items)
    if len(items) < top_k or not items:
        return items, 0, None
    sizes = [tok(it) + framing for it in items]
    total = sum(sizes)
    if total > budget:
        return items, 0, None
    last = items[-1]
    rest_total = total - sizes[-1]
    covered: set = set()
    for it in items:
        covered.update(item_mids(it))
    raw = last.content
    shown, anchor = annotate.run(raw) if annotate is not None else (raw, None)
    slack = budget - total
    added: list[str] = []
    last_n = sizes[-1] - framing
    for row, _ in ranked:
        if slack <= 2:
            break
        if row.mid in covered:
            continue
        line = row.rendered
        sline, anchor2 = annotate.run(line, anchor) if annotate is not None else (line, anchor)
        if tok.count_text(sline) > slack + 3:    # cannot fit even if the join saves a token or two
            continue
        cand = shown + "\n" + sline
        n = tok.count_text(cand)
        if rest_total + n + framing > budget:
            continue
        raw += "\n" + line
        shown, anchor, last_n = cand, anchor2, n
        slack = budget - (rest_total + n + framing)
        covered.add(row.mid)
        added.append(row.mid)
    if not added:
        return items, 0, None
    pid = pack_id(last.id, added)
    items[-1] = OutItem(pid, raw, last.score, last.created_at, ("pack", pid), last.n_messages + len(added))
    return items, len(added), rest_total + last_n + framing


# ------------------------------------------------------------------------------------------------ templates
SPK_SUFFIX = "_spk"
_META_FROM = "has content $c, has seq $s;"
_META_TO = "has content $c, has seq $s, has speaker $spk;"
_SEL_FROM = "select $mid, $c, $t, $s, $sk;"
_SEL_TO = "select $mid, $c, $t, $s, $sk, $spk;"


def _register_speaker_templates() -> list[str]:
    """fetch_messages_meta (and its live variants) with the message's speaker: `<name>_spk`, same parameters."""
    names = []
    for name in [n for n in list(Q.LIBRARY) if n.startswith("fetch_messages_meta") and not n.endswith(SPK_SUFFIX)]:
        t = Q.LIBRARY[name]
        if t.text.count(_META_FROM) != 1 or t.text.count(_SEL_FROM) != 1:
            raise RuntimeError("template %s changed shape; update tam/service/prior.py" % name)
        new = name + SPK_SUFFIX
        if new in Q.LIBRARY:
            continue
        decl, body = t.text.split("; ", 1)   # "given $u: string, ...; match ..."
        Q.define_template(new, t.kind, decl[len("given "):], body.replace(_META_FROM, _META_TO)
                          .replace(_SEL_FROM, _SEL_TO), t.doc + " (with the speaker)")
        if name in FS.FORGET_TEMPLATES:   # live variants need the retraction schema: skipped when forget is off
            FS.FORGET_TEMPLATES.append(new)
        names.append(new)
    return names


def meta_template(base: Q.Template) -> Q.Template:
    """The speaker-returning twin of a fetch_messages_meta template."""
    return Q.LIBRARY[base.name + SPK_SUFFIX]


def _dry_run(u: str, sk: str, rec: str) -> list:
    """Dry-run steps (after the forget plan, in the same uncommitted transaction): the twins run like their originals,
    without a row-count expectation for the live ones (which messages are hidden depends on that plan's last step)."""
    mids = [{"u": u, "mid": u + "-m1"}, {"u": u, "mid": u + "-m3"}, {"u": u, "mid": "nope"}]
    plan: list = [("fetch_messages_meta_spk", mids, None, 2)]
    none = FS.eng_params([])
    for name in REGISTERED:
        if name == "fetch_messages_meta_spk":
            continue
        eng = "_eng" in name
        plan.append((name, [dict(none, **r) if eng else r for r in mids], None, None))
    return plan


REGISTERED = _register_speaker_templates()
Q.DRY_RUN_EXTRA.append(_dry_run)
