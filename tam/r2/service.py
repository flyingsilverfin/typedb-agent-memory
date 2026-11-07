"""R2 served variant of the tail pack (docs/R2.md, P-pack), outside tam/service: nothing there is edited.

`install()` wraps `tam.service.prior.rank_with_prior` (which `MemoryService._search_fit_userturn` calls through the module)
so that, after the unchanged user-turn pipeline, the final list gets the same top-up as the offline arm
(`tam.r2.arms.pack_tail`): if the list has `top_k` items and fits the reader's budget, the last item is extended with
the next-ranked candidates of the capped fused list that no item holds yet, as '[date] content' lines, greedily, a
candidate being skipped when it does not fit, until the budget is used. The item id, the message count and the token-count
cache key of the last item are left unchanged (so the service's guards and token cache are not confused); the extra
messages come from the candidates the live templates already returned (hidden messages are excluded there).

Environment (read by `install_from_env`, used by scripts/r2_service.py): TAM_R2_TAIL_PACK=1 turns the pack on (default
off: the wrapper then calls the original function and changes nothing); TAM_R2_POOL=N cuts the candidates to the first N
before the pipeline (the service fetches the whole recall template, 400 rows for TAM_RECALL_N 300).
"""
from __future__ import annotations

import os
from typing import Callable, Optional

from tam.service import prior as P
from tam.service.assemble import FitResult, OutItem, single_item

_ORIG: Optional[Callable] = None


def pack_out_items(items, ranked, budget: int, top_k: int, tok, framing: int, item_mids) -> tuple[list, int]:
    """The service-side `pack_tail`: -> (items, number of messages added). `tok` is the service TokenCounter."""
    items = list(items)
    if len(items) < top_k or not items:
        return items, 0
    sizes = [tok(it) + framing for it in items]
    total = sum(sizes)
    if total > budget:
        return items, 0
    last = items[-1]
    rest_total = total - sizes[-1]
    covered: set = set()
    for it in items:
        covered.update(item_mids(it))
    content = last.content
    slack = budget - total
    added = 0
    for row, _ in ranked:
        if slack <= 2:
            break
        if row.mid in covered:
            continue
        line = row.rendered
        if tok.count_text(line) > slack + 3:
            continue
        cand = content + "\n" + line
        n = tok.count_text(cand)
        if rest_total + n + framing > budget:
            continue
        content = cand
        slack = budget - (rest_total + n + framing)
        covered.add(row.mid)
        added += 1
    if not added:
        return items, 0
    items[-1] = OutItem(last.id, content, last.score, last.created_at, last.key, last.n_messages)
    return items, added


def wrap(orig: Callable, pack: bool, pool: Optional[int]) -> Callable:
    def rank_with_prior(cands, p, *, rrf_k, top_k, budget, tok, framing, prepare, layouts, member, item_mids):
        if pool:
            cands = cands[:pool]
        out = orig(cands, p, rrf_k=rrf_k, top_k=top_k, budget=budget, tok=tok, framing=framing, prepare=prepare,
                   layouts=layouts, member=member, item_mids=item_mids)
        if not pack:
            return out
        merged = P.merge_user_turns(cands, p, rrf_k)
        prefix, blocking = P.baseline_prefix(out.base.items, budget, tok, framing, item_mids)
        ranked, _ = P.cap_new(merged, prefix, blocking, p, budget, lambda r: tok(single_item(r, 0.0)), framing)
        items, added = pack_out_items(out.fit.items, ranked, budget, top_k, tok, framing, item_mids)
        if not added:
            return out
        total = sum(tok(it) + framing for it in items[:-1]) + tok.count_text(items[-1].content) + framing
        fit = FitResult(items, out.fit.seeds, total, out.fit.fits, out.fit.tried)
        return P.PriorResult(fit, out.base, out.top_score, out.counts, out.user_turns)
    return rank_with_prior


def install(pack: bool, pool: Optional[int] = None) -> None:
    global _ORIG
    if _ORIG is None:
        _ORIG = P.rank_with_prior
    P.rank_with_prior = wrap(_ORIG, pack, pool)


def install_from_env() -> dict:
    pack = os.environ.get("TAM_R2_TAIL_PACK", "").strip().lower() in ("1", "on", "true", "yes")
    pool = int(os.environ["TAM_R2_POOL"]) if os.environ.get("TAM_R2_POOL", "").strip() else None
    install(pack, pool)
    return {"tail_pack": pack, "pool": pool}
