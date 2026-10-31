"""Tier 0, item level: does the labelled evidence reach the reader, when Search returns items, not messages?

tam/tier0.py scores single messages. Stage 2 compares retrievers whose Search items differ in what they hold: one
message, a chunk of one message (InvMem), a neighbour window, or a whole session. This module scores any ranked
list of items, so every arm is measured the same way.

An item is what one Search result carries:
  content      exactly the text Search returns (the reader sees only this)
  message_ids  the base message ids (split parts `#pN` folded to their source id) whose text the item contains
  score        the arm's own score (informational)
  spans        optional (base id, end char offset) per message, in content order, for the cut-prefix variant
  time         optional earliest Unix-ms timestamp, for chronological ordering (arm A3)

Per question (evidence = base ids of the labels; questions without evidence are not scored):
  recall@k              share of the evidence contained in the first k items (k = 10, 25, 50, 100)
  budget{B}             share of the evidence inside the token-counted prefix of B tokens (8,192 / 32,768 /
                        117,760; o200k_base over item content + FRAMING_TOKENS per item). Whole items only: the
                        prefix stops at the first item that does not fit (AML: "Answer keeps a token-counted prefix
                        of Search candidates in returned rank order").
  budget{B}_all         1 when every evidence message is inside that prefix
  cut{B}, cut{B}_all    the same, but the item that crosses the budget is cut at the budget and the messages that
                        end before the cut count. AML may cut content this way ("returned memory content may be
                        truncated if it exceeds the limit"); it matters only for large items (sessions).
  read{B}, nitems{B}    tokens and items inside the whole-item prefix of B (what the reader reads)
  items, tokens_total   what the arm returned
  first_evidence_rank, items_before_first_evidence, tokens_before_first_evidence, tokens_to_first_evidence

Summaries by dataset, category and governance tag. Rows are kept per question (paired by qa_id), so arms are
compared with paired statistics: `paired_diff` (bootstrap over questions) and `mcnemar` (exact, on a 0/1 key).
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import tiktoken

from tam.tier0 import base_id

BUDGETS = (8_192, 32_768, 117_760)  # 117,760 = AML's answer-context input budget
TOP_K = 100                         # AML formal runs search with top_k = 100
RECALL_AT = (10, 25, 50, 100)
FRAMING_TOKENS = 4                  # per-item framing allowance, as tam/tier0.py
AML_BUDGET = BUDGETS[-1]

__all__ = ["Item", "TokenCounter", "IsolationError", "assert_isolated", "score_items", "evaluate", "summarise",
           "paired_diff", "mcnemar", "BUDGETS", "TOP_K", "RECALL_AT", "FRAMING_TOKENS", "AML_BUDGET", "base_id"]


@dataclass(frozen=True)
class Item:
    content: str
    message_ids: frozenset
    score: float = 0.0
    spans: tuple = ()               # ((base_id, end_char), ...) in content order
    time: Optional[int] = None      # earliest Unix ms of the item's messages
    item_id: Optional[str] = None   # the arm's own id (service id, InvMem row id), for parity checks
    order: tuple = field(default=(), compare=False)  # tie-break for chronological sorting (arm-defined)

    @staticmethod
    def single(content: str, mid: str, score: float = 0.0, time: Optional[int] = None,
               item_id: Optional[str] = None, order: tuple = ()) -> "Item":
        b = base_id(mid)
        return Item(content, frozenset((b,)), score, ((b, len(content)),), time, item_id, order)


class TokenCounter:
    """o200k_base token counts, cached by text. Special-token text in content is counted as plain text."""

    def __init__(self, max_entries: int = 500_000):
        self.enc = tiktoken.get_encoding("o200k_base")
        self._cache: dict[str, int] = {}
        self._max = max_entries

    def __call__(self, text: str) -> int:
        n = self._cache.get(text)
        if n is None:
            n = len(self.enc.encode(text, disallowed_special=()))
            if len(self._cache) >= self._max:
                self._cache.clear()
            self._cache[text] = n
        return n

    def prefix(self, text: str, end: int) -> int:
        return self(text[:end]) if end < len(text) else self(text)


class IsolationError(AssertionError):
    pass


def assert_isolated(items: Iterable[Item], user_id: str, owner: Mapping[str, str]) -> None:
    """Every message of every item must belong to `user_id` (owner: base id -> user id). Raises IsolationError."""
    for it in items:
        for b in it.message_ids:
            o = owner.get(b)
            if o != user_id:
                raise IsolationError("item holds message %r of user %r in a search for user %r" % (b, o, user_id))


def _budget_sets(evidence: set, items: Sequence[Item], budget: int, framing: int, tok: TokenCounter):
    """(evidence inside the whole-item prefix, evidence inside the cut prefix, tokens and items in the prefix)."""
    cum = n = 0
    inside: set = set()
    cut: set = set()
    for it in items:
        t = tok(it.content) + framing
        if cum + t <= budget:
            hit = it.message_ids & evidence
            inside |= hit
            cut |= hit
            cum += t
            n += 1
            continue
        remaining = budget - cum - framing
        todo = (it.message_ids & evidence) - cut
        if remaining > 0 and todo and it.spans:
            for mid, end in it.spans:
                if mid in todo and tok.prefix(it.content, end) <= remaining:
                    cut.add(mid)
        break
    return inside, cut, cum, n


def score_items(q: dict, items: Sequence[Item], *, budgets: Sequence[int] = BUDGETS, framing: int = FRAMING_TOKENS,
                tok: Optional[TokenCounter] = None,
                budget_items: Optional[Mapping[int, Sequence[Item]]] = None) -> dict:
    """Score one question. `items` is the arm's answer to Search; budget-aware arms (A3) pass the list they return
    when the reader's budget is B as budget_items[B], and those lists are used for the budget metrics."""
    tok = tok or TokenCounter()
    evidence = {base_id(e) for e in q["evidence"]}
    if not evidence:
        raise ValueError("question %s has no evidence" % q.get("qa_id"))
    out = {"qa_id": q["qa_id"], "user_id": q.get("user_id"), "category": q.get("category"),
           "governance": q.get("governance"), "n_evidence": len(evidence)}
    first_rank: dict[str, int] = {}
    cum = 0
    cums = []
    for r, it in enumerate(items):
        for b in it.message_ids & evidence:
            first_rank.setdefault(b, r)
        cum += tok(it.content) + framing
        cums.append(cum)
    for k in RECALL_AT:
        out[f"recall@{k}"] = sum(1 for r in first_rank.values() if r < k) / len(evidence)
    for b in budgets:
        lst = budget_items.get(b, items) if budget_items else items
        inside, cut, read, n_in = _budget_sets(evidence, lst, b, framing, tok)
        out[f"read{b}"] = read
        out[f"nitems{b}"] = n_in
        out[f"budget{b}"] = len(inside) / len(evidence)
        out[f"budget{b}_all"] = float(len(inside) == len(evidence))
        out[f"cut{b}"] = len(cut) / len(evidence)
        out[f"cut{b}_all"] = float(len(cut) == len(evidence))
    out["items"] = len(items)
    out["tokens_total"] = cums[-1] if cums else 0
    if first_rank:
        r0 = min(first_rank.values())
        out["first_evidence_rank"] = r0 + 1
        out["items_before_first_evidence"] = r0
        out["tokens_before_first_evidence"] = cums[r0 - 1] if r0 > 0 else 0
        out["tokens_to_first_evidence"] = cums[r0]
    else:
        out["first_evidence_rank"] = out["items_before_first_evidence"] = None
        out["tokens_before_first_evidence"] = out["tokens_to_first_evidence"] = None
    return out


def metric_keys(budgets: Sequence[int] = BUDGETS) -> list[str]:
    keys = [f"recall@{k}" for k in RECALL_AT]
    for pre in ("budget", "cut"):
        keys += [f"{pre}{b}" for b in budgets] + [f"{pre}{b}_all" for b in budgets]
    return keys


def _agg(rows: list[dict], budgets: Sequence[int]) -> dict:
    d = {k: round(100 * statistics.fmean(r[k] for r in rows), 1) for k in metric_keys(budgets)}
    d["n"] = len(rows)
    for b in budgets:
        d[f"median_read{b}"] = int(statistics.median(r[f"read{b}"] for r in rows))
        d[f"median_nitems{b}"] = statistics.median(r[f"nitems{b}"] for r in rows)
    d["median_items"] = int(statistics.median(r["items"] for r in rows))
    d["median_tokens_total"] = int(statistics.median(r["tokens_total"] for r in rows))
    d["mean_tokens_total"] = int(statistics.fmean(r["tokens_total"] for r in rows))
    found = [r for r in rows if r["first_evidence_rank"] is not None]
    d["no_evidence_returned"] = round(100 * (1 - len(found) / len(rows)), 1)
    if found:
        d["median_items_before_first_evidence"] = statistics.median(r["items_before_first_evidence"] for r in found)
        d["median_tokens_before_first_evidence"] = int(statistics.median(
            r["tokens_before_first_evidence"] for r in found))
    return d


def summarise(rows: list[dict], budgets: Sequence[int] = BUDGETS) -> dict:
    by_cat: dict = defaultdict(list)
    by_gov: dict = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
        if r["governance"]:
            by_gov[r["governance"]].append(r)
    if not rows:
        return {"all": {"n": 0}, "by_category": {}, "by_governance": {}}
    return {"all": _agg(rows, budgets),
            "by_category": {str(c): _agg(rs, budgets) for c, rs in sorted(by_cat.items(), key=lambda x: str(x[0]))},
            "by_governance": {g: _agg(rs, budgets) for g, rs in sorted(by_gov.items())}}


def evaluate(search: Callable[..., list[Item]], questions: Sequence[dict], owner: Mapping[str, str], *,
             top_k: int = TOP_K, budgets: Sequence[int] = BUDGETS, framing: int = FRAMING_TOKENS,
             budget_aware: bool = False, tok: Optional[TokenCounter] = None,
             progress: Optional[Callable[[int], None]] = None,
             on_items: Optional[Callable[[dict, list, Optional[dict]], None]] = None) -> list[dict]:
    """Run `search(user_id, query, options, top_k[, budget=B])` for every question with evidence and score it.
    Asserts isolation on every list. Budget-aware arms are called once per budget plus once at AML's budget.
    `on_items(question, items, per_budget_lists_or_None)` receives every list (e.g. to save them for Tier 1)."""
    tok = tok or TokenCounter()
    rows = []
    for i, q in enumerate(questions):
        if not q["evidence"]:
            continue
        uid = q["user_id"]
        if budget_aware:
            per = {b: search(uid, q["query"], q.get("options"), top_k, budget=b) for b in budgets}
            items = per[AML_BUDGET] if AML_BUDGET in per else search(uid, q["query"], q.get("options"), top_k,
                                                                     budget=AML_BUDGET)
            for lst in per.values():
                assert_isolated(lst, uid, owner)
                if len(lst) > top_k:
                    raise AssertionError("search returned %d items for top_k %d" % (len(lst), top_k))
        else:
            per = None
            items = search(uid, q["query"], q.get("options"), top_k)
        assert_isolated(items, uid, owner)
        if len(items) > top_k:
            raise AssertionError("search returned %d items for top_k %d" % (len(items), top_k))
        rows.append(score_items(q, items, budgets=budgets, framing=framing, tok=tok, budget_items=per))
        if on_items is not None:
            on_items(q, items, per)
        if progress and (i + 1) % 200 == 0:
            progress(i + 1)
    return rows


# ------------------------------------------------------------------------------------------------ paired statistics
def _paired(rows_a: Sequence[dict], rows_b: Sequence[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    b_by = {r["qa_id"]: r[key] for r in rows_b}
    common = [r for r in rows_a if r["qa_id"] in b_by]
    if len(common) != len(rows_a) or len(common) != len(b_by):
        raise ValueError("rows are not paired: %d vs %d questions, %d in common" % (len(rows_a), len(b_by),
                                                                                    len(common)))
    a = np.array([r[key] for r in common], dtype=np.float64)
    b = np.array([b_by[r["qa_id"]] for r in common], dtype=np.float64)
    return a, b


def bootstrap_ci(d: np.ndarray, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean of d over n_boot resamples (with replacement) of its entries."""
    n = len(d)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = max(1, min(n_boot, 2_000_000 // max(n, 1)))
    for s in range(0, n_boot, step):
        m = min(step, n_boot - s)
        means[s:s + m] = d[rng.integers(0, n, size=(m, n))].mean(axis=1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return float(lo), float(hi)


def paired_diff(rows_a: Sequence[dict], rows_b: Sequence[dict], key: str, n_boot: int = 10_000,
                seed: int = 0) -> dict:
    """Mean of (a - b) over questions paired by qa_id, in points (x100), with a paired-bootstrap 95% interval."""
    a, b = _paired(rows_a, rows_b, key)
    d = a - b
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return {"key": key, "n": len(d), "a": round(100 * float(a.mean()), 2), "b": round(100 * float(b.mean()), 2),
            "diff": round(100 * float(d.mean()), 2), "lo": round(100 * lo, 2), "hi": round(100 * hi, 2)}


def mcnemar(rows_a: Sequence[dict], rows_b: Sequence[dict], key: str) -> dict:
    """Exact McNemar (two-sided sign test on the discordant pairs) for a 0/1 key: a_only = a 1 and b 0."""
    a, b = _paired(rows_a, rows_b, key)
    a_only = int(np.sum((a > 0.5) & (b < 0.5)))
    b_only = int(np.sum((a < 0.5) & (b > 0.5)))
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"key": key, "a_only": a_only, "b_only": b_only, "p": p}
