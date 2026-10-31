"""Parity hook: does A2 in single-message mode (variant msg0) rank exactly as the live service does?

Run after a replay of a prepared dataset into a service database (the service must hold the same users, and only
them, for BM25's global IDF to match; the A2 index must be built over the same users):

    from tam.arms.parity import check_parity
    report = check_parity(cases, responses, a2_msg0_arm)

`cases` are (user_id, query) pairs, `responses` the service's Search replies as JSON ({"data": [...]}), in the same
order, all made with the same top_k. Items are compared by key ("id": the service's `msg_<32 hex>` id, which A2
computes from (user_id, request_id, index) exactly as the service does; or "content"). Two lists are the same up to
ties when they agree position by position after grouping runs of equal service score (within `tol`): inside a run
the order is free. The last run may be cut by top_k, so it only has to be a subset of the expected run.
"""
from __future__ import annotations

from typing import Any, Sequence

from tam.tier0v2 import Item


def _groups(scores: Sequence[float], tol: float) -> list[tuple[int, int]]:
    """[start, end) runs of equal scores (consecutive differences within tol)."""
    out, start = [], 0
    for i in range(1, len(scores) + 1):
        if i == len(scores) or abs(scores[i] - scores[i - 1]) > tol:
            out.append((start, i))
            start = i
    return out


def compare_lists(expected: Sequence[Item], got: Sequence[dict], *, top_k: int, key: str = "id",
                  tol: float = 2e-6) -> dict:
    """Compare one expected A2 list (computed with a few extra items beyond top_k) with one service reply."""
    def ek(it: Item) -> str:
        return it.item_id if key == "id" else it.content

    def gk(d: dict) -> str:
        return d.get("id") if key == "id" else d.get("content")

    n = len(got)
    want_n = min(top_k, len(expected))
    exp_keys = [ek(it) for it in expected]
    got_keys = [gk(d) for d in got]
    got_scores = [float(d.get("score", 0.0)) for d in got]
    out: dict[str, Any] = {"n_service": n, "n_expected": want_n, "first_diff": None}
    if n != want_n:
        out["status"] = "different"
        out["reason"] = "item count"
    elif got_keys == exp_keys[:n]:
        out["status"] = "identical"
    else:
        out["first_diff"] = next(i for i in range(n) if got_keys[i] != exp_keys[i])
        ok = True
        for s, e in _groups(got_scores, tol):
            have = set(got_keys[s:e])
            if have == set(exp_keys[s:e]):
                continue
            if e == n:  # the last run may continue past top_k in the expected list
                run, j = set(), s
                while j < len(expected) and abs(expected[j].score - got_scores[s]) <= tol:
                    run.add(exp_keys[j])
                    j += 1
                if have <= run and len(have) == e - s:
                    continue
            ok = False
            break
        out["status"] = "ties" if ok else "different"
        got_set, exp_set = set(got_keys), set(exp_keys)
        out["missing"] = [k for k in exp_keys[:n] if k not in got_set][:10]
        out["extra"] = [k for k in got_keys if k not in exp_set][:10]
    exp_scores = {ek(it): it.score for it in expected}
    out["score_mismatch"] = sum(1 for k, s in zip(got_keys, got_scores)
                                if k in exp_scores and abs(exp_scores[k] - s) > tol)
    if key == "id":
        exp_content = {it.item_id: it.content for it in expected}
        out["content_mismatch"] = sum(1 for d in got if d.get("id") in exp_content
                                      and exp_content[d.get("id")] != d.get("content"))
        if out["content_mismatch"]:
            out["status"] = "different"
    return out


def check_parity(cases: Sequence[tuple[str, str]], responses: Sequence[dict], arm, *, top_k: int = 100,
                 key: str = "id", tol: float = 2e-6, extra: int = 16) -> dict:
    """Run A2 (single-message mode, no expansion) for every (user_id, query) and compare with the service replies.
    Returns {"summary": {identical, ties, different, ...}, "cases": [...]}."""
    if getattr(arm, "gran", "msg") != "msg" or getattr(arm, "seeds", 0) != 0:
        raise ValueError("parity needs A2 in single-message mode with no expansion (variant msg0)")
    if len(cases) != len(responses):
        raise ValueError("one response per case")
    rows = []
    summary = {"identical": 0, "ties": 0, "different": 0, "content_mismatch": 0}
    for (uid, query), resp in zip(cases, responses):
        got = list(resp.get("data", [])) if isinstance(resp, dict) else list(resp)
        expected = arm.search(uid, query, None, top_k + extra)
        r = compare_lists(expected, got, top_k=top_k, key=key, tol=tol)
        r["user_id"], r["query"] = uid, query
        rows.append(r)
        summary[r["status"]] += 1
        summary["content_mismatch"] += r.get("content_mismatch", 0)
    summary["cases"] = len(rows)
    return {"summary": summary, "cases": rows}
