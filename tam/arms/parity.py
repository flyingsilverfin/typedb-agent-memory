"""Parity hook: does A2 in single-message mode (variant msg0) rank exactly as the live service does?

Run after a replay of a prepared dataset into a service database (the service must hold the same users, and only
them, for BM25's global IDF to match; the A2 index must be built over the same users):

    from tam.arms.parity import check_parity
    report = check_parity(cases, responses, a2_msg0_arm)

`cases` are (user_id, query) pairs, `responses` the service's Search replies as JSON ({"data": [...]}), in the same
order, all made with the same top_k. Items are compared by key ("id": the service's `msg_<32 hex>` id, which A2
computes from (user_id, request_id, index) exactly as the service does; or "content"). Two lists are the same up to
ties when they agree position by position after grouping runs of equal service score (within `tol`): inside a run
the order is free. The last run may be cut by top_k, so it only has to be a subset of the expected run. Ties in the
input lists (equal cosine, equal BM25) change fused scores, so a list that differs is re-fused with the tied
members in the service's order before it is called different ("input-ties").
"""
from __future__ import annotations

from typing import Any, Sequence

from tam.arms.backbone import single_item
from tam.service.core import ServiceConfig, rrf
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


def _input_tie_aligned(arm, uid: str, query: str, got: Sequence[dict], *, key: str, top_k: int, extra: int,
                       tol: float) -> list[Item]:
    """A2's list recomputed after putting the members of every equal-score run of the INPUT lists (equal cosine,
    equal BM25: FTS5's ORDER BY is not stable and the live sidecar's rowids interleave users) in the order the
    service returned them. Runs at the 200-candidate boundary are read in full, so the service's choice of which
    tied members made the cut is honoured too."""
    ix = arm.ix
    gk = (lambda d: d.get("id")) if key == "id" else (lambda d: d.get("content"))
    mk = (lambda m: m.service_id) if key == "id" else (lambda m: m.rendered)
    pos = {gk(d): i for i, d in enumerate(got)}
    nv = ix.vector_n(top_k)

    def align(ranked, n):
        out, i = [], 0
        while i < len(ranked):
            j = i + 1
            while j < len(ranked) and abs(ranked[j][1] - ranked[i][1]) <= tol:
                j += 1
            grp = ranked[i:j]
            if j - i > 1:
                grp = sorted(grp, key=lambda ms: pos.get(mk(ms[0]), len(pos)))
            out.extend(grp)
            i = j
        return [m for m, _ in out[:n]]

    vec = align(ix.vector_ranked(uid, query, top_k, n=nv + 64), nv)
    kw = align(ix.keyword_ranked(uid, query, n=ix.bm25_n + 64), ix.bm25_n)
    by = {m.mid: m for m in vec + kw}
    fused = rrf([[m.mid for m in vec], [m.mid for m in kw]], ix.rrf_k)
    return [single_item(by[mid], sc) for mid, sc in fused[:top_k + extra]]


def check_parity(cases: Sequence[tuple[str, str]], responses: Sequence[dict], arm, *, top_k: int = 100,
                 key: str = "id", tol: float = 2e-6, input_tol: float = 1e-6, extra: int = 16) -> dict:
    """Run A2 (single-message mode, no expansion, the service's fusion) for every (user_id, query) and compare with
    the service replies. Status per case: identical; ties (equal fused scores in another order); input-ties (the
    order differs only inside equal-cosine or equal-BM25 runs of the input lists); different.
    Returns {"summary": {...counts}, "cases": [...]}."""
    if getattr(arm, "gran", None) != "msg" or getattr(arm, "seeds", None) != 0 \
            or getattr(arm, "bm25_weight", None) != 1.0:
        raise ValueError("parity needs A2 in single-message mode with no expansion and the service's fusion (msg0)")
    ix = arm.ix
    want = (ServiceConfig.recall_n, ServiceConfig.bm25_n, ServiceConfig.rrf_k)
    if (ix.recall_n, ix.bm25_n, ix.rrf_k) != want:
        raise ValueError("the A2 index must use the service's recall_n, bm25_n, rrf_k = %s" % (want,))
    if len(cases) != len(responses):
        raise ValueError("one response per case")
    rows = []
    summary = {"identical": 0, "ties": 0, "input-ties": 0, "different": 0, "content_mismatch": 0}
    for (uid, query), resp in zip(cases, responses):
        got = list(resp.get("data", [])) if isinstance(resp, dict) else list(resp)
        expected = arm.search(uid, query, None, top_k + extra)
        r = compare_lists(expected, got, top_k=top_k, key=key, tol=tol)
        if r["status"] == "different" and not r.get("content_mismatch") and r.get("reason") != "item count":
            aligned = _input_tie_aligned(arm, uid, query, got, key=key, top_k=top_k, extra=extra, tol=input_tol)
            r2 = compare_lists(aligned, got, top_k=top_k, key=key, tol=tol)
            if r2["status"] in ("identical", "ties"):
                r = dict(r2, status="input-ties", first_diff=r["first_diff"])
        r["user_id"], r["query"] = uid, query
        rows.append(r)
        summary[r["status"]] += 1
        summary["content_mismatch"] += r.get("content_mismatch", 0)
    summary["cases"] = len(rows)
    return {"summary": summary, "cases": rows}
