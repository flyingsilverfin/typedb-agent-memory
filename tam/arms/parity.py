"""Parity hook: does A2 rank and assemble exactly as the live service does?

Two service assemblies have an offline twin:
  * `msg` (Stage 1, TAM_ASSEMBLY=msg): A2 `msg0` with the service's keyword weight (1.0 by default there);
  * `fit` (Stage 2, the default): A2 `fit` with the same keyword weight (0.0 by default, variant `fitw0`), at the
    service's answer budget (TAM_ANSWER_BUDGET, 117,760 by default).

Run after a replay of a prepared dataset into a fresh service database (the service must hold the same users, and
only them, for BM25's global IDF to match when the keyword weight is above 0; the A2 index must be built over the
same users, with the service's candidate caps):

    from tam.arms.parity import check_parity
    report = check_parity(cases, responses, a2_arm, budget=117_760, service_config=startup["search"])

`cases` are (user_id, query) pairs, `responses` the service's Search replies as JSON ({"data": [...]}), in the same
order, all made with the same top_k. Items are compared by key ("id": the service's `msg_<32 hex>` id for one message,
`win_<first>_<last>` for a window, which A2 computes from (user_id, request_id, index) exactly as the service does; or
"content"). With key "id" the content is compared too. Two lists are the same up to ties when they agree position by
position after grouping runs of equal service score (within `tol`): inside a run the order is free. For `msg` the
last run may be cut by top_k, so it only has to be a subset of the expected run. Ties in the input lists (equal
cosine, equal BM25) change fused scores and so seeds and windows, so a list that differs is re-assembled with the
tied members in the service's order before it is called different ("input-ties"). For fit, a message's place in
the service's order is the place of the item holding it, so a tied message inside another seed's window can still
leave a list "different" after alignment (never a false "identical"); inspect such cases by hand.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from tam.arms.backbone import single_item, weighted_rrf
from tam.service.assemble import AML_ANSWER_BUDGET, item_message_ids
from tam.tier0v2 import Item

SERVICE_DEFAULTS = {"msg": {"keyword_weight": 1.0, "recall_n": 200, "keyword_n": 200, "rrf_k": 60},
                    "fit": {"keyword_weight": 0.0, "recall_n": 200, "keyword_n": 200, "rrf_k": 60,
                            "answer_budget": AML_ANSWER_BUDGET}}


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
    """Compare one expected A2 list (for msg computed with a few extra items beyond top_k) with one service reply."""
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


# ------------------------------------------------------------------------------------------------ reply -> messages
def _by_service_mid(ix) -> dict:
    """internal service message id -> Msg, for every message of the index's dataset (cached on the index)."""
    m = getattr(ix, "_parity_by_mid", None)
    if m is None:
        m = ix._parity_by_mid = {msg.service_id[4:]: msg for msg in ix.data.msgs}
    return m


def reply_members(ix, item_id: str) -> list:
    """The prepared messages a service item holds: one for `msg_<id>`, the session slice first..last for a window.
    Empty when the id names no message of the dataset (or a window whose ends are not in one session)."""
    by = _by_service_mid(ix)
    ends = [by.get(m) for m in item_message_ids(item_id)]
    if not ends or any(e is None for e in ends):
        return []
    if len(ends) == 1:
        return ends
    a, b = ends
    if (a.user_id, a.session_id) != (b.user_id, b.session_id) or b.spos < a.spos:
        return []
    return ix.session_msgs(a)[a.spos:b.spos + 1]


def reply_items(ix, reply: Sequence[dict]) -> list[Item]:
    """A service reply as Tier 0 items: the content Search returned, the message ids its item id names."""
    out = []
    for d in reply:
        ms = reply_members(ix, d.get("id", ""))
        out.append(Item(d.get("content", ""), frozenset(m.base for m in ms), float(d.get("score", 0.0)),
                        item_id=d.get("id")))
    return out


# ------------------------------------------------------------------------------------------------ input ties
def _input_tie_aligned(arm, uid: str, query: str, got: Sequence[dict], *, key: str, top_k: int, extra: int,
                       tol: float, budget: Optional[int]) -> list[Item]:
    """A2's list recomputed after putting the members of every equal-score run of the INPUT lists (equal cosine,
    equal BM25: FTS5's ORDER BY is not stable and the live sidecar's rowids interleave users) in the order the
    service returned them. Runs at the candidate-cap boundary are read in full, so the service's choice of which
    tied members made the cut is honoured too. A message's position is the position of the reply item holding it."""
    ix = arm.ix
    fit = arm.gran == "fit"
    pos: dict[str, int] = {}
    if key == "id":
        for i, d in enumerate(got):
            for m in reply_members(ix, d.get("id", "")):
                pos.setdefault(m.service_id, i)
        mk = (lambda m: m.service_id)  # noqa: E731
    else:
        for i, d in enumerate(got):
            pos.setdefault(d.get("content"), i)
        mk = (lambda m: m.rendered)  # noqa: E731
    nv = ix.vector_n(top_k)

    def align(ranked, n):
        out, i = [], 0
        while i < len(ranked):
            j = i + 1
            while j < len(ranked) and abs(ranked[j][1] - ranked[i][1]) <= tol:
                j += 1
            grp = ranked[i:j]
            if j - i > 1:
                grp = sorted(grp, key=lambda ms: pos.get(mk(ms[0]), len(got)))
            out.extend(grp)
            i = j
        return [m for m, _ in out[:n]]

    vec = align(ix.vector_ranked(uid, query, top_k, n=nv + 64), nv)
    kw = align(ix.keyword_ranked(uid, query, n=ix.bm25_n + 64), ix.bm25_n) if arm.bm25_weight > 0 else []
    by = {m.mid: m for m in vec + kw}
    fused = weighted_rrf([[m.mid for m in vec], [m.mid for m in kw]], (1.0, arm.bm25_weight), ix.rrf_k)
    if fit:
        return arm._fit([(by[mid], sc) for mid, sc in fused], top_k, budget)
    return [single_item(by[mid], sc) for mid, sc in fused[:top_k + extra]]


# ------------------------------------------------------------------------------------------------ the check
def _check_config(arm, budget: Optional[int], service_config: Optional[Mapping[str, Any]]) -> str:
    gran = getattr(arm, "gran", None)
    if gran == "fit":
        assembly = "fit"
    elif gran == "msg" and getattr(arm, "seeds", None) == 0:
        assembly = "msg"
    else:
        raise ValueError("parity needs A2 msg0 (the service's msg assembly) or A2 fit (its fit assembly)")
    cfg = dict(SERVICE_DEFAULTS[assembly])
    if service_config is not None:
        if service_config.get("assembly") != assembly:
            raise ValueError("the service ran assembly %r, the arm is %r" % (service_config.get("assembly"), assembly))
        cfg.update({k: service_config[k] for k in cfg if k in service_config})
    ix = arm.ix
    have = {"keyword_weight": arm.bm25_weight, "recall_n": ix.recall_n, "keyword_n": ix.bm25_n, "rrf_k": ix.rrf_k}
    if assembly == "fit":
        have["answer_budget"] = budget
        have["framing_tokens"] = arm.framing
        cfg.setdefault("framing_tokens", (service_config or {}).get("framing_tokens", 4))
    bad = {k: (have[k], cfg[k]) for k in cfg if float(have[k]) != float(cfg[k])}
    if bad:
        raise ValueError("the A2 arm does not match the service's Search configuration (arm, service): %s" % bad)
    return assembly


def check_parity(cases: Sequence[tuple[str, str]], responses: Sequence[dict], arm, *, top_k: int = 100,
                 key: str = "id", tol: float = 2e-6, input_tol: float = 1e-6, extra: int = 16,
                 budget: Optional[int] = None, service_config: Optional[Mapping[str, Any]] = None) -> dict:
    """Run A2 for every (user_id, query) and compare with the service replies. The arm is A2 msg0 for the service's
    msg assembly or A2 fit for its fit assembly (at `budget`, default AML's 117,760), with the service's keyword
    weight and candidate caps (`service_config`, the service's startup["search"]; without it the service defaults).
    Status per case: identical; ties (equal fused scores in another order); input-ties (the order differs only
    inside equal-cosine or equal-BM25 runs of the input lists); different.
    Returns {"summary": {...counts}, "cases": [...]}."""
    if budget is None:
        budget = int((service_config or {}).get("answer_budget", AML_ANSWER_BUDGET))
    assembly = _check_config(arm, budget, service_config)
    if len(cases) != len(responses):
        raise ValueError("one response per case")
    rows = []
    summary = {"identical": 0, "ties": 0, "input-ties": 0, "different": 0, "content_mismatch": 0}
    for (uid, query), resp in zip(cases, responses):
        got = list(resp.get("data", [])) if isinstance(resp, dict) else list(resp)
        if assembly == "fit":
            expected = arm.search(uid, query, None, top_k, budget=budget)
        else:
            expected = arm.search(uid, query, None, top_k + extra)
        r = compare_lists(expected, got, top_k=top_k, key=key, tol=tol)
        if r["status"] == "different" and not r.get("content_mismatch") and \
                (r.get("reason") != "item count" or assembly == "fit"):
            aligned = _input_tie_aligned(arm, uid, query, got, key=key, top_k=top_k, extra=extra, tol=input_tol,
                                         budget=budget)
            r2 = compare_lists(aligned, got, top_k=top_k, key=key, tol=tol)
            if r2["status"] in ("identical", "ties"):
                r = dict(r2, status="input-ties", first_diff=r["first_diff"])
        r["user_id"], r["query"] = uid, query
        rows.append(r)
        summary[r["status"]] += 1
        summary["content_mismatch"] += r.get("content_mismatch", 0)
    summary["cases"] = len(rows)
    summary["assembly"] = assembly
    return {"summary": summary, "cases": rows}
