"""RD1 Part C: read-time selection among a question's top-15 memories (diagnostic). Pure functions, no model, no I/O
beyond `require_choice`; the driver is scripts/rd1_c.py and the spec var/rd1/spec_C.md.

The method lists, with one reader call at Search time, the memories of the top 15 that state a value for what the
question asks, and returns the LATEST of the listed one in code (`latest_of`). The metric is "exactly latest": the
returned memory cites at least one message of the pair's gold newer side (side_b). Baselines: B1 = latest of the top 3
by cosine; B2 = E1's slot head of the top-1 hit (`slot_head`).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

SEED = 20261107
FOLD_SEED = "20261107:rd1c"
TOP_K = 15
B1_K = 3
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 0
BAR_POINTS = 0.15            # frozen: method >= better baseline + 15 points on the REPORT fold

# ------------------------------------------------------------------------------------------------ folds (frozen)
N_USERS = 20
# E1 was developed on conv-1 and conv-3 and calibrated on conv-5, 11, 15, 17, 19 (docs/E2.md section 12).
EXCLUDED_USERS = (1, 3, 5, 11, 15, 17, 19)
CLEAN_USERS = tuple(u for u in range(1, N_USERS + 1) if u not in EXCLUDED_USERS)     # 13 users
DEV_SIZE = 10


def conv_no(user: str) -> int:
    return int(user.rsplit("conv-", 1)[1])


def make_folds(seed: str = FOLD_SEED) -> dict:
    """DEV = 10 users drawn from the 13 clean users; REPORT = the other 10 (3 clean + the 7 excluded). User ids only."""
    dev_n = sorted(random.Random(seed).sample(sorted(CLEAN_USERS), DEV_SIZE))
    rep_n = [u for u in range(1, N_USERS + 1) if u not in dev_n]
    uid = lambda n: f"beam_100k:conv-{n}"      # noqa: E731
    return {"seed": seed, "dev": [uid(n) for n in dev_n], "report": [uid(n) for n in rep_n],
            "excluded": [uid(n) for n in EXCLUDED_USERS],
            "clean": [uid(n) for n in CLEAN_USERS],
            "report_clean": [uid(n) for n in rep_n if n in CLEAN_USERS],
            "report_excluded": [uid(n) for n in rep_n if n in EXCLUDED_USERS]}


def fold_of(folds: dict, user: str) -> str:
    return "dev" if user in folds["dev"] else "report"


# ------------------------------------------------------------------------------------------------ texts, ids, order
def norm_text(t: str) -> str:
    return " ".join(t.lower().split())


def base_id(mid: str) -> str:
    return mid.split("#")[0]


def mem_no(mid: str) -> int:
    m = re.search(r"(\d+)\s*$", mid or "")
    return int(m.group(1)) if m else 0


def msg_pos(pos: dict, e: str) -> Optional[int]:
    """Stream position of a cited message id (a split part resolves through its base id)."""
    p = pos.get(e)
    return p if p is not None else pos.get(base_id(e))


def latest_key(m: dict, pos: dict) -> tuple:
    """(recorded_at date, max stream position of the cited messages, mid number); strictly orders a user's memories."""
    ps = [p for p in (msg_pos(pos, e) for e in m.get("evidence") or []) if p is not None]
    return ((m.get("recorded_at") or "")[:10], max(ps) if ps else -1, mem_no(m["mid"]))


def latest_key_pos_only(m: dict, pos: dict) -> tuple:
    """Sensitivity only (never the frozen rule): (max stream position of the cited messages, mid number)."""
    k = latest_key(m, pos)
    return (k[1], k[2])


def latest_of(mems: Sequence[dict], pos: dict, key=None) -> dict:
    """The latest memory of a non-empty set (single rule for the method, B1, B2 and latest-of-15); `key` replaces
    latest_key for sensitivity runs only."""
    if not mems:
        raise ValueError("latest_of: empty set")
    key = key or latest_key
    return max(mems, key=lambda m: key(m, pos))


def superseded_mids(dump: dict) -> set:
    """The predecessor (superseded) ends of E1's supersessions (void links ignored, as tam/typed/render.py)."""
    return {s["superseded"] for s in dump.get("supersessions") or [] if not s.get("void")}


def slot_head(top1: dict, mems: Sequence[dict], superseded: set, pos: dict, key=None) -> dict:
    """B2: among the memories with the same `slot` string as the top-1 hit, the latest one that is not the predecessor
    end of a supersession; if none, the top-1 itself."""
    same = [m for m in mems if m["slot"] == top1["slot"] and m["mid"] not in superseded]
    return latest_of(same, pos, key) if same else top1


def _ev(m: dict) -> set:
    ev = set(m.get("evidence") or [])
    return ev | {base_id(e) for e in ev}


def cites(m: dict, ids: Iterable[str]) -> bool:
    """E0's rule (tam/bench/score.py _citing): the memory cites a message of the side (split parts included)."""
    ids = set(ids)
    return bool(_ev(m) & (ids | {base_id(i) for i in ids}))


def side_order(side_a: Sequence[str], side_b: Sequence[str], pos: dict) -> str:
    """How the gold sides sit in the message stream: "ok" (side_b has a later message than side_a), "empty_b" (no side_b
    message), "same_msg" (the sides share a message or end at the same one: "latest" is not defined), "b_earlier"."""
    pa = [p for p in (msg_pos(pos, e) for e in side_a) if p is not None]
    pb = [p for p in (msg_pos(pos, e) for e in side_b) if p is not None]
    if not pb:
        return "empty_b"
    if {base_id(e) for e in side_a} & {base_id(e) for e in side_b} or (pa and max(pa) == max(pb)):
        return "same_msg"
    return "b_earlier" if pa and max(pb) < max(pa) else "ok"


# ------------------------------------------------------------------------------------------------ top-k
def top_k(mems: Sequence[dict], scores: Sequence[float], k: int = TOP_K) -> tuple[list[int], int]:
    """Indices of the k highest-cosine memories, ties by position in the store; a memory whose normalised text equals a
    better-ranked one's is dropped (the best is kept). Returns (indices in rank order, number of duplicates skipped)."""
    order = sorted(range(len(mems)), key=lambda i: (-float(scores[i]), i))
    seen, out, dups = set(), [], 0
    for i in order:
        t = norm_text(mems[i]["text"])
        if t in seen:
            dups += 1
            continue
        seen.add(t)
        out.append(i)
        if len(out) == k:
            break
    return out, dups


# ------------------------------------------------------------------------------------------------ prompts (frozen)
HEADER = "Below are a question and numbered memories about a user."
V1_INSTRUCTION = ('List the numbers of the memories that state a value for what the question asks. '
                  'Return JSON {"memories":[numbers]}.')
V2_INSTRUCTION = ('List the numbers of the memories that state a value for what the question asks. '
                  'Only list a memory if it gives a value for the same specific thing the question asks about '
                  '(the same item, project or attribute); skip memories about related but different things. '
                  'Return JSON {"memories":[numbers]}.')
INSTRUCTIONS = {"V1": V1_INSTRUCTION, "V2": V2_INSTRUCTION}
VARIANTS = ("V1", "V2")
CHAT_PARAMS = {"max_tokens": 256, "json_mode": True, "think": False, "temperature": 0.0}


def build_prompt(question: str, texts: Sequence[str], variant: str) -> str:
    """Question plus the memories numbered 1..n in cosine order, text only (no dates, scores or links); the task line
    comes last so the two variants share a prefix."""
    lines = [f"{i}. {' '.join(t.split())}" for i, t in enumerate(texts, 1)]
    return f"{HEADER}\n\nQuestion: {question.strip()}\n\nMemories:\n" + "\n".join(lines) + "\n\n" + INSTRUCTIONS[variant]


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def _numbers(v, n: int) -> list[int]:
    if not isinstance(v, list):
        return []
    out = []
    for x in v:
        if isinstance(x, bool):
            continue
        if isinstance(x, float) and x == int(x):
            x = int(x)
        elif isinstance(x, str) and x.strip().rstrip(".").isdigit():
            x = int(x.strip().rstrip("."))
        if isinstance(x, int) and 1 <= x <= n and x not in out:
            out.append(x)
    return out


def parse_selection(text: str, n: int = TOP_K) -> list[int]:
    """The model's JSON reply -> the listed numbers (1-based, in range, deduplicated, in the order given). Accepts
    {"memories":[..]}, a bare list, a fenced block, JSON inside other text; anything else -> []."""
    if not text or not text.strip():
        return []
    cands = [text.strip()]
    cands += [m.strip() for m in _FENCE.findall(text)]
    for open_, close in (("{", "}"), ("[", "]")):
        i, j = text.find(open_), text.rfind(close)
        if 0 <= i < j:
            cands.append(text[i:j + 1])
    for c in cands:
        try:
            v = json.loads(c)
        except (ValueError, TypeError):
            continue
        if isinstance(v, dict):
            if "memories" in v:
                return _numbers(v["memories"], n)
            lists = [x for x in v.values() if isinstance(x, list)]
            return _numbers(lists[0], n) if len(lists) == 1 else []
        if isinstance(v, list):
            return _numbers(v, n)
    return []


# ------------------------------------------------------------------------------------------------ one pair
def select_returned(top: Sequence[dict], selected: Sequence[int], pos: dict) -> tuple[dict, bool]:
    """The method's returned memory: latest of the listed (1-based indices into `top`); an empty list falls back to the
    top-1 by cosine. Returns (memory, empty_fallback)."""
    chosen = [top[i - 1] for i in selected if 1 <= i <= len(top)]
    if not chosen:
        return top[0], True
    return latest_of(chosen, pos), False


def pair_outcomes(top: Sequence[dict], all_mems: Sequence[dict], superseded: set, side_b: Sequence[str], pos: dict,
                  selected: Optional[Sequence[int]] = None, key=None) -> dict:
    """Booleans for one pair: each rule's returned memory cites side_b ("exactly latest"). `selected` is the method's
    listing for this pair (None: model-free outcomes only); `key` is for the baselines' sensitivity run only."""
    hit = [cites(m, side_b) for m in top]
    out = {"b1": cites(latest_of(top[:B1_K], pos, key), side_b),
           "b2": cites(slot_head(top[0], all_mems, superseded, pos, key), side_b),
           "latest15": cites(latest_of(top, pos, key), side_b),
           "top1": hit[0],
           "oracle15": any(hit),
           "first_hit_rank": next((i + 1 for i, h in enumerate(hit) if h), None),
           "n_hit_in_top15": sum(hit)}
    if selected is not None:
        ret, fb = select_returned(top, selected, pos)
        sel = [top[i - 1] for i in selected if 1 <= i <= len(top)]
        out.update({"method": cites(ret, side_b), "empty_fallback": fb, "set_size": len(sel),
                    "any_selected_cites_b": any(cites(m, side_b) for m in sel), "returned_mid": ret["mid"]})
    return out


# ------------------------------------------------------------------------------------------------ metrics
def rate(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None}


def mean_rate(rows: Sequence[dict], key: str) -> dict:
    return rate(sum(bool(r[key]) for r in rows), len(rows))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], groups: Sequence[str], by: str = "users",
                     resamples: int = BOOTSTRAPS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Paired bootstrap of mean(a) - mean(b). by="users": resample the groups (users) with replacement and pool their
    pairs; by="pairs": resample pairs. 95% percentile interval."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    if n == 0:
        return {"diff": None, "ci95": None, "resamples": resamples, "by": by}
    rng = np.random.default_rng(seed)
    if by == "users":
        names = sorted(set(groups))
        idx = {g: i for i, g in enumerate(names)}
        sums = np.zeros(len(names))
        cnts = np.zeros(len(names))
        for x, g in zip(d, groups):
            sums[idx[g]] += x
            cnts[idx[g]] += 1
        pick = rng.integers(0, len(names), size=(resamples, len(names)))
        est = sums[pick].sum(1) / cnts[pick].sum(1)
    elif by == "pairs":
        pick = rng.integers(0, n, size=(resamples, n))
        est = d[pick].mean(1)
    else:
        raise ValueError(by)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "resamples": resamples, "by": by, "seed": seed}


def compare(rows: Sequence[dict], a: str, b: str, resamples: int = BOOTSTRAPS) -> dict:
    """Paired difference a - b over rows (each has `user` and boolean columns a, b), bootstrapped over users and pairs."""
    av = [float(r[a]) for r in rows]
    bv = [float(r[b]) for r in rows]
    us = [r["user"] for r in rows]
    return {"users": paired_bootstrap(av, bv, us, "users", resamples),
            "pairs": paired_bootstrap(av, bv, us, "pairs", resamples)}


def better_baseline(rows: Sequence[dict]) -> str:
    """The baseline (b1 or b2) with the higher exactly-latest rate on these very rows (ties: b1). Chosen on the REPORT
    fold itself, so it is biased in the baseline's favour; reported next to the separate comparisons."""
    k1 = sum(bool(r["b1"]) for r in rows)
    k2 = sum(bool(r["b2"]) for r in rows)
    return "b2" if k2 > k1 else "b1"


# ------------------------------------------------------------------------------------------------ protocol guard
class ProtocolError(SystemExit):
    """Raised (as a SystemExit with a message) when the development protocol would be broken."""


def require_choice(path: Path) -> dict:
    """The REPORT fold may only be called, or scored, once the DEV choice file exists and is well-formed."""
    path = Path(path)
    if not path.exists():
        raise ProtocolError(f"refusing: {path} does not exist; run `dev` then `choose` before touching the REPORT fold")
    try:
        c = json.loads(path.read_text())
    except ValueError:
        raise ProtocolError(f"refusing: {path} is not valid JSON") from None
    if c.get("variant") not in VARIANTS:
        raise ProtocolError(f"refusing: {path} has no valid variant (one of {VARIANTS})")
    return c


def choose_variant(dev_rows: Sequence[dict]) -> dict:
    """DEV rows (one per pair and variant, each with `variant` and boolean `method`): the variant with the higher
    exactly-latest count wins; a tie goes to V1. Needs both variants on the same pairs."""
    ids = {v: {r["qa_id"] for r in dev_rows if r["variant"] == v} for v in VARIANTS}
    if ids["V1"] != ids["V2"] or not ids["V1"]:
        raise ProtocolError("refusing to choose: V1 and V2 do not cover the same non-empty set of DEV pairs")
    k = {v: sum(bool(r["method"]) for r in dev_rows if r["variant"] == v) for v in VARIANTS}
    n = len(ids["V1"])
    pick = "V2" if k["V2"] > k["V1"] else "V1"
    return {"variant": pick, "dev_exactly_latest": {v: rate(k[v], n) for v in VARIANTS},
            "rule": "higher DEV exactly-latest; tie -> V1", "n_dev_pairs": n}
