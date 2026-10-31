"""Key-quality metrics without annotators, for any keying of a user's memories (v3, v3c, O1a, O1b, free).

The unit is a memory of a store dump (TypedStore.dump()): its slot under the keying being measured, its text and
the message ids it cites (restatements add evidence to the memory they restate).

* **Pair recall.** BEAM's knowledge_update questions carry `source_chat_ids` {original_info: [...], updated_info:
  [...]} and its contradiction_resolution questions {first_statement: [...], second_statement: [...]}: two message
  sets that hold two values of one attribute. A pair is linked when two different memories, one citing each side,
  share a slot; three strengths (pair_linked): **top** (the question's nearest memory on each side; the headline),
  **near** (a shared slot holding one side's nearest memory), **any** (any shared slot; loose). One memory citing
  both sides is a merge, counted apart. `covered` = both sides have at least one memory (the ceiling).
* **Slot purity (proxy).** For slots with >= 2 memories, a memory pair is judged "same attribute" when the
  cosine of the two memory texts is >= 0.80, the "same thing?" threshold B0 calibrated on 43 judged links (same-
  thing precision 0.87, recall 0.62 there; docs/STAGE3.md). It is a lower-bound-leaning proxy: it misses same-
  attribute pairs worded differently. Reported micro (all pairs) and macro (mean over slots). A blind sample
  labelled by annotators (make_blind / score_blind) gives the direct estimate on the pilot.
* **Extraction stats** (O1 only): coverage (share of statements with an ontology property), class coverage, and the
  menu hit rate (rank of the chosen property in the retrieved menu: top-5, top-10, top-30, from a known fact).
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable, Optional

import numpy as np

from tam import config

PURITY_THRESHOLD = 0.80
_MID = re.compile(r":m(\d+)(?:#p\d+)?$")


# ------------------------------------------------------------------------------------------------ labelled pairs
@dataclass
class Pair:
    qa_id: str
    user_id: str
    kind: str                      # knowledge_update | contradiction
    side_a: list                   # prepared message ids (all split parts)
    side_b: list
    question: str
    raw: dict = field(default_factory=dict)


def message_index(user_id: str, adds: Iterable[dict]) -> dict[int, list[str]]:
    """BEAM message number -> prepared message ids of this user (a split message has several parts)."""
    out: dict[int, list[str]] = defaultdict(list)
    for a in adds:
        for mid in a["_message_ids"]:
            m = _MID.search(mid)
            if m:
                out[int(m.group(1))].append(mid)
    return out


def beam_pairs(dataset: str = "beam_100k", users: Optional[Iterable[str]] = None) -> list[Pair]:
    from tam.onto.run import load_adds
    raw = config.DATA_DIR / "raw" / dataset
    out = []
    convs = sorted((p for p in raw.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    want = set(users) if users is not None else None
    for d in convs:
        uid = f"{dataset}:conv-{d.name}"
        if want is not None and uid not in want:
            continue
        pq = json.loads((d / "probing_questions.json").read_text(encoding="utf-8"))
        idx = message_index(uid, load_adds(uid))
        for ability, kind, (ka, kb) in (("knowledge_update", "knowledge_update", ("original_info", "updated_info")),
                                        ("contradiction_resolution", "contradiction",
                                         ("first_statement", "second_statement"))):
            for i, it in enumerate(pq.get(ability, [])):
                src = it.get("source_chat_ids") or {}
                if not isinstance(src, dict):
                    continue
                a = [m for n in src.get(ka, []) for m in idx.get(int(n), [])]
                b = [m for n in src.get(kb, []) for m in idx.get(int(n), [])]
                out.append(Pair(f"{uid}:{ability}:{i}", uid, kind, a, b, it.get("question", ""),
                                {ka: src.get(ka), kb: src.get(kb)}))
    return out


# ------------------------------------------------------------------------------------------------ memories
@dataclass
class Mem:
    mid: str
    slot: str
    text: str
    evidence: set
    value: str = ""


def base_id(mid: str) -> str:
    return mid.split("#")[0]


def memories(dump: dict, keying: str = "slot") -> list[Mem]:
    """A store dump's memories (retracted ones left out) under a keying: "slot" = the key the extractor's output
    maps to (v3: the normalised model key; O1: subject + property); "variant" = after the 0.80 "same thing?" split
    (`slot#n`, what v3c's timelines group by)."""
    dead = {m for r in dump.get("retractions", []) for m in r["memories"]}
    out = []
    for m in dump["memories"]:
        if m["mid"] in dead:
            continue
        if keying == "variant" and m["card"] == "one":
            slot = m["key"]
        else:
            slot = m["slot"]
        ev = set(m["evidence"]) | {base_id(e) for e in m["evidence"]}
        out.append(Mem(m["mid"], slot, m["text"], ev, m.get("value", "")))
    return out


def citing(mems: list[Mem], ids: Iterable[str]) -> list[Mem]:
    ids = set(ids) | {base_id(i) for i in ids}
    return [m for m in mems if m.evidence & ids]


def _top(ms: list[Mem], qvec, vecs: dict, exclude: Optional[str] = None) -> Optional[Mem]:
    ms = [m for m in ms if m.mid != exclude]
    return max(ms, key=lambda m: float(vecs[m.mid] @ qvec)) if ms else None


def pair_linked(p: Pair, mems: list[Mem], qvec=None, vecs: Optional[dict] = None) -> dict:
    """Is the labelled pair keyed together? Two *different* memories, one citing side A and one citing side B,
    must share a slot (one memory citing both sides is a merge, e.g. the update restated as the old value, and is
    counted apart as `merged`, never as linked).
    any:  some such pair of memories shares a slot (loose: a message with several facts gives a coarse keying
          several chances of an accidental shared slot);
    near: a shared slot that holds the memory most similar to the question on side A or on side B;
    top:  the question's nearest memory on side A and the nearest *other* memory on side B share a slot (strict)."""
    A, B = citing(mems, p.side_a), citing(mems, p.side_b)
    shared = set()
    for a in A:
        for b in B:
            if a.slot == b.slot and a.mid != b.mid:
                shared.add(a.slot)
    row = {"any": bool(shared), "shared_slots": sorted(shared), "n_a": len(A), "n_b": len(B),
           "covered": bool(A) and bool(B),
           "merged": any(a.mid == b.mid for a in A for b in B) and
           set(map(base_id, p.side_a)) != set(map(base_id, p.side_b))}
    if qvec is not None and vecs is not None and A and B:
        ta, tb = _top(A, qvec, vecs), _top(B, qvec, vecs)
        row["near"] = bool(shared & {ta.slot, tb.slot})
        tb2 = _top(B, qvec, vecs, exclude=ta.mid)
        row["top"] = bool(tb2 is not None and tb2.slot == ta.slot)
    elif qvec is not None:
        row["near"] = row["top"] = False
    return row


def pair_recall(pairs: list[Pair], mems_by_user: dict[str, list[Mem]], qvecs: Optional[dict] = None,
                vecs: Optional[dict] = None) -> dict:
    rows = []
    for p in pairs:
        if p.user_id not in mems_by_user:
            continue
        r = pair_linked(p, mems_by_user[p.user_id], qvecs[p.qa_id] if qvecs is not None else None, vecs)
        rows.append({"qa_id": p.qa_id, "kind": p.kind, **r})

    def agg(rs):
        n = len(rs)
        d = {"n": n, "covered": sum(r["covered"] for r in rs), "merged": sum(r["merged"] for r in rs)}
        for k in ("top", "near", "any"):
            if rs and k in rs[0]:
                d[k] = sum(1 for r in rs if r[k])
                d["recall_" + k] = round(d[k] / n, 3) if n else None
        d["shared_slots_mean"] = round(float(np.mean([len(r["shared_slots"]) for r in rs])), 2) if rs else None
        return d
    return {"all": agg(rows), "knowledge_update": agg([r for r in rows if r["kind"] == "knowledge_update"]),
            "contradiction": agg([r for r in rows if r["kind"] == "contradiction"]), "rows": rows}


# ------------------------------------------------------------------------------------------------ purity, slots
def slot_groups(mems: list[Mem]) -> dict[str, list[Mem]]:
    g: dict[str, list[Mem]] = defaultdict(list)
    for m in mems:
        g[m.slot].append(m)
    return g


def slot_stats(mems: list[Mem]) -> dict:
    g = slot_groups(mems)
    sizes = [len(v) for v in g.values()]
    multi = [s for s in sizes if s >= 2]
    return {"memories": len(mems), "slots": len(g), "multi_slots": len(multi),
            "memories_in_multi": sum(multi), "share_in_multi": round(sum(multi) / len(mems), 3) if mems else None,
            "largest_slot": max(sizes) if sizes else 0,
            "pairs_in_slots": sum(s * (s - 1) // 2 for s in sizes)}


def purity_proxy(mems: list[Mem], vecs: dict, threshold: float = PURITY_THRESHOLD) -> dict:
    """Pairs of memories within a slot judged "same attribute" by text cosine >= threshold. Raw counts are kept so
    users can be pooled: micro = all pairs, macro = mean over slots (each slot with >= 2 memories counts once)."""
    pairs = same = 0
    per_slot = []
    for slot, ms in slot_groups(mems).items():
        if len(ms) < 2:
            continue
        n = k = 0
        for a, b in combinations(ms, 2):
            n += 1
            k += float(vecs[a.mid] @ vecs[b.mid]) >= threshold
        pairs += n
        same += k
        per_slot.append(k / n)
    return {"pairs": pairs, "same": same, "micro": round(same / pairs, 3) if pairs else None,
            "macro": round(float(np.mean(per_slot)), 3) if per_slot else None, "slots": len(per_slot),
            "per_slot": per_slot, "threshold": threshold}


# ------------------------------------------------------------------------------------------------ O1 extraction stats
def extraction_stats(statements: list[dict]) -> dict:
    """Over the statements O1b kept (echoes of known facts, dropped by the echo guard, are left out)."""
    statements = [s for s in statements if "o1b" not in (s.get("dropped_in") or [])]
    n = len(statements)
    with_p = [s for s in statements if s.get("property")]
    ranks = [s["prop_rank"] for s in with_p if s.get("prop_rank")]
    known = sum(1 for s in with_p if s.get("prop_from_known"))
    hows = Counter(s.get("how") for s in statements)
    props = Counter(s["property"] for s in with_p)
    return {
        "statements": n,
        "coverage": round(len(with_p) / n, 3) if n else None,
        "with_property": len(with_p),
        "class_coverage": round(sum(1 for s in statements if s.get("subject_class")) / n, 3) if n else None,
        "hit_top5": round(sum(1 for r in ranks if r <= 5) / len(with_p), 3) if with_p else None,
        "hit_top10": round(sum(1 for r in ranks if r <= 10) / len(with_p), 3) if with_p else None,
        "hit_top30": round(sum(1 for r in ranks if r <= 30) / len(with_p), 3) if with_p else None,
        "from_known_fact": round(known / len(with_p), 3) if with_p else None,
        "rank_median": float(np.median(ranks)) if ranks else None,
        "subject_resolution": dict(hows),
        "distinct_properties": len(props),
        "top_properties": props.most_common(15),
    }


def token_overhead(o1_recs: list[dict], v3_recs: list[dict]) -> dict:
    """Prompt tokens per Add, O1 vs prompt v3, on the Adds both called (the model's own counts), plus the o200k
    size of the menu block and of the whole user turn (what gpt-4o-mini would bill)."""
    v3 = {r["add_index"]: r for r in v3_recs if "prompt_tokens" in r}
    o1 = {r["add_index"]: r for r in o1_recs if "prompt_tokens" in r}
    both = sorted(set(v3) & set(o1))
    out = {"adds_both": len(both)}
    if both:
        out["o1_prompt_mean"] = round(float(np.mean([o1[i]["prompt_tokens"] for i in both])), 1)
        out["v3_prompt_mean"] = round(float(np.mean([v3[i]["prompt_tokens"] for i in both])), 1)
        out["delta_mean"] = round(out["o1_prompt_mean"] - out["v3_prompt_mean"], 1)
        out["delta_ratio"] = round(out["o1_prompt_mean"] / out["v3_prompt_mean"], 3)
        out["o1_completion_mean"] = round(float(np.mean([o1[i]["completion_tokens"] for i in both])), 1)
        out["v3_completion_mean"] = round(float(np.mean([v3[i]["completion_tokens"] for i in both])), 1)
        out["o1_seconds_mean"] = round(float(np.mean([o1[i]["seconds"] for i in both])), 1)
        out["v3_seconds_mean"] = round(float(np.mean([v3[i]["seconds"] for i in both])), 1)
    menus = [r["o200k_menu"] for r in o1.values() if "o200k_menu" in r]
    if menus:
        out["o200k_menu_mean"] = round(float(np.mean(menus)), 1)
        out["o200k_user_turn_mean"] = round(float(np.mean([r["o200k_user_turn"] for r in o1.values()])), 1)
    return out


# ------------------------------------------------------------------------------------------------ blind purity sample
def make_blind(variants: dict[str, list[Mem]], n_per_variant: int = 30, seed: int = 0) -> tuple[list, dict]:
    """One random memory pair from each of n randomly chosen multi-memory slots per variant, shuffled together and
    renamed. Returns (items for annotators: id + two texts, key: id -> (variant, slot))."""
    rng = random.Random(seed)
    items, key = [], {}
    for v, mems in sorted(variants.items()):
        slots = sorted((s, ms) for s, ms in slot_groups(mems).items() if len(ms) >= 2)
        rng.shuffle(slots)
        for slot, ms in slots[:n_per_variant]:
            a, b = rng.sample(ms, 2)
            items.append({"a": a.text, "b": b.text, "_v": v, "_slot": slot, "_mids": [a.mid, b.mid]})
    rng.shuffle(items)
    out = []
    for i, it in enumerate(items):
        pid = f"P{i + 1:03d}"
        out.append({"id": pid, "a": it["a"], "b": it["b"]})
        key[pid] = {"variant": it["_v"], "slot": it["_slot"], "mids": it["_mids"]}
    return out, key


def score_blind(labels: dict[str, str], key: dict) -> dict:
    """labels: id -> same | different | unclear. Purity = same / labelled; unclear counts as not same (strict)."""
    agg: dict[str, Counter] = defaultdict(Counter)
    for pid, lab in labels.items():
        if pid in key:
            agg[key[pid]["variant"]][lab] += 1
    out = {}
    for v, c in sorted(agg.items()):
        n = sum(c.values())
        out[v] = {"n": n, **dict(c), "purity_strict": round(c["same"] / n, 3) if n else None,
                  "purity_excl_unclear": round(c["same"] / (c["same"] + c["different"]), 3)
                  if (c["same"] + c["different"]) else None}
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (round((c - r) / d, 3), round((c + r) / d, 3))


# ------------------------------------------------------------------------------------------------ property fit sample
def make_fit_sample(statements: list[dict], onto, n: int = 40, seed: int = 0) -> tuple[list, dict]:
    """A random sample of O1 statements that got a property, for annotators to judge whether the property names the
    statement's attribute: fit (the property's label and description say what the value is), loose (related but
    too broad, too narrow or the inverse direction), wrong (another attribute). Items show the statement, the
    subject and the property's label and description; nothing about the keys or other variants."""
    rng = random.Random(seed)
    pool = [s for s in statements if s.get("property")]
    pick = rng.sample(pool, min(n, len(pool)))
    items, key = [], {}
    for i, s in enumerate(pick):
        c = onto.get(s["property"]) or {}
        fid = f"F{i + 1:03d}"
        items.append({"id": fid, "statement": s["text"], "value": s["value"], "subject": s["subject"],
                      "property": c.get("label"), "property_description": c.get("description", "")[:200]})
        key[fid] = {"property": s["property"], "prop_rank": s.get("prop_rank"), "add_index": s.get("add_index")}
    return items, key


def score_fit(labels: dict[str, str]) -> dict:
    c = Counter(labels.values())
    n = sum(c.values())
    return {"n": n, **dict(c), "fit_share": round(c["fit"] / n, 3) if n else None,
            "fit_or_loose_share": round((c["fit"] + c["loose"]) / n, 3) if n else None,
            "fit_wilson": wilson(c["fit"], n)}
