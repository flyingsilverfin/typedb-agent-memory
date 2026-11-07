"""RD1 Part B: the pre-registered sample and run order (pure; ids only, no text).

TARGET  = the 80 BEAM knowledge_update + contradiction questions of E0's labelled pairs.
CONTROL = 5 questions per category for 7 other categories (seeded), 35 in all.
ORDER   = class D (the three prompts differ in some arm pair) first, targets alternating KU, CR with a class-D control
          after every 4 targets; then the remaining class D; class I (all three prompts identical) last, arm N only.
"""
from __future__ import annotations

import hashlib
import random
from typing import Iterable, Sequence

SEED = 20261107
KU, CR = "knowledge_update", "contradiction_resolution"
TARGET_CATEGORIES = (KU, CR)
CONTROL_CATEGORIES = ("abstention", "information_extraction", "instruction_following", "multi_session_reasoning",
                      "preference_following", "summarization", "temporal_reasoning")   # not event_ordering (27 extra judge calls)
PER_CONTROL_CATEGORY = 5
CONTROL_EVERY = 4
ARMS = ("N", "T", "S")


def shuffled(ids: Iterable[str], key: str, seed: int = SEED) -> list[str]:
    """Seeded shuffle of the sorted list; independent of PYTHONHASHSEED."""
    out = sorted(ids)
    random.Random(f"{seed}:{key}").shuffle(out)
    return out


def pair_kind(pair: dict) -> str:
    """The category name a labelled pair has in questions.jsonl."""
    return KU if pair["kind"] == "knowledge_update" else CR


def sample(questions: Sequence[dict], pairs: Sequence[dict], seed: int = SEED) -> dict:
    """{"target": {KU: [qa_id...], CR: [...]}, "control": {category: [qa_id x5]}} (shuffled, ids only)."""
    by_id = {q["qa_id"]: q for q in questions}
    target = {KU: [], CR: []}
    for p in pairs:
        if p["dataset"] != "beam_100k":
            continue
        q = by_id.get(p["qa_id"])
        if q is None:
            raise ValueError(f"pair {p['id']} has no question {p['qa_id']}")
        if q["category"] != pair_kind(p):
            raise ValueError(f"pair {p['id']} is {p['kind']} but its question is {q['category']}")
        target[q["category"]].append(p["qa_id"])
    if len(set(target[KU]) | set(target[CR])) != len(target[KU]) + len(target[CR]):
        raise ValueError("a question is in two pairs")
    target = {k: shuffled(v, f"target:{k}", seed) for k, v in target.items()}
    control = {}
    for cat in CONTROL_CATEGORIES:
        ids = [q["qa_id"] for q in questions if q["category"] == cat]
        control[cat] = shuffled(ids, f"control:{cat}", seed)[:PER_CONTROL_CATEGORY]
    return {"seed": seed, "target": target, "control": control}


def run_order(smp: dict, classes: dict, seed: int = SEED) -> list[dict]:
    """classes: qa_id -> "D" | "I" for every sampled question. Returns [{qa_id, kind, category, class, position,
    arms}] with kind "ku" | "cr" | "control"."""
    kind = {q: "ku" for q in smp["target"][KU]}
    kind.update({q: "cr" for q in smp["target"][CR]})
    cat = {q: KU for q in smp["target"][KU]}
    cat.update({q: CR for q in smp["target"][CR]})
    for c, ids in smp["control"].items():
        for q in ids:
            kind[q], cat[q] = "control", c
    missing = set(kind) - set(classes)
    if missing:
        raise ValueError(f"no class for {sorted(missing)[:3]}")
    ku = [q for q in smp["target"][KU] if classes[q] == "D"]
    cr = [q for q in smp["target"][CR] if classes[q] == "D"]
    targets, i = [], 0
    while i < max(len(ku), len(cr)):
        if i < len(ku):
            targets.append(ku[i])
        if i < len(cr):
            targets.append(cr[i])
        i += 1
    ctl = {c: [q for q in ids if classes[q] == "D"] for c, ids in smp["control"].items()}

    def next_control(state: dict):
        for _ in range(len(CONTROL_CATEGORIES)):
            c = CONTROL_CATEGORIES[state["i"] % len(CONTROL_CATEGORIES)]
            state["i"] += 1
            if ctl[c]:
                return ctl[c].pop(0)
        return None

    order, st = [], {"i": 0}
    for n, q in enumerate(targets, 1):
        order.append(q)
        if n % CONTROL_EVERY == 0:
            c = next_control(st)
            if c:
                order.append(c)
    rest = [q for c in CONTROL_CATEGORIES for q in ctl[c]]          # remaining class-D controls
    order += rest
    klass_i = shuffled([q for q in kind if classes[q] == "I"], "order:I", seed)
    order += klass_i
    return [{"qa_id": q, "kind": kind[q], "category": cat[q], "class": classes[q], "position": n,
             "arms": list(ARMS) if classes[q] == "D" else ["N"]} for n, q in enumerate(order, 1)]


def prompt_class(shas: dict) -> str:
    """D when the three prompts differ in at least one arm pair, I when all are identical."""
    return "I" if len({shas[a] for a in ARMS}) == 1 else "D"


def sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
