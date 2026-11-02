"""Pair sets for N2, read from the Stage 3 stores (read-only).

* ``judged_pairs``: every supersession / conflict / extension judged in Phase A, B0 and B0.2
  (tam.tags.evaluate.load_judged_links), each as (A, B) in the order the two memories were said.
* ``beam_pairs``: BEAM 100K's labelled knowledge_update (original_info / updated_info) and contradiction
  (first_statement / second_statement) pairs, mapped to memories of a store set by the messages they cite
  (tam.onto.metrics); the pair classified is the memory of each side nearest to the question (query embedding,
  cached), the "top" pairing of tam.onto.metrics.pair_linked.
* ``slot_pairs``: same-slot candidate pairs of a store set: consecutive memories (in said order) of one slot
  variant (the key after the 0.80 "same thing?" split; the pairs v3a's resolver compares), one-valued, not past.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from tam.norm.values import said_key

ROOT = Path(__file__).resolve().parents[2]
STORE_SETS = {"local": ROOT / "runs/typed/b1/sample", "p2": ROOT / "runs/typed/p2/stores"}


@dataclass
class MemPair:
    pid: str
    source: str                   # phaseA | b0 | b02 | beam:<set> | slot:<set>
    store: str
    user: str
    a: dict                       # earlier memory record
    b: dict                       # later memory record
    kind: str = ""                # judged: supersession | conflict | extension; beam: knowledge_update | contradiction
    verdict: str = ""             # judged: right | wrong
    tag: str = ""                 # judged: different-things | not-a-change | same-fact | ...
    extra: dict = field(default_factory=dict)


_stores: dict = {}


def load_store(store: str | Path, user: str) -> dict:
    k = (str(store), user)
    if k not in _stores:
        p = Path(store)
        if not p.is_absolute():
            p = ROOT / p
        d = json.loads((p / user.replace(":", "_") / "store.json").read_text(encoding="utf-8"))
        d["_by_mid"] = {m["mid"]: m for m in d["memories"]}
        _stores[k] = d
    return _stores[k]


def ordered(a: dict, b: dict) -> tuple[dict, dict]:
    return (a, b) if said_key(a) <= said_key(b) else (b, a)


def user_parity(user: str) -> str:
    m = re.search(r"(\d+)$", user)
    return "odd" if m and int(m.group(1)) % 2 else "even"


def judged_pairs() -> list[MemPair]:
    from tam.tags.evaluate import load_judged_links
    out = []
    for i, x in enumerate(load_judged_links(ROOT)):
        d = load_store(x.store, x.user)
        a, b = ordered(d["_by_mid"][x.a], d["_by_mid"][x.b])
        out.append(MemPair(f"J{i:03d}", x.source, x.store, x.user, a, b, x.kind, x.verdict, x.tag))
    return out


def beam_pairs(store_set: str, embedder=None, select: str = "sim") -> list[MemPair]:
    """The 80 BEAM 100K labelled pairs on one store set; side memories by citation. The pair classified:
    select="sim": the cross pair whose two texts are most similar (cosine; the likeliest "same thing" pair);
    select="question": the pair nearest the question (the larger of the two sides' smaller cosines)."""
    import numpy as np
    from tam.onto.metrics import beam_pairs as _pairs, citing, memories
    pairs = _pairs("beam_100k")
    root = STORE_SETS[store_set]
    qv = embedder.embed_queries([p.question for p in pairs]) if embedder is not None else None
    out = []
    for i, p in enumerate(pairs):
        d = load_store(root, p.user_id)
        mems = memories(d)
        A, B = citing(mems, p.side_a), citing(mems, p.side_b)
        rec = MemPair(f"{store_set}:{select}:{p.qa_id}", "beam:" + store_set, str(root), p.user_id, {}, {}, p.kind,
                      extra={"question": p.question, "covered": bool(A and B), "n_a": len(A), "n_b": len(B)})
        if A and B:
            cand = [(x, y) for x in A for y in B if x.mid != y.mid]
            if cand:
                if qv is not None:
                    texts = sorted({m.text for m in A + B})
                    vec = dict(zip(texts, embedder.embed(texts)))
                    q = qv[i]
                    if select == "sim":
                        x, y = max(cand, key=lambda c: float(vec[c[0].text] @ vec[c[1].text]))
                    else:
                        x, y = max(cand, key=lambda c: (min(float(vec[c[0].text] @ q), float(vec[c[1].text] @ q)),
                                                        float(vec[c[0].text] @ q) + float(vec[c[1].text] @ q)))
                else:
                    x, y = cand[0]
                a, b = ordered(d["_by_mid"][x.mid], d["_by_mid"][y.mid])
                rec.a, rec.b = a, b
                rec.extra["all_cross"] = [[c[0].mid, c[1].mid] for c in cand]
            else:
                rec.extra["merged"] = True
        out.append(rec)
    return out


def slot_pairs(store_set: str, users: Optional[list] = None) -> list[MemPair]:
    """Consecutive same-variant pairs (one-valued, not past, not retracted) of every user of a store set."""
    root = STORE_SETS[store_set]
    out = []
    for udir in sorted(p for p in root.iterdir() if (p / "store.json").exists()):
        d = load_store(root, udir.name.replace("_", ":", 1))
        user = d["user_id"]
        if users is not None and user not in users:
            continue
        dead = {m for r in d.get("retractions", []) for m in r["memories"]}
        groups: dict = {}
        for m in d["memories"]:
            if m["mid"] in dead or m["card"] != "one" or m["tense"] == "past":
                continue
            groups.setdefault(m["key"], []).append(m)
        for key, ms in groups.items():
            ms.sort(key=said_key)
            for x, y in zip(ms, ms[1:]):
                out.append(MemPair(f"{store_set}:{user}:{x['mid']}-{y['mid']}", "slot:" + store_set, str(root), user,
                                   x, y, "slot", extra={"key": key}))
    return out
