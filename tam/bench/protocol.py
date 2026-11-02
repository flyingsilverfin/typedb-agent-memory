"""E0's fixed blind-labelling protocol: the same fresh precision check for every future extractor.

* **Users** (frozen, `bench/extraction/protocol.json`): 6 BEAM 100K and 6 LongMemEval-S knowledge-update users,
  drawn once with seed 0 from the users both baselines were scored on.
* **Memories**: 5 per user (60), stratified by kind within the user (Stage 3's allocation: each kind
  proportional, at least 2 when it has them), seed 0 for every extractor.
* **Controls**: 10 memories already labelled in the P2 blind round with both annotators agreeing (4 correct,
  3 partly, 3 wrong where available), mixed in to measure this round's strictness.
* Shuffled with the seed, renamed M01..M70; the annotators see the memory's text, subject / slot, value, kind,
  tense / time when present, and its cited messages with their speaker; never the extractor, tags or ids.
* **Two annotators**, the rubric in `bench/extraction/rubric.md`, the prompt in `annotator_prompt.md`; per memory the
  stricter label of the two counts. Report correct / partly / wrong / trivial shares with Wilson intervals, the
  error tags, agreement, and the controls' agreement with their earlier labels.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Optional

from tam.bench import stores as ST

PROTOCOL = ST.ROOT / "bench/extraction/protocol.json"
RANK = {"correct": 0, "partly": 1, "wrong": 2}
SEED = 0
PER_USER = 5
USER_CAP, ASSISTANT_CAP = 2000, 600


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text())


def sample_user(mems: list[dict], k: int, rng: random.Random) -> list[dict]:
    """k memories of one user, stratified by kind (Stage 3's allocation rule)."""
    by_kind: dict = {}
    for m in mems:
        by_kind.setdefault(m.get("kind") or "fact", []).append(m)
    total = sum(len(v) for v in by_kind.values())
    if total <= k:
        return list(mems)
    alloc = {kind: min(len(v), max(2, round(k * len(v) / total))) for kind, v in by_kind.items()}
    while sum(alloc.values()) > k:
        alloc[max(alloc, key=lambda x: (alloc[x], x))] -= 1
    while sum(alloc.values()) < k and any(alloc[x] < len(by_kind[x]) for x in by_kind):
        alloc[max(by_kind, key=lambda x: (len(by_kind[x]) - alloc[x], x))] += 1
    out = []
    for kind, v in sorted(by_kind.items()):
        out += rng.sample(sorted(v, key=lambda m: m["mid"]), alloc[kind])
    return out


def _msg_line(mid: str, msgs: dict) -> str:
    m = msgs.get(mid) or msgs.get(ST.base_id(mid))
    if m is None:
        return f"      - (missing message {mid})"
    cap = ASSISTANT_CAP if m["role"] == "assistant" else USER_CAP
    t = m["content"].replace("\n", " ")
    t = t[:cap] + (" ...[cut]" if len(t) > cap else "")
    return f"      - [{m['role']}] {t}"


def mem_block(m: dict, msgs: dict, ev_limit: int = 3) -> list[str]:
    lines = [f"    kind: {m.get('kind')}" + (f", tense {m['tense']}" if m.get("tense") else "")
             + (f", card {m['card']}" if m.get("card") else "") + (", negated" if m.get("neg") else ""),
             f"    text: {m['text']}",
             f"    subject / slot: {m.get('subject') or ''} / {m['slot']}" + (f" | value: {m['value']}"
                                                                         if m.get("value") else "")]
    st = m.get("start") or {}
    if st or m.get("time_expression"):
        lines.append(f"    time: {st.get('label')} ({st.get('precision')}) | expression: {m.get('time_expression')!r}")
    lines.append(f"    evidence ({len(m['evidence'])}):")
    lines += [_msg_line(e, msgs) for e in m["evidence"][:ev_limit]]
    if len(m["evidence"]) > ev_limit:
        lines.append(f"      - ... {len(m['evidence']) - ev_limit} more")
    return lines


def make(store_dir: Path | str, out_dir: Path, rubric: str, seed: int = SEED) -> dict:
    """Write review_blind.md (holds dataset text: runs/, never git) and key.json; return the key."""
    P = protocol()
    users = P["users"]
    dumps = ST.load_store_dir(store_dir, users=users)
    missing = [u for u in users if u not in dumps]
    rng = random.Random(seed)
    items = []
    for u in users:
        if u in dumps:
            items += [("new", u, m["mid"]) for m in sample_user(ST.live(dumps[u]), P["per_user"], rng)]
    items += [("control", c["user"], c["mid"], c) for c in P["controls"]]
    rng.shuffle(items)
    msgs = ST.load_messages({it[1] for it in items})
    key = {"store": str(store_dir), "seed": seed, "missing_users": missing, "memories": {}}
    out = ["# Blind review set (E0 protocol)", "", rubric.strip(), "", "## Memories", ""]
    for i, it in enumerate(items, 1):
        item = f"M{i:02d}"
        if it[0] == "new":
            m = next(x for x in dumps[it[1]]["memories"] if x["mid"] == it[2])
            key["memories"][item] = {"version": "new", "user": it[1], "mid": it[2]}
        else:
            c = it[3]
            m = ST.named_memory(c["store"], c["user"], c["mid"])
            key["memories"][item] = {"version": "control", "user": c["user"], "mid": c["mid"], "store": c["store"],
                                     "earlier_label": c["label"]}
        out.append(f"### {item}")
        out += mem_block(m, msgs[it[1]])
        out.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "key.json").write_text(json.dumps(key, indent=1))
    (out_dir / "review_blind.md").write_text("\n".join(out) + "\n")
    return key


def wilson(k: int, n: int) -> Optional[list]:
    from tam.bench.score import wilson as w
    return w(k, n)


def _counts(items: list[str], labels: dict) -> dict:
    c = Counter(labels[k][0] for k in items)
    n = len(items)
    return {"n": n, **{x: c[x] for x in ("correct", "partly", "wrong")},
            "trivial": sum(1 for k in items if labels[k][2]),
            "wrong_share": round(c["wrong"] / n, 3) if n else None, "wrong_ci95": wilson(c["wrong"], n),
            "correct_share": round(c["correct"] / n, 3) if n else None, "correct_ci95": wilson(c["correct"], n),
            "error_tags": dict(Counter(t for k in items for t in labels[k][1]).most_common())}


def score(key: dict, annotators: dict[str, dict], gate_wrong: float = 0.10) -> dict:
    """annotators: name -> {item: [label, [error tags], trivial]}."""
    mem = key["memories"]
    new = sorted(k for k, v in mem.items() if v["version"] == "new")
    ctrl = sorted(k for k, v in mem.items() if v["version"] == "control")
    res: dict = {name: {"new": _counts(new, l), "controls": _counts(ctrl, l),
                        "controls_agree": sum(1 for k in ctrl if l[k][0] == mem[k]["earlier_label"])}
                 for name, l in annotators.items()}
    if len(annotators) >= 2:
        ls = list(annotators.values())
        strict = {k: [max((l[k][0] for l in ls), key=RANK.get), sorted({t for l in ls for t in l[k][1]}),
                      any(l[k][2] for l in ls)] for k in mem}
        res["agreement"] = {"label": sum(1 for k in mem if len({l[k][0] for l in ls}) == 1), "n": len(mem)}
        res["stricter"] = {"new": _counts(new, strict), "controls": _counts(ctrl, strict)}
        w = res["stricter"]["new"]["wrong_share"]
        res["gate_wrong_le_10pct"] = None if w is None else w <= gate_wrong
    return res
