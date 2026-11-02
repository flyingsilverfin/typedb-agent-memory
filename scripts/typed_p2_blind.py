"""P2: a blind precision check of the gpt-4o-mini extraction (prompt v4), with local-extractor controls.

    .venv/bin/python scripts/typed_p2_blind.py make     # runs/typed/p2/blind/review_blind.md, tags_review.md, key.json
    .venv/bin/python scripts/typed_p2_blind.py score    # needs labels_blind.json (and labels_tags.json)

Memories: 30 drawn from the P2 stores (3 each from 10 users, 5 BEAM 100K and 5 LongMemEval-S users drawn with a
seed, stratified by kind as scripts/typed_review.py), plus 10 controls drawn from the B0.2 blind round's labelled
memories (local qwen3-30b extractor, prompt v3: runs/typed/b02/labels_blind.json). Shuffled and renamed (M01..M40);
tags, memory ids and versions are not shown, so the annotator cannot tell the extractors apart. Same rubric as
B0 / B0.2: correct (every field right), partly (true and supported, but a field would mislead resolution or a
reader), wrong (not supported by the user's words, or false as dated); trivial = a help request or meta-chat.

Tags (not blind: only P2 memories have them): for the same 30 memories, does the tag set name the specific thing,
name the attribute, keep numbers inside names, and avoid values and generic words?
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.typed_review import messages_of  # noqa: E402
from scripts.typed_review_blind import mem_block, sample_memories, stores_of  # noqa: E402

P2 = ROOT / "runs/typed/p2"
OUT = P2 / "blind"
B02 = ROOT / "runs/typed/b02"
SEED = 7


def make() -> None:
    rng = random.Random(SEED)
    stores = stores_of(P2 / "stores")
    beam = sorted(u for u in stores if u.startswith("beam_100k"))
    lme = sorted(u for u in stores if u.startswith("longmemeval_s"))
    users = rng.sample(beam, 5) + rng.sample(lme, 5)
    picked = [("p2", u, mid) for u, mid in sample_memories({u: stores[u] for u in users}, 30, rng, SEED)]
    labels = json.loads((B02 / "labels_blind.json").read_text())["memories"]
    bkey = json.loads((B02 / "blind" / "key.json").read_text())["memories"]
    pool = sorted(k for k in labels if bkey[k]["version"] != "old")       # B0.2's own (prompt v3) memories
    controls = rng.sample(pool, 10)
    store_dirs = {"v3b": B02 / "v3b", "v3a": B02 / "v3a"}
    items = picked + [("b02", bkey[k]["user"], bkey[k]["mid"], k) for k in controls]
    rng.shuffle(items)
    old_stores = {v: stores_of(d) for v, d in store_dirs.items()}
    msgs = {}
    key = {"memories": {}}
    out = ["# Blind review set (P2)", "",
           "Rubric: **correct** = every field right (text, key, value, start and precision, kind, tense, "
           "cardinality); **partly** = the claim is true and supported by the user's own words, but a field would "
           "mislead resolution or a reader; **wrong** = not supported by the user's words (assistant's suggestion, "
           "wrong value, evidence that does not say it) or false as dated. Also mark **trivial** (a help request or "
           "meta-chat kept as a memory). Error tags: key-too-generic, request-as-fact, wrong-value, "
           "assistant-attributed, mis-cited-evidence, compound-value, wrong-cardinality, wrong-kind, "
           "key-names-value, wrong-time, other.", "", "## Memories", ""]
    tag_out = ["# Tag review (P2 memories only)", "",
               "For each memory: does its tag set (a) name the specific thing it is about, (b) name the attribute, "
               "(c) keep numbers inside names (\"sprint 2\", not \"sprint\"), (d) avoid values, dates and generic "
               "words? Label each tag set good / partly / poor, with the failed criteria.", ""]
    for i, it in enumerate(items, 1):
        item = f"M{i:02d}"
        if it[0] == "p2":
            _, u, mid = it
            m = next(x for x in stores[u]["memories"] if x["mid"] == mid)
            key["memories"][item] = {"version": "p2", "user": u, "mid": mid}
        else:
            _, u, mid, old_item = it
            ver = bkey[old_item]["version"]
            m = next(x for x in old_stores[ver][u]["memories"] if x["mid"] == mid)
            key["memories"][item] = {"version": "b02-" + ver, "user": u, "mid": mid, "b02_item": old_item,
                                     "b02_label": labels[old_item]}
        if u not in msgs:
            msgs[u] = messages_of(u)
        out.append(f"### {item} ({u})")
        out += mem_block(m, msgs[u])
        out.append("")
        if it[0] == "p2":
            tag_out += [f"### {item} ({u})", f"    text: {m['text']}", f"    key: {m['key'].split('#')[0]} | "
                        f"value: {m['value']}", f"    tags: {'; '.join(m.get('tags') or [])}", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    (OUT / "review_blind.md").write_text("\n".join(out))
    (OUT / "tags_review.md").write_text("\n".join(tag_out))
    print(f"{len(items)} memories ({len(controls)} controls); users {users}")


def _score_labels(key: dict, labels: dict) -> dict:
    res: dict = {}
    for ver in ("p2", "b02"):
        items = [k for k, v in key.items() if v["version"].startswith(ver)]
        c = Counter(labels[k][0] for k in items)
        tags = Counter(t for k in items for t in labels[k][1])
        res[ver] = {"n": len(items), "correct": c["correct"], "partly": c["partly"], "wrong": c["wrong"],
                    "trivial": sum(1 for k in items if labels[k][2]), "error_tags": dict(tags.most_common())}
        for split in ("beam_100k", "longmemeval_s"):
            sub = [k for k in items if key[k]["user"].startswith(split)]
            cs = Counter(labels[k][0] for k in sub)
            res[ver][split] = {"n": len(sub), **{x: cs[x] for x in ("correct", "partly", "wrong")}}
    ctrl = [k for k, v in key.items() if v["version"].startswith("b02")]
    res["controls_agree_with_b02"] = sum(1 for k in ctrl if labels[k][0] == key[k]["b02_label"][0])
    return res


RANK = {"correct": 0, "partly": 1, "wrong": 2}


def score() -> None:
    """Each annotator's labels (labels_blind_a.json, labels_blind_b.json), their agreement, and the stricter of the
    two per memory; the tag labels."""
    key = json.loads((OUT / "key.json").read_text())["memories"]
    files = sorted(OUT.glob("labels_blind_*.json"))
    labs = {f.stem.rsplit("_", 1)[1]: json.loads(f.read_text())["memories"] for f in files}
    res: dict = {name: _score_labels(key, l) for name, l in labs.items()}
    if len(labs) == 2:
        (na, la), (nb, lb) = labs.items()
        res["agreement"] = {"label": sum(1 for k in key if la[k][0] == lb[k][0]), "n": len(key)}
        strict = {k: [max(la[k][0], lb[k][0], key=RANK.get), sorted(set(la[k][1]) | set(lb[k][1])),
                      la[k][2] or lb[k][2]] for k in key}
        res["stricter_of_two"] = _score_labels(key, strict)
    ctrl = [k for k, v in key.items() if v["version"].startswith("b02")]
    res["controls_b02_labels"] = dict(Counter(key[k]["b02_label"][0] for k in ctrl))
    tp = OUT / "labels_tags.json"
    if tp.exists():
        tl = json.loads(tp.read_text())
        res["tags"] = {"n": len(tl), **dict(Counter(v[0] for v in tl.values())),
                       "failed": dict(Counter(t for v in tl.values() for t in v[1]).most_common())}
    (OUT / "scores.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    a = ap.parse_args()
    make() if a.step == "make" else score()
