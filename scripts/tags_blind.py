"""T1: a fresh blind sample of top-1 neighbours, the out-of-sample precision check the judged Stage 3 links cannot give
(those links are almost all inside one slot, so they test within-slot discrimination only).

    .venv/bin/python scripts/tags_blind.py make [--n 40] [--seed 11]    # runs/tags/blind/{items.json, key.json}
    # annotators write runs/tags/blind/labels.json: {"N001": "same" | "related" | "unrelated", ...}
    .venv/bin/python scripts/tags_blind.py score                         # runs/tags/blind/scores.json

For n seeded random B1 memories (spread over the 20 users), the top-1 neighbour under each score (ties by a fixed
random order, seed 0 of tags_eval.py). Items show the two memory texts and the dates they were said; nothing about
keys, tags, scores or which score chose the pair; a pair chosen by several scores is shown once.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.onto.metrics import wilson                                   # noqa: E402
from tam.tags import score as S                                         # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import tags_eval as TE                                                  # noqa: E402

OUT = ROOT / "runs/tags/blind"
SCORES = ("T", "K/slot+T", "E/text/user", "H0.5:E/text/user")


def make(n: int, seed: int) -> None:
    from tam.models import Embedder
    emb = Embedder()
    users = sorted((p.name.replace("beam_100k_", "beam_100k:") for p in TE.B1.iterdir()
                    if p.is_dir() and (p / "store.json").exists()), key=TE.conv_no)
    ctx = {u: TE.UserCtx(u, json.loads((TE.B1 / u.replace(":", "_") / "store.json").read_text())) for u in users}
    rng = random.Random(seed)
    picks = []
    order = users[:]
    while len(picks) < n:
        rng.shuffle(order)
        for u in order:
            if len(picks) >= n:
                break
            picks.append((u, rng.randrange(len(ctx[u].mids))))
    need = sorted({u for u, _ in picks})
    tags = sorted({t for u in need for v in ("key", "phrase", "text", "all") for ts in ctx[u].tag_lists(v) for t in ts})
    tv = emb.embed(tags)
    tag_vecs = {t: tv[i] for i, t in enumerate(tags)}
    texts = sorted({m["text"] for u in need for m in ctx[u].mems})
    xv = emb.embed(texts)
    text_vecs = {t: xv[i] for i, t in enumerate(texts)}
    gidf = {v: S.idf([ts for c in ctx.values() for ts in c.tag_lists(v)]) for v in ("key", "phrase", "text", "all")}
    pairs: dict[tuple, dict] = {}
    for u in need:
        c = ctx[u]
        mats = TE.score_matrices(c, tag_vecs, text_vecs, gidf)
        tb = np.random.default_rng(1000 * 0 + TE.conv_no(u)).permutation(len(c.mids))
        for (pu, i) in picks:
            if pu != u:
                continue
            for name in SCORES:
                nb = S.neighbours(mats[name], i, 1, tb)
                if not nb:
                    continue
                j = nb[0]
                key = (u,) + tuple(sorted((c.mids[i], c.mids[j])))
                d = pairs.setdefault(key, {"user": u, "a": c.mids[i], "b": c.mids[j], "chosen_by": [],
                                           "query": c.mids[i]})
                d["chosen_by"].append({"score": name, "query": c.mids[i], "value": round(float(mats[name][i, j]), 3)})
    items, key = [], {}
    rows = list(pairs.values())
    rng.shuffle(rows)
    for k, r in enumerate(rows):
        c = ctx[r["user"]]
        ma, mb = c.by_mid[r["a"]], c.by_mid[r["b"]]
        if rng.random() < 0.5:
            ma, mb = mb, ma
        pid = f"N{k + 1:03d}"
        items.append({"id": pid, "a": ma["text"], "a_said": (ma.get("stated") or [None])[0],
                      "b": mb["text"], "b_said": (mb.get("stated") or [None])[0]})
        key[pid] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(picks)} memories, {len(items)} distinct pairs -> {OUT / 'items.json'}")


def score() -> None:
    labels = json.loads((OUT / "labels.json").read_text())
    key = json.loads((OUT / "key.json").read_text())
    per: dict[str, Counter] = defaultdict(Counter)
    for pid, r in key.items():
        lab = labels.get(pid)
        if lab is None:
            continue
        for ch in r["chosen_by"]:
            per[ch["score"]][lab] += 1
    out = {}
    for name in SCORES:
        c = per[name]
        n = sum(c.values())
        out[name] = {"n": n, **{k: c[k] for k in ("same", "related", "unrelated")},
                     "same_share": round(c["same"] / n, 3) if n else None, "same_wilson": wilson(c["same"], n),
                     "same_or_related_share": round((c["same"] + c["related"]) / n, 3) if n else None,
                     "same_or_related_wilson": wilson(c["same"] + c["related"], n)}
    out["_labels"] = dict(Counter(labels.values()))
    (OUT / "scores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args(argv)
    make(a.n, a.seed) if a.step == "make" else score()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
