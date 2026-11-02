"""N1: why does H miss a labelled pair? For every covered labelled pair whose other side is not H's top-1, the
closest cross-side memory pair under H (best rank, seed-0 ties) is shown blind to an annotator, who says how the two
statements name the thing they share — the ceiling for any lexical matcher.

    .venv/bin/python scripts/lex_gaps.py make      # runs/lex/gaps/{items,key}.json
    .venv/bin/python scripts/lex_gaps.py score     # after runs/lex/gaps/labels.json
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

from tam.lex import data as LD  # noqa: E402
from tam.onto import metrics as OM  # noqa: E402
from tam.tags import evaluate as EV, score as S  # noqa: E402

OUT = ROOT / "runs/lex/gaps"


def make():
    from tam.models import Embedder
    emb = Embedder()
    rng = random.Random(5)
    items, key = [], {}
    for st in LD.SETS:
        dumps = LD.load_dumps(st)
        users = list(dumps)
        pairs = LD.pairs_for(st, users)
        by_user = defaultdict(list)
        for p in pairs:
            by_user[p.user_id].append(p)
        for uid in users:
            if not by_user[uid]:
                continue
            d = dumps[uid]
            mems = LD.live(d)
            mids = [m["mid"] for m in mems]
            idx = {m: i for i, m in enumerate(mids)}
            tv = LD.embed_map(emb, {m["text"] for m in mems})
            X = np.stack([tv[m["text"]] for m in mems]).astype(np.float64)
            T = X @ X.T
            tags = LD.base_tags(st, d)
            tl = [tags[m] for m in mids]
            E = S.exact(S.UserTags(uid, mids, tl, S.idf(tl)))
            H = 0.5 * E + 0.5 * T
            om = OM.memories(d, "slot")
            tb = np.random.default_rng(LD.conv_no(uid)).permutation(len(mids))
            for p in by_user[uid]:
                A = [idx[m.mid] for m in OM.citing(om, p.side_a)]
                B = [idx[m.mid] for m in OM.citing(om, p.side_b)]
                if not (A and B):
                    continue
                best = (np.inf, None, None)
                for src, dst in ((A, B), (B, A)):
                    for i in src:
                        rk = EV.ranks(H, i, tb)
                        for j in dst:
                            if j != i and rk[j] < best[0]:
                                best = (rk[j], i, j)
                if best[1] is None or best[0] <= 1:
                    continue
                i, j = best[1], best[2]
                key[f"{st}|{p.qa_id}"] = {"set": st, "qa_id": p.qa_id, "kind": p.kind, "h_rank": float(best[0]),
                                          "a": mids[i], "b": mids[j], "tags_a": tags[mids[i]],
                                          "tags_b": tags[mids[j]], "question": p.question}
                items.append({"_k": f"{st}|{p.qa_id}", "a": mems[i]["text"], "b": mems[j]["text"]})
    rng.shuffle(items)
    out_items, out_key = [], {}
    for n, x in enumerate(items):
        gid = f"G{n + 1:03d}"
        out_items.append({"id": gid, "a": x["a"], "b": x["b"]})
        out_key[gid] = key[x["_k"]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(out_items, indent=1, ensure_ascii=False))
    (OUT / "key.json").write_text(json.dumps(out_key, indent=1, ensure_ascii=False))
    print(f"{len(out_items)} missed pairs -> {OUT / 'items.json'}")


def score():
    key = json.loads((OUT / "key.json").read_text())
    lab = json.loads((OUT / "labels.json").read_text())
    c = Counter()
    by_set = defaultdict(Counter)
    for gid, k in key.items():
        if gid in lab:
            x = lab[gid]["label"] if isinstance(lab[gid], dict) else lab[gid]
            c[x] += 1
            by_set[k["set"]][x] += 1
    out = {"all": dict(c), "by_set": {s: dict(v) for s, v in by_set.items()}, "n": sum(c.values())}
    (OUT / "scores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("make", "score"))
    a = ap.parse_args()
    make() if a.step == "make" else score()
