"""Blind edge sample for the best adjacency arm (key+gloss, R=0.95, A=0.75). Writes var/kr1/edges_blind.json + edges_key.json."""
import json, sys, random, re
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import tags_eval as TE
from tam.tags import derive as D
from tam.kr1 import registry as R
from tam.models import Embedder
RR, AA = 0.95, 0.75
emb = Embedder(cache_path=ROOT / "var/kr1/emb.sqlite")
users = sorted((p.name.replace("beam_100k_", "beam_100k:") for p in TE.B1.iterdir() if p.is_dir() and (p / "store.json").exists()), key=TE.conv_no)
cands = []
for u in users:
    c = TE.UserCtx(u, json.loads((TE.B1 / u.replace(":", "_") / "store.json").read_text()))
    ut = D.user_tokens(c.dump.get("user_name"))
    strs = []
    for m in c.mems:
        ws = []
        for w in D.split_words(m["text"], camel=False):
            t = D.lemma(w.lower())
            if w.lower() not in ut and D._ok(t) and t not in ws: ws.append(t)
        strs.append(re.sub(r"[|_\-]+", " ", m["slot"]).strip() + ": " + " ".join(ws))
    V = emb.embed(strs)
    key_of, edges, nk, _ = R.build(V, RR, AA)
    first = {}; names = {}
    for i, k in enumerate(key_of):
        first.setdefault(int(k), i)
    cent = {k: V[[i for i in range(len(V)) if key_of[i] == k]].mean(0) for k in range(nk)}
    for a, b in edges:
        ca, cb = cent[a] / np.linalg.norm(cent[a]), cent[b] / np.linalg.norm(cent[b])
        s = float(ca @ cb)
        fa, fb = first[a], first[b]
        cands.append({"user": u, "sim": s, "a": {"key": c.mems[fa]["slot"], "text": c.mems[fa]["text"]},
                      "b": {"key": c.mems[fb]["slot"], "text": c.mems[fb]["text"]}})
rng = random.Random(1)
near = sorted(cands, key=lambda x: x["sim"])[:30]
rest = [x for x in cands if x not in near]
rnd = rng.sample(rest, 30)
sample = [dict(x, group="near") for x in near] + [dict(x, group="random") for x in rnd]
rng.shuffle(sample)
json.dump([{"id": i, "a": s["a"], "b": s["b"]} for i, s in enumerate(sample)], open(ROOT / "var/kr1/edges_blind.json", "w"), indent=1)
json.dump([{"id": i, "group": s["group"], "sim": round(s["sim"], 3), "user": s["user"]} for i, s in enumerate(sample)], open(ROOT / "var/kr1/edges_key.json", "w"))
print(len(cands), "edges total")
