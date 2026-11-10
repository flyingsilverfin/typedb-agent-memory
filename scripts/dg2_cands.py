#!/usr/bin/env python
"""DG2 step A: build candidates for every question/arm, embed phrases and candidate texts (batched, cached in var/dg2). -> var/dg2/cands.pkl"""
import sys, pickle, time
sys.path.insert(0, "/home/user/typedb-agent-memory")
from pathlib import Path
from tam.dg2.core import *
from tam.dg2.data import load
from tam.dg1.events import split_events
from tam.models import Embedder
T, Q, S0, MSG, LAST = load()
print("loaded", len(T), len(MSG), flush=True)
items = []
for r in T:
    q = Q[r["qa_id"]]; kind, ph = split_events(r["query"]); ph = [clean_phrase(p) for p in ph[:2]]
    for arm, ids in (("oracle", q["evidence"]), ("real", S0[r["qa_id"]]["kept_message_ids"] if r["qa_id"] in S0 else None)):
        if ids is None: continue
        c = []
        for i in ids:
            if i in MSG: c += make_candidates(i, MSG[i]["text"], MSG[i]["day"])
        items.append(dict(qa_id=r["qa_id"], arm=arm, kind=kind, phrases=ph, cands=c))
texts = sorted({c["text"] for it in items for c in it["cands"]} | {p for it in items for p in it["phrases"]})
print("items", len(items), "cands", sum(len(i["cands"]) for i in items), "distinct texts", len(texts), flush=True)
emb = Embedder(cache_path=Path("/home/user/typedb-agent-memory/var/dg2/embeddings.sqlite"), batch_size=32)
t0 = time.time(); V = emb.embed(texts, progress=True); print("embedded", time.time() - t0, flush=True)
pickle.dump(dict(items=items, vec={t: V[i] for i, t in enumerate(texts)}), open("/home/user/typedb-agent-memory/var/dg2/cands.pkl", "wb"))
