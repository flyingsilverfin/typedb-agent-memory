"""UB1: build the reader input of rungs R1..R5 for the 136 DR1 questions (docs/UB1.md). The only model use is the embedding
model (sentence choice of R2), so run it under the Mac lock:

    flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/ub1_build.py

Writes var/ub1/items/R{1..5}.jsonl (dataset text), var/ub1/sentences.json (chosen sentences) and runs/ub1/build.json (counts).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.dg1.events import sentences  # noqa: E402
from tam.models import Embedder  # noqa: E402
from tam.ub1 import common as C  # noqa: E402


def gold_text(q: dict) -> str:
    a = q["answer"]
    if isinstance(a, list):
        return " / ".join(str(x) for x in a)
    return str(a)


def main() -> int:
    t0 = time.time()
    qs = C.load_questions()
    msgs = {}
    for ds in C.DS:
        msgs.update(C.load_messages(ds, {q["user_id"] for q in qs if q["_dataset"] == ds}))
    emb = Embedder()
    rungs = {k: {} for k in ("R1", "R2", "R3", "R4", "R5")}
    chosen_log, n_emb = {}, 0
    for q in qs:
        qid = q["qa_id"]
        if q["_abst"]:
            for k in ("R1", "R2", "R3", "R4"):
                rungs[k][qid] = []
            rungs["R5"][qid] = [{"content": "Memory note: no memory mentions this.", "message_ids": [], "score": None}]
            continue
        ev = C.evidence_messages(q, msgs)
        r1 = [{"content": C.prefix(e["ts"]) + e["text"], "message_ids": [e["id"]], "score": None} for e in ev]
        sents = [[s.strip() for s in sentences(C.split_speaker(e["text"])[1])] or [e["text"]] for e in ev]
        flat = [s for ss in sents for s in ss]
        qv = emb.embed_queries([q["query"]])[0]
        sv = emb.embed(flat)
        n_emb += len(flat) + 1
        sims, pos, r2, entries, chosen_ids = sv @ qv, 0, [], [], []
        for e, ss in zip(ev, sents):
            sim = sims[pos:pos + len(ss)]
            pos += len(ss)
            ch = C.pick(ss, sim)
            chosen_ids.append([ss.index(c) for c in ch])
            r2.append({"content": C.r2_line(e, ch), "message_ids": [e["id"]], "score": None})
            spk, _ = C.split_speaker(e["text"])
            d = C.dt(e["ts"]).date()
            body = C.resolve_inline(" ".join(c[:400] for c in ch), d)
            entries.append((d, spk, body, e["id"]))
        entries.sort(key=lambda x: (x[0],))   # stable: chronological already, ties keep message order
        r3l = C.timeline([x[:3] for x in entries])
        r3 = [{"content": l, "message_ids": [x[3]], "score": None} for l, x in zip(r3l, entries)]
        r4l = C.timeline([x[:3] for x in entries], numbered=True)
        r4 = [{"content": l, "message_ids": [x[3]], "score": None} for l, x in zip(r4l, entries)]
        tab = C.pair_table([x[0] for x in entries])
        if tab:
            r4.append({"content": tab, "message_ids": [], "score": None})
        r5 = r1 + [{"content": "Memory note: the answer to this question is: %s" % gold_text(q), "message_ids": [], "score": None}]
        for k, v in (("R1", r1), ("R2", r2), ("R3", r3), ("R4", r4), ("R5", r5)):
            rungs[k][qid] = v
        chosen_log[qid] = chosen_ids
    for k, d in rungs.items():
        with open(C.UB / "items" / f"{k}.jsonl", "w", encoding="utf-8") as fh:
            for qid, items in d.items():
                fh.write(json.dumps({"qa_id": qid, "arm": k, "items": items}, ensure_ascii=False) + "\n")
    (C.UB / "sentences.json").write_text(json.dumps(chosen_log))
    meta = {"n_questions": len(qs), "n_abstention": sum(q["_abst"] for q in qs), "embedded_texts": n_emb,
            "embed_wall_s": round(time.time() - t0, 1),
            "items_per_rung": {k: sum(len(v) for v in d.values()) for k, d in rungs.items()}}
    (C.RUNS / "build.json").write_text(json.dumps(meta, indent=1))
    print(meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
