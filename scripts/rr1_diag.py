"""RR1 no-reader diagnostic: embeddings of S1 items (no chat model), duplicate share of folder tokens per threshold.
    flock var/mac_chat.lock .venv/bin/python scripts/rr1_diag.py   -> var/rr1/emb.npz, runs/rr1/diag.json"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import common as C
from tam.rr1 import lib as R
from tam.ub1 import common as UC

THR = (0.85, 0.90, 0.95)
qs = {q["qa_id"]: q for q in UC.load_questions()}
s1 = C.s1_dr1()
(ROOT / "var/rr1").mkdir(parents=True, exist_ok=True); (ROOT / "runs/rr1").mkdir(parents=True, exist_ok=True)
emb = R.item_vectors(qs, s1)
out = {"thresholds": THR, "by_dataset": {}}
tc = {}
for ds in UC.DS + ("BEAM",):
    ids = [q for q in qs if qs[q]["_dataset"] == ds or (ds == "BEAM" and qs[q]["_dataset"].startswith("beam"))]
    row = {"n_questions": len(ids)}
    for t in THR:
        dup_tok_read, tot_read, dup_tok_all, tot_all, nclus, ndup_q = 0, 0, 0, 0, 0, 0
        for q in ids:
            its = s1[q]
            rp, _ = C.prompt_info(qs[q]["_dataset"], qs[q], its, tok_cache=tc)
            k = rp.n_kept
            reps, rep_of = R.cluster(emb[q], t)
            toks = [R.ntok(i.content) for i in its]
            dup = [r != i for i, r in enumerate(rep_of)]
            dup_tok_read += sum(toks[i] for i in range(k) if dup[i]); tot_read += sum(toks[:k])
            dup_tok_all += sum(toks[i] for i in range(len(its)) if dup[i]); tot_all += sum(toks)
            ndup_q += any(dup[:k])
        row[str(t)] = {"dup_token_share_in_read_folder": round(dup_tok_read / tot_read, 4), "dup_token_share_full_list": round(dup_tok_all / tot_all, 4),
                       "questions_with_a_duplicate_in_read_folder": ndup_q}
    out["by_dataset"][ds] = row
(ROOT / "runs/rr1/diag.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
