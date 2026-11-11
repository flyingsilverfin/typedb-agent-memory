"""RR1 arm lists (no reader): a/b at each threshold, c (MMR lambda 0.7), evidence kept and folder tokens per arm (offline Tier 0 view).
    .venv/bin/python scripts/rr1_items.py -> var/rr1/items/<arm>.jsonl (arms RR1a85 RR1a90 RR1a95 RR1b85 RR1c), runs/rr1/offline.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import common as C
from tam.rr1 import lib as R
from tam.ub1 import common as UC
qs = {q["qa_id"]: q for q in UC.load_questions()}
s1 = C.s1_dr1()
emb = R.item_vectors(qs, s1)
arms = {"S1": lambda it, v: it}
for t in (85, 90, 95):
    arms["RR1a%d" % t] = (lambda t: lambda it, v: R.arm_a(it, v, t / 100))(t)
    arms["RR1b%d" % t] = (lambda t: lambda it, v: R.arm_b(it, v, t / 100))(t)
arms["RR1c"] = lambda it, v: R.arm_c(it, v, 0.7)
(ROOT / "var/rr1/items").mkdir(parents=True, exist_ok=True)
tc, off = {}, {}
for a, f in arms.items():
    fo = open(ROOT / "var/rr1/items" / (a + ".jsonl"), "w")
    stats = {}
    for q, qd in qs.items():
        its = f(s1[q], emb[q])
        fo.write(json.dumps({"qa_id": q, "items": [i.as_dict() for i in its]}, ensure_ascii=True) + "\n")
        rp, h = C.prompt_info(qd["_dataset"], qd, its, tok_cache=tc)
        for g in (qd["_dataset"], "BEAM" if qd["_dataset"].startswith("beam") else "LoCoMo+LME"):
            s = stats.setdefault(g, {"tok": [], "ev": [], "chg": [], "kept": []})
            s["tok"].append(rp.items_tokens)
            e = C.evidence_kept(qd, rp)
            if e is not None: s["ev"].append(e)
            s["chg"].append(h != C.prompt_info(qd["_dataset"], qd, s1[q], tok_cache=tc)[1])
            s["kept"].append(rp.n_kept)
    fo.close()
    off[a] = {g: {"mean_folder_tokens": round(float(np.mean(s["tok"])), 1), "mean_evidence_kept": round(float(np.mean(s["ev"])), 4) if s["ev"] else None,
                  "n_evidence_q": len(s["ev"]), "questions_whose_prompt_changes": int(sum(s["chg"])), "n": len(s["chg"]), "mean_items_kept": round(float(np.mean(s["kept"])), 1)}
              for g, s in stats.items()}
(ROOT / "runs/rr1/offline.json").write_text(json.dumps(off, indent=1))
for a, v in off.items():
    print(a, {g: (x["mean_evidence_kept"], x["questions_whose_prompt_changes"], x["mean_folder_tokens"]) for g, x in v.items() if g in ("BEAM", "LoCoMo+LME")})
