"""VG1: S1 lists for the 130 sample questions (DR1 captures + var/night4/cap_vg1.jsonl), sentence embeddings, grouping-quality diagnostic over a config grid
(no chat model).   .venv/bin/python scripts/vg1_items.py [diag|build CFG]"""
import json, sys, itertools
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import dr1_items as DI
from tam.night4 import common as C
from tam.vg1 import lib as V
from tam.ub1 import common as UC
VAR, RUNS = ROOT / "var/vg1", ROOT / "runs/vg1"
VAR.mkdir(parents=True, exist_ok=True)
sample = json.load(open(RUNS / "sample.json"))["questions"]
qs = {}
for s in sample:
    for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
        if f'"{s["qa_id"]}"' in line[:200]:
            q = json.loads(line); q["_dataset"] = s["dataset"]; q["_evidence"] = UC.as_list(q.get("evidence")); q["_role"] = s["role"]; qs[q["qa_id"]] = q; break
def s1_lists():
    p = VAR / "s1.jsonl"
    if p.exists():
        return C.load_items_file(p)
    out = dict(C.s1_dr1())
    out = {k: v for k, v in out.items() if k in qs}
    caps = {json.loads(l)["key"]: json.loads(l) for l in open(ROOT / "var/night4/cap_vg1.jsonl")}
    mps = {}
    for qid, r in caps.items():
        ds = qs[qid]["_dataset"]
        if ds not in mps:
            mps[ds] = DI.Mapper(ds, {q["user_id"] for q in qs.values() if q["_dataset"] == ds})
        out[qid] = [C.Item(**i) for i in DI.to_items(mps[ds], r)]
    with open(p, "w") as f:
        for k, v in out.items():
            f.write(json.dumps({"qa_id": k, "items": [i.as_dict() for i in v]}, ensure_ascii=True) + "\n")
    return out
s1 = s1_lists()
msgs = {}
for ds in ("longmemeval_s", "beam_100k", "beam_1m"):
    msgs.update(UC.load_messages(ds, {q["user_id"] for q in qs.values() if q["_dataset"] == ds}))
emb = C.embedder()
SS, VEC, QV = {}, {}, {}
for q, d in qs.items():
    ss = V.user_sentences(s1[q], msgs)
    SS[q] = ss
    VEC[q] = emb.embed([s.text for s in ss])
    QV[q] = emb.embed_queries([d["query"]])[0]
def gold_hits(q, g):
    ev = {e for e in qs[q]["_evidence"]}
    return sum(1 for s in {x.mid for x in g} if s in ev)
def evaluate(floor, tau):
    r = {"tgt_blocks": 0, "tgt_q": 0, "tgt_q_with_block": 0, "tgt_q_ge2gold": 0, "blocks": 0, "blocks_no_gold": 0, "ctl_q_with_block": 0, "ctl_q": 0, "conflict_blocks": 0}
    for q, d in qs.items():
        gs = V.groups(SS[q], VEC[q], QV[q], floor, tau)
        if d["_role"] == "control":
            r["ctl_q"] += 1; r["ctl_q_with_block"] += bool(gs); continue
        r["tgt_q"] += 1; r["tgt_q_with_block"] += bool(gs)
        r["tgt_q_ge2gold"] += any(gold_hits(q, g) >= 2 for g in gs)
        for g in gs:
            r["blocks"] += 1; r["blocks_no_gold"] += gold_hits(q, g) == 0; r["conflict_blocks"] += V.block_differs(g)
    r["share_q_with_block"] = round(r["tgt_q_with_block"] / r["tgt_q"], 3)
    r["share_q_block_ge2_gold"] = round(r["tgt_q_ge2gold"] / r["tgt_q"], 3)
    r["share_blocks_no_gold"] = round(r["blocks_no_gold"] / max(1, r["blocks"]), 3)
    r["score"] = round(r["share_q_block_ge2_gold"] - r["share_blocks_no_gold"], 3)
    r["ctl_share_with_block"] = round(r["ctl_q_with_block"] / max(1, r["ctl_q"]), 3)
    return r
if sys.argv[1] == "diag":
    cq = np.concatenate([VEC[q] @ QV[q] for q in qs if len(SS[q])])
    print("cos(q,s) percentiles 50/75/90/95/99:", np.percentile(cq, [50, 75, 90, 95, 99]).round(3), "sentences", len(cq))
    grid = {}
    for f, t in itertools.product((0.55, 0.60, 0.65, 0.70), (0.30, 0.38, 0.45)):
        grid["%.2f/%.2f" % (f, t)] = evaluate(f, t); print(f, t, grid["%.2f/%.2f" % (f, t)])
    (RUNS / "diag.json").write_text(json.dumps({"grid": grid, "n_questions": len(qs)}, indent=1))
else:
    f, t = float(sys.argv[2]), float(sys.argv[3])
    items = {a: {} for a in ("S1", "VG", "VGC")}
    nb = {}
    for q in qs:
        gs = V.groups(SS[q], VEC[q], QV[q], f, t)
        items["S1"][q] = s1[q]; items["VG"][q] = V.with_blocks(s1[q], gs, False); items["VGC"][q] = V.with_blocks(s1[q], gs, True)
        nb[q] = len(gs)
    for a, d in items.items():
        with open(VAR / ("%s.jsonl" % a), "w") as fo:
            for q, its in d.items():
                fo.write(json.dumps({"qa_id": q, "items": [i.as_dict() for i in its]}, ensure_ascii=True) + "\n")
    print("built", f, t, "questions with a block", sum(1 for v in nb.values() if v))
