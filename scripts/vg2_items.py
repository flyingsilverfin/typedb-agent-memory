"""VG2: S1 lists from var/vg2/cap.jsonl, sentence embeddings, VG and VG-gated arms -> var/vg2/{S1,VG,VGG}.jsonl, runs/vg2/items_meta.json (counts only).
.venv/bin/python scripts/vg2_items.py [build]   (no chat model; embeddings qwen3-embedding:0.6b)"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import dr1_items as DI
from tam.night4 import common as C
from tam.vg1 import lib as V
from tam.vg2 import lib as G
from tam.ub1 import common as UC
VAR, RUNS = ROOT / "var/vg2", ROOT / "runs/vg2"
sample = json.load(open(RUNS / "sample.json"))["questions"]
meta = {s["qa_id"]: s for s in sample}
qs = {}
for s in sample:
    for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
        if f'"{s["qa_id"]}"' in line[:200]:
            q = json.loads(line); q["_dataset"] = s["dataset"]; qs[q["qa_id"]] = q; break
caps = {json.loads(l)["key"]: json.loads(l) for l in open(VAR / "cap.jsonl")}
mps, s1 = {}, {}
for qid, r in caps.items():
    ds = qs[qid]["_dataset"]
    if ds not in mps:
        mps[ds] = DI.Mapper(ds, {q["user_id"] for q in qs.values() if q["_dataset"] == ds})
    s1[qid] = [C.Item(**i) for i in DI.to_items(mps[ds], r)]
msgs = {}
for ds in {q["_dataset"] for q in qs.values()}:
    msgs.update(UC.load_messages(ds, {q["user_id"] for q in qs.values() if q["_dataset"] == ds}))
emb = C.embedder()
arms = {a: {} for a in ("S1", "VG", "VGG")}
st = {}
t_embed = t_group = 0.0
for qid, d in qs.items():
    ss = V.user_sentences(s1[qid], msgs)
    t0 = time.time(); vec = emb.embed([s.text for s in ss]); qv = emb.embed_queries([d["query"]])[0]; t1 = time.time()
    gs = V.groups(ss, vec, qv, G.FLOOR, G.TAU); t2 = time.time()
    t_embed += t1 - t0; t_group += t2 - t1
    arms["S1"][qid] = s1[qid]; arms["VG"][qid] = G.vg_items(s1[qid], gs); arms["VGG"][qid] = G.gated_items(s1[qid], gs, d["query"])
    nb = len(arms["VGG"][qid]) - len(s1[qid])
    st[qid] = {"sentences": len(ss), "blocks": len(gs), "blocks_gated": nb, "cue": G.question_cue(d["query"]), "differs": [V.block_differs(g) for g in gs],
               "embed_s": round(t1 - t0, 3), "group_s": round(t2 - t1, 4), "block_chars": sum(len(i.content) for i in arms["VG"][qid][:len(gs)])}
for a, dd in arms.items():
    with open(VAR / (a + ".jsonl"), "w") as f:
        for q, its in dd.items(): f.write(json.dumps({"qa_id": q, "items": [i.as_dict() for i in its]}, ensure_ascii=True) + "\n")
def agg(role):
    x = [v for q, v in st.items() if meta[q]["role"] == role]
    n = len(x)
    return {"n": n, "share_with_block_VG": round(sum(v["blocks"] > 0 for v in x) / n, 3), "share_with_block_gated": round(sum(v["blocks_gated"] > 0 for v in x) / n, 3),
            "share_cue": round(sum(v["cue"] for v in x) / n, 3), "mean_blocks_VG": round(float(np.mean([v["blocks"] for v in x])), 2),
            "mean_block_chars": round(float(np.mean([v["block_chars"] for v in x if v["blocks"]] or [0])), 0),
            "mean_embed_s": round(float(np.mean([v["embed_s"] for v in x])), 3), "mean_group_s": round(float(np.mean([v["group_s"] for v in x])), 4), "mean_sentences": round(float(np.mean([v["sentences"] for v in x])), 1)}
out = {"targets": agg("target"), "controls": agg("control"), "config": {"floor": G.FLOOR, "tau": G.TAU}}
(RUNS / "items_meta.json").write_text(json.dumps(out, indent=1)); (RUNS / "block_stats.json").write_text(json.dumps(st))
print(json.dumps(out, indent=1))
