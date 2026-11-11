"""VG2 analysis.  .venv/bin/python scripts/vg2_analyse.py [--check] -> runs/vg2/metrics.json (metrics only, no dataset text)"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3.common import boot_ci, load_rows
from tam.night4 import common as C
VAR, RUNS = ROOT / "var/vg2", ROOT / "runs/vg2"
sample = json.load(open(RUNS / "sample.json"))["questions"]
meta = {s["qa_id"]: s for s in sample}
user = {q: m["user_id"] for q, m in meta.items()}
bs = json.load(open(RUNS / "block_stats.json"))
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
def block_tokens(arm_items, s1_items):
    n = len(arm_items) - len(s1_items)
    return sum(len(enc.encode(i.content)) for i in arm_items[:n]) if n > 0 else 0

def prefix(tag, arms):
    ch = json.load(open(RUNS / ("changed_%s.json" % tag)))
    rows = {a: load_rows(VAR / tag / "answers" / f"{a}.jsonl") for a in arms}
    chs = set(ch["changed"]); stop = len(ch["order"])
    for i, q in enumerate(ch["order"]):
        if q in chs and not all(q in rows[a] for a in arms):
            stop = i; break
    return ch["order"][:stop], chs, rows, ch["order"]

def diff(rows, chs, ids, a, b):
    d, u = [], []
    for q in ids:
        d.append(rows[a][q]["score"] - rows[b][q]["score"] if q in chs else 0.0); u.append(user[q])
    return d, u

def est(rows, chs, ids, a, b):
    d, u = diff(rows, chs, ids, a, b)
    r = boot_ci(d, u)
    arr = np.array(d)
    r["flips_up"] = int((arr > 0).sum()); r["flips_down"] = int((arr < 0).sum()); r["n_changed_run"] = sum(1 for q in ids if q in chs)
    return r

def label(t, c):
    if t["n"] == 0: return "NO DATA"
    ctrl_ok = c["n"] > 0 and c["lo"] > -5
    return "CONFIRMED" if (t["mean"] >= 8 and t["lo"] > 0 and ctrl_ok) else "NOT CONFIRMED"

def strata(ids):
    S = {"targets": [q for q in ids if meta[q]["role"] == "target"], "controls": [q for q in ids if meta[q]["role"] == "control"]}
    for ds in ("beam_100k", "beam_1m", "longmemeval_s"):
        S["targets_" + ds] = [q for q in S["targets"] if meta[q]["dataset"] == ds]
    for cat in ("knowledge_update", "contradiction_resolution", "knowledge-update"):
        S["targets_cat_" + cat] = [q for q in S["targets"] if meta[q]["category"] == cat]
    S["targets_beam"] = [q for q in S["targets"] if meta[q]["dataset"].startswith("beam")]
    for ds in ("beam_100k", "beam_1m", "longmemeval_s", "locomo_refined"):
        S["controls_" + ds] = [q for q in S["controls"] if meta[q]["dataset"] == ds]
    S["controls_abstention"] = [q for q in S["controls"] if meta[q]["category"] == "abstention"]
    S["controls_nonabstention"] = [q for q in S["controls"] if meta[q]["category"] != "abstention"]
    return S

out = {}
for tag, arms, cmp_ in (("main", ["S1", "VG", "VGG"], [("VG", "S1"), ("VGG", "S1"), ("VGG", "VG")]), ("big", ["S1_BIG", "VG_BIG"], [("VG_BIG", "S1_BIG")])):
    if not (RUNS / ("changed_%s.json" % tag)).exists():
        continue
    ids, chs, rows, order = prefix(tag, arms)
    S = strata(ids)
    o = {"n_prefix": len(ids), "n_order": len(order), "n_changed_run": sum(1 for q in ids if q in chs), "n": {k: len(v) for k, v in S.items()},
         "contrasts": {"%s-%s" % (a, b): {k: est(rows, chs, v, a, b) for k, v in S.items() if v} for a, b in cmp_}}
    o["labels"] = {a: label(o["contrasts"]["%s-%s" % (a, arms[0])]["targets"], o["contrasts"]["%s-%s" % (a, arms[0])].get("controls", {"n": 0})) for a, _ in cmp_ if _ == arms[0]}
    o["means_changed_only"] = {a: {k: round(100 * float(np.mean([rows[a][q]["score"] for q in v if q in chs])), 1) for k, v in S.items() if k in ("targets", "controls") and any(q in chs for q in v)} for a in arms}
    out[tag] = o
    if tag == "main":
        s1 = C.load_items_file(VAR / "S1.jsonl"); vg = C.load_items_file(VAR / "VG.jsonl"); vgg = C.load_items_file(VAR / "VGG.jsonl")
        bl = {}
        for role in ("target", "control"):
            q = [x for x in ids if meta[x]["role"] == role]
            if not q: continue
            tv = [block_tokens(vg[x], s1[x]) for x in q]; tg = [block_tokens(vgg[x], s1[x]) for x in q]
            bl[role] = {"n": len(q), "share_block_VG": round(float(np.mean([t > 0 for t in tv])), 3), "share_block_VGG": round(float(np.mean([t > 0 for t in tg])), 3),
                        "mean_block_tokens_VG_when_present": round(float(np.mean([t for t in tv if t] or [0])), 1), "mean_block_tokens_VGG_when_present": round(float(np.mean([t for t in tg if t] or [0])), 1),
                        "VG_equals_VGG_prompt": round(float(np.mean([vg[x] == vgg[x] if False else (len(vg[x]) == len(vgg[x])) for x in q])), 3)}
        o["blocks"] = bl
        o["offline_latency_s"] = {"embed_mean_per_search": json.load(open(RUNS / "items_meta.json"))["targets"]["mean_embed_s"], "group_mean_per_search": json.load(open(RUNS / "items_meta.json"))["targets"]["mean_group_s"],
                                  "capture_search": json.load(open(RUNS / "capture_cap.json"))}
comp = {}
for tag in ("main", "big"):
    p = RUNS / tag / "compute.json"
    if p.exists(): comp[tag] = json.loads(p.read_text())
out["compute"] = comp
if "--check" in sys.argv:
    old = json.loads((RUNS / "metrics.json").read_text()); print("CHECK", "OK" if {k: old[k] for k in ("main",) if k in old} == {k: json.loads(json.dumps(out[k])) for k in ("main",) if k in out} and old.get("big") == json.loads(json.dumps(out.get("big"))) else "MISMATCH")
else:
    (RUNS / "metrics.json").write_text(json.dumps(out, indent=1))
    for tag, o in out.items():
        if tag == "compute": continue
        print(tag, o["n_prefix"], o["labels"])
        for k, v in o["contrasts"].items():
            for s in ("targets", "controls"):
                if s in v: print(" ", k, s, {x: v[s][x] for x in ("n", "mean", "lo", "hi", "flips_up", "flips_down")})
