"""EV2 analysis.  .venv/bin/python scripts/ev2_analyse.py [--check] -> runs/ev2/metrics.json (metrics only)"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3.common import boot_ci, load_rows
from tam.night4 import stats as S4
VAR, RUNS = ROOT / "var/ev2", ROOT / "runs/ev2"
sample = json.load(open(RUNS / "sample.json"))["questions"]
meta = {s["qa_id"]: s for s in sample}; user = {q: m["user_id"] for q, m in meta.items()}
ch = json.load(open(RUNS / "changed.json")); chs = set(ch["changed"])
arms = ["S1", "EVS", "EVL"]
rows = {a: load_rows(VAR / "answers" / f"{a}.jsonl") for a in arms}
stop = len(ch["order"])
for i, q in enumerate(ch["order"]):
    if q in chs and not all(q in rows[a] for a in arms):
        stop = i; break
ids = ch["order"][:stop]
St = {"targets": [q for q in ids if meta[q]["role"] == "target"], "controls": [q for q in ids if meta[q]["role"] == "control"]}
for ds in ("locomo_refined", "longmemeval_s", "beam_100k"):
    St["targets_" + ds] = [q for q in St["targets"] if meta[q]["dataset"] == ds]
    St["controls_" + ds] = [q for q in St["controls"] if meta[q]["dataset"] == ds]
for cat in ("temporal", "temporal_reasoning", "event_ordering", "temporal-reasoning"):
    St["targets_cat_" + cat] = [q for q in St["targets"] if meta[q]["category"] == cat]
def est(v, a, b):
    d = [rows[a][q]["score"] - rows[b][q]["score"] if q in chs else 0.0 for q in v]
    r = boot_ci(d, [user[q] for q in v]); arr = np.array(d)
    r["flips_up"] = int((arr > 0).sum()); r["flips_down"] = int((arr < 0).sum()); r["n_changed_run"] = sum(1 for q in v if q in chs); return r
out = {"n_prefix": len(ids), "n_order": len(ch["order"]), "n": {k: len(v) for k, v in St.items() if v}, "contrasts": {}}
for a, b in (("EVS", "S1"), ("EVL", "S1"), ("EVL", "EVS")):
    out["contrasts"]["%s-%s" % (a, b)] = {k: est(v, a, b) for k, v in St.items() if v}
out["labels"] = {a: S4.label(out["contrasts"]["%s-S1" % a]["targets"], out["contrasts"]["%s-S1" % a].get("controls", {"n": 0}), 10.0) for a in ("EVS", "EVL")}
out["means"] = {a: {k: round(100 * float(np.mean([rows[a][q]["score"] if q in chs else rows["S1"][q]["score"] for q in St[k]])), 1) for k in ("targets", "controls") if St[k]} for a in arms}
comp = json.loads((RUNS / "compute.json").read_text()) if (RUNS / "compute.json").exists() else {}
out["compute"] = comp
if "--check" in sys.argv:
    old = json.loads((RUNS / "metrics.json").read_text()); print("CHECK", "OK" if old["contrasts"] == json.loads(json.dumps(out["contrasts"])) and old["labels"] == out["labels"] else "MISMATCH")
else:
    (RUNS / "metrics.json").write_text(json.dumps(out, indent=1))
    print(out["n_prefix"], out["labels"], out["n"])
    for k, v in out["contrasts"].items():
        for s in ("targets", "controls"):
            if s in v: print(" ", k, s, {x: v[s][x] for x in ("n", "mean", "lo", "hi", "flips_up", "flips_down")})
