"""VG1 analysis.  .venv/bin/python scripts/vg1_analyse.py [--check] -> runs/vg1/metrics.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import stats as S
from tam.night3.common import load_rows
VAR, RUNS = ROOT / "var/vg1", ROOT / "runs/vg1"
sample = json.load(open(RUNS / "sample.json"))["questions"]
meta = {s["qa_id"]: s for s in sample}
user = {q: meta[q]["user_id"] for q in meta}
ch = json.loads((RUNS / "changed.json").read_text())
fin = set(ch["unchanged"])
rows = {a: load_rows(VAR / "answers" / f"{a}.jsonl") for a in ("S1", "VG", "VGC")}
fin |= {q for q in ch["changed"] if all(q in rows[a] for a in rows)}
st = {"targets": [q for q in meta if meta[q]["role"] == "target" and q in fin], "controls": [q for q in meta if meta[q]["role"] == "control" and q in fin]}
st["targets_beam"] = [q for q in st["targets"] if meta[q]["dataset"].startswith("beam")]
st["targets_lme"] = [q for q in st["targets"] if meta[q]["dataset"] == "longmemeval_s"]
st["targets_changed"] = [q for q in st["targets"] if q in ch["changed"]]
out = {"n": {k: len(v) for k, v in st.items()}, "contrasts": {}, "labels": {}}
for arm in ("VG", "VGC"):
    out["contrasts"][arm] = {k: S.ci(VAR, RUNS, arm, "S1", v, user) for k, v in st.items()}
    out["labels"][arm] = S.label(out["contrasts"][arm]["targets"], out["contrasts"][arm]["controls"], 10.0)
out["VGC-VG"] = {k: S.ci(VAR, RUNS, "VGC", "VG", v, user) for k, v in st.items()}
ids = st["targets_changed"]
out["changed_target_means"] = {a: round(100 * float(np.mean([rows[a][q]["score"] for q in ids if q in rows[a]])), 2) if ids else None for a in rows}
out["compute"] = json.loads((RUNS / "compute.json").read_text()); out["diag"] = json.loads((RUNS / "diag.json").read_text())
if "--check" in sys.argv:
    old = json.loads((RUNS / "metrics.json").read_text()); print("CHECK", "OK" if old["contrasts"] == out["contrasts"] and old["labels"] == out["labels"] else "MISMATCH")
else:
    (RUNS / "metrics.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("n", "contrasts", "labels", "VGC-VG")}, indent=1))
