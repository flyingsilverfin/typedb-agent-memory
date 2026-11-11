"""EV1 analysis.  .venv/bin/python scripts/ev1_analyse.py [--check] -> runs/ev1/metrics.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import stats as S
from tam.night3.common import load_rows
VAR, RUNS = ROOT / "var/ev1", ROOT / "runs/ev1"
sample = json.load(open(RUNS / "sample.json"))["questions"]
meta = {s["qa_id"]: s for s in sample}
user = {q: meta[q]["user_id"] for q in meta}
ch = json.loads((RUNS / "changed.json").read_text())
rows = {a: load_rows(VAR / "answers" / f"{a}.jsonl") for a in ("S1", "EVS", "EVL")}
fin = set(ch["unchanged"]) | {q for q in ch["changed"] if all(q in rows[a] for a in rows)}
st = {"targets": [q for q in meta if meta[q]["role"] == "target" and q in fin], "controls": [q for q in meta if meta[q]["role"] == "control" and q in fin]}
for ds in ("locomo_refined", "longmemeval_s", "beam_100k"):
    st["targets_" + ds] = [q for q in st["targets"] if meta[q]["dataset"] == ds]
st["targets_in_dr1"] = [q for q in st["targets"] if meta[q]["in_dr1"]]
out = {"n": {k: len(v) for k, v in st.items()}, "contrasts": {}, "labels": {}}
for arm in ("EVS", "EVL"):
    out["contrasts"][arm] = {k: S.ci(VAR, RUNS, arm, "S1", v, user) for k, v in st.items()}
out["labels"]["EVS"] = S.label(out["contrasts"]["EVS"]["targets"], out["contrasts"]["EVS"]["controls"], 10.0)
out["labels"]["EVL"] = S.label(out["contrasts"]["EVL"]["targets"], out["contrasts"]["EVL"]["controls"], 10.0)
out["EVL-EVS"] = {k: S.ci(VAR, RUNS, "EVL", "EVS", v, user) for k, v in st.items()}
# UB1 oracle timeline R3 reference on the overlap (descriptive)
r3 = load_rows(ROOT / "var/ub1/answers/R3.jsonl") if (ROOT / "var/ub1/answers/R3.jsonl").exists() else {}
ov = [q for q in st["targets"] if q in r3 and q in rows["S1"] and q in rows["EVS"]]
out["r3_reference"] = {"n": len(ov), "S1": round(100 * float(np.mean([rows["S1"][q]["score"] for q in ov])), 2) if ov else None,
                       "EVS": round(100 * float(np.mean([rows["EVS"][q]["score"] for q in ov])), 2) if ov else None,
                       "EVL": round(100 * float(np.mean([rows["EVL"][q]["score"] for q in ov])), 2) if ov else None,
                       "UB1_R3": round(100 * float(np.mean([r3[q]["score"] for q in ov])), 2) if ov else None}
out["compute"] = json.loads((RUNS / "compute.json").read_text()); out["events"] = json.loads((RUNS / "events_meta.json").read_text())
if (RUNS / "blind_scores.json").exists(): out["blind"] = json.loads((RUNS / "blind_scores.json").read_text())
if "--check" in sys.argv:
    old = json.loads((RUNS / "metrics.json").read_text()); print("CHECK", "OK" if old["contrasts"] == out["contrasts"] and old["labels"] == out["labels"] else "MISMATCH")
else:
    (RUNS / "metrics.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("n", "contrasts", "labels", "EVL-EVS", "r3_reference")}, indent=1))
