"""RR1 analysis: recomputes headline numbers from rows.  .venv/bin/python scripts/rr1_analyse.py [--check] -> runs/rr1/metrics.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import stats as S
from tam.night3.common import load_rows
from tam.ub1 import common as UC
VAR, RUNS = ROOT / "var/rr1", ROOT / "runs/rr1"
qs = {q["qa_id"]: q for q in UC.load_questions()}
user = {q: qs[q]["user_id"] for q in qs}
strata = {"BEAM": [q for q in qs if qs[q]["_dataset"].startswith("beam")], "LoCoMo+LME": [q for q in qs if not qs[q]["_dataset"].startswith("beam")]}
for ds in UC.DS:
    strata["dataset:" + ds] = [q for q in qs if qs[q]["_dataset"] == ds]
ch = json.loads((RUNS / "changed.json").read_text())
strata["changed_prompts"] = ch["changed"]
out = {"contrasts": {k: S.ci(VAR, RUNS, "RR1a90", "S1", v, user) for k, v in strata.items()}}
a, b = load_rows(VAR / "answers/RR1a90.jsonl"), load_rows(VAR / "answers/S1.jsonl")
both = [q for q in ch["changed"] if q in a and q in b]
out["changed_means"] = {"n": len(both), "S1": round(100 * float(np.mean([b[q]["score"] for q in both])), 2) if both else None,
                        "RR1a90": round(100 * float(np.mean([a[q]["score"] for q in both])), 2) if both else None,
                        "score_changed": int(sum(a[q]["score"] != b[q]["score"] for q in both))}
out["label"] = S.label(out["contrasts"]["BEAM"], out["contrasts"]["LoCoMo+LME"], 8.0)
out["compute"] = json.loads((RUNS / "compute.json").read_text())
out["offline"] = json.loads((RUNS / "offline.json").read_text())
if "--check" in sys.argv:
    old = json.loads((RUNS / "metrics.json").read_text())
    print("CHECK", "OK" if old["contrasts"] == out["contrasts"] and old["label"] == out["label"] else "MISMATCH")
else:
    (RUNS / "metrics.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("contrasts", "changed_means", "label")}, indent=1))
