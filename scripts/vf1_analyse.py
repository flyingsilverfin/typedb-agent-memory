"""VF1 analysis from rows (var/vf1/classify.jsonl, var/vf1/answers/VF.jsonl, S0 rows). --check compares with runs/vf1/metrics.json."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3.common import boot_ci, load_rows
from tam.vf1 import data as D
VAR, RUNS = ROOT / "var/vf1", ROOT / "runs/vf1"
samp = json.load(open(RUNS / "sample.json"))
meta = {p["qa_id"]: dict(p, kind="abstention") for p in samp["abstention"]}
meta.update({p["qa_id"]: dict(p, kind="control") for p in samp["controls"]})
S0 = D.s0_rows(); VF = load_rows(VAR / "answers" / "VF.jsonl")
cls = {json.loads(l)["qa_id"]: json.loads(l) for l in open(VAR / "classify.jsonl")}
flag = {q for q, r in cls.items() if r["verdict"] == "not covered"}
ran = {q for q in flag if q in VF}
def score(q, arm): return VF[q]["score"] if (arm == "VF" and q in VF) else S0[q]["score"]
out = json.load(open(RUNS / "classifier.json"))
out["per_dataset_flag_rate"] = {}
for ds in ("longmemeval_s", "beam_100k", "beam_1m"):
    for kind in ("abstention", "control"):
        qs = [q for q in cls if meta[q]["dataset"] == ds and meta[q]["kind"] == kind]
        out["per_dataset_flag_rate"][f"{ds}:{kind}"] = {"n": len(qs), "flagged": sum(q in flag for q in qs)}
out["flagged_ran_reader"] = len(ran); out["flagged_not_run_cap"] = len(flag - ran)
out["contrasts"], out["means"] = {}, {}
for kind in ("abstention", "control"):
    qs = [q for q in meta if meta[q]["kind"] == kind and q in cls]
    # a flagged question the cap did not reach keeps S0's score (counts as no change); reported separately above
    d = np.array([score(q, "VF") - S0[q]["score"] for q in qs])
    out["means"][kind] = {"n": len(qs), "S0": round(100 * float(np.mean([S0[q]["score"] for q in qs])), 2), "VF": round(100 * float(np.mean([score(q, "VF") for q in qs])), 2)}
    out["contrasts"][kind] = boot_ci(d, np.array([meta[q]["user"] for q in qs]))
    out["contrasts"][kind]["gained"] = int((d > 0.5).sum()); out["contrasts"][kind]["lost"] = int((d < -0.5).sum())
a, c = out["contrasts"]["abstention"], out["contrasts"]["control"]
if c["hi"] < -3: lab = "HARM"
elif a["mean"] >= 15 and a["lo"] > 0 and c["mean"] >= -3: lab = "WIN"
elif a["mean"] >= 15: lab = "DIRECTIONAL"
else: lab = "NO EFFECT"
out["label"] = lab if out.get("proceed") else "STOPPED (classifier precision < 0.8)"
comp = json.loads((RUNS / "compute.json").read_text()); out["compute"] = comp; out["compute_total_s"] = round(sum(v["compute_s"] for v in comp.values()), 1)
p = RUNS / "metrics.json"
if "--check" in sys.argv: print("MATCH" if json.loads(p.read_text()) == json.loads(json.dumps(out)) else "MISMATCH")
else: p.write_text(json.dumps(out, indent=1)); print(out["label"], out["compute_total_s"])
