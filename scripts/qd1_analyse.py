"""QD1 analysis from rows (var/qd1/answers/QD.jsonl, DR1 S0 rows). --check compares with runs/qd1/metrics.json."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3.common import boot_ci, load_rows
from tam.ub1 import common as UC
VAR, RUNS = ROOT / "var/qd1", ROOT / "runs/qd1"
samp = json.load(open(RUNS / "sample.json"))
S0 = {q["qa_id"]: q["_s0"] for q in UC.load_questions()}
QD = load_rows(VAR / "answers" / "QD.jsonl")
meta = {q["qa_id"]: dict(q, kind="targeted") for q in samp["targeted"]}
meta.update({q["qa_id"]: dict(q, kind="control") for q in samp["controls"]})
sub = {json.loads(l)["qa_id"]: json.loads(l) for l in open(VAR / "subqueries.jsonl")}
ids = [q for q in meta if q in QD]
def contrast(sel):
    sel = [q for q in sel if q in QD]
    if not sel: return None
    d = np.array([QD[q]["score"] - S0[q]["score"] for q in sel])
    return boot_ci(d, np.array([meta[q]["user"] for q in sel]))
st = {"targeted": [q for q in ids if meta[q]["kind"] == "targeted"], "controls": [q for q in ids if meta[q]["kind"] == "control"]}
for g in ("G4_TCALC", "G7_AGG", "G2_PARTIAL"):
    st["targeted:" + g] = [q for q in st["targeted"] if meta[q]["group"] == g]
for ds in ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"):
    st["targeted:" + ds] = [q for q in st["targeted"] if meta[q]["dataset"] == ds]
out = {"n_finished": len(ids), "n_sample": len(meta), "means": {}, "contrasts": {}, "evidence": {}}
for k, v in st.items():
    if v:
        out["means"][k] = {"n": len(v), "S0": round(100 * float(np.mean([S0[q]["score"] for q in v])), 2), "QD": round(100 * float(np.mean([QD[q]["score"] for q in v])), 2)}
        out["contrasts"][k] = contrast(v)
        e0 = [S0[q]["evidence_in_context"] for q in v if S0[q].get("evidence_in_context") is not None]
        e1 = [QD[q]["evidence_in_context"] for q in v if QD[q].get("evidence_in_context") is not None]
        out["evidence"][k] = {"S0": round(float(np.mean(e0)), 4) if e0 else None, "QD": round(float(np.mean(e1)), 4) if e1 else None, "n": len(e0)}
out["subqueries"] = {"mean_per_question": round(float(np.mean([len(sub[q]["subqueries"]) for q in ids])), 2), "fallback_to_original": sum(1 for q in ids if sub[q]["subqueries"] == [None])}
t, c = out["contrasts"].get("targeted"), out["contrasts"].get("controls")
if t and c:
    if c["hi"] < -3 or t["hi"] < 0: lab = "HARM"   # credible harm first (precedence fixed after the first run printed DIRECTIONAL; see docs/QD1.md 2.5)
    elif t["mean"] >= 10 and t["lo"] > 0 and c["mean"] >= -3: lab = "WIN"
    elif t["mean"] >= 10: lab = "DIRECTIONAL"
    else: lab = "NO EFFECT"
    out["label"] = lab
comp = json.loads((RUNS / "compute.json").read_text()); out["compute"] = comp; out["compute_total_s"] = round(sum(v["compute_s"] for v in comp.values()), 1)
p = RUNS / "metrics.json"
if "--check" in sys.argv: print("MATCH" if json.loads(p.read_text()) == json.loads(json.dumps(out)) else "MISMATCH")
else: p.write_text(json.dumps(out, indent=1)); print("wrote", out.get("label"), out["n_finished"], out["compute_total_s"])
