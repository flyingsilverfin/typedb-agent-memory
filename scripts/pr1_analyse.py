"""PR1 analysis: recomputes every headline number from the row files (var/pr1/answers, DR1 S0 rows, var/pr1/selection.jsonl).
    .venv/bin/python scripts/pr1_analyse.py [--check]      -> runs/pr1/metrics.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3.common import boot_ci, load_rows
from tam.ub1 import common as UC

VAR, RUNS = ROOT / "var/pr1", ROOT / "runs/pr1"
ARMS = ["SEL", "SELT", "K5", "K10", "K20", "T8192"]
MODEL_FREE = ["K5", "K10", "K20", "T8192"]
qs = UC.load_questions()
meta = {q["qa_id"]: q for q in qs}
rows = {"S0": {q["qa_id"]: q["_s0"] for q in qs}}
for a in ARMS:
    rows[a] = load_rows(VAR / "answers" / f"{a}.jsonl")


def strata():
    s = {"overall": [q["qa_id"] for q in qs]}
    for ds in UC.DS:
        s["dataset:" + ds] = [q["qa_id"] for q in qs if q["_dataset"] == ds]
    s["BEAM"] = [q["qa_id"] for q in qs if q["_dataset"].startswith("beam")]
    s["LoCoMo+LME"] = [q["qa_id"] for q in qs if not q["_dataset"].startswith("beam")]
    s["abstention"] = [q["qa_id"] for q in qs if q["_abst"]]
    s["answerable"] = [q["qa_id"] for q in qs if not q["_abst"]]
    s["BEAM_answerable"] = [i for i in s["BEAM"] if not meta[i]["_abst"]]
    return s


def main():
    st = strata()
    out = {"n": len(qs), "rows": {a: len(r) for a, r in rows.items()}, "means": {}, "contrasts": {}, "evidence": {}, "tokens": {}}
    for a, r in rows.items():
        for name, ids in st.items():
            v = [r[i]["score"] for i in ids if i in r]
            if v:
                out["means"].setdefault(name, {})[a] = {"n": len(v), "mean": round(100 * float(np.mean(v)), 2)}
        ev = [r[i]["evidence_in_context"] for i in r if r[i].get("evidence_in_context") is not None]
        out["evidence"][a] = {"mean_evidence_kept": round(float(np.mean(ev)), 4) if ev else None, "n": len(ev)}
        for grp in ("BEAM", "LoCoMo+LME"):
            e2 = [r[i]["evidence_in_context"] for i in st[grp] if i in r and r[i].get("evidence_in_context") is not None]
            if e2:
                out["evidence"][a][grp] = round(float(np.mean(e2)), 4)
        tk = [r[i]["items_tokens_o200k"] for i in r]
        out["tokens"][a] = {"mean_folder_tokens": round(float(np.mean(tk)), 1) if tk else None}
    for a in ARMS:
        for name, ids in st.items():
            ids = [i for i in ids if i in rows[a]]
            if ids:
                d = np.array([rows[a][i]["score"] - rows["S0"][i]["score"] for i in ids])
                out["contrasts"].setdefault(a + "-S0", {})[name] = boot_ci(d, np.array([meta[i]["user_id"] for i in ids]))
    # candidates and labels
    done_free = [a for a in MODEL_FREE if rows[a] and len(rows[a]) == len(qs)]
    best = max(done_free, key=lambda a: out["contrasts"][a + "-S0"]["BEAM"]["mean"]) if done_free else None
    out["best_model_free"] = best
    out["labels"] = {}
    for a in ([best] if best else []) + ["SEL", "SELT"]:
        c = out["contrasts"].get(a + "-S0")
        if not c or "BEAM" not in c:
            continue
        b, l = c["BEAM"], c["LoCoMo+LME"]
        if b["mean"] >= 8 and b["lo"] > 0 and l["mean"] >= -3:
            lab = "WIN"
        elif b["mean"] >= 8 or (b["mean"] >= 8 and l["mean"] < -3):
            lab = "DIRECTIONAL"
        elif b["hi"] < 0 or l["hi"] < -3:
            lab = "HARM"
        else:
            lab = "NO EFFECT"
        out["labels"][a] = {"label": lab, "BEAM": b, "LoCoMo+LME": l, "confirmatory": a in (best, "SEL")}
    # selection diagnostics
    sel = {json.loads(l)["qa_id"]: json.loads(l) for l in open(VAR / "selection.jsonl")}
    s0 = {json.loads(l)["qa_id"]: json.loads(l)["items"] for l in open(ROOT / "var/dr1/items/S0.jsonl")}
    msgs = {}
    cov30, covsel, nsel, nofb = [], [], [], 0
    for q in qs:
        r = sel.get(q["qa_id"])
        if not r:
            continue
        nsel.append(len(r["ids"])); nofb += not r["ids"]
        ev = {e.split("#p")[0] for e in q["_evidence"]}
        if ev:
            its = s0[q["qa_id"]]
            def kept(idx):
                k = {m.split("#p")[0] for i in idx for m in its[i]["message_ids"]}
                return len(ev & k) / len(ev)
            cov30.append(kept(range(min(30, len(its))))); covsel.append(kept([i - 1 for i in r["ids"]] if r["ids"] else range(5)))
    out["selection"] = {"questions": len(nsel), "mean_selected": round(float(np.mean(nsel)), 2) if nsel else None, "none_selected_fallback": nofb,
                        "evidence_in_top30": round(float(np.mean(cov30)), 4) if cov30 else None,
                        "evidence_in_selected": round(float(np.mean(covsel)), 4) if covsel else None,
                        "selection_compute_s": round(sum(r["compute_s"] for r in sel.values()), 1)}
    out["compute"] = json.loads((RUNS / "compute.json").read_text()) if (RUNS / "compute.json").exists() else {}
    out["compute_total_s"] = round(sum(v["compute_s"] for v in out["compute"].values()), 1)
    return out


if __name__ == "__main__":
    o = main()
    p = RUNS / "metrics.json"
    if "--check" in sys.argv:
        print("MATCH" if json.loads(p.read_text()) == json.loads(json.dumps(o)) else "MISMATCH")
    else:
        p.write_text(json.dumps(o, indent=1)); print("wrote", p, "total compute", o["compute_total_s"])
