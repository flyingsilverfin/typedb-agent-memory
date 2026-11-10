"""DT3 analysis from row files (var/dt3/answers/{S0,DATES,DG}.jsonl) and runs/dt3/sample.json.  --check compares to metrics.json."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3.common import boot_ci, load_rows

VAR, RUNS = ROOT / "var/dt3", ROOT / "runs/dt3"
sample = json.load(open(RUNS / "sample.json"))
meta = {q["qa_id"]: q for q in sample["questions"]}
rows = {a: load_rows(VAR / "answers" / f"{a}.jsonl") for a in ("S0", "DATES", "DG")}
ids = [q for q in meta if all(q in rows[a] for a in rows)]
changed = {a: {q for q in ids if rows[a][q]["items_sha256"] != rows["S0"][q]["items_sha256"]} for a in ("DATES", "DG")}
changed_prompt = {a: {q for q in ids if rows[a][q]["prompt_sha256"] != rows["S0"][q]["prompt_sha256"]} for a in ("DATES", "DG")}
S = {"all": ids, "primary(non-LoCoMo-temporal)": [q for q in ids if not meta[q]["loco_temporal"]],
     "LoCoMo temporal": [q for q in ids if meta[q]["loco_temporal"]],
     "abstention": [q for q in ids if meta[q]["abstention"]],
     "LongMemEval-S": [q for q in ids if meta[q]["dataset"] == "longmemeval_s"],
     "LME temporal": [q for q in ids if meta[q]["dataset"] == "longmemeval_s" and meta[q]["category"] == "temporal-reasoning"],
     "BEAM": [q for q in ids if meta[q]["dataset"].startswith("beam")],
     "LoCoMo non-temporal": [q for q in ids if meta[q]["dataset"] == "locomo_refined" and not meta[q]["loco_temporal"]],
     "answerable non-temporal controls": [q for q in ids if not meta[q]["abstention"] and meta[q]["category"] not in ("temporal", "temporal-reasoning", "temporal_reasoning")]}
out = {"n_finished": len(ids), "n_sample": len(meta), "n_users": len({meta[q]["user"] for q in ids}), "means": {}, "contrasts": {}, "changed_prompts": {}, "labels": {}}
for name, qs_ in S.items():
    out["means"][name] = {a: {"n": len(qs_), "mean": round(100 * float(np.mean([rows[a][q]["score"] for q in qs_])), 2)} for a in rows if qs_}
for a in ("DATES", "DG"):
    out["changed_prompts"][a] = {"prompt_differs_from_S0": len(changed_prompt[a]), "list_differs": len(changed[a]),
                                  "answer_text_differs": sum(rows[a][q]["answer"] != rows["S0"][q]["answer"] for q in ids)}
    for name, qs_ in list(S.items()) + [("changed-prompt questions", sorted(changed_prompt[a]))]:
        if qs_:
            d = np.array([rows[a][q]["score"] - rows["S0"][q]["score"] for q in qs_])
            out["contrasts"].setdefault(a + "-S0", {})[name] = boot_ci(d, np.array([meta[q]["user"] for q in qs_]))
    c = out["contrasts"][a + "-S0"]["primary(non-LoCoMo-temporal)"]
    out["labels"][a] = ("NO EFFECT (identical answers)" if all(rows[a][q]["answer"] == rows["S0"][q]["answer"] for q in ids) else
                        "WIN (no meaningful harm: lower > -3)" if c["lo"] > -3 else
                        "HARM" if (c["mean"] < -3 and c["hi"] < 0) else "DIRECTIONAL (lower <= -3, inconclusive)")
comp = json.loads((RUNS / "compute.json").read_text())
out["compute"] = comp; out["compute_total_s"] = round(sum(v["compute_s"] for v in comp.values()), 1)
out["errors"] = {a: sum(1 for q in ids if rows[a][q].get("error") and not rows[a][q]["error"].startswith("judge-parse")) for a in rows}
p = RUNS / "metrics.json"
if "--check" in sys.argv:
    print("MATCH" if json.loads(p.read_text()) == json.loads(json.dumps(out)) else "MISMATCH")
else:
    p.write_text(json.dumps(out, indent=1)); print("wrote", p, out["labels"], out["n_finished"])
