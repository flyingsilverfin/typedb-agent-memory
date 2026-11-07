"""CO1 descriptive diagnostics of the rendered contexts (no answers read): where the labelled evidence sits in each
arm's items text, and how much of it the 8k prefix holds. Writes runs/co1/context_diagnostics.json (metrics only)."""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.tier1 import items as im  # noqa: E402
from tam.tier1.reader import count_tokens  # noqa: E402

sample = json.loads((ROOT / "runs" / "co1" / "sample.json").read_text())
Q = {}
for ds in ("locomo_refined", "beam_100k", "longmemeval_s"):
    for line in open(ROOT / "data" / "prepared" / ds / "questions.jsonl"):
        q = json.loads(line)
        Q[q["qa_id"]] = q
arms = ("today", "chrono", "session", "mm")
its = {a: im.load_items(ROOT / "var" / "co1" / "work" / "items" / ("%s.jsonl" % a)) for a in arms}
out = {"n_with_evidence": 0, "evidence_fully_in_context": 0, "by_arm": {a: [] for a in arms}}
for sq in sample["questions"]:
    q = Q[sq["qa_id"]]
    ev = {e.split("#p")[0] for e in q.get("evidence") or []}
    if not ev:
        continue
    out["n_with_evidence"] += 1
    kept = {m.split("#p")[0] for it in its["today"][sq["qa_id"]] for m in it.message_ids}
    out["evidence_fully_in_context"] += ev <= kept
    if not (ev & kept):
        continue
    for a in arms:
        total = 0
        pos = []
        toks = [count_tokens(i.content) + 1 for i in its[a][sq["qa_id"]]]
        T = sum(toks) or 1
        run = 0
        for i, t in zip(its[a][sq["qa_id"]], toks):
            if ev & {m.split("#p")[0] for m in i.message_ids}:
                pos.append((run + t / 2) / T)      # item midpoint, share of the context
            run += t
        if pos:
            out["by_arm"][a].append({"first": min(pos), "last": max(pos), "mean": statistics.fmean(pos)})
res = {"n_with_evidence": out["n_with_evidence"], "evidence_fully_in_context": out["evidence_fully_in_context"], "by_arm": {}}
for a, rows in out["by_arm"].items():
    res["by_arm"][a] = {"n": len(rows), "mean_relative_position_of_evidence_items": round(statistics.fmean(r["mean"] for r in rows), 3),
                        "share_with_last_evidence_item_in_final_quarter": round(sum(r["last"] > 0.75 for r in rows) / len(rows), 3),
                        "share_with_first_evidence_item_in_first_quarter": round(sum(r["first"] < 0.25 for r in rows) / len(rows), 3)}
(ROOT / "runs" / "co1" / "context_diagnostics.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
