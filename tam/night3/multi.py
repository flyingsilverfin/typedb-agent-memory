"""Question-by-question multi-arm runner (shares the reader's prompt-prefix cache across arms, as DR1 did)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from tam.night3 import common as N
from tam.tier1.run import RunSpec, judge_question, read_question, items_sha256


def run_multi(exp: str, arms: list, qs: dict, items: dict, budgets: dict, order: list, *, var: Path, runs: Path,
              cache_path: Path, cap_s: float, chunk: int = 4) -> dict:
    """items: arm -> qid -> list[Item]. Stops before a chunk if total compute (runs/compute.json) >= cap_s."""
    reader, judge = N.chats(cache_path)
    (var / "answers").mkdir(parents=True, exist_ok=True)
    have = {a: N.load_rows(var / "answers" / f"{a}.jsonl") for a in arms}
    comp_p = runs / "compute.json"
    tok, specs = {}, {}
    done = 0
    for i in range(0, len(order), chunk):
        comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
        total = sum(v["compute_s"] for v in comp.values())
        ids = order[i:i + chunk]
        if all(all(a in have and q in have[a] for a in arms) for q in ids):
            done = i + len(ids)
            continue
        if total >= cap_s:
            N.log("cap reached", total, "before chunk", i // chunk)
            return {"stopped": True, "questions_finished": done}
        for q in ids:
            for a in arms:
                its = items[a][q]
                h = have[a].get(q)
                if h and (not h.get("error") or h["error"].startswith("judge-parse")) and h.get("items_sha256") == items_sha256(its):
                    continue
                t0 = time.time()
                ds = qs[q]["_dataset"]
                sp = specs.setdefault((a, ds), RunSpec(dataset=ds, arm=a, budget=budgets[ds], concurrency=1, top_k=100))
                row = judge_question(sp, qs[q], read_question(sp, qs[q], its, reader, tok), judge)
                with open(var / "answers" / f"{a}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                have[a][q] = row
                comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
                e = comp.setdefault(a, {"compute_s": 0.0, "wall_s": 0.0, "rows": 0, "error_rows": 0})
                e["compute_s"] = round(e["compute_s"] + N.row_secs(row), 1)
                e["wall_s"] = round(e["wall_s"] + time.time() - t0, 1)
                e["rows"] += 1
                e["error_rows"] += int(bool(row.get("error")) and not row["error"].startswith("judge-parse"))
                comp_p.write_text(json.dumps(comp, indent=1))
        done = i + len(ids)
        N.log(exp, "chunk", i // chunk, "total compute %.0f" % sum(v["compute_s"] for v in json.loads(comp_p.read_text()).values()))
    return {"stopped": False, "questions_finished": done}
