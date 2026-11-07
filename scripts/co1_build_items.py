"""CO1 step 0b: from the captured Search replies, build the reader's item lists for every arm (no model).

    .venv/bin/python scripts/co1_build_items.py [--budget 8192]

Reads var/co1/work/search.jsonl (the one capture) and the prepared Adds; for each sampled question
  1. resolves every Search item to its member messages and checks the service's text byte for byte;
  2. cuts the retrieved set: the rank-order prefix of the Search list that fits AML's rule at the reader budget
     (the whole prompt in o200k tokens, items dropped whole from the end: tam.tier1.reader.build_prompt);
  3. renders that one set four ways (tam/co1/render.py) and checks the arms hold the same messages.
Writes var/co1/work/items/<arm>.jsonl (text: stays out of runs/) and runs/co1/items_meta.json (metrics only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.co1 import render as R  # noqa: E402
from tam.tier1 import reader as reader_mod  # noqa: E402
from tam.tier1.items import Item as T1Item  # noqa: E402

DATASETS = ("locomo_refined", "beam_100k", "longmemeval_s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=8192)
    a = ap.parse_args()
    sample = json.loads((ROOT / "runs" / "co1" / "sample.json").read_text())
    users = {q["user_id"] for q in sample["questions"]}
    adds = []
    for ds in DATASETS:
        with open(ROOT / "data" / "prepared" / ds / "adds.jsonl") as f:
            for line in f:
                x = json.loads(line)
                if x["user_id"] in users:
                    adds.append(x)
    index = R.build_index(adds)
    questions = {}
    for ds in DATASETS:
        for line in open(ROOT / "data" / "prepared" / ds / "questions.jsonl"):
            q = json.loads(line)
            questions[q["qa_id"]] = (ds, q)
    search = {}
    for line in open(ROOT / "var" / "co1" / "work" / "search.jsonl"):
        r = json.loads(line)
        assert r["ok"], r["qa_id"]
        search[r["qa_id"]] = r
    out_dir = ROOT / "var" / "co1" / "work" / "items"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {arm: open(out_dir / ("%s.jsonl" % arm), "w") for arm in R.ARMS}
    meta_rows = []
    other_ids = 0
    for sq in sample["questions"]:
        ds, q = questions[sq["qa_id"]]
        raw = search[sq["qa_id"]]["response"]["data"]
        items, bad = [], 0
        for r in raw:
            if not (r["id"].startswith("msg_") or r["id"].startswith("win_")):
                other_ids += 1
                continue
            it = R.resolve_item(r, index[q["user_id"]])
            if not R.check_item(it):
                bad += 1
            items.append(it)
        assert not bad, (sq["qa_id"], "service text differs from re-rendered text for %d items" % bad)
        t1 = [T1Item(it.content, [m.src for m in it.msgs], None) for it in items]
        rp = reader_mod.build_prompt(ds, q, t1, a.budget, top_k=10**6)
        k = rp.n_kept
        kept = items[:k]
        keys0 = sorted(R.message_keys(R.render_today(kept)))
        row = {"qa_id": sq["qa_id"], "dataset": ds, "category": sq["category"], "user_id": q["user_id"],
               "n_search_items": len(items), "n_search_msgs": sum(len(i.msgs) for i in items), "n_kept_items": k,
               "n_kept_msgs": len(keys0), "n_sessions": len({i.session for i in kept}),
               "kept_item_tokens_o200k": rp.items_tokens, "arms": {}}
        for arm in R.ARMS:
            rendered = R.RENDERERS[arm](kept)
            assert sorted(R.message_keys(rendered)) == keys0, (sq["qa_id"], arm, "message set differs")
            t1a = [T1Item(t, [index[q["user_id"]][kk].src for kk in ks], None) for t, ks in rendered]
            files[arm].write(json.dumps({"qa_id": sq["qa_id"], "arm": arm, "dataset": ds,
                                         "items": [i.as_dict() for i in t1a]}, ensure_ascii=False) + "\n")
            prompt_items = "\n".join(t for t, _ in rendered)
            row["arms"][arm] = {"n_reader_items": len(rendered),
                                "items_tokens_o200k": reader_mod.count_tokens(prompt_items),
                                "items_sha256": hashlib.sha256(prompt_items.encode()).hexdigest()[:16]}
        row["order_same_today_chrono"] = row["arms"]["today"]["items_sha256"] == row["arms"]["chrono"]["items_sha256"]
        meta_rows.append(row)
    for f in files.values():
        f.close()
    summ = {}
    for arm in R.ARMS:
        toks = [r["arms"][arm]["items_tokens_o200k"] for r in meta_rows]
        summ[arm] = {"mean_items_tokens_o200k": round(statistics.fmean(toks), 1), "max": max(toks),
                     "mean_reader_items": round(statistics.fmean(r["arms"][arm]["n_reader_items"] for r in meta_rows), 1)}
    meta = {"reader_budget_o200k": a.budget, "n": len(meta_rows), "non_msg_win_items_skipped": other_ids,
            "identical_today_vs_chrono": sum(r["order_same_today_chrono"] for r in meta_rows),
            "arm_token_summary": summ,
            "mean_search_items": round(statistics.fmean(r["n_search_items"] for r in meta_rows), 1),
            "mean_kept_items": round(statistics.fmean(r["n_kept_items"] for r in meta_rows), 1),
            "mean_kept_sessions": round(statistics.fmean(r["n_sessions"] for r in meta_rows), 1),
            "items_files_sha256": {arm: hashlib.sha256((out_dir / ("%s.jsonl" % arm)).read_bytes()).hexdigest()
                                   for arm in R.ARMS},
            "rows": meta_rows}
    (ROOT / "runs" / "co1" / "items_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
