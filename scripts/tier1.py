"""Tier 1: AML's answer + judge stages over one arm's retrieved items, with local stand-in models.

Run (one output file per budget in runs/tier1/<ts>/, resumable with --out <that dir>):

    .venv/bin/python scripts/tier1.py --dataset locomo_refined --items runs/arms/bm25_locomo.jsonl \\
        --budgets 8192,30000 [--limit N] [--arm NAME]
    .venv/bin/python scripts/tier1.py --dataset beam_100k --items tier0 --budgets 8192 --limit 10

`--items` is an arm's per-question item lists or recorded service Search responses (tam/tier1/items.py), or
`tier0`: the single-message Tier 0 ranking over the cached embeddings. A `{budget}` in the path loads one file per
budget, for budget-aware arms: `--items runs/arms/<run>/items/A3@{budget}_locomo_refined.jsonl`.

Compare two runs (paired bootstrap CI; McNemar on binary datasets):

    .venv/bin/python scripts/tier1.py compare runs/tier1/A/locomo_refined_x_8192.jsonl \\
        runs/tier1/B/locomo_refined_y_8192.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

from tam import config
from tam.tier1 import compare as compare_mod
from tam.tier1 import items as items_mod
from tam.tier1 import reader as reader_mod
from tam.tier1.backends import CachedChat, CallCache, make_backend
from tam.tier1.judge import EO_SCORE_FIELDS
from tam.tier1.run import CACHE_PATH, RUNS_DIR, RunSpec, Tier1Runner, load_questions, select_questions

DEFAULT_READER = config.CHAT_MODEL            # qwen3:30b-a3b-instruct-2507-q4_K_M, stand-in for gpt-4o-mini
DEFAULT_JUDGE = "qwen3:14b"                   # AML's judge is Qwen/Qwen3-14B, thinking off
THINK = {"false": False, "true": True, "omit": None}


def print_summary(s: dict) -> None:
    o = s["overall"]
    print(f"\n== {s['dataset']} / {s['arm']} / budget {s['budget']}: score {o['score_0_100']} (n={o['n']})")
    for name, block in (("category", s["by_category"]), ("governance", s["by_governance"]),
                        ("abstention", s["by_abstention"])):
        for k, v in block.items():
            print(f"   {name:10s} {k:28s} n={v['n']:4d} score={v['score_0_100']}")
    if "beam_alternatives" in s:
        print("   BEAM dataset score if event_ordering is scored by:",
              {k.split("_by_")[1]: v for k, v in s["beam_alternatives"].items()})
    print("   errors", s["errors"], "| context", s["context"])
    for k, v in s["timing"].items():
        if v["calls"]:
            print(f"   timing {k:11s} {v}")
    print("   wrote", s["file"])


def main_compare(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="tier1.py compare")
    ap.add_argument("x")
    ap.add_argument("y")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = compare_mod.compare(a.x, a.y, a.n_boot, a.seed)
    print(json.dumps(r, indent=1) if a.json else compare_mod.format_report(r))
    return 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "compare":
        return main_compare(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(reader_mod.DATASET_KIND))
    ap.add_argument("--items", required=True, help="arm items / service responses file, or 'tier0'")
    ap.add_argument("--arm", help="arm name for file names (default: items file stem, or tier0-numpy)")
    ap.add_argument("--budgets", default=",".join(str(b) for b in reader_mod.DEFAULT_BUDGETS))
    ap.add_argument("--limit", type=int, help="category-stratified sample of N questions")
    ap.add_argument("--qa-ids", help="comma-separated qa_ids (overrides --limit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=2, help="questions (and model calls) in flight")
    ap.add_argument("--out", help="run directory (default runs/tier1/<ts>); reuse one to resume")
    ap.add_argument("--scope", choices=["prompt", "items"], default="prompt",
                    help="what the budget counts: the whole rendered prompt (AML reading) or only the items")
    ap.add_argument("--eo-score", choices=EO_SCORE_FIELDS, default="final_score",
                    help="per-question score of BEAM event_ordering questions")
    ap.add_argument("--reader-api", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--reader-model", default=DEFAULT_READER)
    ap.add_argument("--reader-url", default=config.MODEL_URL)
    ap.add_argument("--reader-ctx", type=int, default=32_768, help="reader context window in tokens")
    ap.add_argument("--judge-api", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE)
    ap.add_argument("--judge-url", default=config.MODEL_URL)
    ap.add_argument("--reader-think", choices=["false", "true", "omit"], default="false",
                    help="Ollama `think` for the reader ('omit' for models that take levels, e.g. gpt-oss)")
    ap.add_argument("--judge-think", choices=["false", "true", "omit"], default="false",
                    help="AML's Qwen3-14B judge runs with thinking off")
    ap.add_argument("--allow-embed", action="store_true",
                    help="with --items tier0: embed cache misses on the model server instead of failing")
    ap.add_argument("--no-cache", action="store_true", help="do not read or write the model-call cache")
    ap.add_argument("--interleaved", action="store_true",
                    help="reader then judge per question (default: all reader calls, then all judge calls, so "
                         "Ollama does not swap the two models on every call)")
    a = ap.parse_args(argv)

    budgets = [int(b) for b in a.budgets.split(",") if b.strip()]
    for b in budgets:
        warning = reader_mod.check_context(b, a.dataset, a.reader_ctx)
        if warning:
            print("note:", warning)

    questions = load_questions(a.dataset)
    out_dir = Path(a.out) if a.out else RUNS_DIR / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    qa_ids = a.qa_ids.split(",") if a.qa_ids else None
    if a.items == "tier0":
        arm = a.arm or "tier0-numpy"
        selected = select_questions(questions, a.limit, qa_ids, a.seed)
        items_path = out_dir / f"items_{a.dataset}_{arm}.jsonl"
        if items_path.exists():
            items_by_qa = items_mod.load_items(items_path)
        else:
            print(f"building Tier 0 numpy items for {len(selected)} questions ...", flush=True)
            items_by_qa = items_mod.tier0_numpy_items(a.dataset, selected, allow_embed=a.allow_embed)
            items_mod.write_items(items_path, items_by_qa, arm, a.dataset)
        missing = [q["qa_id"] for q in selected if q["qa_id"] not in items_by_qa]
        if missing:
            raise SystemExit(f"{items_path} lacks {len(missing)} selected questions; use a fresh --out")
        per_budget = {b: (items_by_qa, str(items_path)) for b in budgets}
    else:
        # `{budget}` in the path: one file per reader budget (budget-aware arms, e.g. scripts/compare_arms.py
        # --dump-items writes items/<arm>@<B>_<dataset>.jsonl).
        per_budget = {}
        for b in budgets:
            path = Path(a.items.replace("{budget}", str(b)))
            per_budget[b] = (items_mod.load_items(path), str(path.resolve()))
        arm = a.arm or Path(a.items).stem.replace("@{budget}", "").replace("{budget}", "").removesuffix(
            "_" + a.dataset)
        known = {q["qa_id"] for q in questions}
        unknown = {k for m, _ in per_budget.values() for k in m if k not in known}
        if unknown:
            print(f"warning: {len(unknown)} item lists name questions not in {a.dataset}, e.g. {sorted(unknown)[:3]}")
        have = [q for q in questions if all(q["qa_id"] in m for m, _ in per_budget.values())]
        print(f"{len(have)} of {len(questions)} {a.dataset} questions have items in {a.items}")
        selected = select_questions(have, a.limit, qa_ids, a.seed)

    inflight = threading.Semaphore(a.concurrency)
    cache = None if a.no_cache else CallCache(CACHE_PATH)
    reader_chat = CachedChat(make_backend(a.reader_api, a.reader_model, a.reader_url), cache, inflight)
    judge_chat = CachedChat(make_backend(a.judge_api, a.judge_model, a.judge_url), cache, inflight)
    runner = Tier1Runner(reader_chat, judge_chat, out_dir, phased=not a.interleaved)
    for b in budgets:
        spec = RunSpec(dataset=a.dataset, arm=arm, budget=b, scope=a.scope, eo_field=a.eo_score,
                       reader_think=THINK[a.reader_think], judge_think=THINK[a.judge_think],
                       concurrency=a.concurrency)
        items_by_qa, items_source = per_budget[b]
        print_summary(runner.run(spec, selected, items_by_qa, items_source))
    print(f"\nrun directory: {out_dir}  (reader calls {reader_chat.stats}, judge calls {judge_chat.stats})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
