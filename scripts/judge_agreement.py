"""Judge agreement gate: does the local 4-bit judge agree with an 8-bit judge before Tier 1 numbers are trusted?

The plan's rule: on 300 (question, answer) pairs sampled from a Tier 1 run, stratified across datasets, the
judge used for Tier 1 (default qwen3:14b, Ollama's Q4_K_M) and a higher-precision copy of the same model
(default qwen3:14b-q8_0) must agree on at least 97% of answers. Agreement is per answer:

* LoCoMo-Refined / LongMemEval: the same CORRECT/WRONG label (an unparseable reply counts as its own label);
* BEAM: the same score for every rubric nugget (0/0.5/1) and the same s_i (for event_ordering this includes the
  alignment). Nugget-level agreement and mean |delta s_i| are reported alongside.

Both judges run through the same cached calls as Tier 1, with AML's judge prompts and parameters, thinking off.

    .venv/bin/python scripts/judge_agreement.py --run runs/tier1/<ts> [--n 300] [--check-only]

Exit code 0 = gate passed, 1 = failed, 2 = a judge model is missing (the pull command is printed) or no data.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tam import config
from tam.tier1 import judge as judge_mod
from tam.tier1.backends import CachedChat, CallCache, OllamaNative, full_tag, ollama_tags
from tam.tier1.reader import kind_of
from tam.tier1.run import CACHE_PATH, load_questions


def load_pairs(run_dir: Path) -> dict[str, list[dict]]:
    """dataset -> unique (qa_id, answer) rows with an answer, across every result file in the run."""
    seen: set[tuple] = set()
    out: dict[str, list[dict]] = defaultdict(list)
    for p in sorted(run_dir.glob("*.jsonl")):
        if p.name.startswith("items_"):
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("answer") is None:
                continue
            key = (r["dataset"], r["qa_id"], r["answer"])
            if key not in seen:
                seen.add(key)
                out[r["dataset"]].append(r)
    return out


def stratified_sample(pairs: dict[str, list[dict]], n: int, seed: int) -> list[dict]:
    """Equal share per dataset; a dataset with fewer pairs gives its unused share to the others."""
    rng = random.Random(seed)
    pools = {d: rng.sample(rs, len(rs)) for d, rs in sorted(pairs.items())}
    quota = {d: 0 for d in pools}
    remaining = n
    while remaining > 0:
        open_ds = [d for d in pools if quota[d] < len(pools[d])]
        if not open_ds:
            break
        share = max(1, remaining // len(open_ds))
        for d in open_ds:
            take = min(share, len(pools[d]) - quota[d], remaining)
            quota[d] += take
            remaining -= take
            if remaining == 0:
                break
    return [r for d in pools for r in pools[d][:quota[d]]]


def verdict_key(kind: str, v: dict):
    """Binary: the label. BEAM: s_i plus every nugget score (an unparseable reply has no nugget scores), so two
    judges agree only if they score each nugget the same and, for event_ordering, align the lines the same."""
    if kind == "binary":
        return v.get("label") or "UNPARSEABLE"
    nuggets = tuple(r["score"] for r in v["rubric_scores"]) if v.get("rubric_scores") else "UNPARSEABLE"
    return (round(v["score"], 6), nuggets)


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    labels = sorted({x for p in pairs for x in p})
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum((sum(1 for a, _ in pairs if a == lab) / n) * (sum(1 for _, b in pairs if b == lab) / n)
             for lab in labels)
    return None if pe == 1 else (po - pe) / (1 - pe)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Tier 1 run directory (runs/tier1/<ts>)")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--judge", default="qwen3:14b", help="the judge Tier 1 uses")
    ap.add_argument("--reference-judge", default="qwen3:14b-q8_0")
    ap.add_argument("--url", default=config.MODEL_URL)
    ap.add_argument("--threshold", type=float, default=0.97)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--eo-score", choices=judge_mod.EO_SCORE_FIELDS, default="final_score")
    ap.add_argument("--check-only", action="store_true", help="check models and print the sample plan, no calls")
    a = ap.parse_args(argv)

    run_dir = Path(a.run)
    try:
        tags = ollama_tags(a.url)
    except OSError as e:
        print(f"cannot reach Ollama at {a.url}: {e!r}")
        return 2
    missing = [m for m in (a.judge, a.reference_judge) if full_tag(m) not in tags]
    for m in missing:
        print(f"judge model {m} is not installed. On the Mac run:\n    ollama pull {m}")
    pairs = load_pairs(run_dir)
    sample = stratified_sample(pairs, a.n, a.seed)
    plan = {d: sum(1 for r in sample if r["dataset"] == d) for d in pairs}
    print(f"{sum(len(v) for v in pairs.values())} distinct answers in {run_dir}; sample of {len(sample)}: {plan}")
    if len(sample) < a.n:
        print(f"warning: only {len(sample)} answers available (< {a.n}); run Tier 1 on more questions first")
    if missing or not sample:
        return 2
    if a.check_only:
        return 0

    questions = {}
    for d in pairs:
        for q in load_questions(d):
            questions[q["qa_id"]] = q
    cache = CallCache(CACHE_PATH)
    inflight = threading.Semaphore(a.concurrency)
    ja = CachedChat(OllamaNative(a.judge, a.url), cache, inflight)
    jb = CachedChat(OllamaNative(a.reference_judge, a.url), cache, inflight)

    def one(r: dict) -> dict:
        kind = kind_of(r["dataset"])
        q = questions[r["qa_id"]]
        va = judge_mod.judge(ja, kind, q, r["answer"], eo_field=a.eo_score)
        vb = judge_mod.judge(jb, kind, q, r["answer"], eo_field=a.eo_score)
        res = {"dataset": r["dataset"], "qa_id": r["qa_id"], "budget": r.get("budget"), "arm": r.get("arm"),
               "kind": kind, "a": verdict_key(kind, va), "b": verdict_key(kind, vb),
               "score_a": va["score"], "score_b": vb["score"]}
        res["agree"] = res["a"] == res["b"]
        if kind == "beam" and va.get("rubric_scores") and vb.get("rubric_scores"):
            res["nuggets"] = len(va["rubric_scores"])
            res["nuggets_agree"] = sum(1 for x, y in zip(va["rubric_scores"], vb["rubric_scores"])
                                       if x["score"] == y["score"])
        return res

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        for i, fut in enumerate(as_completed([pool.submit(one, r) for r in sample]), 1):
            results.append(fut.result())
            if i % 10 == 0 or i == len(sample):
                agree = sum(r["agree"] for r in results) / len(results)
                print(f"  {i}/{len(sample)} agreement so far {agree:.3f} ({time.time() - t0:.0f}s)", flush=True)

    by_ds = defaultdict(list)
    for r in results:
        by_ds[r["dataset"]].append(r)
    agreement = sum(r["agree"] for r in results) / len(results)
    binary_pairs = [(r["a"], r["b"]) for r in results if r["kind"] == "binary"]
    nug = [r for r in results if "nuggets" in r]
    report = {
        "run": str(run_dir), "judge": a.judge, "reference_judge": a.reference_judge,
        "judge_digest": tags.get(full_tag(a.judge)), "reference_digest": tags.get(full_tag(a.reference_judge)),
        "n": len(results), "agreement": round(agreement, 4), "threshold": a.threshold,
        "passed": agreement >= a.threshold and len(results) >= a.n,
        "by_dataset": {d: {"n": len(rs), "agreement": round(sum(r["agree"] for r in rs) / len(rs), 4),
                           "mean_abs_score_delta": round(sum(abs(r["score_a"] - r["score_b"]) for r in rs)
                                                         / len(rs), 4)}
                       for d, rs in sorted(by_ds.items())},
        "binary_cohen_kappa": cohen_kappa(binary_pairs),
        "beam_nugget_agreement": (round(sum(r["nuggets_agree"] for r in nug) / sum(r["nuggets"] for r in nug), 4)
                                  if nug else None),
        "disagreements": [r for r in results if not r["agree"]],
        "seconds": round(time.time() - t0, 1),
    }
    out = run_dir / f"judge_agreement_{a.judge.replace(':', '-')}_vs_{a.reference_judge.replace(':', '-')}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "disagreements"}, indent=1))
    print(f"{'PASS' if report['passed'] else 'FAIL'}: agreement {agreement:.3f} on {len(results)} answers "
          f"(threshold {a.threshold}); wrote {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
