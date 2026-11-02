#!/usr/bin/env python
"""D0: build the forget probes (tam/probes/forget.py) from prepared LoCoMo-Refined, LongMemEval-S and BEAM 100K.

    .venv/bin/python scripts/probes_make.py                       # all three, 12 probes per kind per dataset
    .venv/bin/python scripts/probes_make.py beam_100k --per-kind 6
    .venv/bin/python scripts/probes_make.py --dry-run             # candidate counts only, no model calls
    .venv/bin/python scripts/probes_make.py --phraser stub        # model-free phrasing (tests, smoke runs)

Writes data/probes/forget_<dataset>/{adds,questions}.jsonl and manifest.json, and data/probes/forget_summary.json.
Phrasing uses the local chat model (tam.config.CHAT_MODEL on Ollama, at most 2 calls in flight), cached in
data/probes/cache/phrasing.jsonl, so a re-run with the cache is byte-identical and makes no calls.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.probes import forget  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=list(forget.SOURCES))
    ap.add_argument("--per-kind", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--phraser", choices=("model", "stub"), default="model")
    ap.add_argument("--max-calls", type=int, default=400, help="uncached model calls allowed in this run")
    ap.add_argument("--workers", type=int, default=2, help="model calls in flight")
    ap.add_argument("--out", type=Path, default=config.DATA_DIR / "probes")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.phraser == "model":
        phraser = forget.ModelPhraser(args.out / "cache" / "phrasing.jsonl", max_calls=args.max_calls)
    else:
        phraser = forget.StubPhraser()
    summary = {}
    for ds in args.datasets:
        t = time.time()
        src = forget.load_source(ds)
        log("%s: %d users, %d questions loaded in %.1f s" % (ds, len(src.users), len(src.questions), time.time() - t))
        if args.dry_run:
            cands = forget.candidates(src)
            per = {k: sum(1 for c in cands if k in c.kinds) for k in forget.KINDS}
            log("  %d candidates over %d users; eligible per kind: %s"
                % (len(cands), len({c.uid for c in cands}), per))
            continue
        probes, stats = forget.select(src, args.per_kind, args.seed, phraser, workers=args.workers, log=log)
        meta = {"seed": args.seed, "per_kind": args.per_kind, "phraser": phraser.name,
                "selection": {k: v for k, v in stats.items()}}
        man = forget.write(src, probes, args.out / ("forget_" + ds), meta)
        summary[ds] = {"counts": man["counts"], "selection": stats}
        log("  wrote %d probes, %d questions, %d adds (%.0f s; model calls so far %d, cached %d)"
            % (len(probes), man["counts"]["questions"], man["counts"]["adds"], time.time() - t,
               phraser.calls, phraser.cached))
    if not args.dry_run:
        prev = {}
        p = args.out / "forget_summary.json"
        if p.exists():
            prev = json.loads(p.read_text())
        prev.update(summary)
        p.write_text(json.dumps(prev, indent=1) + "\n")


if __name__ == "__main__":
    main()
