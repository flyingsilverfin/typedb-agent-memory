"""Fetch (pinned) and prepare the Stage 0 datasets.

    python scripts/prepare_datasets.py all
    python scripts/prepare_datasets.py locomo_refined --locomo-shape official
    python scripts/prepare_datasets.py beam_100k --beam-markers strip --force

Raw downloads go to data/raw/<name>/, outputs to data/prepared/<name>/ (docs/DATA_FORMAT.md). Re-running is a
no-op for datasets already prepared from the same pinned inputs, options and loader code; --force re-downloads
and rebuilds. Rendering options are recorded in each manifest.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import datasets  # noqa: E402
from tam.datasets import beam, locomo_refined  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", default=["all"], help=f"'all' or any of: {', '.join(datasets.LOADERS)}")
    p.add_argument("--force", action="store_true", help="re-download and rebuild even if already prepared")
    p.add_argument("--locomo-shape", choices=locomo_refined.SHAPES, default=locomo_refined.DEFAULT_SHAPE,
                   help="LoCoMo-Refined Add shape: alluser (every role 'user', the scored-pool shape seen in "
                        "Cycle-2 traffic; default) or official (the dataset's roles)")
    p.add_argument("--beam-markers", choices=beam.MARKER_MODES, default=beam.DEFAULT_MARKERS,
                   help="BEAM '->-> b,n' turn markers: keep verbatim (default) or strip")
    args = p.parse_args()
    names = list(datasets.LOADERS) if "all" in args.names else args.names
    unknown = [n for n in names if n not in datasets.LOADERS]
    if unknown:
        p.error(f"unknown dataset(s): {', '.join(unknown)}")
    chosen = {"add_shape": args.locomo_shape, "markers": args.beam_markers}
    for name in names:
        options = {k: v for k, v in chosen.items() if k in datasets.OPTIONS[name]}
        t0 = time.time()
        manifest, ran = datasets.prepare(name, force=args.force, **options)
        c = manifest["counts"]
        state = f"prepared in {time.time() - t0:.0f}s" if ran else "already prepared (same inputs)"
        opts = "".join(f" {k}={v}" for k, v in options.items())
        print(f"{name}{opts}: {state}: {c['samples']} samples, {c['sessions']} sessions, {c['messages']} messages, "
              f"{c['adds']} adds, {c['questions']} questions ({c['questions_with_evidence']} with evidence, "
              f"{c['evidence_unresolved']} unresolved refs) -> {datasets.prepared_dir(name)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
