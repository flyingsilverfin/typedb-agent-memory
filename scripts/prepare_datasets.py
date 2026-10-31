"""Fetch (pinned) and prepare the Stage 0 datasets.

    python scripts/prepare_datasets.py all
    python scripts/prepare_datasets.py locomo_refined longmemeval_s --force

Raw downloads go to data/raw/<name>/, outputs to data/prepared/<name>/ (docs/DATA_FORMAT.md). Re-running is a
no-op for datasets already prepared from the same pinned inputs and loader version; --force re-downloads and
rebuilds.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import datasets  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", default=["all"], help=f"'all' or any of: {', '.join(datasets.LOADERS)}")
    p.add_argument("--force", action="store_true", help="re-download and rebuild even if already prepared")
    args = p.parse_args()
    names = list(datasets.LOADERS) if "all" in args.names else args.names
    unknown = [n for n in names if n not in datasets.LOADERS]
    if unknown:
        p.error(f"unknown dataset(s): {', '.join(unknown)}")
    for name in names:
        t0 = time.time()
        manifest, ran = datasets.prepare(name, force=args.force)
        c = manifest["counts"]
        state = f"prepared in {time.time() - t0:.0f}s" if ran else "already prepared (same inputs)"
        print(f"{name}: {state}: {c['samples']} samples, {c['sessions']} sessions, {c['messages']} messages, "
              f"{c['adds']} adds, {c['questions']} questions ({c['questions_with_evidence']} with evidence, "
              f"{c['evidence_unresolved']} unresolved refs) -> {datasets.prepared_dir(name)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
