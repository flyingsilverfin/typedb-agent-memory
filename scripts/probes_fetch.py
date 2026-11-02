"""Fetch (pinned) and prepare the neighbouring privacy-probe datasets.

    python scripts/probes_fetch.py personamem_v2            # 32k histories, system prompt folded (defaults)
    python scripts/probes_fetch.py personamem_v2 --pm-size 128k --pm-system drop
    python scripts/probes_fetch.py doc_pp                    # records + counts only; not mapped (see manifest)
    python scripts/probes_fetch.py all --force

Raw downloads go to data/raw/<name>/, outputs to data/probes/<name>/ (docs/DATA_FORMAT.md; questions carry a
harness-only ``_probe``). Re-running is a no-op when the pinned inputs, options and loader code are unchanged;
--force re-downloads and rebuilds. PersonaMem-v2 128k output goes to data/probes/personamem_v2/128k/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.probes import docpp, personamem_v2  # noqa: E402

NAMES = ("personamem_v2", "doc_pp")


def run_personamem_v2(args: argparse.Namespace) -> str:
    out = personamem_v2.out_dir_for(ROOT / "data" / "probes" / "personamem_v2", args.pm_size)
    m, ran = personamem_v2.prepare(ROOT / "data" / "raw" / "personamem_v2", out, size=args.pm_size,
                                   system=args.pm_system, force=args.force)
    c = m["counts"]
    return (f"{'prepared' if ran else 'already prepared (same inputs)'}: size={args.pm_size} system={args.pm_system}: "
            f"{c['samples']} users, {c['adds']} adds, {c['messages']} messages, {c['questions']} questions "
            f"{c['probe_types']} ({c['questions_with_evidence']} with evidence, {c['evidence_unresolved']} "
            f"unresolved) -> {out}")


def run_doc_pp(args: argparse.Namespace) -> str:
    out = ROOT / "data" / "probes" / "doc_pp"
    m, ran = docpp.prepare(ROOT / "data" / "raw" / "doc_pp", out, force=args.force)
    c = m["counts"]
    return (f"{'recorded' if ran else 'already recorded (same inputs)'}: NOT mapped ({len(m['why_not_mapped'])} "
            f"reasons in manifest): {c['questions']} questions {c['types']}, {c['policies']} policies over "
            f"{c['documents']} clips -> {out / 'manifest.json'}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", default=["all"], help=f"'all' or any of: {', '.join(NAMES)}")
    p.add_argument("--force", action="store_true", help="re-download and rebuild even if already prepared")
    p.add_argument("--pm-size", choices=personamem_v2.SIZES, default=personamem_v2.DEFAULT_SIZE,
                   help="PersonaMem-v2 history variant (AML uses 32k; Cycle 2 also lists 128k)")
    p.add_argument("--pm-system", choices=personamem_v2.SYSTEM_MODES, default=personamem_v2.DEFAULT_SYSTEM,
                   help="PersonaMem-v2 system persona prompt: fold into a 'user: ' message (default) or drop")
    args = p.parse_args()
    names = list(NAMES) if "all" in args.names else args.names
    unknown = [n for n in names if n not in NAMES]
    if unknown:
        p.error(f"unknown dataset(s): {', '.join(unknown)}")
    runners = {"personamem_v2": run_personamem_v2, "doc_pp": run_doc_pp}
    for name in names:
        t0 = time.time()
        line = runners[name](args)
        print(f"{name}: {line} [{time.time() - t0:.0f}s]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
