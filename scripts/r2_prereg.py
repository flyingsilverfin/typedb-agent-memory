#!/usr/bin/env python
"""R2: record the code hashes (second record of runs/r2/prereg.json), after the crash tests and before the first scoring
run. Verifies first that the frozen text in docs/R2.md still hashes to the sha256 recorded at the freeze.

    .venv/bin/python scripts/r2_prereg.py            # writes code_sha256 and code_frozen_at_utc once
    .venv/bin/python scripts/r2_prereg.py --check    # compares the files with the record
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRE = ROOT / "runs" / "r2" / "prereg.json"
FILES = (["tam/r2/__init__.py", "tam/r2/arms.py", "tam/r2/choose.py", "tam/r2/ctx.py", "tam/r2/grids.py"]
         + ["scripts/r2_%s.py" % n for n in ("run", "report", "ceiling", "e1", "latency", "prereg")] + ["tests/test_r2.py"])
END = "--- end of pre-registration ---"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frozen_text_sha() -> str:
    text = (ROOT / "docs" / "R2.md").read_text()
    head = text[:text.rindex(END) + len(END)] + "\n"
    return hashlib.sha256(head.encode()).hexdigest()


def main():
    rec = json.loads(PRE.read_text())
    ok = frozen_text_sha() == rec["preregistration"]["sha256"] == sha(ROOT / "runs" / "r2" / "prereg_R2.md")
    if not ok:
        raise SystemExit("the frozen text of docs/R2.md no longer matches the sha256 recorded at the freeze")
    now = {f: sha(ROOT / f) for f in FILES}
    if "--check" in sys.argv:
        old = rec.get("code_sha256") or {}
        bad = [f for f in FILES if old.get(f) != now[f]]
        print("code hashes match the record" if not bad else "changed since the record: %s" % bad)
        return
    if rec.get("code_sha256"):
        raise SystemExit("code hashes are already recorded (%s); a later change is a deviation to list in docs/R2.md"
                         % rec["code_frozen_at_utc"])
    rec["code_sha256"] = now
    rec["code_frozen_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["state_at_code_freeze"] = ("crash tests and unit tests run; no baseline and no arm scored; no metric printed "
                                   "or saved by any crash test")
    PRE.write_text(json.dumps(rec, indent=1))
    print("recorded", rec["code_frozen_at_utc"])


if __name__ == "__main__":
    main()
