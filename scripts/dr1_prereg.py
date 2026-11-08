"""DR1 pre-registration record (docs/DR1.md).

    .venv/bin/python scripts/dr1_prereg.py freeze          # hash the frozen text and the inputs; write runs/dr1/prereg.json
    .venv/bin/python scripts/dr1_prereg.py amend "text"    # log an amendment with the time and whether answers had been read
    .venv/bin/python scripts/dr1_prereg.py check           # re-hash everything and report what changed since the freeze

The frozen text is the part of docs/DR1.md between the markers PREREG-START and PREREG-END; an exact copy is kept in
runs/dr1/prereg_doc.md. Whether answers had been read is derived, not asserted: the number of answer rows under
var/dr1/work/answers (the pilot writes to answers_pilot) and whether metrics.json (the only script that prints a score)
exists.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "dr1"
DOC = ROOT / "docs" / "DR1.md"
FILES = ["scripts/dr1_ingest.py", "scripts/dr1_sample.py", "scripts/dr1_a1.py", "scripts/dr1_capture.py",
         "scripts/dr1_items.py", "scripts/dr1_run.py", "scripts/dr1_analyse.py", "scripts/dr1_serve.sh",
         "scripts/dr1_ops.py", "scripts/dr1_prereg.py", "tam/tier1/prompts.py", "tam/tier1/judge.py",
         "tam/tier1/reader.py", "tam/tier1/run.py", "tam/service/core.py", "tam/service/prior.py", "tam/service/dates.py",
         "tam/service/assemble.py", "runs/dr1/sample.json", "runs/dr1/items_meta.json", "runs/dr1/a1_meta.json",
         "var/dr1/items/S0.jsonl", "var/dr1/items/BOTH.jsonl", "var/dr1/items/PACK.jsonl", "var/dr1/items/DATES.jsonl",
         "var/dr1/items/CTRL.jsonl", "var/dr1/items/A1.jsonl"]


def sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def frozen_text() -> str:
    t = DOC.read_text()
    a, b = t.index("<!-- PREREG-START -->"), t.index("<!-- PREREG-END -->")
    return t[a:b + len("<!-- PREREG-END -->")] + "\n"


def answers_state() -> dict:
    ans = ROOT / "var" / "dr1" / "work" / "answers"
    n = sum(1 for p in ans.glob("*.jsonl") for l in p.read_text().splitlines() if l.strip()) if ans.exists() else 0
    return {"answer_rows_in_main_answers_dir": n, "metrics_json_exists": (OUT / "metrics.json").exists(),
            "answers_read": bool(n or (OUT / "metrics.json").exists())}


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    pj = OUT / "prereg.json"
    if cmd == "freeze":
        txt = frozen_text()
        (OUT / "prereg_doc.md").write_text(txt)
        st = answers_state()
        rec = {"experiment": "DR1 local dress rehearsal", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "prereg_doc": "docs/DR1.md between PREREG-START and PREREG-END; exact copy in runs/dr1/prereg_doc.md",
               "prereg_doc_sha256": hashlib.sha256(txt.encode()).hexdigest(),
               "answers_read_before_freeze": st["answers_read"], "answer_state_at_freeze": st,
               "file_sha256": {f: sha(ROOT / f) for f in FILES}, "amendments": []}
        pj.write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: rec[k] for k in ("frozen_utc", "prereg_doc_sha256", "answers_read_before_freeze")}, indent=1))
        return 0
    rec = json.loads(pj.read_text())
    if cmd == "amend":
        st = answers_state()
        rec["amendments"].append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "text": sys.argv[2],
                                  "answers_had_been_read": st["answers_read"], "answer_state": st})
        pj.write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec["amendments"][-1], indent=1))
        return 0
    if cmd == "check":
        cur = {f: sha(ROOT / f) for f in FILES}
        changed = {f: (rec["file_sha256"].get(f), cur[f]) for f in FILES if rec["file_sha256"].get(f) != cur[f]}
        doc_ok = hashlib.sha256(frozen_text().encode()).hexdigest() == rec["prereg_doc_sha256"]
        print(json.dumps({"frozen_text_unchanged": doc_ok, "files_changed_since_freeze": sorted(changed),
                          "amendments": len(rec["amendments"])}, indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
