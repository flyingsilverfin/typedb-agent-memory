"""UB1 pre-registration record: freeze | check (see scripts/dr1_prereg.py)."""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT, DOC = ROOT / "runs" / "ub1", ROOT / "docs" / "UB1.md"
FILES = ["scripts/ub1_build.py", "scripts/ub1_run.py", "scripts/ub1_prereg.py", "tam/ub1/common.py", "tam/ub1/extract.py",
         "runs/ub1/subset.json", "runs/ub1/build.json", "tam/tier1/prompts.py", "tam/tier1/judge.py", "tam/tier1/reader.py",
         "tam/tier1/run.py", "var/ub1/items/R1.jsonl", "var/ub1/items/R2.jsonl", "var/ub1/items/R3.jsonl",
         "var/ub1/items/R4.jsonl", "var/ub1/items/R5.jsonl"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def text():
    t = DOC.read_text()
    return t[t.index("<!-- PREREG-START -->"):t.index("<!-- PREREG-END -->") + len("<!-- PREREG-END -->")] + "\n"


def main():
    ans = ROOT / "var/ub1/answers"
    n = sum(1 for p in ans.glob("*.jsonl") for _ in open(p)) if ans.exists() else 0
    if sys.argv[1] == "freeze":
        t = text()
        (OUT / "prereg_doc.md").write_text(t)
        rec = {"experiment": "UB1 upper-bound ladder", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "prereg_doc_sha256": hashlib.sha256(t.encode()).hexdigest(), "new_answer_rows_at_freeze": n,
               "answers_read_before_freeze": False if n == 0 else None,
               "file_sha256": {f: sha(ROOT / f) for f in FILES}}
        (OUT / "prereg.json").write_text(json.dumps(rec, indent=1))
        print(rec["frozen_utc"], rec["prereg_doc_sha256"], n)
    else:
        rec = json.loads((OUT / "prereg.json").read_text())
        print({"text_unchanged": hashlib.sha256(text().encode()).hexdigest() == rec["prereg_doc_sha256"],
               "files_changed": [f for f in FILES if sha(ROOT / f) != rec["file_sha256"][f]]})


main()
