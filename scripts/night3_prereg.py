"""NIGHT3 pre-registration record: freeze|check <name> (doc docs/<NAME>.md between PREREG markers)."""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
name, mode = sys.argv[2].lower(), sys.argv[1]
OUT, DOC = ROOT / "runs" / name, ROOT / "docs" / (name.upper() + ".md")
OUT.mkdir(parents=True, exist_ok=True)
FILES = sys.argv[3:]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
t = DOC.read_text(); t = t[t.index("<!-- PREREG-START -->"):t.index("<!-- PREREG-END -->") + 21] + "\n"
ans = ROOT / "var" / name / "answers"
n = sum(1 for p in ans.glob("*.jsonl") for _ in open(p)) if ans.exists() else 0
if mode == "freeze":
    rec = {"experiment": name, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "prereg_doc_sha256": hashlib.sha256(t.encode()).hexdigest(), "answer_rows_at_freeze": n,
           "file_sha256": {f: sha(ROOT / f) for f in FILES}}
    (OUT / "prereg_doc.md").write_text(t); (OUT / "prereg.json").write_text(json.dumps(rec, indent=1)); print(rec["frozen_utc"], n)
else:
    rec = json.loads((OUT / "prereg.json").read_text())
    print({"text_unchanged": hashlib.sha256(t.encode()).hexdigest() == rec["prereg_doc_sha256"],
           "files_changed": [f for f, h in rec["file_sha256"].items() if sha(ROOT / f) != h]})
