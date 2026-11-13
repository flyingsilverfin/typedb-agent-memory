"""Freeze runs/dr2/prereg.json: sha256 of the docs/DR2.md PREREG block, of the code and item files, UTC time. Refuses to run if any answer file exists."""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
assert not any((ROOT / "var/dr2").glob("*/answers/*.jsonl")), "answers exist"
blk = (ROOT / "docs/DR2.md").read_text().split("<!-- PREREG-START -->")[1].split("<!-- PREREG-END -->")[0]
files = sorted([str(p.relative_to(ROOT)) for p in (list((ROOT / "scripts").glob("dr2_*.py")) + [ROOT / "tam/service/vg.py", ROOT / "tam/service/core.py", ROOT / "tam/night5/common.py", ROOT / "tam/vg1/lib.py", ROOT / "tam/vg2/lib.py", ROOT / "runs/dr2/sample.json", ROOT / "runs/dr2/items_meta.json", ROOT / "runs/dr2/parity.json"] + list((ROOT / "var/dr2/items").glob("*.jsonl")))])
out = {"design_sha256": hashlib.sha256(blk.encode()).hexdigest(), "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "files": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}, "caps_s": {"main": 22000, "big": 7000}, "seed": 20261112}
(ROOT / "runs/dr2/prereg.json").write_text(json.dumps(out, indent=1)); (ROOT / "runs/dr2/prereg_doc.md").write_text(blk); print(out["design_sha256"], out["frozen_utc"])
