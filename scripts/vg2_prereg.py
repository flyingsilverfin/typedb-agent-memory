"""Freeze runs/vg2/prereg.json: design sha256 (docs/VG2.md PREREG block + code hashes) and UTC time. Refuses to run if any answer file exists."""
import hashlib, json, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1]  # vg2 | ev2
assert not any((ROOT / "var" / name).glob("**/answers/*.jsonl")) and not any((ROOT / "var" / name).glob("*/answers/*.jsonl")), "answers exist"
doc = (ROOT / "docs" / (name.upper() + ".md")).read_text()
blk = doc.split("<!-- PREREG-START -->")[1].split("<!-- PREREG-END -->")[0]
files = sorted(str(p.relative_to(ROOT)) for p in list((ROOT / "tam" / name).glob("*.py")) + list((ROOT / "scripts").glob(name + "_*.py")) + [ROOT / "tam/night5/common.py", ROOT / "tam/vg1/lib.py", ROOT / "tam/ev1/lib.py", ROOT / "runs" / name / "sample.json"])
hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files if (ROOT / f).exists()}
out = {"design_sha256": hashlib.sha256(blk.encode()).hexdigest(), "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": hashes,
       "caps_s": json.loads(sys.argv[2]) if len(sys.argv) > 2 else None}
(ROOT / "runs" / name / "prereg.json").write_text(json.dumps(out, indent=1)); print(out["design_sha256"], out["frozen_utc"])
