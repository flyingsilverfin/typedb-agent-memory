"""Freeze SM1: write runs/sm1/prereg.json (sha256 of section 1, scripts, package, config, orders) and refuse if any scored (p1/p2) row exists."""
import json, hashlib, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = list((ROOT / "var/sm1/rows").glob("p[12]_*.jsonl"))
if any(r.stat().st_size for r in rows):
    sys.exit("scored rows exist; refusing to freeze")
doc = (ROOT / "docs/SM1.md").read_text()
sec = re.search(r"<!-- PREREG-START -->(.*)<!-- PREREG-END -->", doc, re.S).group(1)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = ["scripts/sm1_run.py", "scripts/sm1_analyse.py", "scripts/sm1_prepare.py", "scripts/sm1_prereg.py", "tam/sm1/lib.py", "tam/sm1/link.py",
         "tam/sm1/tasks.py", "runs/sm1/config.json", "runs/sm1/orders.json", "runs/sm1/link_pools_summary.json"]
out = {"experiment": "SM1", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "section1_sha256": hashlib.sha256(sec.encode()).hexdigest(),
       "file_sha256": {f: sha(ROOT / f) for f in files}, "scored_rows_at_freeze": 0,
       "pilot_work_s": sum(v["work_s"] for k, v in json.loads((ROOT / "runs/sm1/compute.json").read_text()).items() if k.startswith("pilot"))}
(ROOT / "runs/sm1/prereg.json").write_text(json.dumps(out, indent=1)); print(out["frozen_utc"], out["pilot_work_s"])
