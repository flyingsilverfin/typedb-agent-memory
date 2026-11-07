#!/usr/bin/env python
"""FV2: record the pre-registration (hashes and time) in runs/fv2/prereg.json.

    .venv/bin/python scripts/fv2_prereg.py            # after docs/FV2.md's pre-registration body is final

The pre-registration body is docs/FV2.md up to the line "## Amendments". Everything after that line (amendments, results)
may change; the body may not (a reviewer recomputes the hash from the file with the same rule). Also recorded: the
detector's sha256 (tam/forget/detect2.py, checked by scripts/fv2_confirm.py before it reads any test text), the code of the
v2 path, the fitted Rule2, the grid spec and the selection rule.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ["tam/forget/detect2.py", "tam/forget/spans.py", "tam/forget/scope2.py", "tam/forget/scope.py",
        "tam/forget/detect.py", "tam/forget/schema.py", "schema/retraction_v2.tql", "tam/service/core.py",
        "scripts/fv2_sim.py", "scripts/fv2_sim_pm.py", "scripts/fv2_search.py", "scripts/fv2_measure.py",
        "scripts/fv2_probes_live.py", "scripts/fv2_answers.py", "scripts/fv2_confirm.py", "scripts/fv2_detect_report.py",
        "scripts/fv2_reresolve.py", "tests/test_forget_v2.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def body_sha(p: Path) -> str:
    text = p.read_text(encoding="utf-8")
    i = text.find("\n## Amendments")
    return hashlib.sha256((text if i < 0 else text[:i + 1]).encode("utf-8")).hexdigest()


def main() -> None:
    doc = ROOT / "docs" / "FV2.md"
    out = {"recorded_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "doc": "docs/FV2.md", "doc_body_sha256": body_sha(doc),
           "detector_sha256": sha(ROOT / "tam" / "forget" / "detect2.py"),
           "rule2": json.loads((ROOT / "runs" / "fv2" / "rule2.json").read_text()),
           "rule2_sha256": sha(ROOT / "runs" / "fv2" / "rule2.json"),
           "selection_rule_sha256": sha(ROOT / "runs" / "fv2" / "selection_rule.md"),
           "grid_spec_sha256": {n: sha(ROOT / "runs" / "fv2" / n) for n in ("grid_spec_stage1.json", "grid_spec_stage1b.json", "grid_spec_stage1c.json", "grid_spec_stage2.json")},
           "dev_grids": {n: sha(ROOT / "runs" / "fv2" / n) for n in ("dev_grid_stage1b.jsonl", "dev_grid_pm_stage1b.jsonl", "dev_grid_stage1c.jsonl", "dev_grid_pm_stage1c.jsonl", "dev_grid_stage2_on1b.jsonl", "dev_grid_pm_stage2_on1b.jsonl", "dev_grid_stage2c.jsonl", "dev_grid_pm_stage2c.jsonl") if (ROOT / "runs" / "fv2" / n).exists()},
           "code_sha256_12": {c: sha(ROOT / c)[:12] for c in CODE}}
    p = ROOT / "runs" / "fv2" / "prereg.json"
    if p.exists():
        raise SystemExit("runs/fv2/prereg.json exists; amendments go in docs/FV2.md (a new record would hide the first)")
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
