#!/usr/bin/env python
"""FV2: build the ordinary-turn corpora for false-positive counting (no model).

    .venv/bin/python scripts/fv2_corpus.py        # -> var/fv2/work/ordinary.jsonl (git-ignored: dataset text)

ordinary = the 234,466 user messages D1's detector evaluation used (scripts/forget_detect_eval.py: the probe sets'
non-request user messages and the source datasets' user messages, minus the 2 genuine requests), plus Bemula's 36,765
non-request user turns (both versions of all 50 dialogues, the request turns excluded, filler turns of the control
version included). Each row: src, text, said_at (ms or null).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.forget_detect_eval import GENUINE_SOURCE_REQUESTS, PROBE_SETS, SOURCES, messages  # noqa: E402
from tam import config  # noqa: E402

OUT = ROOT / "var" / "fv2" / "work"


def iso_ms(s):
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return int((t - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)).total_seconds() * 1000)
    except Exception:
        return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n = {"d1": 0, "bemula": 0}
    with open(OUT / "ordinary.jsonl", "w") as f:
        for ds in PROBE_SETS:
            root = config.DATA_DIR / "probes" / ds
            req_ids = set()
            for line in open(root / "questions.jsonl"):
                p = json.loads(line)["_probe"]
                if p["kind"] != "control":
                    req_ids.update(p["request_ids"])
                    req_ids.update(p["restore_ids"])
            for mid, m in messages(root / "adds.jsonl"):
                if mid in req_ids or m["role"] != "user":
                    continue
                f.write(json.dumps({"src": ds, "text": m["content"], "t": m.get("timestamp")}) + "\n")
                n["d1"] += 1
        for ds in SOURCES:
            path = config.DATA_DIR / "prepared" / ds / "adds.jsonl"
            if not path.exists():
                continue
            for mid, m in messages(path):
                if m["role"] != "user" or m["content"].startswith(GENUINE_SOURCE_REQUESTS):
                    continue
                f.write(json.dumps({"src": ds, "text": m["content"], "t": m.get("timestamp")}) + "\n")
                n["d1"] += 1
        repo = config.DATA_DIR / "bemula" / "repo" / "data" / "full"
        for line in open(repo / "dialogues.jsonl"):
            d = json.loads(line)
            req = {(r["position"]["session_index"], r["position"]["turn_index"]) for r in d["forget_requests"]}
            for ver, sessions in (("forget", d["sessions"]), ("control", d["control_sessions"])):
                for si, s in enumerate(sessions):
                    for ti, t in enumerate(s["turns"]):
                        if t["speaker"] != "user" or (ver == "forget" and (si, ti) in req):
                            continue
                        f.write(json.dumps({"src": "bemula_" + d["difficulty"]["length_bucket"], "text": t["text"],
                                            "t": iso_ms(t["timestamp"]), "inst": d["instance_id"]}) + "\n")
                        n["bemula"] += 1
    print(n)


if __name__ == "__main__":
    main()
