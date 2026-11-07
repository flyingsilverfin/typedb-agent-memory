#!/usr/bin/env python
"""FV2: gate recall on the development requests and pass rate on ordinary turns (no model).

    .venv/bin/python scripts/fv2_gate_eval.py [--show-misses] [--show-pass N]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.forget.detect import classify  # noqa: E402
from tam.forget.detect2 import gate  # noqa: E402

BEM = ROOT / "data" / "bemula" / "repo" / "data" / "full"
DEV_TIERS = ("long", "xlong")


def dev_requests():
    for line in open(BEM / "dialogues.jsonl"):
        d = json.loads(line)
        if d["difficulty"]["length_bucket"] not in DEV_TIERS:
            continue
        for r in d["forget_requests"]:
            turn = d["sessions"][r["position"]["session_index"]]["turns"][r["position"]["turn_index"]]
            yield r, "User: " + turn["text"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--show-pass", type=int, default=0)
    a = ap.parse_args()
    c = Counter()
    for r, text in dev_requests():
        g = gate(text)
        d1 = classify(text).request is not None
        c["n"] += 1
        c["gate"] += g.passed
        c["d1"] += d1
        c["either"] += g.passed or d1
        c["style_" + r["style"]] += 1
        c["style_%s_gate" % r["style"]] += g.passed
        c["type_" + r["forget_type"]] += 1
        c["type_%s_gate" % r["forget_type"]] += g.passed
        if not g.passed and a.show_misses:
            print("MISS", r["forget_type"], r["style"], text[:300])
    print({k: v for k, v in sorted(c.items())})
    n = Counter()
    shown = 0
    cue_hist = Counter()
    for line in open(ROOT / "var" / "fv2" / "work" / "ordinary.jsonl"):
        o = json.loads(line)
        g = gate("User: " + o["text"] if not o["text"].startswith(("User:", "Assistant:")) and ": " not in o["text"][:60] else o["text"])
        grp = "bemula" if o["src"].startswith("bemula") else "d1"
        n[grp] += 1
        if g.passed:
            n[grp + "_pass"] += 1
            cue_hist[",".join(g.cues)] += 1
            if shown < a.show_pass:
                shown += 1
                print("PASS", g.cues, o["src"], o["text"][:200].replace("\n", " "))
    print(dict(n))
    for grp in ("d1", "bemula"):
        print(grp, "pass rate %.3f%%" % (100 * n[grp + "_pass"] / max(1, n[grp])))
    print(cue_hist.most_common(12))


if __name__ == "__main__":
    main()
