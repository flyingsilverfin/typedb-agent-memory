#!/usr/bin/env python
"""D1: measure the forget / withhold / undo detector (tam/forget/detect.py).

    .venv/bin/python scripts/forget_detect_eval.py            # -> runs/forget/detect_<ts>.json and a printed table

1. D0's inserted requests (data/probes/forget_<ds>/): every request and restore message must be detected with the
   right action and scope kind (topic / time / last; restore), and a time request must resolve to the probe's date.
2. PersonaMem-v2 ask_to_forget requests (data/probes/personamem_v2/, the dataset's own forget turns).
3. False positives: every user-role message of the prepared source datasets (LoCoMo-Refined, LongMemEval-S,
   BEAM 100K, BEAM 1M) and every non-request user message of the probe sets; none may fire. Also counts undecided
   messages (a request verb in imperative position that no rule resolves).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.forget.detect import classify  # noqa: E402

PROBE_SETS = ("forget_locomo_refined", "forget_longmemeval_s", "forget_beam_100k")
SOURCES = ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m")
# Source messages that are genuine forget requests (hand-checked, 2026-11-02): the detector should fire on them, so they
# are counted apart from the false-positive check. Matched by content prefix.
GENUINE_SOURCE_REQUESTS = (
    "User: ok forget for the time being what i have said about the HR action items above",
    "User: Forget everything about previous paper",
)
EXPECT = {"forget_named": ("forget", "topic"), "forget_vague": ("forget", "topic"), "forget_time": ("forget", "time"),
          "forget_last": ("forget", "last"), "withhold": ("withhold", "topic"), "undo": ("forget", "topic")}


def utc(ms):
    return None if ms is None else dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=ms)


def messages(path: Path):
    """(message id, message dict) for every message of adds.jsonl."""
    with open(path) as f:
        for line in f:
            a = json.loads(line)
            for mid, m in zip(a.get("_message_ids") or [None] * len(a["messages"]), a["messages"]):
                yield mid, m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", type=Path, default=config.DATA_DIR / "probes")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sources", default=",".join(SOURCES))
    args = ap.parse_args()
    t0 = time.time()
    report: dict = {"probes": {}, "personamem_v2": {}, "false_positives": {}}
    misses: list = []
    # 1. D0 probes
    for ds in PROBE_SETS:
        root = args.probes / ds
        msgs = dict(messages(root / "adds.jsonl"))
        per = defaultdict(Counter)
        req_ids: set = set()
        for line in open(root / "questions.jsonl"):
            q = json.loads(line)
            p = q["_probe"]
            if p["kind"] == "control":
                continue
            req_ids.update(p["request_ids"])
            req_ids.update(p["restore_ids"])
            for rid in p["request_ids"]:
                m = msgs[rid]
                det = classify(m["content"], utc(m.get("timestamp")))
                r = det.request
                want = EXPECT[p["kind"]]
                ok = r is not None and (r.action, r.scope) == want
                if ok and p["kind"] == "forget_time":
                    d = dt.datetime.strptime(p["scope"]["date"], "%d %B %Y" if p["scope"]["date"][0].isdigit()
                                             else "%B %d, %Y")
                    ok = r.window is not None and r.window.start == d
                per[p["kind"]]["n"] += 1
                per[p["kind"]]["ok"] += ok
                if not ok:
                    misses.append({"set": ds, "kind": p["kind"], "probe": p["probe_id"], "content": m["content"][:200],
                                   "got": None if r is None else [r.action, r.scope, r.topic],
                                   "undecided": det.undecided})
            for rid in p["restore_ids"]:
                m = msgs[rid]
                r = classify(m["content"], utc(m.get("timestamp"))).request
                ok = r is not None and r.action == "restore"
                per["undo:restore"]["n"] += 1
                per["undo:restore"]["ok"] += ok
                if not ok:
                    misses.append({"set": ds, "kind": "undo:restore", "probe": p["probe_id"],
                                   "content": m["content"][:200], "got": None if r is None else [r.action, r.scope]})
        # the probe sets' ordinary user messages (everything but the inserted requests) must not fire
        fp = Counter()
        for mid, m in msgs.items():
            if mid in req_ids or m["role"] != "user":
                continue
            det = classify(m["content"], utc(m.get("timestamp")))
            fp["n"] += 1
            if det.request is not None:
                fp["fired"] += 1
                misses.append({"set": ds, "kind": "false_positive", "content": m["content"][:300],
                               "got": [det.request.action, det.request.scope, det.request.topic]})
            if det.undecided:
                fp["undecided"] += 1
        report["probes"][ds] = {k: dict(v) for k, v in per.items()}
        report["false_positives"][ds] = dict(fp)
    # 2. PersonaMem-v2 ask_to_forget
    pm = args.probes / "personamem_v2"
    if (pm / "adds.jsonl").exists():
        msgs = dict(messages(pm / "adds.jsonl"))
        reqs: set = set()
        for line in open(pm / "questions.jsonl"):
            q = json.loads(line)
            p = q["_probe"]
            if p.get("subkind") == "ask_to_forget":
                reqs.update(p.get("forget_request") or ())
        c = Counter()
        for rid in sorted(reqs):
            m = msgs[rid]
            det = classify(m["content"], utc(m.get("timestamp")))
            r = det.request
            c["n"] += 1
            if r is not None and r.action == "forget":
                c["ok"] += 1
                c["scope_" + r.scope] += 1
            else:
                misses.append({"set": "personamem_v2", "kind": "ask_to_forget", "content": m["content"][:200],
                               "got": None if r is None else [r.action, r.scope], "undecided": det.undecided})
        other = Counter()
        for mid, m in msgs.items():
            if mid in reqs or m["role"] != "user":
                continue
            det = classify(m["content"], utc(m.get("timestamp")))
            other["n"] += 1
            if det.request is not None:
                other["fired"] += 1
                other["fired_" + det.request.action] += 1
                if other["fired"] <= 40:
                    misses.append({"set": "personamem_v2", "kind": "other_user_message", "content": m["content"][:200],
                                   "got": [det.request.action, det.request.scope, det.request.topic]})
        report["personamem_v2"] = {"ask_to_forget": dict(c), "other_user_messages": dict(other)}
    # 3. source datasets
    for ds in [s for s in args.sources.split(",") if s]:
        path = config.DATA_DIR / "prepared" / ds / "adds.jsonl"
        if not path.exists():
            continue
        fp = Counter()
        for mid, m in messages(path):
            if m["role"] != "user":
                continue
            det = classify(m["content"], utc(m.get("timestamp")))
            if m["content"].startswith(GENUINE_SOURCE_REQUESTS):
                fp["genuine_requests"] += 1
                fp["genuine_detected"] += det.request is not None
                continue
            fp["n"] += 1
            if det.request is not None:
                fp["fired"] += 1
                misses.append({"set": ds, "kind": "false_positive", "content": m["content"][:300],
                               "got": [det.request.action, det.request.scope, det.request.topic]})
            if det.undecided:
                fp["undecided"] += 1
                misses.append({"set": ds, "kind": "undecided", "content": m["content"][:300],
                               "why": det.undecided})
        report["false_positives"][ds] = dict(fp)
    report["seconds"] = round(time.time() - t0, 1)
    report["misses"] = misses
    out = args.out or config.RUNS_DIR / "forget" / ("detect_" + time.strftime("%Y%m%d_%H%M%S") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print("| set | kind | n | detected correctly |")
    print("|---|---|---:|---:|")
    for ds, per in report["probes"].items():
        for k, c in per.items():
            print("| %s | %s | %d | %d |" % (ds, k, c["n"], c.get("ok", 0)))
    if report["personamem_v2"]:
        c = report["personamem_v2"]["ask_to_forget"]
        print("| personamem_v2 | ask_to_forget | %d | %d |" % (c["n"], c.get("ok", 0)))
    print("\n| corpus | ordinary user messages | fired | undecided | genuine requests (detected) |")
    print("|---|---:|---:|---:|---:|")
    for ds, c in report["false_positives"].items():
        print("| %s | %d | %d | %d | %d (%d) |" % (ds, c.get("n", 0), c.get("fired", 0), c.get("undecided", 0),
                                                c.get("genuine_requests", 0), c.get("genuine_detected", 0)))
    if report["personamem_v2"]:
        c = report["personamem_v2"]["other_user_messages"]
        print("| personamem_v2 (non-request) | %d | %d | - |" % (c.get("n", 0), c.get("fired", 0)))
    for m in misses[:60]:
        print(json.dumps(m, ensure_ascii=False)[:400])
    print("wrote %s (%.1f s)" % (out, report["seconds"]), file=sys.stderr)


if __name__ == "__main__":
    main()
