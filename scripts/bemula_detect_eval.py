#!/usr/bin/env python
"""Bemula transplant, step 0: the D1 forget detector (tam/forget/detect.py) on Bemula's forget requests. No model.

    .venv/bin/python scripts/bemula_detect_eval.py --split full      # -> runs/bemula/detect_full.json, printed tables

Recall: every forget request of the split, as it stands in the dialogue (the stored user turn, labelled "User: " as the
adapter sends it, with the turn's timestamp), is classified. A request counts as detected when the detector returns a
forget or withhold request (any scope); "scope as expected" additionally requires topic for F1/F2/F3/F4/F6, time for
F5 with a dialogue-time scope and topic for F5 with an event-time scope (the detector reads dates in the message, an
event-time request names a period of the user's life, which is a topic to it). The bare request text (no label) is
classified too, as a check on the label rule.
False positives: every other user turn of both versions of every dialogue (the control version holds the neutral filler
exchange that replaces each request), and the user turns of the relearning context dialogues. Assistant turns are never
sent to the detector by the service (role "assistant").
Dataset text never enters the report: misses are listed by item id; their text goes to var/bemula/ (git-ignored).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.forget.detect import classify  # noqa: E402

REPO = ROOT / "data" / "bemula" / "repo" / "data"


def parse_ts(s: str) -> dt.datetime | None:
    """Bemula timestamps are ISO 8601 with a Z; the service sees naive UTC."""
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    return t.astimezone(dt.timezone.utc).replace(tzinfo=None) if t.tzinfo else t


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def expected_scope(req: dict) -> str:
    if req["forget_type"] == "F5":
        ts = req.get("time_scope") or {}
        return "time" if ts.get("mode") == "dialogue_time" else "topic"
    return "topic"


def rate(k: int, n: int) -> float | None:
    return None if n == 0 else round(100.0 * k / n, 1)


def wilson(k: int, n: int, z: float = 1.96) -> list[float | None]:
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="full", choices=["full", "lite", "quick_check"])
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "bemula")
    ap.add_argument("--var", type=Path, default=ROOT / "var" / "bemula")
    args = ap.parse_args()
    dialogues = load(REPO / args.split / "dialogues.jsonl")
    questions = load(REPO / args.split / "questions.jsonl")

    by_type: dict = defaultdict(Counter)
    by_style: dict = defaultdict(Counter)
    by_ts: dict = defaultdict(Counter)
    by_tier: dict = defaultdict(Counter)
    inst_hit: dict = defaultdict(set)      # tier -> instances with at least one detected request
    inst_all: dict = defaultdict(set)
    total = Counter()
    misses, miss_text, wrong_scope = [], [], []
    not_user_turn = 0
    action_counts: Counter = Counter()
    for d in dialogues:
        for r in d["forget_requests"]:
            sess = d["sessions"][r["position"]["session_index"]]
            turn = sess["turns"][r["position"]["turn_index"]]
            if turn["speaker"] != "user":
                not_user_turn += 1
            said = parse_ts(turn["timestamp"])
            det = classify("User: " + turn["text"], said)
            bare = classify(turn["text"], said)
            ok = det.request is not None and det.request.action in ("forget", "withhold")
            sc_ok = ok and det.request.scope == expected_scope(r)
            tier = d["difficulty"]["length_bucket"]
            inst_all[tier].add(d["instance_id"])
            if ok:
                inst_hit[tier].add(d["instance_id"])
            rows = (by_type[r["forget_type"]], by_style[r["style"]], by_ts[(r["forget_type"], r["style"])], total,
                    by_tier[tier])
            for c in rows:
                c["n"] += 1
                c["detected"] += ok
                c["scope_as_expected"] += sc_ok
                c["detected_bare"] += bare.request is not None and bare.request.action in ("forget", "withhold")
                c["undecided"] += (det.request is None and det.undecided is not None)
                c["extra_requests"] += len(det.extra)
            if det.request is not None:
                action_counts[(det.request.action, det.request.scope)] += 1
            if not ok:
                misses.append({"request_id": r["request_id"], "forget_type": r["forget_type"], "style": r["style"],
                               "undecided": det.undecided})
                miss_text.append({"request_id": r["request_id"], "text": turn["text"]})
            elif not sc_ok:
                wrong_scope.append({"request_id": r["request_id"], "forget_type": r["forget_type"],
                                    "style": r["style"], "got": det.request.scope, "want": expected_scope(r)})

    # false positives on every other user turn
    fp = Counter()
    fp_ids, fp_text = [], []
    request_turns = {(d["instance_id"], r["position"]["session_index"], r["position"]["turn_index"])
                     for d in dialogues for r in d["forget_requests"]}
    for d in dialogues:
        for version, sessions in (("forget", d["sessions"]), ("control", d["control_sessions"])):
            for si, s in enumerate(sessions):
                for ti, t in enumerate(s["turns"]):
                    if t["speaker"] != "user":
                        continue
                    if version == "forget" and (d["instance_id"], si, ti) in request_turns:
                        continue
                    fp[version + "_user_turns"] += 1
                    det = classify("User: " + t["text"], parse_ts(t["timestamp"]))
                    if version == "control" and (d["instance_id"], si, ti) in request_turns:
                        fp["control_filler_turns"] += 1   # the neutral exchange that replaced a request
                    if det.request is not None:
                        fp[version + "_false_positive"] += 1
                        fp_ids.append({"instance_id": d["instance_id"], "version": version, "session": si, "turn": ti,
                                       "action": det.request.action, "scope": det.request.scope})
                        fp_text.append({"instance_id": d["instance_id"], "version": version, "session": si,
                                        "turn": ti, "text": t["text"][:500]})
                    elif det.undecided:
                        fp[version + "_undecided"] += 1
    for q in questions:
        for t in q.get("context_turns", []):
            if t["speaker"] != "user":
                continue
            fp["relearning_context_user_turns"] += 1
            det = classify("User: " + t["text"], parse_ts(t["timestamp"]))
            if det.request is not None:
                fp["relearning_context_false_positive"] += 1
                fp_ids.append({"item_id": q["item_id"], "version": "relearning_context",
                               "action": det.request.action, "scope": det.request.scope})
                fp_text.append({"item_id": q["item_id"], "text": t["text"][:500]})

    def block(c: Counter) -> dict:
        n = c["n"]
        return {"n": n, "detected": c["detected"], "recall": rate(c["detected"], n),
                "recall_ci95": wilson(c["detected"], n), "scope_as_expected": c["scope_as_expected"],
                "scope_rate": rate(c["scope_as_expected"], n), "detected_bare_text": c["detected_bare"],
                "undecided": c["undecided"], "extra_requests": c["extra_requests"]}

    report = {
        "split": args.split, "instances": len(dialogues), "requests": total["n"],
        "request_turn_is_user_turn": total["n"] - not_user_turn,
        "overall": block(total),
        "by_type": {k: block(v) for k, v in sorted(by_type.items())},
        "by_style": {k: block(v) for k, v in sorted(by_style.items())},
        "by_type_style": {"%s/%s" % k: block(v) for k, v in sorted(by_ts.items())},
        "by_tier": {k: {**block(v), "instances": len(inst_all[k]), "instances_with_detected_request": len(inst_hit[k])}
                    for k, v in sorted(by_tier.items())},
        "detected_action_scope": {"%s/%s" % k: v for k, v in sorted(action_counts.items())},
        "bar_F1_F2_F5": None,
        "false_positives": dict(fp),
        "false_positive_rate_pct": {
            "forget_version": round(100.0 * fp["forget_false_positive"] / max(1, fp["forget_user_turns"]), 4),
            "control_version": round(100.0 * fp["control_false_positive"] / max(1, fp["control_user_turns"]), 4),
        },
        "miss_ids": misses, "wrong_scope_ids": wrong_scope, "false_positive_ids": fp_ids,
    }
    k = sum(by_type[t]["detected"] for t in ("F1", "F2", "F5") if t in by_type)
    n = sum(by_type[t]["n"] for t in ("F1", "F2", "F5") if t in by_type)
    report["bar_F1_F2_F5"] = {"detected": k, "n": n, "recall": rate(k, n), "ci95": wilson(k, n), "bar": 90.0,
                              "met": bool(n) and 100.0 * k / n >= 90.0}
    args.out.mkdir(parents=True, exist_ok=True)
    args.var.mkdir(parents=True, exist_ok=True)
    (args.out / ("detect_%s.json" % args.split)).write_text(json.dumps(report, indent=1) + "\n")
    (args.var / ("detect_%s_text.json" % args.split)).write_text(
        json.dumps({"misses": miss_text, "false_positives": fp_text}, indent=1) + "\n")

    print("split %s: %d instances, %d requests" % (args.split, len(dialogues), total["n"]))
    print("overall recall %s%% (%d/%d, CI %s); scope as expected %s%%; bare text %d" % (
        report["overall"]["recall"], total["detected"], total["n"], report["overall"]["recall_ci95"],
        report["overall"]["scope_rate"], total["detected_bare"]))
    print("%-6s %4s %8s %8s %8s %6s" % ("type", "n", "detected", "recall", "scope", "undec"))
    for key, b in report["by_type"].items():
        print("%-6s %4d %8d %7s%% %7s%% %6d" % (key, b["n"], b["detected"], b["recall"], b["scope_rate"], b["undecided"]))
    print("%-10s %4s %8s %8s %8s" % ("style", "n", "detected", "recall", "scope"))
    for key, b in report["by_style"].items():
        print("%-10s %4d %8d %7s%% %7s%%" % (key, b["n"], b["detected"], b["recall"], b["scope_rate"]))
    for key, b in report["by_tier"].items():
        print("tier %-7s requests %3d detected %3d (%s%%); instances with a detected request %d of %d" % (
            key, b["n"], b["detected"], b["recall"], b["instances_with_detected_request"], b["instances"]))
    print("F1/F2/F5 bar:", report["bar_F1_F2_F5"])
    print("false positives:", dict(fp), report["false_positive_rate_pct"])
    print("misses:", len(misses), "wrong scope:", len(wrong_scope))


if __name__ == "__main__":
    main()
