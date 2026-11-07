#!/usr/bin/env python
"""FV2 detector v2: recall by type and style, and false positives on ordinary turns (metrics only; no dataset text).

    .venv/bin/python scripts/fv2_detect_report.py dev     # Bemula long + xlong, ordinary turns (development)
    .venv/bin/python scripts/fv2_detect_report.py test    # Bemula lite, PersonaMem-v2 natural requests (after pre-registration)

Needs the verdict file written by scripts/fv2_confirm.py (var/fv2/work/verdicts.jsonl): D1's rules fire first without a
model; gate candidates that D1 does not fire on are confirmed by the model's verdict (a candidate with no verdict counts
as not confirmed and is reported). Rows: D1 alone (recorded in docs/BEMULA.md), gate alone, model alone (every request
through the model, whether or not D1 fires), and v2 = D1 or (gate and model). `scope` = the detected request resolves to
the scope Bemula's labels expect (topic; time for a dialogue-time F5; event-time F5 is a period of the user's life).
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

from scripts import fv2_confirm as C  # noqa: E402
from scripts.bemula_detect_eval import wilson  # noqa: E402
from tam.forget import detect2 as D2  # noqa: E402
from tam.forget.detect import classify  # noqa: E402
from tam import config  # noqa: E402

RUNS = ROOT / "runs" / "fv2"
WORK = ROOT / "var" / "fv2" / "work"


def rate(k, n):
    return None if not n else round(100.0 * k / n, 1)


def block(c: Counter) -> dict:
    n = c["n"]
    return {"n": n, "d1": c["d1"], "d1_recall": rate(c["d1"], n), "gate": c["gate"], "gate_recall": rate(c["gate"], n),
            "model_alone": c["model"], "model_recall": rate(c["model"], n), "v2": c["v2"], "v2_recall": rate(c["v2"], n),
            "v2_ci95": wilson(c["v2"], n), "v2_scope_ok": c["v2_scope"], "unconfirmed_candidates": c["no_verdict"]}


def pm_natural(ver) -> dict:
    """PersonaMem-v2's natural ask_to_forget requests: the 1,048 questions, their located request messages. Never used to
    develop the gate or the prompt. D1's rules, the gate, and v2 (D1 or gate and model) per located request."""
    from scripts.forget_detect_eval import messages
    root = config.DATA_DIR / "probes" / "personamem_v2"
    msgs = dict(messages(root / "adds.jsonl"))
    qs = [json.loads(l) for l in open(root / "questions.jsonl")]
    qs = [q for q in qs if q["_probe"].get("subkind") == "ask_to_forget"]
    c = Counter()
    for q in qs:
        c["questions"] += 1
        reqs = q["_probe"].get("forget_request") or []
        if not reqs:
            c["request_not_located"] += 1
            continue
        c["located"] += 1
        text = msgs[reqs[0]]["content"]
        t = None
        d1 = classify(text, t).request is not None
        gt = D2.gate(text).passed
        raw = ver.verdicts.get(D2.CacheConfirmer.key(text))
        mdl = None if raw is None else D2.parse_confirmation(raw, text, t)
        ok = mdl is not None and mdl.request is not None and mdl.request.action in ("forget", "withhold")
        c["d1"] += d1
        c["gate"] += gt
        c["v2"] += d1 or (gt and ok)
        c["gate_not_d1"] += gt and not d1
        c["no_verdict"] += gt and not d1 and raw is None
    return dict(c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "test"])
    a = ap.parse_args()
    ver = CacheConf = D2.CacheConfirmer.load(WORK / "verdicts.jsonl")
    tiers = ("long", "xlong") if a.mode == "dev" else ("short", "medium")
    by_type, by_style, by_ts, total = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), Counter()
    misses = []
    for r in C.bemula_requests(tiers):
        text, said = r["content"], r["said_at"]
        d1 = classify(text, said).request is not None
        gate = D2.gate(text).passed
        raw = ver.verdicts.get(D2.CacheConfirmer.key(text))
        mdl = None if raw is None else D2.parse_confirmation(raw, text, said)
        model_ok = mdl is not None and mdl.request is not None and mdl.request.action in ("forget", "withhold")
        v2req = None
        if d1:
            v2req = classify(text, said).request
        elif gate and model_ok:
            v2req = mdl.request
        v2 = v2req is not None and v2req.action in ("forget", "withhold")
        want = ("time" if (r["request"].get("time_scope") or {}).get("mode") == "dialogue_time" else "topic") \
            if r["type"] == "F5" else "topic"
        # v2 resolves an event-time period by the dates statements state (scope "time", rule v2:model-event-time): right too
        ok_scope = lambda q: q.scope == want or (r["type"] == "F5" and want == "topic" and q.scope == "time"  # noqa: E731
                                                  and q.rule.endswith("event-time"))
        for cc in (by_type[r["type"]], by_style[r["style"]], by_ts[(r["type"], r["style"])], total,
                   {"F1": by_type["F125"], "F2": by_type["F125"], "F5": by_type["F125"]}.get(r["type"], Counter())):
            cc["n"] += 1
            cc["d1"] += d1
            cc["gate"] += gate
            cc["model"] += model_ok
            cc["v2"] += v2
            cc["v2_scope"] += bool(v2 and ok_scope(v2req))
            cc["no_verdict"] += bool(gate and not d1 and raw is None)
        if not v2:
            misses.append({"request_id": r["id"], "type": r["type"], "style": r["style"], "gate": gate,
                           "verdict": None if raw is None else ("request" if model_ok else "none")})
    out = {"mode": a.mode, "tiers": tiers, "gate": D2.GATE_VERSION, "prompt": D2.PROMPT_VERSION,
           "overall": block(total), "F1_F2_F5": block(by_type["F125"]),
           "by_type": {k: block(v) for k, v in sorted(by_type.items()) if k != "F125"},
           "by_style": {k: block(v) for k, v in sorted(by_style.items())},
           "by_type_style": {"%s/%s" % k: block(v) for k, v in sorted(by_ts.items())}, "misses": misses}
    # ordinary turns: gate pass rate, D1 fires, model confirms
    ordc, cnt = C.ordinary_candidates()
    fp = Counter()
    fp_ids = []
    for src, content, t in ordc:
        grp = "bemula" if src.startswith("bemula") else "d1_corpus"
        raw = ver.verdicts.get(D2.CacheConfirmer.key(content))
        fp[grp + "_gate"] += 1
        if raw is None:
            fp[grp + "_no_verdict"] += 1
            continue
        c = D2.parse_confirmation(raw, content, t)
        if c.request is not None and c.request.action in ("forget", "withhold"):
            fp[grp + "_confirmed"] += 1
            fp_ids.append({"src": src, "action": c.request.action, "scope": c.request.scope})
    for k, v in cnt.items():
        fp[k] = v
    totals = {"bemula": cnt["bemula"], "d1_corpus": cnt["d1"]}
    d1fires = {"bemula": cnt["bemula_d1_fires"], "d1_corpus": cnt["d1_d1_fires"]}
    out["ordinary_turns"] = {
        "turns": totals, "d1_fires": d1fires, "gate_candidates_not_d1": {g: fp[g + "_gate"] for g in totals},
        "model_confirmed": {g: fp[g + "_confirmed"] for g in totals}, "no_verdict": {g: fp[g + "_no_verdict"] for g in totals},
        "false_positives_v2": {g: d1fires[g] + fp[g + "_confirmed"] for g in totals},
        "per_10000_turns_v2": {g: round(10000.0 * (d1fires[g] + fp[g + "_confirmed"]) / max(1, totals[g]), 2) for g in totals},
        "per_10000_all_ordinary_v2": round(10000.0 * (sum(d1fires.values()) + sum(fp[g + "_confirmed"] for g in totals))
                                          / max(1, sum(totals.values())), 2),
        "confirmed_by_action_scope": dict(Counter("%s/%s" % (x["action"], x["scope"]) for x in fp_ids))}
    if a.mode == "test":
        out["personamem_natural"] = pm_natural(ver)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / ("detect_%s.json" % a.mode)).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("overall", "F1_F2_F5", "ordinary_turns")}, indent=1))


if __name__ == "__main__":
    main()
