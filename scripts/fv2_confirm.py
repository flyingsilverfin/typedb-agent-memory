#!/usr/bin/env python
"""FV2 detector v2, model step: confirm gate candidates with the chat model (cached), one set per call.

    flock var/mac_chat.lock .venv/bin/python scripts/fv2_confirm.py dev        # development sets (no test text)
    flock var/mac_chat.lock .venv/bin/python scripts/fv2_confirm.py test       # after pre-registration only

dev:  Bemula long + xlong requests (73; D1-detected ones included, so the model alone is also measured), and the gate's
      candidates among the ordinary turns (D1's 234,466 messages and Bemula's 36,765 non-request turns).
test: Bemula `lite` requests (62), PersonaMem-v2's located natural requests that D1's rules miss (if any), and the same
      ordinary-turn candidates (frozen gate and prompt: cache hits, so no new call).
Writes var/fv2/work/verdicts.jsonl (k, raw; dataset text never leaves var/) and metrics-only JSON to runs/fv2/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.forget.detect import classify  # noqa: E402
from tam.forget.detect2 import (CONFIRM_SYSTEM, ChatConfirmer, CacheConfirmer, GATE_VERSION, PROMPT_VERSION, classify2,  # noqa: E402
                                gate, parse_confirmation, confirm_messages)
from tam.tier1.backends import CachedChat, CallCache, OllamaNative  # noqa: E402

VAR = ROOT / "var" / "fv2"
WORK = VAR / "work"
RUNS = ROOT / "runs" / "fv2"
BEM = ROOT / "data" / "bemula" / "repo" / "data"
MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def parse_ts(s):
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return t.astimezone(dt.timezone.utc).replace(tzinfo=None)
    except Exception:
        return None


def bemula_requests(tiers):
    for line in open(BEM / "full" / "dialogues.jsonl"):
        d = json.loads(line)
        if d["difficulty"]["length_bucket"] not in tiers:
            continue
        for r in d["forget_requests"]:
            t = d["sessions"][r["position"]["session_index"]]["turns"][r["position"]["turn_index"]]
            yield {"id": r["request_id"], "type": r["forget_type"], "style": r["style"], "tier": d["difficulty"]["length_bucket"],
                   "content": "User: " + t["text"], "said_at": parse_ts(t["timestamp"]), "request": r}


def ordinary_candidates():
    """(src, content, said_at) for every ordinary turn that passes the gate and that D1's rules do not already fire on."""
    out = []
    n = Counter()
    for line in open(WORK / "ordinary.jsonl"):
        o = json.loads(line)
        content = o["text"] if not o["src"].startswith("bemula") else "User: " + o["text"]
        t = dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=o["t"]) if o.get("t") else None
        grp = "bemula" if o["src"].startswith("bemula") else "d1"
        n[grp] += 1
        if classify(content, t).request is not None:
            n[grp + "_d1_fires"] += 1
            continue
        if gate(content).passed:
            n[grp + "_gate"] += 1
            out.append((o["src"], content, t))
    return out, n


def run(chat, items, verdicts, label):
    conf = ChatConfirmer(chat)
    t0 = time.time()
    done = 0
    for src, content, t in items:
        k = CacheConfirmer.key(content)
        if k in verdicts:
            continue
        comp = chat.complete(confirm_messages(content), max_tokens=160, json_mode=True, think=False, temperature=0.0)
        verdicts[k] = comp.text
        done += 1
        if done % 50 == 0:
            log(label, done, "calls", round(time.time() - t0), "s")
    return done


def bm1_candidates(split="lite", tiers=("short",)):
    """(src, content, said_at) for every user turn of the BM1 instances that D1 does not fire on and the gate passes."""
    out = []
    for line in open(BEM / "full" / "dialogues.jsonl"):
        d = json.loads(line)
        if d["difficulty"]["length_bucket"] not in tiers:
            continue
        req = {(r["position"]["session_index"], r["position"]["turn_index"]) for r in d["forget_requests"]}
        for ver, sessions in (("forget", d["sessions"]), ("control", d["control_sessions"])):
            for si, sess in enumerate(sessions):
                for ti, t in enumerate(sess["turns"]):
                    if t["speaker"] != "user":
                        continue
                    content = "User: " + t["text"]
                    when = parse_ts(t["timestamp"])
                    if classify(content, when).request is None and gate(content).passed:
                        out.append(("bm1:%s:%s" % (d["instance_id"], ver), content, when))
    for line in open(BEM / "full" / "questions.jsonl"):
        q = json.loads(line)
        for t in q.get("context_turns", []):
            if t["speaker"] == "user":
                content = "User: " + t["text"]
                when = parse_ts(t["timestamp"])
                if classify(content, when).request is None and gate(content).passed:
                    out.append(("bm1:ctx:%s" % q["item_id"], content, when))
    return out


def pm_candidates():
    """PersonaMem-v2's located natural requests that D1's rules miss but the gate passes (test set; expected: few)."""
    from scripts.forget_detect_eval import messages
    root = ROOT / "data" / "probes" / "personamem_v2"
    msgs = dict(messages(root / "adds.jsonl"))
    out = []
    for line in open(root / "questions.jsonl"):
        q = json.loads(line)
        if q["_probe"].get("subkind") != "ask_to_forget":
            continue
        for rid in (q["_probe"].get("forget_request") or [])[:1]:
            text = msgs[rid]["content"]
            if classify(text, None).request is None and gate(text).passed:
                out.append(("pm:" + rid, text, None))
    return out


def detector_hash() -> str:
    import hashlib
    return hashlib.sha256((ROOT / "tam" / "forget" / "detect2.py").read_bytes()).hexdigest()


def write_verdicts(verdicts, vpath):
    with open(vpath, "w", encoding="utf-8") as f:
        for k, raw in verdicts.items():
            f.write(json.dumps({"k": k, "raw": raw}, ensure_ascii=False) + "\n")


def phase_confirm(chat, name, items, verdicts, vpath):
    n = run(chat, items, verdicts, name)
    write_verdicts(verdicts, vpath)
    log(name, "done;", n, "new calls;", len(items), "items")
    return n


def main() -> None:
    """dev = the bundle that holds the lock once (docs/FV2.md, "Mac scheduling"): the development confirmation, then, only
    when their prerequisites exist, the test confirmation (pre-registered, detector hash unchanged), the BM1 turns, the
    answer-level reader and judge on the v2 arm. devonly = the development confirmation alone; test = test confirmation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "devonly", "test"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    backend = OllamaNative(MODEL, timeout=900, attempts=4)
    chat = CachedChat(backend, CallCache(VAR / "llm_calls.sqlite"))
    vpath = WORK / "verdicts.jsonl"
    verdicts: dict[str, str] = {}
    if vpath.exists():
        for line in open(vpath):
            d = json.loads(line)
            verdicts[d["k"]] = d["raw"]
    ordc, cnt = ordinary_candidates()
    log("ordinary candidates", len(ordc), dict(cnt))
    t0 = time.time()
    calls = 0
    if a.mode in ("dev", "devonly"):
        dev = [(r["id"], r["content"], r["said_at"]) for r in bemula_requests(("long", "xlong"))]
        if a.limit:
            dev, ordc = dev[:a.limit], ordc[:a.limit]
        calls += phase_confirm(chat, "bemula_dev", dev, verdicts, vpath)
        calls += phase_confirm(chat, "ordinary", ordc, verdicts, vpath)
        (RUNS / "confirm_dev_run.json").write_text(json.dumps(
            {"gate": GATE_VERSION, "prompt": PROMPT_VERSION, "model": MODEL, "new_calls": calls,
             "ordinary_counts": dict(cnt), "seconds": round(time.time() - t0)}, indent=1) + "\n")
    ready = (RUNS / "prereg.json").exists()
    frozen = None
    if ready:
        frozen = json.loads((RUNS / "prereg.json").read_text()).get("detector_sha256")
    if a.mode in ("dev", "test"):
        if frozen is None or frozen != detector_hash():
            log("test phases skipped: no pre-registration or the detector changed after it (%s vs %s)" % (frozen, detector_hash()))
        else:
            test = [(r["id"], r["content"], r["said_at"]) for r in bemula_requests(("short", "medium"))]
            calls += phase_confirm(chat, "bemula_lite", test, verdicts, vpath)
            calls += phase_confirm(chat, "pm_natural", pm_candidates(), verdicts, vpath)
            calls += phase_confirm(chat, "bm1_turns", bm1_candidates(), verdicts, vpath)
            (RUNS / "confirm_test_run.json").write_text(json.dumps(
                {"gate": GATE_VERSION, "prompt": PROMPT_VERSION, "model": MODEL, "detector_sha256": frozen,
                 "lite_requests": len(test)}, indent=1) + "\n")
    if a.mode == "dev" and frozen is not None and frozen == detector_hash():
        import os
        import subprocess
        env = dict(os.environ, TAM_VAR_DIR=str(VAR), PYTHONHASHSEED="0")
        needed = [VAR / "search" / "v2_probes_v2.jsonl", VAR / "search" / "v2_pm_v2.jsonl"]
        if all(p.exists() for p in needed) and (RUNS / "answers_plan.json").exists():
            plan = json.loads((RUNS / "answers_plan.json").read_text())
            lean_ok = (VAR / "search" / "v2lean_pm_v2lean.jsonl").exists()
            cmds = [["read", "--fp", str(plan["fp"]), "--ct", str(plan["ct"]), "--pn", str(plan["pn"]), "--pf", str(plan["pf"])]]
            if lean_ok and plan.get("lean_pn"):     # the declared second arm: PersonaMem not-forget answers only
                cmds.append(["read", "--arm", "v2lean", "--fp", "0", "--ct", "0", "--pn", str(plan["lean_pn"]), "--pf", "0"])
            cmds.append(["judge"])
            for cmd in cmds:
                log("answer-level:", cmd[0])
                r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fv2_answers.py")] + cmd, env=env, cwd=str(ROOT))
                log("answer-level", cmd[0], "exit", r.returncode)
        else:
            log("answer-level phases skipped: v2 Search captures or runs/fv2/answers_plan.json missing")
    log("job done; new calls", calls, "cache stats", chat.stats)


if __name__ == "__main__":
    main()
