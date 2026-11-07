#!/usr/bin/env python
"""FV2 BM1: the Bemula `short` tier, forget off against v2 (docs/FV2.md; bars and plan in docs/BEMULA.md).

    flock var/mac_chat.lock .venv/bin/python scripts/fv2_bm1.py [--tiers short] [--suites stage1] [--run bm1]

One job, one lock hold, phases as in docs/BEMULA.md section 5 (reader phases first, judge phases after, because the Mac cannot
keep the 30B reader and the 14B judge resident together):
  1. two services on ports 8305 (off: TAM_FORGET=off) and 8306 (v2: TAM_FORGET_V2=on, the pre-registered Rule2, the verdict
     file from scripts/fv2_confirm.py for the BM1 turns), each on its own TypeDB database (bm1_off, bm1_v2);
  2. `bemula_run.py answer` for arm off, then arm on (= v2); resumable;
  3. services stopped; judge validation on the authors' 100 human labels; `judge` for both arms; `compare` with the detector
     recall of runs/fv2/detect_test.json (F1/F2/F5 on `lite`) and the judge validation.
Everything is cached (var/fv2/llm_calls.sqlite). Summaries (numbers and ids only) go to runs/bemula/<run>/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
VAR = ROOT / "var" / "fv2"
PY = sys.executable


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def start(db: str, port: int, env: dict) -> subprocess.Popen:
    (VAR / "logs").mkdir(parents=True, exist_ok=True)
    f = open(VAR / "logs" / ("service_%s.log" % db), "a")
    p = subprocess.Popen([PY, str(ROOT / "scripts" / "run_service.py"), "--port", str(port), "--admin", "--db", db,
                          "--embedder", "ollama", "--answer-budget", "8192"], stdout=f, stderr=subprocess.STDOUT,
                         cwd=str(ROOT), env=dict(os.environ, **env))
    url = "http://127.0.0.1:%d" % port
    deadline = time.time() + 900
    while time.time() < deadline:
        if p.poll() is not None:
            raise RuntimeError("service %s exited (see %s)" % (db, f.name))
        try:
            if httpx.get(url + "/health", timeout=2).status_code == 200:
                return p
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("service %s did not become healthy" % db)


def stop(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()


def run(args: list[str], env: dict | None = None) -> None:
    log("run:", " ".join(args[:6]))
    r = subprocess.run([PY, str(ROOT / "scripts" / "bemula_run.py")] + args, cwd=str(ROOT), env=dict(os.environ, **(env or {})))
    if r.returncode != 0:
        raise SystemExit("bemula_run.py %s failed (%d)" % (args[0], r.returncode))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="bm1")
    ap.add_argument("--split", default="lite")
    ap.add_argument("--tiers", default="short")
    ap.add_argument("--suites", default="stage1")
    ap.add_argument("--rule", default=str(ROOT / "runs" / "fv2" / "rule2.json"))
    ap.add_argument("--verdicts", default=str(VAR / "work" / "verdicts.jsonl"))
    ap.add_argument("--skip-answer", action="store_true")
    a = ap.parse_args()
    base = {"TAM_VAR_DIR": str(VAR), "TAM_TYPEDB_GRPC": "127.0.0.1:58629", "TAM_TYPEDB_HTTP": "http://127.0.0.1:59629",
            "TAM_USERTURN": "off", "PYTHONHASHSEED": "0"}
    sel = ["--split", a.split, "--tiers", a.tiers, "--suites", a.suites]
    if not a.skip_answer:
        # run bm1: off against v2 (the bars); run bm1d1: off (shared) against D1 as shipped, to separate what the detector
        # and what the statement-level path each add
        arms = [(a.run, "off", "bm1_off", 8305, dict(base, TAM_FORGET="off")),
                (a.run, "on", "bm1_v2", 8306, dict(base, TAM_FORGET="on", TAM_FORGET_V2="on", TAM_FORGET_V2_RULE=a.rule,
                                                   TAM_FORGET_CONFIRM=a.verdicts)),
                (a.run + "d1", "on", "bm1_d1", 8305, dict(base, TAM_FORGET="on", TAM_FORGET_V2="off"))]
        for run_name, arm, db, port, env in arms:
            svc = start(db, port, env)
            try:
                run(["answer", "--run", run_name, "--arm", arm, "--url", "http://127.0.0.1:%d" % port, "--reader", "ollama",
                     "--top-k", "30", "--budget", "8192", "--nonce", "bm1"] + sel, env=base)
            finally:
                stop(svc)
    run(["validate-judge", "--judge", "ollama"], env=base)
    for run_name, arm in ((a.run, "off"), (a.run, "on"), (a.run + "d1", "on")):
        run(["judge", "--run", run_name, "--arm", arm, "--judge", "ollama", "--split", a.split], env=base)
    d1_off = VAR / "bemula_runs" / (a.run + "d1") / "off"
    if not d1_off.exists():
        d1_off.parent.mkdir(parents=True, exist_ok=True)
        d1_off.symlink_to(VAR / "bemula_runs" / a.run / "off")
    det = ROOT / "runs" / "fv2" / "detect_test_for_compare.json"
    d = json.loads((ROOT / "runs" / "fv2" / "detect_test.json").read_text())
    det.write_text(json.dumps({"bar_F1_F2_F5": {"recall": d["F1_F2_F5"]["v2_recall"]}}) + "\n")
    for run_name in (a.run, a.run + "d1"):
        run(["compare", "--run", run_name, "--on-arm", "on", "--detect", str(det),
             "--judge-validation", str(ROOT / "runs" / "bemula" / "judge_validation.json")], env=base)
    log("BM1 done")


if __name__ == "__main__":
    main()
