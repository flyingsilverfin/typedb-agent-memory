#!/usr/bin/env python
"""FV2: capture Search responses of D2's items from the live service, D1 arm and v2 arm (no model, no reader).

    export TAM_VAR_DIR=$PWD/var/fv2 TAM_TYPEDB_GRPC=127.0.0.1:58629 TAM_TYPEDB_HTTP=http://127.0.0.1:59629
    .venv/bin/python scripts/fv2_search.py capture --arm d1 --split test       # D1 rules on d1_probes / d1_pm
    .venv/bin/python scripts/fv2_search.py capture --arm v2 --split test --rule RULE.json [--confirm VERDICTS]

Same capture as D2 (scripts/d2_answers.py search): top_k 100, answer budget 32,768, fit assembly, admin `_debug` for the
member ids of every item; `TAM_USERTURN=off` on both arms (D1 and D2 measured without S0's prior). The v2 arm reads the
v2_* copies of D2's databases after scripts/fv2_reresolve.py. Output: var/fv2/search/<db>_<arm>.jsonl in D2's row format
(qa_id, variant, budget, seconds, items[id, content, score, members]). The service listens on port 8305.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import d2_answers as D2A  # noqa: E402
from scripts import fv2_sim as V  # noqa: E402

VAR = ROOT / "var" / "fv2"
SEARCH = VAR / "search"
PORT = 8305
DB = {"d1": {"probes": "d1_probes", "pm": "d1_pm"}, "v2": {"probes": "v2_probes", "pm": "v2_pm"},
      "v2lean": {"probes": "v2lean_probes", "pm": "v2lean_pm"}}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def items_for(split: str, data: D2A.Data) -> dict[str, list[str]]:
    """qa ids per database kind. test = D2's final 17 per stratum; all = every probe / persona question."""
    s = D2A.load_sample()
    if split == "fresh":
        from scripts import fv2_sim_pm as VP
        pf, pn = VP.fresh_items(data)
        return {"probes": [], "pm": pf + pn}
    if split == "test":
        want = {k: [x for x in v[:V.D2_FINAL] if x] for k, v in s["order"].items()}
    elif split == "smoke":
        want = {k: [x for x in v if x] for k, v in s["smoke"].items()}
    else:
        want = {k: [x for x in v if x] for k, v in s["order"].items()}
    return {"probes": list(dict.fromkeys(want["FP"] + want["CT"])), "pm": list(dict.fromkeys(want["PF"] + want["PN"]))}


class Svc:
    def __init__(self, db: str, env: dict, tag: str):
        self.url = "http://127.0.0.1:%d" % PORT
        try:
            httpx.get(self.url + "/health", timeout=2)
            raise RuntimeError("port %d is already serving" % PORT)
        except httpx.HTTPError:
            pass
        (VAR / "logs").mkdir(parents=True, exist_ok=True)
        self.log = open(VAR / "logs" / ("service_%s_%s.log" % (db, tag)), "a")
        cmd = [sys.executable, str(ROOT / "scripts" / "run_service.py"), "--port", str(PORT), "--admin", "--db", db,
               "--answer-budget", str(D2A.BUDGET), "--no-rebuild"]
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                                     env=dict(os.environ, **env))
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("service exited (see %s)" % self.log.name)
            try:
                if httpx.get(self.url + "/health", timeout=2).status_code == 200:
                    self.startup = httpx.get(self.url + "/admin/metrics", timeout=30).json()["startup"]
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise RuntimeError("service did not become healthy")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def capture(arm: str, split: str, rule: str, confirm: str, workers: int, out_tag: str) -> None:
    data = D2A.Data()
    todo_all = items_for(split, data)
    env = {"TAM_USERTURN": "off", "TAM_FORGET": "on", "TAM_FORGET_V2": "off" if arm == "d1" else "on",
           "TAM_ADMIN": "1"}
    if arm != "d1":
        if rule:
            env["TAM_FORGET_V2_RULE"] = rule
        if confirm:
            env["TAM_FORGET_CONFIRM"] = confirm
    for kind in ("probes", "pm"):
        db = DB[arm][kind]
        path = SEARCH / ("%s_%s.jsonl" % (db, out_tag))
        have = {r["qa_id"] for r in D2A.read_jsonl(path)}
        todo = [q for q in todo_all[kind] if q not in have]
        if not todo:
            log(db, "all searched")
            continue
        svc = Svc(db, env, out_tag)
        (SEARCH / ("%s_%s.startup.json" % (db, out_tag))).write_text(json.dumps(svc.startup, indent=1) + "\n")
        lock = threading.Lock()
        try:
            def one(qa):
                q = data.q[qa]
                with httpx.Client(base_url=svc.url, timeout=1800) as c:
                    t0 = time.perf_counter()
                    res = D2A.post(c, "/search", {"query": q["query"], "user_id": q["user_id"], "top_k": 100,
                                                  "_debug": True})
                    dt = time.perf_counter() - t0
                items = [{"id": d["id"], "content": d["content"], "score": d.get("score"),
                          "members": d.get("_members", [])} for d in res["data"]]
                D2A.append_jsonl(path, {"qa_id": qa, "variant": arm, "budget": D2A.BUDGET, "seconds": round(dt, 3),
                                        "items": items}, lock)
            t0 = time.time()
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(one, todo))
            log("%s %s: searched %d in %.0f s" % (db, arm, len(todo), time.time() - t0))
        finally:
            svc.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["capture"])
    ap.add_argument("--arm", choices=["d1", "v2", "v2lean"], required=True)
    ap.add_argument("--split", choices=["test", "smoke", "all", "fresh"], default="test")
    ap.add_argument("--rule", default="")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    SEARCH.mkdir(parents=True, exist_ok=True)
    capture(a.arm, a.split, a.rule, a.confirm, a.workers, a.tag or a.arm)


if __name__ == "__main__":
    main()
