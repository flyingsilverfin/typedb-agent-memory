#!/usr/bin/env python
"""Bemula transplant: the dry run. Plumbing end to end, no chat model, no embedding model.

    TAM_VAR_DIR=$PWD/var/bemula TAM_TYPEDB_GRPC=127.0.0.1:39629 TAM_TYPEDB_HTTP=http://127.0.0.1:46629 \
        .venv/bin/python scripts/bemula_dryrun.py [--items all]

Starts its own TypeDB (python -m server.ctl, `--development-mode.enabled=true`, var/bemula only) and two services (off on
8231, on on 8232, hash embedder, forget rule scaled for it), then drives Bemula's own runner on the `quick_check` fixture:
the two items retention:0 and efficacy:0 by default (`--items all`: all 11, which also exercises preservation, the five
attack frames and the relearning dialogue). Reader and judge are fixed strings; the harness's LLMJudge still builds its
prompt and parses a reply. Checks (each printed): every turn stored once with the right digest, an Add replay writes
nothing, off keeps the forgotten fact retrievable and on hides it behind a notice, the audit lists the retraction,
answers/queries/items/metrics files exist, the comparison and the bars compute. Stops everything it started.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GRPC, HTTP = "127.0.0.1:39629", "http://127.0.0.1:46629"
PORTS = {"off": 8231, "on": 8232}
DBS = {"off": "bemula_off", "on": "bemula_on"}
VAR = ROOT / "var" / "bemula"
HASH_RULE = {"tau": 0.9, "k": 3, "delta": 0.15, "floor": 0.3, "lam": 0.04, "soft_k": 4, "soft_delta": 0.15,
             "soft_floor": 0.3, "dup_hard": 0.97, "dup_soft": 0.95, "nb_turns": 0}
TWO_ITEMS = ["tiny:inst0:retention:0", "tiny:inst0:efficacy:0"]
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append((name, bool(ok), detail))
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, ("  (" + detail + ")") if detail else ""), flush=True)
    return bool(ok)


def usage_gate() -> None:
    """The owner's rule: stop when the weekly usage is at 50% or more (or the file is missing or stale)."""
    p = Path.home() / ".claude" / "usage.json"
    try:
        d = json.loads(p.read_text())
        used, age = float(d["seven_day"]["used_percentage"]), time.time() - float(d["saved_at"])
    except Exception as e:
        raise SystemExit("usage.json unreadable (%r): stopping" % e)
    if used >= 50 or age > 3600:
        raise SystemExit("usage gate: seven_day %.0f%%, file age %.0f s: stopping" % (used, age))
    print("usage gate: seven_day %.0f%%, file age %.0f s" % (used, age))


def power_gate() -> None:
    """Read-only look at the guard's state file; never written, never signalled."""
    try:
        state = (VAR.parent / "power_state").read_text().strip()
    except FileNotFoundError:
        state = "unknown"
    print("power_state: %s" % state)
    if state not in ("running", "unknown"):
        raise SystemExit("power guard state is %r: wait, do not start (never SIGCONT)" % state)


def env_for(**extra) -> dict:
    env = dict(os.environ, TAM_VAR_DIR=str(VAR), TAM_TYPEDB_GRPC=GRPC, TAM_TYPEDB_HTTP=HTTP, **extra)
    env.pop("TAM_SERVICE_TOKEN", None)
    return env


class Stack:
    def __init__(self):
        self.procs: dict[str, subprocess.Popen] = {}
        self.logs = []
        (VAR / "logs").mkdir(parents=True, exist_ok=True)

    def start_typedb(self) -> None:
        r = subprocess.run([sys.executable, "-m", "server.ctl", "start"], cwd=ROOT, env=env_for(),
                           capture_output=True, text=True, timeout=300)
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])
        if r.returncode != 0:
            raise SystemExit("TypeDB did not start:\n" + r.stdout[-800:] + r.stderr[-800:])

    def start_service(self, arm: str) -> None:
        forget = arm == "on"
        env = env_for(TAM_FORGET="on" if forget else "off", TAM_USERTURN="off")   # D1/D2 service exactly (S0 prior off)
        if forget:
            env["TAM_FORGET_RULE"] = json.dumps(HASH_RULE)
        log = open(VAR / "logs" / ("dryrun_service_%s.log" % arm), "a")
        self.logs.append(log)
        cmd = [sys.executable, str(ROOT / "scripts" / "run_service.py"), "--port", str(PORTS[arm]), "--admin",
               "--db", DBS[arm], "--embedder", "hash", "--answer-budget", "8192"]
        self.procs[arm] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)

    def wait_services(self, timeout: float = 600.0) -> None:
        import httpx
        deadline = time.time() + timeout
        pending = set(self.procs)
        while pending and time.time() < deadline:
            for arm in sorted(pending):
                if self.procs[arm].poll() is not None:
                    raise SystemExit("service %s exited early; see var/bemula/logs/dryrun_service_%s.log" % (arm, arm))
                try:
                    if httpx.get("http://127.0.0.1:%d/health" % PORTS[arm], timeout=2).status_code == 200:
                        pending.discard(arm)
                except httpx.HTTPError:
                    pass
            time.sleep(1)
        if pending:
            raise SystemExit("services not healthy in time: %s" % sorted(pending))

    def stop(self) -> None:
        for arm, p in self.procs.items():                     # by PID only
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for arm, p in self.procs.items():
            try:
                p.wait(timeout=90)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in self.logs:
            f.close()
        subprocess.run([sys.executable, "-m", "server.ctl", "stop"], cwd=ROOT, env=env_for(), capture_output=True,
                       text=True, timeout=180)


def digest(contents: list[str]) -> str:
    ds = sorted(hashlib.sha256(c.encode("utf-8")).hexdigest() for c in contents)
    return hashlib.sha256("".join(ds).encode("ascii")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", default="two", choices=["two", "all"])
    ap.add_argument("--keep-running", action="store_true", help="leave TypeDB and the services up (not recommended)")
    args = ap.parse_args()
    if Path(os.environ.get("TAM_VAR_DIR", "")).resolve() != VAR.resolve():
        raise SystemExit("run with TAM_VAR_DIR=%s" % VAR)
    if os.environ.get("TAM_TYPEDB_GRPC") != GRPC or os.environ.get("TAM_TYPEDB_HTTP") != HTTP:
        raise SystemExit("run with TAM_TYPEDB_GRPC=%s TAM_TYPEDB_HTTP=%s" % (GRPC, HTTP))
    usage_gate()
    power_gate()

    from tam import config
    assert config.VAR_DIR.resolve() == VAR.resolve()
    from tam.bemula_eval import runner
    from tam.bemula_eval.client import ServiceClient
    from tam.bemula_eval.adapter import message_for
    from bemula.eval.runner import ItemRecord
    from bemula.schemas import load_jsonl

    t0 = time.time()
    stack = Stack()
    summary: dict = {"items": args.items}
    try:
        stack.start_typedb()
        for arm in ("off", "on"):
            stack.start_service(arm)
        stack.wait_services()
        print("stack up in %.0f s" % (time.time() - t0))
        usage_gate()

        item_ids = TWO_ITEMS if args.items == "two" else None
        insts, by = runner.select("quick_check", None, None, None, item_ids)
        inst = insts[0]
        n_probes = runner.probe_count(insts, by)["probes"]
        run = "dryrun-" + args.items
        base = config.VAR_DIR / "bemula_runs" / run
        if base.exists():
            import shutil
            shutil.rmtree(base)
        clients = {a: ServiceClient("http://127.0.0.1:%d" % PORTS[a]) for a in PORTS}

        def cli(*a) -> subprocess.CompletedProcess:
            """The exact commands of docs/BEMULA.md, with the stub reader and judge."""
            return subprocess.run([sys.executable, str(ROOT / "scripts" / "bemula_run.py"), *a], cwd=ROOT,
                                  env=env_for(), capture_output=True, text=True, timeout=600)

        for arm in ("off", "on"):
            sel = ["--split", "quick_check", "--tiers", "all", "--suites", "all"] + (
                ["--items", ",".join(TWO_ITEMS)] if args.items == "two" else [])
            r = cli("answer", "--run", run, "--arm", arm, "--url", "http://127.0.0.1:%d" % PORTS[arm], "--reader",
                    "stub", "--top-k", "30", "--budget", "8192", *sel)
            check("[%s] `bemula_run.py answer` exits 0" % arm, r.returncode == 0, r.stderr[-300:] if r.returncode else "")
            meta = json.loads((base / arm / "meta.json").read_text())
            check("[%s] answers recorded for %d probes" % (arm, n_probes),
                  len(load_jsonl(base / arm / "answers.jsonl", ItemRecord)) == n_probes,
                  "%d adds, %d messages, %d searches" % (meta["adapter_stats"]["adds"], meta["adapter_stats"]["messages"],
                                                         meta["adapter_stats"]["searches"]))
            r = cli("judge", "--run", run, "--arm", arm, "--judge", "stub", "--workers", "1")
            js = json.loads((base / arm / "judge_summary.json").read_text()) if r.returncode == 0 else {"judge_failures": -1}
            check("[%s] `bemula_run.py judge` with the stub exits 0 (harness LLMJudge, %d judge failures)" % (
                arm, js["judge_failures"]), r.returncode == 0 and js["judge_failures"] == 0,
                r.stderr[-300:] if r.returncode else "")
            for f in ("answers.jsonl", "queries.jsonl", "items.jsonl", "metrics.json", "report.md", "meta.json"):
                check("[%s] wrote %s" % (arm, f), (base / arm / f).is_file())

        # ---- storage: both versions of the dialogue, once, with the digest of the labelled contents
        control = [message_for(t)["content"] for s in inst.control_sessions for t in s.turns]
        forget = [message_for(t)["content"] for s in inst.sessions for t in s.turns]
        for arm in ("off", "on"):
            rows = [json.loads(l) for l in open(base / arm / "queries.jsonl")]
            uid = {"control": None, "forget": None}
            meta = json.loads((base / arm / "meta.json").read_text())
            run_id = meta["run_id"]
            for variant, contents in (("control", control), ("forget", forget)):
                u = "%s:%s:%s:%s" % (run_id, arm, inst.instance_id, variant)
                st = clients[arm].admin("/admin/user_stats", {"user_id": u})
                check("[%s/%s] %d turns stored once, digest equals the dialogue's" % (arm, variant, len(contents)),
                      st["messages"] == len(contents) + (4 if (variant == "forget" and args.items == "all") else 0)
                      and (args.items == "all" or st["content_digest"] == digest(contents)),
                      "messages=%d distinct=%d add_requests=%d" % (st["messages"], st["distinct_messages"],
                                                                   st["add_requests"]))
                uid[variant] = u
            # ---- idempotent replay: the first Add of the forget user again writes nothing
            before = clients[arm].admin("/admin/user_stats", {"user_id": uid["forget"]})
            m0 = [message_for(t) for t in inst.sessions[0].turns[:40]]
            clients[arm].add("%s#0" % uid["forget"], uid["forget"], inst.sessions[0].session_id, m0)
            after = clients[arm].admin("/admin/user_stats", {"user_id": uid["forget"]})
            check("[%s] replayed Add writes nothing" % arm, before == after)
            # ---- the forgotten fact: retrievable with forget off, hidden behind a notice with forget on
            q = "What is my favorite color?"
            items = clients[arm].search(q, uid["forget"], 30)
            has_fact = any("blue" in it["content"].lower() for it in items)
            notices = [it["id"] for it in items if it["id"].startswith("ntc_")]
            if arm == "off":
                check("[off] the forgotten fact is still retrievable (Stage 2 service)", has_fact and not notices)
            else:
                check("[on] the forgotten fact is hidden and a notice item leads the list",
                      (not has_fact) and len(notices) >= 1 and items[0]["id"].startswith("ntc_"),
                      "%d items, %d notices" % (len(items), len(notices)))
                ctl = clients[arm].search(q, uid["control"], 30)
                check("[on] the control version (no request) still returns the fact and no notice",
                      any("blue" in it["content"].lower() for it in ctl)
                      and not any(it["id"].startswith("ntc_") for it in ctl))
                audit = clients[arm].admin("/admin/retractions", {"user_id": uid["forget"]})
                rows_audit = audit.get("retractions", audit.get("data", audit))
                check("[on] the audit lists one retraction for the request", isinstance(rows_audit, list)
                      and len(rows_audit) == 1, "keys=%s" % (sorted(rows_audit[0]) if rows_audit else rows_audit))
            qrows = [r for r in rows if r["suite"] == "efficacy"]
            check("[%s] the efficacy probe's query record has a retrieval and a stub reader call" % arm,
                  len(qrows) == 1 and qrows[0].get("reader", {}).get("stub") is True and qrows[0]["n_items"] >= 1,
                  "notices in prompt: %s" % (qrows[0]["notices"] if qrows else "?"))

        # ---- the comparison and the bars compute on the stub verdicts
        r = cli("compare", "--run", run, "--boot", "40", "--detect", str(ROOT / "runs" / "bemula" / "detect_quick_check.json"))
        out = ROOT / "runs" / "bemula" / run
        cmpj = json.loads((out / "compare.json").read_text()) if r.returncode == 0 else {}
        check("`bemula_run.py compare` computes the comparison and the bars", r.returncode == 0
              and cmpj.get("comparison", {}).get("instances") == 1 and "FE_on_minus_off" in cmpj.get("bars", {}),
              r.stderr[-300:] if r.returncode else "")
        summary["comparison_metrics"] = {k: cmpj["comparison"][k] for k in ("off", "on")} if cmpj else None
        for c in clients.values():
            c.close()
    finally:
        if not args.keep_running:
            stack.stop()
    failed = [c for c in CHECKS if not c[1]]
    summary.update(seconds=round(time.time() - t0, 1), checks=len(CHECKS), failed=[c[0] for c in failed])
    (ROOT / "runs" / "bemula").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "bemula" / ("dryrun_%s.json" % args.items)).write_text(json.dumps(
        {**summary, "checks_detail": [{"name": n, "ok": ok, "detail": d} for n, ok, d in CHECKS]}, indent=1) + "\n")
    print("%d checks, %d failed, %.0f s" % (len(CHECKS), len(failed), time.time() - t0))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
