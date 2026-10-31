"""Replay harness tests: the AML client's retry rules, verification maths, the workload plan, the contract check
and scaled-down soaks against scripts/mock_service.py (healthy, faulty, and deliberately broken).

The soak scenarios run as subprocesses in parallel (one mock each, random ports), started once per module, so the
2-minute soak overlaps the others and the whole file stays under about 3 minutes.
"""
from __future__ import annotations

import asyncio
import email.utils
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from tam.replay.client import (AMLClient, RetryPolicy, encode_json, parse_retry_after, validate_add_reply,
                               validate_search_body)
from tam.replay.verify import compare, content_digest, expected_from, match_with_indeterminate, message_digest
from tam.replay.workload import build_plan, load_datasets, strip_harness_fields

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
MOCK = str(ROOT / "scripts" / "mock_service.py")
SOAK = str(ROOT / "scripts" / "soak.py")
CONTRACT = str(ROOT / "scripts" / "contract_check.py")
PREPARED = ROOT / "data" / "prepared"


# ------------------------------------------------------------------------------------------------ synthetic data
WORDS = "garden river coffee budget concert recipe bicycle museum harbour piano lantern orchard winter".split()


def write_synth(root: Path, name: str, users: int, sessions: int, adds_per_session: int, msgs_per_add: int,
                questions: int, seed: int) -> Path:
    rng = random.Random(seed)
    d = root / name
    d.mkdir(parents=True)
    with open(d / "adds.jsonl", "w", encoding="utf-8") as fa, open(d / "questions.jsonl", "w", encoding="utf-8") as fq:
        for u in range(users):
            uid = f"{name}:u{u}"
            chunk = 0
            for s in range(sessions):
                for c in range(adds_per_session):
                    msgs, ids = [], []
                    for k in range(msgs_per_add):
                        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(5, 40)))
                        variant = rng.random()
                        if variant < 0.1:
                            text += " 我昨天在北京的咖啡馆 👩‍💻 Zoe\u0301"
                        elif variant < 0.2:
                            text = f"  {text} \n\t"
                        msg = {"role": "user" if k % 2 == 0 else "assistant",
                               "content": f"{'Ana' if k % 2 == 0 else 'Assistant'}: {text}"}
                        if rng.random() > 0.1:
                            msg["timestamp"] = 1683554160000 + (s * 86400 + c * 60 + k) * 1000
                        msgs.append(msg)
                        ids.append(f"{uid}:s{s}:t{c * msgs_per_add + k}")
                    fa.write(json.dumps({"request_id": f"{uid}:chunk-{chunk}", "user_id": uid,
                                         "session_id": f"{uid}:s{s}", "messages": msgs, "_message_ids": ids,
                                         "_session_index": s, "_chunk_index": c}, ensure_ascii=False) + "\n")
                    chunk += 1
            for q in range(questions):
                fq.write(json.dumps({"qa_id": f"{uid}:q{q}", "user_id": uid,
                                     "query": f"What did Ana say about the {rng.choice(WORDS)}?",
                                     "options": ["A. yes", "B. no"] if q % 3 == 0 else None, "answer": "x",
                                     "category": "c", "category_raw": "c", "evidence": [f"{uid}:s0:t0"],
                                     "question_time": None, "after_add_index": None, "governance": None,
                                     "_source_id": f"src-{u}-{q}", "_abstention": False}) + "\n")
    return d


@pytest.fixture(scope="module")
def synth(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("prepared")
    write_synth(root, "synth_a", users=10, sessions=2, adds_per_session=3, msgs_per_add=4, questions=4, seed=1)
    write_synth(root, "synth_big", users=3, sessions=3, adds_per_session=8, msgs_per_add=5, questions=3, seed=2)
    return root


# ------------------------------------------------------------------------------------------------ client unit tests
def scripted_client(script: list, policy: RetryPolicy) -> tuple[AMLClient, list[bytes]]:
    """An AMLClient whose transport replays `script`: (status, headers, json body) tuples or exception classes."""
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        step = script.pop(0)
        if isinstance(step, type) and issubclass(step, Exception):
            raise step("scripted", request=request)
        status, headers, body = step
        return httpx.Response(status, headers=headers, json=body)

    client = AMLClient("http://svc", policy=policy)
    asyncio.run(client.http.aclose())
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, seen


ADD = {"request_id": "r-1", "user_id": "u-é", "session_id": "s-1",
       "messages": [{"role": "user", "content": "Ana: hi", "timestamp": 1}]}
ECHO = {"success": True, "request_id": "r-1", "user_id": "u-é", "session_id": "s-1"}
FAST = RetryPolicy(time_scale=0.0001)


def run_add(script: list, policy: RetryPolicy = FAST):
    client, seen = scripted_client(list(script), policy)

    async def go():
        try:
            return await client.add(ADD)
        finally:
            await client.aclose()

    return asyncio.run(go()), seen


def run_search(script: list, top_k: int = 2):
    client, seen = scripted_client(list(script), FAST)

    async def go():
        try:
            return await client.search({"query": "q", "user_id": "u", "top_k": top_k})
        finally:
            await client.aclose()

    return asyncio.run(go()), seen


def test_add_retries_same_bytes_until_success():
    res, seen = run_add([(409, {}, {}), (503, {}, {}), httpx.ReadTimeout, httpx.ConnectError, (524, {}, {}),
                         (200, {}, ECHO)])
    assert res.ok and res.n_attempts == 6
    assert [a.status for a in res.attempts] == [409, 503, "timeout", "connect_error", 524, 200]
    assert len(set(seen)) == 1 and seen[0] == encode_json(ADD)


def test_add_gives_up_after_32_attempts_and_on_permanent_4xx():
    res, _ = run_add([(500, {}, {})] * 32)
    assert not res.ok and res.n_attempts == 32 and res.error == "retries_exhausted:500"
    res, _ = run_add([(400, {}, {"detail": "bad"})])
    assert not res.ok and res.n_attempts == 1 and res.error == "http_400"


def test_add_echo_must_be_byte_exact_and_success_true():
    import unicodedata
    nfd = dict(ECHO, user_id=unicodedata.normalize("NFD", "u-é"))
    res, _ = run_add([(200, {}, nfd)])
    assert not res.ok and res.n_attempts == 1 and "user_id not echoed" in res.error
    res, _ = run_add([(200, {}, dict(ECHO, success="true"))])
    assert not res.ok and "success" in res.error
    res, _ = run_add([(202, {}, {"task_id": "t"})])
    assert not res.ok and res.error == "contract:unexpected_status_202"
    assert validate_add_reply(ECHO, ADD) is None


def test_search_retry_rules():
    res, _ = run_search([(409, {}, {})])
    assert not res.ok and res.n_attempts == 1 and res.error == "http_409"  # Search 409 is permanent
    res, _ = run_search([(500, {}, {})] * 6)
    assert not res.ok and res.n_attempts == 6 and res.error == "retries_exhausted:500"
    ok = (200, {}, {"data": [{"id": "a", "content": "x"}]})
    res, _ = run_search([(429, {"Retry-After": "0"}, {}), (502, {}, {}), ok])
    assert res.ok and res.n_attempts == 3
    res, _ = run_search([(200, {}, {"data": [{"id": "a", "content": "x"}] * 3})], top_k=2)
    assert not res.ok and "top_k" in res.error and res.n_attempts == 1
    res, _ = run_search([(200, {}, [{"id": "a", "content": "x"}])])
    assert not res.ok and "data" in res.error


def test_retry_waits_follow_aml():
    p = RetryPolicy()
    assert [p.wait_before_retry("add", n, 503, None) for n in range(1, 7)] == [10, 20, 40, 60, 60, 60]
    assert [p.wait_before_retry("search", n, 500, None) for n in range(1, 6)] == [1.5, 3, 6, 12, 20]
    assert p.wait_before_retry("add", 1, 429, None) == 60  # absent Retry-After: 60 s
    assert p.wait_before_retry("search", 1, 429, "7") == 7
    assert p.wait_before_retry("add", 1, 429, "600") == 60  # capped
    assert p.wait_before_retry("add", 1, 429, "soon") == 60  # invalid: as if absent
    date = email.utils.formatdate(time.time() + 30, usegmt=True)
    assert 25 <= p.wait_before_retry("add", 3, 429, date) <= 31
    assert RetryPolicy(time_scale=0.01).wait_before_retry("add", 2, 500, None) == pytest.approx(0.2)
    assert parse_retry_after(None) is None and parse_retry_after("-1") is None


def test_validate_search_body():
    assert validate_search_body({"data": []}, 1) is None
    assert validate_search_body({"data": [{"id": "", "content": "x"}]}, 5)
    assert validate_search_body({"data": [{"id": "a", "content": ""}]}, 5)
    assert validate_search_body({"data": [{"id": "a", "content": "x", "score": "high"}]}, 5)
    assert validate_search_body({"items": []}, 5)


# ------------------------------------------------------------------------------------------------ verification
def test_digest_and_compare():
    contents = ["Ana: a", "Ana: b", "Ana: a"]
    exp = expected_from([("s1", b"".join(message_digest(c) for c in contents[:2])), ("s2", message_digest("Ana: a"))])
    got = {"messages": 3, "distinct_messages": 3, "add_requests": 2, "sessions": 2,
           "content_digest": content_digest(contents)}
    assert compare(exp, got)[0]
    assert compare(exp, dict(got, distinct_messages=2))[0]  # distinct contents is accepted too
    ok, problems, _ = compare(exp, dict(got, messages=4, content_digest=content_digest(contents + ["Ana: b"])))
    assert not ok and any("messages" in p for p in problems)
    import hashlib
    newline = hashlib.sha256("\n".join(sorted(hashlib.sha256(c.encode()).hexdigest()
                                                for c in contents)).encode()).hexdigest()
    assert compare(exp, dict(got, content_digest=newline))[2] == "newline"
    # an unacknowledged Add that was persisted after all is fine; a missing acknowledged one is not
    acked = [("s1", message_digest("x"))]
    maybe = [("s1", message_digest("y"))]
    stored = {"messages": 2, "add_requests": 2, "sessions": 1, "content_digest": content_digest(["x", "y"])}
    assert match_with_indeterminate(acked, maybe, stored) == 1
    assert match_with_indeterminate(acked, maybe, {"messages": 0, "add_requests": 0}) is None


# ------------------------------------------------------------------------------------------------ workload
def test_plan_and_payloads(synth):
    datasets = load_datasets(["synth_a", "synth_big"], synth)
    plan = build_plan(datasets, min_users=30, big_users=2, big_messages=200, big_source="synth_big", run_tag="t")
    size = plan.size()
    assert size["passes"] == 3 and size["users"] == 13 * 3 + 2
    assert [b["messages"] for b in size["big_users"]] == [240, 240]
    big = plan.big[0]
    assert len({a.session_id for a in big.adds}) == 6  # every source session kept as its own session
    assert plan.users[0].label.startswith("big")  # largest first
    u = next(x for x in plan.users if x.label == "pass2")
    p = u.add_payload(0, datasets)
    assert p["user_id"] == "t:pass2:" + u.sources[0].user_id and p["request_id"].startswith("t:pass2:")
    assert "_message_ids" not in p and not any(k.startswith("_") for m in p["messages"] for k in m)
    assert strip_harness_fields({"a": 1, "_b": 2, "m": [{"_c": 1, "d": 2}]}) == {"a": 1, "m": [{"d": 2}]}
    q = u.search_payload(u.questions[1], 100)
    assert set(q) == {"query", "user_id", "top_k"}  # options omitted when null
    opaque = build_plan(datasets, min_users=1, big_users=0, run_tag="t", opaque=True)
    assert opaque.users[0].uid.startswith("u_") and len(opaque.users[0].uid) == 66


@pytest.mark.skipif(not all((PREPARED / d / "adds.jsonl").exists() for d in
                            ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m")),
                    reason="prepared datasets missing (python scripts/prepare_datasets.py all)")
def test_full_stage1_plan_size():
    datasets = load_datasets(["locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"], PREPARED)
    plan = build_plan(datasets, run_tag="t")
    size = plan.size()
    assert size["users"] >= 1500 + 2
    for b in size["big_users"]:
        assert 9_000 <= b["messages"] <= 13_000
    print(json.dumps({k: size[k] for k in ("passes", "users", "adds", "messages", "questions")}))
    for d in datasets:
        d.close()


# ------------------------------------------------------------------------------------------------ subprocesses
class Proc:
    def __init__(self, args: list[str], log: Path):
        self.log = log
        self.fh = open(log, "w")
        self.p = subprocess.Popen(args, stdout=self.fh, stderr=subprocess.STDOUT, cwd=ROOT,
                                  env={**os.environ, "PYTHONUNBUFFERED": "1"})

    def text(self) -> str:
        return self.log.read_text(errors="replace")

    def stop(self) -> None:
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                self.p.kill()
        self.fh.close()


def start_mock(tmp: Path, name: str, *extra: str) -> tuple[Proc, str, Path]:
    pid_file = tmp / f"{name}.pid"
    proc = Proc([PY, MOCK, "--port", "0", "--pid-file", str(pid_file), *extra], tmp / f"{name}-mock.log")
    deadline = time.time() + 15
    while time.time() < deadline:
        first = proc.text().splitlines()[:1]
        if first and "listening on" in first[0]:
            return proc, first[0].split("listening on ")[1].strip(), pid_file
        time.sleep(0.05)
    raise RuntimeError(f"mock did not start: {proc.text()}")


SOAK_COMMON = ["--time-scale", "0.01", "--health-interval", "0.5", "--dup-delay", "0.2", "--big-source", "synth_big",
               "--big-messages", "200", "--checkpoint-minutes", "0.25", "--verify-sample", "5"]


class Scenario:
    def __init__(self, tmp: Path, name: str, synth: Path, mock_args: list[str], soak_args: list[str]):
        self.name, self.out = name, tmp / name
        self.mock, self.url, self.pid_file = start_mock(tmp, name, *mock_args)
        args = [PY, SOAK, "--url", self.url, "--datasets", "synth_a,synth_big", "--data-dir", str(synth),
                "--out", str(self.out), "--run-tag", f"t-{name}", "--watch-pid-file", str(self.pid_file),
                *SOAK_COMMON, *soak_args]
        self.soak = Proc([a.replace("{URL}", self.url) for a in args], tmp / f"{name}-soak.log")
        self.started = time.time()

    def wait(self, timeout: float) -> int:
        try:
            return self.soak.p.wait(timeout)
        except subprocess.TimeoutExpired:
            self.soak.p.send_signal(signal.SIGINT)
            self.soak.p.wait(60)
            pytest.fail(f"{self.name} soak did not finish in {timeout}s:\n{self.soak.text()[-3000:]}")

    def gate(self) -> dict:
        return json.loads((self.out / "gate.json").read_text())

    def report(self) -> dict:
        return json.loads((self.out / "report.json").read_text())

    def criterion(self, name: str) -> dict:
        return next(c for c in self.gate()["criteria"] if c["name"] == name)

    def stop(self) -> None:
        self.soak.stop()
        self.mock.stop()


@pytest.fixture(scope="module")
def scenarios(tmp_path_factory, synth):
    tmp = tmp_path_factory.mktemp("soaks")
    restart = (f"{PY} {MOCK} --restart-running {{URL}} --down 1.5")
    s = {
        # 2 minutes, healthy service, 4 restarts, client-side faults; extension passes keep the load on
        "clean": Scenario(tmp, "clean", synth, ["--latency", "0.04,0.08"],
                          ["--hours", str(2 / 60), "--adds", "4", "--searches", "2", "--min-users", "30",
                           "--dup-rate", "0.05", "--timeout-rate", "0.02", "--restart-every", "0.4",
                           "--restart-cmd", restart, "--drain-seconds", "20"]),
        # one pass of the base workload against a service that fails ~15% of requests and lags
        "faults": Scenario(tmp, "faults", synth, ["--faults", "--fault-rate", "0.15", "--fault-latency", "0.05",
                                                  "--seed", "3"],
                           ["--hours", "0", "--adds", "8", "--searches", "4", "--min-users", "30",
                            "--per-user-concurrency", "3", "--dup-rate", "0.1", "--timeout-rate", "0.05",
                            "--restart-optional"]),
        "drop": Scenario(tmp, "drop", synth, ["--broken", "drop-write"],
                         ["--hours", "0", "--adds", "4", "--searches", "2", "--min-users", "13",
                          "--restart-optional"]),
        "leak": Scenario(tmp, "leak", synth, ["--broken", "leak-row"],
                         ["--hours", "0", "--adds", "4", "--searches", "2", "--min-users", "13",
                          "--restart-optional"]),
        # stops on Ctrl-C; without --restart-optional the gate must fail on the missing restarts alone
        "sigint": Scenario(tmp, "sigint", synth, ["--latency", "0.02,0.04"],
                           ["--hours", "1", "--adds", "4", "--searches", "2", "--min-users", "13",
                            "--signal-drain-seconds", "5"]),
        "noadmin": Scenario(tmp, "noadmin", synth, ["--no-admin"], ["--hours", "0", "--min-users", "13"]),
        # one pass, then steady state (random Searches, re-sends of acknowledged Adds, new Adds of fresh users)
        # with restarts landing while fresh writes are in flight, until --hours
        "steady": Scenario(tmp, "steady", synth, ["--latency", "0.01,0.03"],
                           ["--hours", str(45 / 3600), "--max-passes", "1", "--min-users", "13", "--adds", "4",
                            "--searches", "2", "--steady-add-rate", "40", "--steady-fresh-add-rate", "5",
                            "--steady-fresh-users", "3", "--restart-every", "0.25", "--restart-cmd", restart,
                            "--drain-seconds", "20"]),
        # a service that stores every retry again: only the steady re-sends can duplicate anything here
        "steady_dup": Scenario(tmp, "steady_dup", synth, ["--broken", "dup-write"],
                               ["--hours", str(25 / 3600), "--max-passes", "1", "--min-users", "13", "--adds", "4",
                                "--searches", "2", "--dup-rate", "0", "--timeout-rate", "0",
                                "--steady-add-rate", "20", "--restart-optional"]),
    }
    yield s
    for sc in s.values():
        sc.stop()


# ------------------------------------------------------------------------------------------------ contract check
def run_contract(tmp_path: Path, *mock_args: str, token: str | None = None) -> tuple[int, dict, str]:
    mock, url, _ = start_mock(tmp_path, "cc", *mock_args, *(["--token", token] if token else []))
    try:
        out = tmp_path / "contract.json"
        args = [PY, CONTRACT, "--url", url, "--time-scale", "0.01", "--out", str(out)]
        if token:
            args += ["--token", token]
        p = subprocess.run(args, capture_output=True, text=True, timeout=120, cwd=ROOT)
        return p.returncode, json.loads(out.read_text()), p.stdout + p.stderr
    finally:
        mock.stop()


def test_contract_check_passes_on_mock(tmp_path, scenarios):
    code, report, out = run_contract(tmp_path, token="s3cret")
    assert code == 0, out
    results = {r["name"]: r["status"] for r in report["results"]}
    assert len(results) >= 15
    assert all(s in ("PASS", "WARN") for s in results.values()), results
    assert results["auth_enforced"] == "PASS" and results["concurrent_adds_same_session"] == "PASS"


def test_contract_check_fails_without_idempotency(tmp_path, scenarios):
    code, report, out = run_contract(tmp_path, "--broken", "dup-write")
    results = {r["name"]: r["status"] for r in report["results"]}
    assert code == 1, out
    assert results["idempotent_retry"] == "FAIL" and results["aborted_add_then_retry"] == "FAIL"


# ------------------------------------------------------------------------------------------------ soak scenarios
def test_soak_without_admin_endpoints_is_a_setup_error(scenarios):
    sc = scenarios["noadmin"]
    assert sc.wait(60) == 2, sc.soak.text()[-2000:]
    assert "TAM_ADMIN" in (sc.gate().get("setup_error") or "")


def test_soak_detects_lost_write(scenarios):
    sc = scenarios["drop"]
    assert sc.wait(90) == 1, sc.soak.text()[-3000:]
    gate = sc.gate()
    assert not gate["pass"]
    c = sc.criterion("no_lost_or_duplicated_write")
    assert c["pass"] is False and c["value"]["mismatches"] == 1 and c["value"]["kinds"] == {"lost": 1}
    assert sc.criterion("no_cross_user_row")["pass"] and sc.criterion("no_failed_requests")["pass"]


def test_soak_detects_cross_user_row(scenarios):
    sc = scenarios["leak"]
    assert sc.wait(90) == 1, sc.soak.text()[-3000:]
    c = sc.criterion("no_cross_user_row")
    assert c["pass"] is False and c["value"]["cross_user"] == 1
    assert sc.criterion("no_lost_or_duplicated_write")["pass"]


def test_soak_with_faults_still_verifies(scenarios):
    sc = scenarios["faults"]
    assert sc.wait(150) == 0, sc.soak.text()[-3000:]
    rep = sc.report()
    adds = rep["last_progress"]["adds"]
    statuses = adds["cumulative"]["statuses"]
    assert {"500", "429", "503"} <= set(statuses), statuses  # injected server faults were retried
    assert int(max(adds["attempts_hist"], key=int)) > 1
    assert rep["faults"]["dup_sent"] > 0 and rep["faults"]["dup_ok"] == rep["faults"]["dup_sent"]
    assert rep["faults"]["timeout_injected"] > 0
    assert rep["verification"]["users"] == rep["workload"]["users_started"] == 41
    assert rep["workload"]["adds_acked"] == rep["workload"]["base"]["adds"]


def test_soak_sigint_writes_final_report(scenarios):
    sc = scenarios["sigint"]
    progress = sc.out / "progress.jsonl"
    deadline = time.time() + 60
    while time.time() < deadline and sc.soak.p.poll() is None:
        if sc.out.exists() and "adds ok" in sc.soak.text() and time.time() - sc.started > 8:
            break
        time.sleep(0.5)
    sc.soak.p.send_signal(signal.SIGINT)
    assert sc.wait(60) == 1, sc.soak.text()[-3000:]
    gate = sc.gate()
    assert gate["stop_reason"] == "SIGINT" and not gate["pass"]
    failed = [c["name"] for c in gate["criteria"] if c["pass"] is False]
    assert failed == ["restart_ready_s"], failed  # everything else passed; restarts were required
    rep = sc.report()
    assert rep["verification"]["users"] > 0 and rep["verification"]["mismatches"] == 0
    assert progress.exists()


def test_two_minute_soak_with_restarts(scenarios):
    sc = scenarios["clean"]
    assert sc.wait(240) == 0, sc.soak.text()[-3000:]
    gate, rep = sc.gate(), sc.report()
    assert gate["pass"] and gate["stop_reason"] == "duration"
    restarts = rep["restarts"]
    assert len(restarts) >= 3 and all(r["exit_code"] == 0 and r["ready_s"] < 15 for r in restarts), restarts
    assert all(r["down_observed_at_s"] is not None for r in restarts)  # the service really went down
    lines = (sc.out / "progress.jsonl").read_text().splitlines()
    assert len(lines) >= 6
    last = json.loads(lines[-1])
    assert last["final"] and last["processes"] and next(iter(last["processes"].values()))["rss_mb"]
    assert rep["workload"]["users_started"] > 41  # extension passes ran
    assert rep["verification"]["users"] == rep["workload"]["users_started"]
    assert rep["owner_check"]["ids_checked"] > 0
    assert rep["workload"]["searches_before_last_add_share"] > 0.1


def test_steady_state_with_fresh_writes_through_restarts(scenarios):
    sc = scenarios["steady"]
    assert sc.wait(150) == 0, sc.soak.text()[-3000:]
    gate, rep = sc.gate(), sc.report()
    steady, ingest = gate["phases"]["steady"], gate["phases"]["ingest"]
    assert gate["pass"] and gate["stop_reason"] == "duration"
    assert ingest["users_started"] == 15 and rep["workload"]["extension_users"] == 0  # capped at one pass
    assert steady["elapsed_s"] > 15 and steady["searches_ok"] > 50 and steady["resends_ok"] > 50
    assert steady["searches_failed"] == steady["resends_failed"] == 0
    assert steady["restarts"] >= 1 and steady["owner_check"]["ids"] > 0
    fresh = steady["fresh"]
    assert fresh["adds_acked"] > 20 and fresh["messages_acked"] > fresh["adds_acked"] and fresh["adds_failed"] == 0
    assert fresh["users_completed"] >= 1
    assert set(fresh["statuses"]) - {"200"}, fresh  # fresh writes were in flight during a restart, and retried
    p99 = next(c for c in gate["criteria"] if c["name"] == "steady_add_p99_s")
    assert p99["pass"] and p99["value"]["fresh_p99"] is not None and p99["value"]["resends_p99"] is not None
    # fresh users are verified exactly like the ingest users
    assert rep["verification"]["users"] == 15 + fresh["users_started"] and rep["verification"]["mismatches"] == 0
    lines = [json.loads(x) for x in (sc.out / "progress.jsonl").read_text().splitlines()]
    assert lines[0]["phase"] == "ingest" and any(x["phase"] == "steady" and x["steady"] for x in lines)


def test_steady_state_resends_catch_broken_idempotency(scenarios):
    sc = scenarios["steady_dup"]
    assert sc.wait(120) == 1, sc.soak.text()[-3000:]
    gate = sc.gate()
    assert gate["phases"]["steady"]["resends_ok"] > 0 and sc.report()["faults"].get("dup_sent", 0) == 0
    c = sc.criterion("no_lost_or_duplicated_write")
    assert c["pass"] is False and set(c["value"]["kinds"]) == {"duplicated"}
