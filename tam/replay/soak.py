"""Stage 1 soak: replay the prepared datasets against a memory service the way AML would, for hours, with faults.

    python scripts/soak.py --url http://127.0.0.1:8090 --hours 12 \
        --restart-cmd '.venv/bin/python -m server.ctl restart' --restart-every 60 \
        --watch-pid-file var/typedb/server.pid

What it does (docs/REPLAY.md has the reasoning and the AML facts behind each choice):

* Builds the workload (tam/replay/workload.py): dataset passes until ≥ 1,500 users, plus two ≈10k-message users.
* Add workers (`--adds`, default 64) each own one user at a time and send its Adds in order
  (`--per-user-concurrency`, default 1); at most `--per-dataset-cap` (48) users of one dataset are active.
* Search workers (`--searches`, default 32) ask each user's questions; `--early-share` (40%) of them are released
  while the user's Adds are still running (after a random number of acknowledged Adds), the rest after its last.
* Faults: re-send 5% of acknowledged Adds (same request_id and bytes); time out the first attempt of 1% of Adds
  client-side and retry; run `--restart-cmd` every `--restart-every` minutes under load and time it to /health 200.
* Every `--checkpoint-minutes`: a line in progress.jsonl (throughput, p50/p95/p99 per endpoint over the window
  and cumulative, statuses, errors, attempts histogram, restarts, RSS of `--watch-pid-file` processes), plus a
  sampled user_stats check of finished users.
* At the end: /admin/user_stats for every user against the acknowledged Adds, /admin/owner for every id every
  Search returned, and the Stage 1 gate (gate.json). Ctrl-C or SIGTERM stops dispatch, drains, verifies and
  writes the report; a second Ctrl-C skips verification.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import sys
import time
import traceback
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from tam import config
from tam.replay.client import AUTH_SCHEMES, TIMEOUT, AMLClient, CallResult, RetryPolicy, encode_json
from tam.replay.stats import EndpointStats, percentiles
from tam.replay.verify import classify, compare, expected_from, match_with_indeterminate
from tam.replay.workload import ORDERS, Plan, PlannedUser, build_plan, load_datasets

NOT_SENT, INFLIGHT, ACKED, FAILED = 0, 1, 2, 3
DEFAULT_DATASETS = "locomo_refined,longmemeval_s,beam_100k,beam_1m"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ok(status: Any) -> bool:
    return isinstance(status, int) and 200 <= status < 300


# ------------------------------------------------------------------------------------------------ process watch
def proc_alive(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    if Path("/proc").is_dir():
        try:
            state = stat.read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError, IndexError, PermissionError):
            return False
        return state not in ("Z", "X")
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def proc_rss_kb(pid: int) -> Optional[int]:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, ValueError, PermissionError):
        return None
    return None


class PidWatch:
    """Follows the PID in a pid file: liveness, RSS, and PID changes or deaths outside restart windows."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.pid: Optional[int] = None
        self.alive: Optional[bool] = None
        self.rss_kb: Optional[int] = None
        self.peak_rss_kb = 0
        self.events: list[dict] = []

    def read_pid(self) -> Optional[int]:
        try:
            return int(self.path.read_text().strip())
        except (FileNotFoundError, ValueError, PermissionError):
            return None

    def poll(self, elapsed_s: float, planned: bool) -> None:
        pid = self.read_pid()
        alive = pid is not None and proc_alive(pid)
        if self.alive is not None:
            if pid != self.pid:
                self.events.append({"at_elapsed_s": round(elapsed_s, 1), "event": "pid_changed", "from": self.pid,
                                    "to": pid, "planned": planned})
            elif self.alive and not alive:
                self.events.append({"at_elapsed_s": round(elapsed_s, 1), "event": "died", "pid": pid,
                                    "planned": planned})
        self.pid, self.alive = pid, alive
        self.rss_kb = proc_rss_kb(pid) if alive else None
        if self.rss_kb:
            self.peak_rss_kb = max(self.peak_rss_kb, self.rss_kb)

    def unplanned(self) -> list[dict]:
        return [e for e in self.events if not e["planned"]]

    def snapshot(self) -> dict:
        return {"pid": self.pid, "alive": self.alive,
                "rss_mb": round(self.rss_kb / 1024, 1) if self.rss_kb else None,
                "peak_rss_mb": round(self.peak_rss_kb / 1024, 1), "events": len(self.events),
                "unplanned_events": len(self.unplanned())}


# ------------------------------------------------------------------------------------------------ owner check
class OwnerChecker:
    """Resolves every id a Search returned with /admin/owner; anything not owned by the searching user counts."""

    def __init__(self, client: AMLClient, sample: float, seed: int, batch_ids: int = 500, deadline_s: float = 900):
        self.client, self.sample, self.batch_ids, self.deadline_s = client, sample, batch_ids, deadline_s
        self.rng = random.Random(f"{seed}:owner")
        self.queue: asyncio.Queue = asyncio.Queue()
        self.searches_checked = self.ids_checked = self.cross_user = self.unknown = self.errors = 0
        self.searches_skipped = self.skipped_backlog = 0
        self.by_phase: dict[str, Counter] = {}
        self.examples: list[dict] = []

    def submit(self, uid: str, ids: list[str], *, sample: Optional[float] = None, phase: str = "ingest",
               max_backlog: Optional[int] = None) -> None:
        if not ids:
            return
        sample = self.sample if sample is None else sample
        if sample < 1.0 and self.rng.random() >= sample:
            self.searches_skipped += 1
            return
        if max_backlog is not None and self.queue.qsize() >= max_backlog:
            self.skipped_backlog += 1  # steady state only: never let the checker fall hours behind
            return
        self.queue.put_nowait((uid, ids, phase))

    async def run(self) -> None:
        while True:
            item = await self.queue.get()
            batch = [item]
            n = len(item[1])
            while n < self.batch_ids and not self.queue.empty():
                nxt = self.queue.get_nowait()
                batch.append(nxt)
                n += len(nxt[1])
            try:
                await self._check(batch)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # keep checking; count it
                self.errors += 1
                self._example({"error": repr(e)[:300]})
            finally:
                for _ in batch:
                    self.queue.task_done()

    def _example(self, ex: dict) -> None:
        if len(self.examples) < 50:
            self.examples.append(ex)

    async def _check(self, batch: list[tuple[str, list[str]]]) -> None:
        ids = sorted({i for _, ids, _ in batch for i in ids})
        status, body = await self.client.owners(ids, deadline_s=self.deadline_s)
        owners = body.get("owners") if status == 200 and isinstance(body, dict) else None
        if not isinstance(owners, dict):
            self.errors += 1
            self._example({"error": f"/admin/owner HTTP {status}", "body": str(body)[:200]})
            return
        for uid, rids, phase in batch:
            self.searches_checked += 1
            counts = self.by_phase.setdefault(phase, Counter())
            counts["searches"] += 1
            for rid in rids:
                self.ids_checked += 1
                counts["ids"] += 1
                owner = owners.get(rid)
                if owner == uid:
                    continue
                if owner is None:
                    self.unknown += 1
                    counts["unknown"] += 1
                    self._example({"kind": "unknown_id", "phase": phase, "search_user": uid, "id": rid})
                else:
                    self.cross_user += 1
                    counts["cross_user"] += 1
                    self._example({"kind": "cross_user", "phase": phase, "search_user": uid, "id": rid,
                                   "owner": owner})

    async def drain(self, timeout: float) -> bool:
        try:
            await asyncio.wait_for(self.queue.join(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def snapshot(self) -> dict:
        return {"searches_checked": self.searches_checked, "searches_skipped": self.searches_skipped,
                "skipped_backlog": self.skipped_backlog, "ids_checked": self.ids_checked,
                "cross_user": self.cross_user, "unknown_ids": self.unknown, "errors": self.errors,
                "queued": self.queue.qsize(), "by_phase": {k: dict(v) for k, v in self.by_phase.items()}}


# ------------------------------------------------------------------------------------------------ scheduling
class UserState:
    __slots__ = ("user", "state", "n_acked", "early", "early_i", "late", "adds_done", "complete", "pending_dups",
                 "rng", "sampled", "next_i", "busy")

    def __init__(self, user: PlannedUser, early: list, late: list, rng: random.Random):
        self.user = user
        self.state = bytearray(len(user.adds))
        self.n_acked = 0
        self.early, self.early_i, self.late = early, 0, late
        self.adds_done = self.complete = self.sampled = False
        self.pending_dups = 0
        self.rng = rng
        self.next_i, self.busy = 0, False  # fresh users: next Add to send, one in flight

    @property
    def quiescent(self) -> bool:
        return self.adds_done and self.pending_dups == 0 and INFLIGHT not in self.state

    def adds_in(self, *states: int) -> list[tuple[str, bytes]]:
        return [(self.user.session_id(i), self.user.adds[i].digests)
                for i, s in enumerate(self.state) if s in states]


class Dispatcher:
    """Hands users to Add workers: lowest plan order first, at most `cap` active users per group."""

    def __init__(self, plan: Plan, cap: int, extend: bool, max_passes: Optional[int]):
        self.plan, self.cap, self.extend, self.max_passes = plan, cap, extend, max_passes
        self.queues: dict[str, deque] = {}
        self.active: Counter = Counter()
        self.wake = asyncio.Event()
        self.seq = 0
        self.next_pass = plan.passes + 1
        self.extension_users: list[PlannedUser] = []
        self.push(plan.users)

    def push(self, users: list[PlannedUser]) -> None:
        for u in users:
            u.order = self.seq
            self.seq += 1
            self.queues.setdefault(u.group, deque()).append(u)
        self.wake.set()  # workers waiting on a capped group may take the new users

    def _pick(self) -> Optional[PlannedUser]:
        best = None
        for group, q in self.queues.items():
            if q and self.active[group] < self.cap and (best is None or q[0].order < self.queues[best][0].order):
                best = group
        return self.queues[best].popleft() if best is not None else None

    async def next(self, stopping: asyncio.Event) -> Optional[PlannedUser]:
        while True:
            if stopping.is_set():
                return None
            user = self._pick()
            if user is not None:
                self.active[user.group] += 1
                return user
            if not any(self.queues.values()):
                if self.extend and (self.max_passes is None or self.next_pass <= self.max_passes):
                    users = self.plan.make_pass(self.next_pass)
                    self.extension_users.extend(users)
                    self.push(users)
                    self.next_pass += 1
                    continue
                return None
            self.wake.clear()
            await self.wake.wait()

    def release(self, user: PlannedUser) -> None:
        self.active[user.group] -= 1
        self.wake.set()

    def remaining(self) -> int:
        return sum(len(q) for q in self.queues.values())


class SearchJob:
    __slots__ = ("st", "qa_id", "payload", "body", "round", "priority")

    def __init__(self, st: UserState, qa_id: str, payload: dict, body: bytes):
        self.st, self.qa_id, self.payload, self.body, self.round, self.priority = st, qa_id, payload, body, 0, 1


# ------------------------------------------------------------------------------------------------ the soak
class Soak:
    def __init__(self, args: argparse.Namespace, plan: Plan, client: AMLClient, out: Path):
        self.a, self.plan, self.client, self.out = args, plan, client, out
        # add_clean: Adds without an injected client fault (no forced first-attempt timeout, no duplicate)
        self.stats = {"add": EndpointStats("add"), "add_clean": EndpointStats("add_clean"),
                      "search": EndpointStats("search"),
                      # steady state: random Searches of finished users, re-sends of acknowledged Adds
                      "steady_search": EndpointStats("steady_search"), "steady_add": EndpointStats("steady_add"),
                      # steady state: new Adds of fresh users (real writes, so restarts happen under write load)
                      "steady_fresh": EndpointStats("steady_fresh")}
        self.steady_t0: Optional[float] = None
        self.steady_t1: Optional[float] = None
        self.ingest_t1: Optional[float] = None
        self.states: dict[str, UserState] = {}
        self.dispatch = Dispatcher(plan, args.per_dataset_cap, args.extend, args.max_passes)
        self.owner = OwnerChecker(client, args.owner_sample, args.seed)
        self.pids = [PidWatch(p) for p in (args.watch_pid_file or [])]
        self.counts: Counter = Counter()
        self.faults: Counter = Counter()
        self.health: Counter = Counter()
        self.outage: Optional[dict] = None
        self.outages: list[dict] = []
        self.restarts: list[dict] = []
        self.restart_windows: list[list] = []
        self.mid_verification: list[dict] = []
        self.final_verification: Optional[dict] = None
        self.error_examples: list[dict] = []
        self.harness_errors: list[str] = []  # first tracebacks of unexpected exceptions (a harness bug)
        self.harness_error_count = 0
        self.verification_skipped: Optional[str] = None
        self.verify_errors = 0
        self.owner_unchecked = 0
        self.main_task: Optional[asyncio.Task] = None
        self.stop_reason: Optional[str] = None
        self.signals = 0
        self.setup_error: Optional[str] = None
        self.exception: Optional[str] = None
        self.final_health: Any = None
        self.phase = "starting"
        self.t0 = time.monotonic()
        self.last_cp = self.t0
        self.started_at = utc_now()
        self.stopping = asyncio.Event()
        self.hard = asyncio.Event()
        self.finishing = asyncio.Event()
        self.finished = asyncio.Event()
        self.add_slots = asyncio.Semaphore(args.adds)
        # early questions (asked while the user's Adds run) go ahead of late ones, or queueing would defer them
        self.search_queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self.search_seq = 0
        self.user_tasks: list[asyncio.Task] = []
        self.search_tasks: list[asyncio.Task] = []
        self.dup_tasks: set[asyncio.Task] = set()
        self.restart_task: Optional[asyncio.Task] = None
        self.drain_task: Optional[asyncio.Task] = None
        self.out.mkdir(parents=True, exist_ok=True)
        self.errors_fh = open(self.out / "errors.jsonl", "a", encoding="utf-8")
        self.requests_fh = open(self.out / "requests.jsonl", "a", encoding="utf-8") if args.request_log else None

    # ----------------------------------------------------------------------------------------------- control
    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def stop(self, reason: str, drain_s: float) -> None:
        if self.stopping.is_set():
            return
        self.stop_reason = reason
        self.stopping.set()
        self.dispatch.wake.set()
        print(f"[soak] stopping ({reason}) at {self.elapsed():.0f}s; draining in-flight requests for up to "
              f"{drain_s:.0f}s", flush=True)
        self.drain_task = asyncio.get_running_loop().create_task(self._drain_after(drain_s))

    async def _drain_after(self, drain_s: float) -> None:
        if not self.hard.is_set():
            try:
                await asyncio.wait_for(self.hard.wait(), drain_s)
            except asyncio.TimeoutError:
                pass
        for t in [*self.user_tasks, *self.search_tasks, *self.dup_tasks]:
            t.cancel()

    def _on_signal(self, signame: str) -> None:
        self.signals += 1
        if self.signals == 1:
            print(f"\n[soak] {signame}: stopping, then verifying; Ctrl-C again to skip verification", flush=True)
            if self.stopping.is_set():
                self.stop_reason = f"{self.stop_reason}+{signame}"
            else:
                self.stop(signame, min(self.a.drain_seconds, self.a.signal_drain_seconds))
        elif not self.hard.is_set():
            print(f"\n[soak] {signame} again: cancelling in-flight requests, skipping verification; a third "
                  f"one abandons everything and writes the report", flush=True)
            self.hard.set()
            self.stop_reason = (self.stop_reason or "") + "+hard"
        elif self.main_task is not None:
            self.stop_reason = (self.stop_reason or "") + "+abandoned"
            self.main_task.cancel()

    async def _unless_hard(self, aw: Any, timeout: Optional[float] = None) -> tuple[bool, Any]:
        """Await `aw` unless a second Ctrl-C (or the timeout) comes first; then cancel it. (finished, result)."""
        task = asyncio.ensure_future(aw)
        hard = asyncio.get_running_loop().create_task(self.hard.wait())
        done, _ = await asyncio.wait([task, hard], timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        hard.cancel()
        if task in done:
            return True, task.result()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return False, None

    async def _wait(self, event: asyncio.Event, timeout: float) -> bool:
        try:
            await asyncio.wait_for(event.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def in_restart_window(self, t: float) -> bool:
        grace = self.a.restart_grace
        return any(s <= t <= (e if e is not None else float("inf")) + grace for s, e in self.restart_windows)

    def _harness_error(self, where: str) -> None:
        self.harness_error_count += 1
        if len(self.harness_errors) < 20:
            tb = traceback.format_exc()
            self.harness_errors.append(f"{where}: {tb}")
            print(f"[soak] harness error in {where} (the gate will fail):\n{tb}", file=sys.stderr, flush=True)

    def _log(self, res: CallResult, what: str = "") -> None:
        rec = res.summary()
        if what:
            rec["what"] = what
        if self.requests_fh:
            self.requests_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if not res.ok:
            self.errors_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.errors_fh.flush()
            if len(self.error_examples) < 50:
                self.error_examples.append(rec)

    # ----------------------------------------------------------------------------------------------- main
    async def run(self) -> int:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._on_signal, sig.name)
            except (NotImplementedError, RuntimeError):
                pass
        self.main_task = asyncio.create_task(self._preflight_and_main())
        try:
            await self.main_task
        except asyncio.CancelledError:
            pass
        except Exception:
            self.exception = traceback.format_exc()
            print(self.exception, file=sys.stderr, flush=True)
        finally:
            self.finished.set()
            for t in [*self.user_tasks, *self.search_tasks, *self.dup_tasks]:
                t.cancel()
            if self.restart_task:
                self.restart_task.cancel()
        return self._finish()

    async def _preflight_and_main(self) -> None:
        if await self._preflight():
            await self._main()

    async def _preflight(self) -> bool:
        self.phase = "preflight"
        deadline = time.monotonic() + self.a.startup_timeout
        status = None
        while time.monotonic() < deadline:
            status = await self.client.health(timeout=self.a.health_timeout)
            if _ok(status) or self.stopping.is_set():
                break
            await asyncio.sleep(1.0)
        if not _ok(status):
            self.setup_error = f"/health is not 2xx after {self.a.startup_timeout}s (last: {status})"
            return False
        for w in self.pids:
            w.poll(0.0, planned=False)
            if not w.alive:
                print(f"[soak] warning: no live process in {w.path} at start", flush=True)
        if self.a.no_verify:
            return True
        probe = [f"{self.plan.run_tag}:probe-{i}" for i in range(self.owner.batch_ids)]  # a full-size batch
        status, body = await self.client.owners(probe, deadline_s=30)
        if status != 200 or not isinstance(body, dict) or not isinstance(body.get("owners"), dict) \
                or any(body["owners"].get(i) is not None for i in probe):
            self.setup_error = (f"/admin/owner answered HTTP {status} {str(body)[:200]}; start the service with "
                                f"TAM_ADMIN=1 (and the token) or pass --no-verify")
            return False
        first = self.plan.users[0]
        status, body = await self.client.user_stats(first.uid, deadline_s=30)
        if status not in (200, 404):
            self.setup_error = f"/admin/user_stats answered HTTP {status} {str(body)[:200]}"
            return False
        if status == 200 and isinstance(body, dict) and (body.get("messages") or 0) > 0:
            self.setup_error = (f"user {first.uid!r} already has {body.get('messages')} messages: run tag "
                                f"{self.plan.run_tag!r} was used before; pick another --run-tag or wipe the service")
            return False
        return True

    async def _main(self) -> None:
        loop = asyncio.get_running_loop()
        self.phase = "ingest"
        self.t0 = self.last_cp = time.monotonic()
        background = [loop.create_task(self._health_loop()), loop.create_task(self._checkpoint_loop()),
                      loop.create_task(self.owner.run())]
        if self.a.hours > 0:
            background.append(loop.create_task(self._deadline()))
        if self.a.restart_cmd and self.a.restart_every > 0:
            self.restart_task = loop.create_task(self._restart_loop())
        try:
            self.user_tasks = [loop.create_task(self._user_worker()) for _ in range(self.a.active_users)]
            self.search_tasks = [loop.create_task(self._search_worker()) for _ in range(self.a.searches)]
            await asyncio.gather(*self.user_tasks, return_exceptions=True)
            if self.dup_tasks:
                await asyncio.gather(*list(self.dup_tasks), return_exceptions=True)
            if not self.stopping.is_set():  # the ingest phase ends once its queued Searches are done too
                join = loop.create_task(self.search_queue.join())
                stop = loop.create_task(self.stopping.wait())
                await asyncio.wait([join, stop], return_when=asyncio.FIRST_COMPLETED)
                join.cancel()
                stop.cancel()
            for _ in self.search_tasks:
                self._put_search(9, None)
            await asyncio.gather(*self.search_tasks, return_exceptions=True)
            self.ingest_t1 = time.monotonic()
            if self.a.steady_state and not self.stopping.is_set():
                await self._steady()
            self.phase = "draining"
            self.finishing.set()
            await self._unless_hard(self.owner.drain(self.a.ready_timeout))
            self.owner_unchecked = self.owner.queue.qsize()
            if self.owner_unchecked:
                print(f"[soak] {self.owner_unchecked} Search results were never owner-checked", flush=True)
            if self.restart_task and not self.restart_task.done():  # let a restart in progress finish
                finished, _ = await self._unless_hard(asyncio.shield(self.restart_task),
                                                      self.a.restart_timeout + self.a.ready_timeout)
                if not finished:
                    self.restart_task.cancel()
            if self.hard.is_set():
                self.verification_skipped = "second Ctrl-C"
            elif self.a.no_verify:
                self.verification_skipped = "--no-verify"
            else:
                self.phase = "verifying"
                _, ready = await self._unless_hard(self._wait_ready(self.a.ready_timeout))
                if not ready:
                    self.verification_skipped = "service not ready (/health not 2xx) or second Ctrl-C"
                else:
                    finished, _ = await self._unless_hard(self._verify_all())
                    if not finished:
                        self.final_verification = None
                        self.verification_skipped = "second Ctrl-C during verification"
                if self.verification_skipped:
                    print(f"[soak] verification skipped: {self.verification_skipped}", flush=True)
            self.final_health = await self.client.health(timeout=self.a.health_timeout)
            for w in self.pids:
                w.poll(self.elapsed(), planned=self.in_restart_window(time.monotonic()))
        finally:
            self.finished.set()
            for t in background:
                if t.done() and not t.cancelled() and t.exception() is not None:
                    self.harness_error_count += 1
                    self.harness_errors.append(f"background task died: {t.exception()!r}")
                t.cancel()
            await asyncio.gather(*background, return_exceptions=True)

    async def _deadline(self) -> None:
        await asyncio.sleep(self.a.hours * 3600)
        self.stop("duration", self.a.drain_seconds)

    async def _wait_ready(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.hard.is_set():
            if _ok(await self.client.health(timeout=self.a.health_timeout)):
                return True
            await asyncio.sleep(1.0)
        return False

    # ----------------------------------------------------------------------------------------------- Adds
    def _schedule_questions(self, user: PlannedUser, rng: random.Random) -> tuple[list, list]:
        qs = list(user.questions)
        n_adds = len(user.adds)
        if n_adds < 2 or not qs or self.a.early_share <= 0:
            return [], qs
        k = min(len(qs), int(self.a.early_share * len(qs) + rng.random()))
        chosen = set(rng.sample(range(len(qs)), k))
        early = sorted(((rng.randint(1, n_adds - 1), qs[j]) for j in chosen), key=lambda x: x[0])
        late = [qs[j] for j in range(len(qs)) if j not in chosen]
        return early, late

    async def _user_worker(self) -> None:
        try:
            while True:
                user = await self.dispatch.next(self.stopping)
                if user is None:
                    return
                try:
                    await self._run_user(user)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self._harness_error(f"user {user.uid}")
                finally:
                    self.dispatch.release(user)
        except asyncio.CancelledError:
            return

    async def _run_user(self, user: PlannedUser) -> None:
        rng = random.Random(f"{self.a.seed}:{user.uid}")
        early, late = self._schedule_questions(user, rng)
        st = UserState(user, early, late, rng)
        self.states[user.uid] = st
        self.counts["users_started"] += 1
        n = len(user.adds)
        try:
            if self.a.per_user_concurrency <= 1:
                for i in range(n):
                    if self.stopping.is_set():
                        break
                    await self._do_add(st, i)
            else:
                sem = asyncio.Semaphore(self.a.per_user_concurrency)
                tasks: list[asyncio.Task] = []

                async def one(i: int) -> None:
                    try:
                        await self._do_add(st, i)
                    finally:
                        sem.release()

                try:
                    for i in range(n):
                        await sem.acquire()
                        if self.stopping.is_set():
                            sem.release()
                            break
                        tasks.append(asyncio.get_running_loop().create_task(one(i)))
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                    errors = [r for r in results if isinstance(r, BaseException)
                              and not isinstance(r, asyncio.CancelledError)]
                    if errors:
                        raise errors[0]
                except asyncio.CancelledError:
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
        finally:
            st.adds_done = True
            st.complete = all(s == ACKED for s in st.state)
        if not self.stopping.is_set():
            for _, q in st.early[st.early_i:]:
                self._enqueue_search(st, q, early=False)
            st.early_i = len(st.early)
            for q in st.late:
                self._enqueue_search(st, q, early=False)
            self.counts["users_completed" if st.complete else "users_finished_with_failures"] += 1

    def _fault_timeout(self, rng: random.Random) -> float:
        att = self.stats["add"].attempt_latency
        median = float(np.median(np.array(att[-200:], dtype=np.float64))) if len(att) >= 20 else 0.05
        return max(0.002, median * rng.uniform(0.1, 0.9))

    async def _do_add(self, st: UserState, i: int) -> None:
        user = st.user
        payload = user.add_payload(i, self.plan.datasets)
        body = encode_json(payload)
        fault_timeout = None
        if self.a.timeout_rate > 0 and st.rng.random() < self.a.timeout_rate:
            fault_timeout = self._fault_timeout(st.rng)
        async with self.add_slots:
            st.state[i] = INFLIGHT
            try:
                res = await self.client.add(payload, body=body, first_attempt_timeout=fault_timeout)
            except asyncio.CancelledError:
                st.state[i] = FAILED  # sent, never acknowledged: indeterminate
                self.counts["adds_cancelled"] += 1
                raise
        n_msgs = user.adds[i].n_messages
        self.stats["add"].record(res, units=n_msgs)
        if fault_timeout is None:
            self.stats["add_clean"].record(res, units=n_msgs)
        self._log(res)
        if fault_timeout is not None:
            self.faults["timeout_injected"] += 1
            if res.attempts and res.attempts[0].status == TIMEOUT:
                self.faults["timeout_triggered"] += 1
        if not res.ok:
            st.state[i] = FAILED
            self.counts["adds_failed"] += 1
            return
        st.state[i] = ACKED
        st.n_acked += 1
        self.counts["adds_acked"] += 1
        self.counts["messages_acked"] += n_msgs
        while st.early_i < len(st.early) and st.early[st.early_i][0] <= st.n_acked:
            self._enqueue_search(st, st.early[st.early_i][1], early=True)
            st.early_i += 1
        if self.a.dup_rate > 0 and st.rng.random() < self.a.dup_rate:
            st.pending_dups += 1
            task = asyncio.get_running_loop().create_task(self._dup(st, payload, body, st.rng.random()))
            self.dup_tasks.add(task)
            task.add_done_callback(self.dup_tasks.discard)

    async def _dup(self, st: UserState, payload: dict, body: bytes, u: float) -> None:
        try:
            await asyncio.sleep(u * self.a.dup_delay)
            async with self.add_slots:
                res = await self.client.add(payload, body=body)
            self.stats["add"].record(res)
            self._log(res, "duplicate")
            self.faults["dup_sent"] += 1
            self.faults["dup_ok" if res.ok else "dup_failed"] += 1
        except asyncio.CancelledError:
            self.faults["dup_cancelled"] += 1
        except Exception:
            self._harness_error("duplicate re-send")
        finally:
            st.pending_dups -= 1

    # ----------------------------------------------------------------------------------------------- Searches
    def _put_search(self, priority: int, job: Optional[SearchJob]) -> None:
        self.search_seq += 1
        self.search_queue.put_nowait((priority, self.search_seq, job))

    def _enqueue_search(self, st: UserState, q: dict, early: bool) -> None:
        payload = st.user.search_payload(q, self.a.top_k)
        job = SearchJob(st, q["qa_id"], payload, encode_json(payload))
        job.priority = 0 if early else 1
        self._put_search(job.priority, job)
        self.counts["searches_enqueued"] += 1
        self.counts["searches_enqueued_early"] += int(early)

    async def _search_worker(self) -> None:
        while True:
            try:
                _, _, job = await self.search_queue.get()
            except asyncio.CancelledError:
                return
            try:
                if job is None:
                    return
                if self.stopping.is_set():
                    self.counts["searches_dropped"] += 1
                    continue
                await self._do_search(job)
            except asyncio.CancelledError:
                self.counts["searches_cancelled"] += 1
                return
            except Exception:
                self._harness_error(f"search {job.qa_id if job else None}")
            finally:
                self.search_queue.task_done()

    async def _do_search(self, job: SearchJob) -> None:
        st = job.st
        before_last = st.n_acked < len(st.user.adds)
        res = await self.client.search(job.payload, body=job.body, key=job.qa_id)
        final = res.ok or job.round >= self.a.search_requeues or self.stopping.is_set()
        self.stats["search"].record(res, final=final)
        self._log(res, "" if final else f"requeue {job.round + 1}")
        if res.ok:
            self.counts["searches_ok"] += 1
            if before_last:
                self.counts["searches_before_last_add"] += 1
            self.owner.submit(st.user.uid, [item["id"] for item in res.body["data"]])
        elif not final:
            job.round += 1
            self.counts["searches_requeued"] += 1
            self._put_search(job.priority, job)  # to the back of its class, like a failed-record requeue
        else:
            self.counts["searches_failed"] += 1

    # ----------------------------------------------------------------------------------------------- steady state
    async def _steady(self) -> None:
        """No Add work is left but --hours is not up: keep the service loaded without growing the database.

        Search workers ask random questions of users whose Adds are all acknowledged, at full concurrency; Add
        slots re-send random acknowledged Adds (byte-identical) at --steady-add-rate per second, which must change
        nothing; restarts, checkpoints and the health and PID watch carry on. Runs until --hours or Ctrl-C.
        """
        loop = asyncio.get_running_loop()
        try:
            self._write_progress(final=False)  # closes the ingest window in progress.jsonl
        except Exception:
            self._harness_error("checkpoint")
        self.phase = "steady"
        self.steady_t0 = time.monotonic()
        questions = [(st, q) for st in self.states.values() if st.complete for q in st.user.questions]
        acked = [(st, i) for st in self.states.values() for i, v in enumerate(st.state) if v == ACKED]
        print(f"[soak] steady state at {self.elapsed():.0f}s: random Searches over {len(questions)} questions of "
              f"finished users, re-sending {len(acked)} acknowledged Adds at {self.a.steady_add_rate}/s, new Adds "
              f"of fresh users at {self.a.steady_fresh_add_rate}/s", flush=True)
        workers = []
        fresh = self.a.steady_fresh_add_rate > 0
        if questions or fresh:
            self.search_tasks = [loop.create_task(self._steady_searcher(questions, k))
                                 for k in range(self.a.searches)]
            workers.extend(self.search_tasks)
        if acked and self.a.steady_add_rate > 0:
            workers.append(loop.create_task(self._steady_resender(acked)))
        if fresh:
            workers.append(loop.create_task(self._steady_fresh(questions)))
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        else:
            await self.stopping.wait()
        if self.dup_tasks:
            await asyncio.gather(*list(self.dup_tasks), return_exceptions=True)
        self.steady_t1 = time.monotonic()

    async def _steady_searcher(self, pool: list, k: int) -> None:
        rng = random.Random(f"{self.a.seed}:steady-search:{k}")
        while not self.stopping.is_set():
            if not pool:  # only fresh users so far; their questions join once one is complete
                await self._wait(self.stopping, 1.0)
                continue
            try:
                st, q = rng.choice(pool)
                payload = st.user.search_payload(q, self.a.top_k)
                body = encode_json(payload)
                for rnd in range(1 + self.a.search_requeues):
                    res = await self.client.search(payload, body=body, key=q["qa_id"])
                    final = res.ok or rnd == self.a.search_requeues or self.stopping.is_set()
                    self.stats["steady_search"].record(res, final=final)
                    self._log(res, "steady" if final else f"steady requeue {rnd + 1}")
                    if res.ok:
                        self.counts["steady_searches_ok"] += 1
                        self.owner.submit(st.user.uid, [item["id"] for item in res.body["data"]],
                                          sample=self.a.steady_owner_sample, phase="steady", max_backlog=2000)
                        break
                    if final:
                        self.counts["steady_searches_failed"] += 1
                        break
            except asyncio.CancelledError:
                return
            except Exception:
                self._harness_error("steady search")

    async def _steady_resender(self, pool: list) -> None:
        rng = random.Random(f"{self.a.seed}:steady-add")
        interval = 1.0 / self.a.steady_add_rate
        next_t = time.monotonic()
        loop = asyncio.get_running_loop()
        while not self.stopping.is_set():
            # at most --adds in flight, so a slow service lowers the rate; never block past a stop
            acquire = loop.create_task(self.add_slots.acquire())
            stop = loop.create_task(self.stopping.wait())
            done, _ = await asyncio.wait([acquire, stop], return_when=asyncio.FIRST_COMPLETED)
            stop.cancel()
            if acquire not in done:
                acquire.cancel()
                await asyncio.gather(acquire, return_exceptions=True)
                if acquire.done() and not acquire.cancelled() and acquire.exception() is None:
                    self.add_slots.release()  # it won the race after all
                break
            if self.stopping.is_set():
                self.add_slots.release()
                break
            st, i = rng.choice(pool)
            task = loop.create_task(self._steady_resend(st, i))
            self.dup_tasks.add(task)
            task.add_done_callback(self.dup_tasks.discard)
            next_t += interval
            now = time.monotonic()
            if next_t < now - 1.0:  # fell behind (restart, slow service): do not burst to catch up
                next_t = now
            if next_t > now and await self._wait(self.stopping, next_t - now):
                break

    def _fresh_users(self, rng: random.Random):
        """Users of the passes after the last one sent (make_pass(n), n > --max-passes) as `<tag>:fresh<k>:`."""
        n, k = self.dispatch.next_pass, 1
        while True:
            users = self.plan.make_pass(n, label=f"fresh{k}")
            rng.shuffle(users)  # a mix of datasets, not the largest users first
            yield from users
            n, k = n + 1, k + 1

    async def _steady_fresh(self, pool: list) -> None:
        """New Adds at --steady-fresh-add-rate over --steady-fresh-users users, one Add in flight per user."""
        loop = asyncio.get_running_loop()
        rng = random.Random(f"{self.a.seed}:fresh")
        users = self._fresh_users(rng)
        active: list[UserState] = []
        interval = 1.0 / self.a.steady_fresh_add_rate
        next_t = time.monotonic()
        while not self.stopping.is_set():
            while len(active) < self.a.steady_fresh_users:
                user = next(users)
                st = UserState(user, [], list(user.questions), random.Random(f"{self.a.seed}:{user.uid}"))
                self.states[user.uid] = st
                self.counts["fresh_users_started"] += 1
                active.append(st)
            free = [st for st in active if not st.busy and st.next_i < len(st.user.adds)]
            if free:
                st = rng.choice(free)
                st.busy = True
                task = loop.create_task(self._fresh_add(st, st.next_i, active, pool))
                st.next_i += 1
                self.dup_tasks.add(task)  # cancelled by the drain like the other steady requests
                task.add_done_callback(self.dup_tasks.discard)
            next_t += interval
            now = time.monotonic()
            if next_t < now - 1.0:
                next_t = now
            if next_t > now and await self._wait(self.stopping, next_t - now):
                break

    async def _fresh_add(self, st: UserState, i: int, active: list, pool: list) -> None:
        user = st.user
        try:
            payload = user.add_payload(i, self.plan.datasets)
            body = encode_json(payload)
            async with self.add_slots:
                st.state[i] = INFLIGHT
                try:
                    res = await self.client.add(payload, body=body)
                except asyncio.CancelledError:
                    st.state[i] = FAILED  # sent, never acknowledged: indeterminate
                    self.counts["fresh_adds_cancelled"] += 1
                    raise
            n_msgs = user.adds[i].n_messages
            self.stats["steady_fresh"].record(res, units=n_msgs)
            self._log(res, "fresh")
            if res.ok:
                st.state[i] = ACKED
                st.n_acked += 1
                self.counts["fresh_adds_acked"] += 1
                self.counts["fresh_messages_acked"] += n_msgs
            else:
                st.state[i] = FAILED
                self.counts["fresh_adds_failed"] += 1
            if st.next_i >= len(user.adds):  # that was the user's last Add
                st.adds_done = True
                st.complete = all(v == ACKED for v in st.state)
                active.remove(st)
                self.counts["fresh_users_completed" if st.complete else "fresh_users_with_failures"] += 1
                if st.complete:
                    pool.extend((st, q) for q in user.questions)  # searchable from now on
        except asyncio.CancelledError:
            pass
        except Exception:
            self._harness_error("fresh add")
        finally:
            st.busy = False

    async def _steady_resend(self, st: UserState, i: int) -> None:
        try:
            payload = st.user.add_payload(i, self.plan.datasets)  # same dict, same bytes as the first send
            res = await self.client.add(payload, body=encode_json(payload))
            self.stats["steady_add"].record(res)
            self._log(res, "steady re-send")
            self.counts["steady_resends_ok" if res.ok else "steady_resends_failed"] += 1
        except asyncio.CancelledError:
            self.counts["steady_resends_cancelled"] += 1
        except Exception:
            self._harness_error("steady re-send")
        finally:
            self.add_slots.release()

    # ----------------------------------------------------------------------------------------------- health, restarts
    async def _health_loop(self) -> None:
        while True:
            try:
                t = time.monotonic()
                status = await self.client.health(timeout=self.a.health_timeout)
                now = time.monotonic()  # the request may have hung while a restart window opened
                planned = self.in_restart_window(t) or self.in_restart_window(now)
                ok = _ok(status)
                self.health["ok" if ok else ("fail_in_restart" if planned else "fail")] += 1
                if ok or planned:
                    self._close_outage(t)
                else:
                    if self.outage is None:
                        self.outage = {"t0": t, "at_elapsed_s": round(t - self.t0, 1), "statuses": Counter()}
                    self.outage["statuses"][str(status)] += 1
                for w in self.pids:
                    w.poll(now - self.t0, self.in_restart_window(time.monotonic()) or planned)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._harness_error("health loop")
            if await self._wait(self.finished, self.a.health_interval):
                self._close_outage(time.monotonic())
                return

    def _close_outage(self, t: float) -> None:
        if self.outage is None:
            return
        o = self.outage
        self.outage = None
        self.outages.append({"at_elapsed_s": o["at_elapsed_s"], "duration_s": round(t - o["t0"], 1),
                             "statuses": dict(o["statuses"]),
                             "counts_as_crash": t - o["t0"] >= self.a.outage_threshold})

    async def _restart_loop(self) -> None:
        every = self.a.restart_every * 60
        next_t = self.t0 + every
        n = 0
        while True:
            delay = next_t - time.monotonic()
            if delay > 0:
                stop = asyncio.get_running_loop().create_task(self.stopping.wait())
                fin = asyncio.get_running_loop().create_task(self.finishing.wait())
                await asyncio.wait([stop, fin], timeout=delay, return_when=asyncio.FIRST_COMPLETED)
                stop.cancel()
                fin.cancel()
            if self.stopping.is_set() or self.finishing.is_set():
                return
            n += 1
            await self._one_restart(n)
            next_t += every
            if next_t <= time.monotonic():
                next_t = time.monotonic() + every

    async def _one_restart(self, n: int) -> None:
        t = time.monotonic()
        window = [t, None]
        self.restart_windows.append(window)
        rec: dict[str, Any] = {"n": n, "phase": self.phase, "at_elapsed_s": round(t - self.t0, 1),
                               "started_at": utc_now()}
        print(f"[soak] restart {n}: {self.a.restart_cmd}", flush=True)
        seen = {"first_fail_s": None, "fails": 0}

        async def watch() -> None:
            while True:
                s = await self.client.health(timeout=5)
                if not _ok(s):
                    seen["fails"] += 1
                    if seen["first_fail_s"] is None:
                        seen["first_fail_s"] = round(time.monotonic() - t, 2)
                await asyncio.sleep(0.25)

        watcher = asyncio.get_running_loop().create_task(watch())
        log_path = self.out / f"restart-{n}.log"
        try:
            with open(log_path, "wb") as log:
                proc = await asyncio.create_subprocess_shell(self.a.restart_cmd, cwd=str(config.REPO_ROOT),
                                                             stdout=log, stderr=asyncio.subprocess.STDOUT,
                                                             start_new_session=True)
                try:
                    rec["exit_code"] = await asyncio.wait_for(proc.wait(), self.a.restart_timeout)
                except asyncio.TimeoutError:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)  # the process group we created for the command
                    except ProcessLookupError:
                        pass
                    await proc.wait()
                    rec["exit_code"] = "timeout"
            rec["command_s"] = round(time.monotonic() - t, 2)
            ready = None
            while time.monotonic() - t < self.a.ready_timeout:
                if _ok(await self.client.health(timeout=5)):
                    ready = time.monotonic() - t
                    break
                await asyncio.sleep(0.25)
            rec["ready_s"] = round(ready, 2) if ready is not None else None
        finally:
            watcher.cancel()
            window[1] = time.monotonic()
            rec["down_observed_at_s"] = seen["first_fail_s"]
            rec["health_failures_seen"] = seen["fails"]
            rec["log"] = str(log_path)
            self.restarts.append(rec)
        print(f"[soak] restart {n}: exit {rec.get('exit_code')}, command {rec.get('command_s')}s, ready "
              f"{rec.get('ready_s')}s, first failed /health at {rec['down_observed_at_s']}s", flush=True)

    # ----------------------------------------------------------------------------------------------- verification
    async def _verify_user(self, st: UserState, deadline_s: float = 120.0) -> dict:
        uid = st.user.uid
        if self.verify_errors >= 20:  # the admin endpoint is down: do not spend 2 minutes per user
            return {"user_id": uid, "ok": False, "kind": "error", "problems": ["skipped after 20 admin errors"]}
        status, body = await self.client.user_stats(uid, deadline_s=deadline_s)
        if status not in (200, 404):
            self.verify_errors += 1
            return {"user_id": uid, "ok": False, "kind": "error", "problems": [f"/admin/user_stats HTTP {status}"]}
        got = body if status == 200 and isinstance(body, dict) else {}
        acked = st.adds_in(ACKED)
        indeterminate = st.adds_in(INFLIGHT, FAILED)
        exp = expected_from(acked)
        ok, problems, form = compare(exp, got)
        if ok:
            return {"user_id": uid, "ok": True, "form": form}
        k = match_with_indeterminate(acked, indeterminate, got)
        if k is not None:
            return {"user_id": uid, "ok": True, "form": "with_indeterminate", "indeterminate_persisted": k}
        return {"user_id": uid, "ok": False, "kind": classify(exp, got), "problems": problems,
                "expected": exp.as_dict(), "got": {k2: got.get(k2) for k2 in
                                                   ("messages", "distinct_messages", "add_requests", "sessions",
                                                    "content_digest")},
                "indeterminate_adds": len(indeterminate)}

    async def _verify_many(self, states: list[UserState]) -> list[dict]:
        sem = asyncio.Semaphore(self.a.verify_concurrency)

        async def one(st: UserState) -> dict:
            async with sem:
                try:
                    return await self._verify_user(st)
                except Exception as e:
                    return {"user_id": st.user.uid, "ok": False, "kind": "error", "problems": [repr(e)[:300]]}

        return list(await asyncio.gather(*(one(s) for s in states)))

    async def _verify_sample(self) -> Optional[dict]:
        if self.outage is not None or self.in_restart_window(time.monotonic()):
            return {"skipped": "outage or restart in progress"}
        pool = [s for s in self.states.values() if s.quiescent and not s.sampled]
        if not pool:
            return None
        rng = random.Random(f"{self.a.seed}:sample:{len(self.mid_verification)}")
        chosen = rng.sample(pool, min(self.a.verify_sample, len(pool)))
        for s in chosen:
            s.sampled = True
        results = await self._verify_many(chosen)
        bad = [r for r in results if not r["ok"]]
        self.mid_verification.extend(bad)
        return {"users": len(results), "mismatches": len(bad), "kinds": dict(Counter(r["kind"] for r in bad))}

    async def _verify_all(self) -> None:
        states = list(self.states.values())
        print(f"[soak] verifying {len(states)} users with /admin/user_stats", flush=True)
        t = time.monotonic()
        results = await self._verify_many(states)
        bad = [r for r in results if not r["ok"]]
        self.final_verification = {
            "users": len(results), "ok": len(results) - len(bad),
            "ok_with_indeterminate": sum(1 for r in results if r.get("form") == "with_indeterminate"),
            "mismatches": len(bad), "kinds": dict(Counter(r["kind"] for r in bad)),
            "digest_forms": dict(Counter(r.get("form") for r in results if r["ok"])),
            "examples": bad[:50], "seconds": round(time.monotonic() - t, 1)}
        print(f"[soak] verification: {self.final_verification['ok']}/{len(results)} users match, "
              f"{len(bad)} mismatches {self.final_verification['kinds']}", flush=True)

    # ----------------------------------------------------------------------------------------------- reporting
    async def _checkpoint_loop(self) -> None:
        period = self.a.checkpoint_minutes * 60
        while True:
            if await self._wait(self.finished, period):
                return
            sampled = None
            if self.a.verify_sample > 0 and not self.a.no_verify:
                try:
                    sampled = await self._verify_sample()
                except Exception as e:
                    sampled = {"error": repr(e)[:200]}
            try:
                self._write_progress(final=False, sampled=sampled)
            except Exception:
                self._harness_error("checkpoint")

    def _progress(self, final: bool, sampled: Optional[dict]) -> dict:
        now = time.monotonic()
        window_s, elapsed = now - self.last_cp, now - self.t0
        self.last_cp = now
        inflight = sum(st.state.count(INFLIGHT) for st in self.states.values() if not st.adds_done)
        return {
            "t": utc_now(), "elapsed_s": round(elapsed, 1), "window_s": round(window_s, 1), "final": final,
            "phase": self.phase,
            "users": {"planned_base": len(self.plan.users), "extension": len(self.dispatch.extension_users),
                      "started": self.counts["users_started"], "completed": self.counts["users_completed"],
                      "finished_with_failures": self.counts["users_finished_with_failures"],
                      "waiting": self.dispatch.remaining()},
            "adds": {"acked": self.counts["adds_acked"], "failed": self.counts["adds_failed"],
                     "cancelled": self.counts["adds_cancelled"], "messages_acked": self.counts["messages_acked"],
                     "inflight": inflight, **self.stats["add"].snapshot(window_s, elapsed),
                     "without_injected_faults": {
                         k: v for k, v in self.stats["add_clean"].snapshot(window_s, elapsed).items()
                         if k in ("window", "cumulative")}},
            "searches": {"enqueued": self.counts["searches_enqueued"], "ok": self.counts["searches_ok"],
                         "failed": self.counts["searches_failed"], "requeued": self.counts["searches_requeued"],
                         "dropped": self.counts["searches_dropped"], "queued": self.search_queue.qsize(),
                         "before_last_add": self.counts["searches_before_last_add"],
                         **self.stats["search"].snapshot(window_s, elapsed)},
            "faults": dict(self.faults),
            "restarts": [{k: r.get(k) for k in ("n", "at_elapsed_s", "exit_code", "command_s", "ready_s")}
                         for r in self.restarts],
            "health": {**dict(self.health), "outages": len(self.outages) + (1 if self.outage else 0)},
            "processes": {str(w.path): w.snapshot() for w in self.pids},
            "owner_check": self.owner.snapshot(),
            "sampled_verification": sampled,
            "steady": self._steady_progress(now, window_s),
        }

    def _steady_progress(self, now: float, window_s: float) -> Optional[dict]:
        if self.steady_t0 is None:
            return None
        end = self.steady_t1 or now
        span, win = end - self.steady_t0, min(window_s, end - self.steady_t0)
        c = self.counts
        return {"started_at_elapsed_s": round(self.steady_t0 - self.t0, 1), "elapsed_s": round(span, 1),
                "searches": {"ok": c["steady_searches_ok"], "failed": c["steady_searches_failed"],
                             **self.stats["steady_search"].snapshot(win, span)},
                "resends": {"ok": c["steady_resends_ok"], "failed": c["steady_resends_failed"],
                            "cancelled": c["steady_resends_cancelled"],
                            **self.stats["steady_add"].snapshot(win, span)},
                "fresh": {"users_started": c["fresh_users_started"], "users_completed": c["fresh_users_completed"],
                          "adds_acked": c["fresh_adds_acked"], "adds_failed": c["fresh_adds_failed"],
                          "adds_cancelled": c["fresh_adds_cancelled"], "messages_acked": c["fresh_messages_acked"],
                          **self.stats["steady_fresh"].snapshot(win, span)},
                "owner_check": dict(self.owner.by_phase.get("steady", {}))}

    def _write_progress(self, final: bool, sampled: Optional[dict] = None) -> dict:
        rec = self._progress(final, sampled)
        with open(self.out / "progress.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        a, s = rec["adds"], rec["searches"]
        aw, sw = a["window"], s["window"]
        rss = " ".join(f"rss={p['rss_mb']}MB" for p in rec["processes"].values() if p.get("rss_mb"))
        st = rec.get("steady")
        if st and rec["phase"] == "steady":
            ss, sr, sf = st["searches"], st["resends"], st["fresh"]
            print(f"[soak {rec['elapsed_s']:>8.0f}s] steady {st['elapsed_s']:.0f}s | searches ok {ss['ok']} fail "
                  f"{ss['failed']} ({ss['window']['per_s']}/s, p99 {ss['window']['latency_s'].get('p99', '-')}) | "
                  f"re-sends ok {sr['ok']} fail {sr['failed']} ({sr['window']['per_s']}/s, p99 "
                  f"{sr['window']['latency_s'].get('p99', '-')}) | fresh ok {sf['adds_acked']} fail "
                  f"{sf['adds_failed']} (p99 {sf['window']['latency_s'].get('p99', '-')}) | restarts "
                  f"{len(self.restarts)} | owner x-user {self.owner.cross_user} {rss}".rstrip(), flush=True)
            return rec
        print(f"[soak {rec['elapsed_s']:>8.0f}s] users {rec['users']['started']}/{rec['users']['completed']} "
              f"adds ok {a['acked']} fail {a['failed']} ({aw['per_s']}/s, p99 {aw['latency_s'].get('p99', '-')}) | "
              f"searches ok {s['ok']} fail {s['failed']} q {s['queued']} ({sw['per_s']}/s, p99 "
              f"{sw['latency_s'].get('p99', '-')}) | restarts {len(self.restarts)} | owner x-user "
              f"{self.owner.cross_user} {rss}".rstrip(), flush=True)
        return rec

    def gate(self) -> dict:
        a = self.a
        crit: list[dict] = []

        def add(name: str, passed: Optional[bool], shown: str, value: Any, threshold: str, detail: str) -> None:
            crit.append({"name": name, "pass": passed, "shown": shown, "value": value, "threshold": threshold,
                         "detail": detail})

        unplanned_pid = [e | {"pid_file": str(w.path)} for w in self.pids for e in w.unplanned()]
        long_outages = [o for o in self.outages if o["counts_as_crash"]]
        end_down = self.final_health is not None and not _ok(self.final_health)
        add("no_crash", not unplanned_pid and not long_outages and not end_down,
            f"{len(unplanned_pid)} PID events, {len(long_outages)} outages, /health at end {self.final_health}",
            {"unplanned_pid_events": unplanned_pid[:20], "unplanned_outages": long_outages[:20],
             "health_at_end": self.final_health},
            "0 / 0 / 2xx",
            f"watched PIDs never die or change outside a restart window (+{a.restart_grace:.0f}s grace); /health "
            f"never fails for {a.outage_threshold:.0f}s or more outside one; /health 2xx at the end")

        failed = {"adds_failed": self.counts["adds_failed"], "searches_failed": self.counts["searches_failed"],
                  "duplicate_resends_failed": self.faults["dup_failed"],
                  "steady_searches_failed": self.counts["steady_searches_failed"],
                  "steady_resends_failed": self.counts["steady_resends_failed"],
                  "steady_fresh_adds_failed": self.counts["fresh_adds_failed"]}
        add("no_failed_requests", sum(failed.values()) == 0,
            f"{failed['adds_failed'] + failed['steady_fresh_adds_failed']} Adds, "
            f"{failed['searches_failed']} Searches, "
            f"{failed['duplicate_resends_failed'] + failed['steady_resends_failed']} re-sends, "
            f"{failed['steady_searches_failed']} steady Searches", failed, "0",
            "every Add (after up to 32 attempts) and Search (6 attempts x requeues) ended in a valid 200; AML "
            "fails the stage otherwise")

        fv = self.final_verification
        mid_bad = len(self.mid_verification)
        if fv is None:
            why = self.verification_skipped or self.setup_error or "harness error"
            add("no_lost_or_duplicated_write", False, f"not verified: {why}", None, "0",
                f"not verified ({why})")
        else:
            add("no_lost_or_duplicated_write", fv["mismatches"] == 0 and mid_bad == 0,
                f"{fv['users']} users, {fv['mismatches']} mismatches {fv['kinds'] or ''}".rstrip()
                + (f", {mid_bad} at checkpoints" if mid_bad else ""),
                {"users_verified": fv["users"], "mismatches": fv["mismatches"], "kinds": fv["kinds"],
                 "sampled_mismatches": mid_bad, "ok_with_indeterminate": fv["ok_with_indeterminate"]}, "0",
                "/admin/user_stats of every user equals its acknowledged Adds: messages, add_requests, sessions, "
                "content_digest")

        o = self.owner
        exercised = o.ids_checked > 0
        unchecked = self.owner_unchecked or o.queue.qsize()
        add("no_cross_user_row", exercised and o.cross_user == 0 and o.unknown == 0 and o.errors == 0
            and unchecked == 0,
            f"{o.ids_checked} ids, {o.cross_user} cross-user, {o.unknown} unknown, {o.errors} errors"
            + (f", {unchecked} unchecked" if unchecked else ""),
            {"ids_checked": o.ids_checked, "searches_checked": o.searches_checked, "cross_user": o.cross_user,
             "unknown_ids": o.unknown, "owner_errors": o.errors, "searches_unchecked": unchecked}, "0",
            "every id returned by every checked Search is owned by the searching user (/admin/owner)"
            + ("" if exercised else "; not exercised: no ids checked")
            + (f"; {unchecked} Search results were never checked" if unchecked else ""))

        sp99, ap99, all99 = self.stats["search"].p99(), self.stats["add_clean"].p99(), self.stats["add"].p99()
        add("search_p99_s", sp99 is not None and sp99 < a.gate_search_p99, f"{sp99}", sp99,
            f"< {a.gate_search_p99:g}", "end to end per Search round, retry waits and restart windows included")
        add("add_p99_s", ap99 is not None and ap99 < a.gate_add_p99,
            f"{ap99} (all Adds incl. injected faults: {all99})", {"p99": ap99, "p99_all_adds": all99},
            f"< {a.gate_add_p99:g}",
            "end to end per Add, retry waits and restart windows included; Adds whose first attempt the soak "
            "timed out on purpose, and duplicate re-sends, are left out of the gated figure")
        if self.steady_t0 is not None:
            ss99 = self.stats["steady_search"].p99()
            re99, fr99 = self.stats["steady_add"].p99(), self.stats["steady_fresh"].p99()
            add("steady_search_p99_s", None if ss99 is None else ss99 < a.gate_search_p99, f"{ss99}", ss99,
                f"< {a.gate_search_p99:g}", "steady state: random Searches of finished users, end to end")
            seen = [x for x in (re99, fr99) if x is not None]
            add("steady_add_p99_s", None if not seen else all(x < a.gate_add_p99 for x in seen),
                f"fresh {fr99}, re-sends {re99}", {"fresh_p99": fr99, "resends_p99": re99},
                f"< {a.gate_add_p99:g} each",
                "steady state, end to end with restart windows: new Adds of fresh users (real writes) and "
                "re-sends of acknowledged Adds, each held to the Add budget")

        readies = [r.get("ready_s") for r in self.restarts]
        went_down = [r for r in self.restarts if r.get("down_observed_at_s") is not None]
        if readies:
            worst = None if any(r is None for r in readies) else max(readies)
            add("restart_ready_s", worst is not None and worst < a.gate_restart_ready and bool(went_down),
                f"max {worst} over {len(readies)} restarts, {len(went_down)} seen down",
                {"max": worst, "all": readies, "restarts_seen_down": len(went_down)}, f"< {a.gate_restart_ready:g}",
                "restart command start to the first 2xx /health"
                + ("" if went_down else "; /health never failed during any restart: is the command restarting "
                                        "anything, and does /health check TypeDB?"))
        else:
            why = "no --restart-cmd" if not (a.restart_cmd and a.restart_every > 0) else "no restart happened"
            add("restart_ready_s", None if a.restart_optional else False, f"not exercised ({why})", None,
                f"< {a.gate_restart_ready:g}",
                f"not exercised ({why}); the Stage 1 gate needs restarts under load"
                + (" (accepted: --restart-optional)" if a.restart_optional else
                   "; pass --restart-cmd and --restart-every, or --restart-optional for a run without them"))
        harness = ([self.exception] if self.exception else []) + self.harness_errors
        passed = (all(c["pass"] for c in crit if c["pass"] is not None) and self.setup_error is None
                  and not harness)
        return {"pass": passed, "criteria": crit, "phases": self._phases(), "stop_reason": self.stop_reason,
                "setup_error": self.setup_error,
                "harness_errors": len(harness) + max(0, self.harness_error_count - len(self.harness_errors)),
                "harness_exception": harness[0].strip().splitlines()[-1] if harness else None}

    def _phases(self) -> dict:
        """Ingest (Adds of the workload and their questions) and steady state, reported separately."""
        end = time.monotonic()
        ingest_end = self.ingest_t1 or end
        c = self.counts
        restarts = Counter(r.get("phase") for r in self.restarts)
        out = {"ingest": {
            "elapsed_s": round(ingest_end - self.t0, 1), "users_started": c["users_started"],
            "adds_acked": c["adds_acked"], "adds_failed": c["adds_failed"], "messages_acked": c["messages_acked"],
            "add_latency_s": percentiles(self.stats["add_clean"].latency),
            "add_latency_all_s": percentiles(self.stats["add"].latency),
            "searches_ok": c["searches_ok"], "searches_failed": c["searches_failed"],
            "search_latency_s": percentiles(self.stats["search"].latency),
            "restarts": restarts.get("ingest", 0), "owner_check": dict(self.owner.by_phase.get("ingest", {}))},
            "steady": None}
        if self.steady_t0 is not None:
            span = (self.steady_t1 or end) - self.steady_t0
            out["steady"] = {
                "elapsed_s": round(span, 1),
                "searches_ok": c["steady_searches_ok"], "searches_failed": c["steady_searches_failed"],
                "searches_per_s": round(c["steady_searches_ok"] / span, 3) if span > 0 else None,
                "search_latency_s": percentiles(self.stats["steady_search"].latency),
                "resends_ok": c["steady_resends_ok"], "resends_failed": c["steady_resends_failed"],
                "resends_per_s": round(c["steady_resends_ok"] / span, 3) if span > 0 else None,
                "resend_latency_s": percentiles(self.stats["steady_add"].latency),
                "restarts": restarts.get("steady", 0), "owner_check": dict(self.owner.by_phase.get("steady", {})),
                "fresh": {"users_started": c["fresh_users_started"], "users_completed": c["fresh_users_completed"],
                          "adds_acked": c["fresh_adds_acked"], "adds_failed": c["fresh_adds_failed"],
                          "adds_cancelled": c["fresh_adds_cancelled"], "messages_acked": c["fresh_messages_acked"],
                          "adds_per_s": round(c["fresh_adds_acked"] / span, 3) if span > 0 else None,
                          "add_latency_s": percentiles(self.stats["steady_fresh"].latency),
                          "attempts_hist": {str(k): v for k, v in
                                            sorted(self.stats["steady_fresh"].attempts_hist.items())},
                          "statuses": dict(self.stats["steady_fresh"].status)}}
        return out

    def _finish(self) -> int:
        self.phase = "done"
        last = self._write_progress(final=True)
        gate = self.gate()
        ss = self.counts["searches_ok"]
        report = {
            "started_at": self.started_at, "finished_at": utc_now(), "elapsed_s": round(self.elapsed(), 1),
            "url": self.client.base_url, "stop_reason": self.stop_reason, "setup_error": self.setup_error,
            "exception": self.exception,
            "workload": {"base": self.plan.size(), "extension_users": len(self.dispatch.extension_users),
                         "users_started": self.counts["users_started"],
                         "users_completed": self.counts["users_completed"],
                         "adds_acked": self.counts["adds_acked"], "messages_acked": self.counts["messages_acked"],
                         "searches_ok": ss,
                         "fresh_users_started": self.counts["fresh_users_started"],
                         "fresh_adds_acked": self.counts["fresh_adds_acked"],
                         "fresh_messages_acked": self.counts["fresh_messages_acked"],
                         "searches_before_last_add_share": round(self.counts["searches_before_last_add"] / ss, 3)
                         if ss else None},
            "last_progress": last, "faults": dict(self.faults), "restarts": self.restarts,
            "outages": self.outages, "process_events": {str(w.path): w.events for w in self.pids},
            "verification": self.final_verification, "sampled_mismatches": self.mid_verification[:50],
            "owner_check": {**self.owner.snapshot(), "examples": self.owner.examples},
            "error_examples": self.error_examples, "harness_errors": self.harness_errors[:20], "gate": gate,
        }
        (self.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        (self.out / "gate.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False))
        self.errors_fh.close()
        if self.requests_fh:
            self.requests_fh.close()
        print_gate(gate, self.out)
        if self.setup_error:
            print(f"[soak] setup error: {self.setup_error}", flush=True)
            return 2
        return 0 if gate["pass"] else 1


def print_gate(gate: dict, out: Path) -> None:
    print("\nStage 1 gate", flush=True)
    print(f"{'criterion':<28} {'result':<6} {'value':<58} threshold")
    for c in gate["criteria"]:
        res = "SKIP" if c["pass"] is None else ("PASS" if c["pass"] else "FAIL")
        print(f"{c['name']:<28} {res:<6} {c['shown'][:58]:<58} {c['threshold']}")
    if gate.get("setup_error"):
        print(f"setup error: {gate['setup_error']}")
    if gate.get("harness_exception"):
        print(f"harness exception: {gate['harness_exception']}")
    print(f"gate: {'PASS' if gate['pass'] else 'FAIL'}  (stop: {gate.get('stop_reason')}; report {out})\n",
          flush=True)


# ------------------------------------------------------------------------------------------------ CLI
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("service")
    g.add_argument("--url", default=os.environ.get("TAM_SERVICE_URL", "http://127.0.0.1:8090"))
    g.add_argument("--auth", choices=AUTH_SCHEMES, default="bearer")
    g.add_argument("--token", default=os.environ.get("TAM_SERVICE_TOKEN"),
                   help="service token (default $TAM_SERVICE_TOKEN)")
    g = p.add_argument_group("workload")
    g.add_argument("--datasets", default=DEFAULT_DATASETS,
                   help="comma-separated prepared dataset names (or directories)")
    g.add_argument("--data-dir", default=str(config.DATA_DIR / "prepared"))
    g.add_argument("--max-users-per-dataset", type=int, default=None, help="take only the first N users (smoke)")
    g.add_argument("--min-users", type=int, default=1500, help="replay passes until at least this many users")
    g.add_argument("--big-users", type=int, default=2)
    g.add_argument("--big-messages", type=int, default=10_000)
    g.add_argument("--big-source", default="beam_1m")
    g.add_argument("--order", choices=ORDERS, default="largest-first")
    g.add_argument("--run-tag", default=None, help="id prefix for this run (default soak<timestamp>)")
    g.add_argument("--opaque-ids", action="store_true", help="send u_/s_/r_<sha256> ids like AML Cycle 2")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--plan-only", action="store_true", help="print the workload size and exit")
    g = p.add_argument_group("load")
    g.add_argument("--hours", type=float, default=12.0, help="run length; 0 = run the base workload once")
    g.add_argument("--no-extend", dest="extend", action="store_false",
                   help="stop when the base workload is done instead of adding passes until --hours")
    g.add_argument("--max-passes", type=int, default=None, help="cap on passes including extension passes")
    g.add_argument("--adds", type=int, default=64, help="Add requests in flight (AML max_add_concurrency)")
    g.add_argument("--searches", type=int, default=32, help="Search workers")
    g.add_argument("--active-users", type=int, default=None, help="users with Adds in progress (default --adds)")
    g.add_argument("--per-user-concurrency", type=int, default=1, help="Adds of one user in flight at once")
    g.add_argument("--per-dataset-cap", type=int, default=48, help="active users per dataset (AML Cycle 1: 48)")
    g.add_argument("--top-k", type=int, default=100)
    g.add_argument("--early-share", type=float, default=0.4, help="share of questions asked before the last Add")
    g.add_argument("--search-requeues", type=int, default=3, help="failed Search rounds re-queued (Cycle 1: 3)")
    g.add_argument("--steady-state", action=argparse.BooleanOptionalAction, default=None,
                   help="once no Add work is left and --hours is not up, keep loading without growing the database "
                        "(default: on when --max-passes is set)")
    g.add_argument("--steady-add-rate", type=float, default=20.0,
                   help="steady state: re-sends of acknowledged Adds per second")
    g.add_argument("--steady-owner-sample", type=float, default=0.2,
                   help="steady state: share of Searches whose ids are owner-checked")
    g.add_argument("--steady-fresh-add-rate", type=float, default=0.5,
                   help="steady state: new Adds per second for fresh users (writes under restarts); 0 = none")
    g.add_argument("--steady-fresh-users", type=int, default=4,
                   help="steady state: fresh users written at once, one Add in flight each")
    g = p.add_argument_group("faults")
    g.add_argument("--dup-rate", type=float, default=0.05, help="re-send this share of acknowledged Adds")
    g.add_argument("--dup-delay", type=float, default=2.0, help="max seconds before a duplicate re-send")
    g.add_argument("--timeout-rate", type=float, default=0.01,
                   help="share of Adds whose first attempt is timed out client-side, then retried")
    g.add_argument("--restart-cmd", default=None, help="shell command run from the repo root, e.g. "
                   "'.venv/bin/python -m server.ctl restart'")
    g.add_argument("--restart-every", type=float, default=0.0, help="minutes between restarts (0 = never)")
    g.add_argument("--restart-timeout", type=float, default=600.0, help="kill the restart command after this")
    g.add_argument("--ready-timeout", type=float, default=900.0, help="give up waiting for /health after this")
    g.add_argument("--restart-grace", type=float, default=30.0,
                   help="seconds after ready during which PID changes and failed /health are expected")
    g.add_argument("--watch-pid-file", action="append", default=[], help="pid file to watch (repeatable)")
    g.add_argument("--restart-optional", action="store_true",
                   help="let the gate pass without any restart (the Stage 1 gate itself requires restarts)")
    g = p.add_argument_group("reporting and verification")
    g.add_argument("--checkpoint-minutes", type=float, default=5.0)
    g.add_argument("--verify-sample", type=int, default=25, help="finished users checked per checkpoint")
    g.add_argument("--verify-concurrency", type=int, default=16)
    g.add_argument("--owner-sample", type=float, default=1.0, help="share of Searches whose ids are resolved")
    g.add_argument("--no-verify", action="store_true", help="skip admin checks (the gate then fails)")
    g.add_argument("--request-log", action="store_true", help="write every request to requests.jsonl")
    g.add_argument("--out", default=None, help="output directory (default runs/soak/<timestamp>)")
    g = p.add_argument_group("timing")
    g.add_argument("--time-scale", type=float, default=1.0,
                   help="multiply AML's retry waits (backoff, Retry-After) by this; tests use 0.01")
    g.add_argument("--request-timeout", type=float, default=1800.0, help="per-attempt timeout (AML: 1,800 s)")
    g.add_argument("--health-interval", type=float, default=5.0)
    g.add_argument("--health-timeout", type=float, default=10.0)
    g.add_argument("--outage-threshold", type=float, default=30.0,
                   help="seconds of failed /health outside a restart window that count as a crash")
    g.add_argument("--startup-timeout", type=float, default=60.0)
    g.add_argument("--drain-seconds", type=float, default=300.0, help="in-flight grace at the end of --hours")
    g.add_argument("--signal-drain-seconds", type=float, default=30.0, help="in-flight grace after Ctrl-C")
    g = p.add_argument_group("gate")
    g.add_argument("--gate-search-p99", type=float, default=30.0)
    g.add_argument("--gate-add-p99", type=float, default=60.0)
    g.add_argument("--gate-restart-ready", type=float, default=300.0)
    a = p.parse_args(argv)
    if a.active_users is None:
        a.active_users = a.adds
    if a.hours <= 0:
        a.extend = False
    if a.steady_state is None:
        a.steady_state = a.max_passes is not None and a.hours > 0
    elif a.steady_state and a.hours <= 0:
        p.error("--steady-state needs --hours (it runs until the time is up)")
    if a.run_tag is None:
        a.run_tag = "soak" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return a


def main(argv: Optional[list[str]] = None) -> int:
    a = parse_args(argv)
    t = time.time()
    datasets = load_datasets([d.strip() for d in a.datasets.split(",") if d.strip()], Path(a.data_dir),
                             a.max_users_per_dataset)
    plan = build_plan(datasets, min_users=a.min_users, big_users=a.big_users, big_messages=a.big_messages,
                      big_source=a.big_source, order=a.order, run_tag=a.run_tag, opaque=a.opaque_ids, seed=a.seed,
                      max_passes=a.max_passes)
    size = plan.size()
    print(f"[soak] workload ({time.time() - t:.1f}s to index): {size['users']} users "
          f"({size['passes']} passes + {len(size['big_users'])} big), {size['adds']} Adds, {size['messages']} "
          f"messages, {size['questions']} questions", flush=True)
    for g, row in size["by_group"].items():
        print(f"         {g:<16} {row}", flush=True)
    for b in size["big_users"]:
        print(f"         big user {b['user_id']}: {b['adds']} Adds, {b['messages']} messages, "
              f"{b['sessions']} sessions, {b['questions']} questions", flush=True)
    if a.plan_only:
        print(json.dumps(size, indent=2))
        return 0
    out = Path(a.out) if a.out else config.RUNS_DIR / "soak" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(a).items() if k != "token"}
    cfg["token_set"] = bool(a.token)
    (out / "config.json").write_text(json.dumps({"args": cfg, "workload": size}, indent=2, ensure_ascii=False))
    print(f"[soak] {a.url} for {a.hours}h, adds {a.adds} searches {a.searches} per-user {a.per_user_concurrency}, "
          f"max passes {a.max_passes}, steady state {'on' if a.steady_state else 'off'}, output {out}", flush=True)

    async def go() -> int:
        policy = RetryPolicy(time_scale=a.time_scale, request_timeout=a.request_timeout)
        async with AMLClient(a.url, auth_scheme=a.auth, token=a.token, policy=policy,
                             max_connections=a.adds + a.searches + 64) as client:
            return await Soak(a, plan, client, out).run()

    try:
        return asyncio.run(go())
    finally:
        for d in datasets:
            d.close()


if __name__ == "__main__":
    sys.exit(main())
