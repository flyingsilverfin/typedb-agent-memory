"""SM1 shared helpers: constants, the power-guard gate, a work-seconds ledger with caps that carry across restarts,
and the chat wrapper that logs every call (tokens, seconds, tokens/s, thinking size) to var/sm1/calls/<task>.jsonl.
No dataset text is written outside var/sm1/."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from tam import config
from tam.tier1.backends import CachedChat, CallCache, OllamaNative

ROOT = config.REPO_ROOT
VAR, RUNS = ROOT / "var" / "sm1", ROOT / "runs" / "sm1"
STRONG = "qwen3.8:27b"
SEED = 20261201
BATTERY = Path("/opt/project/battery.log")
STALE_S = 600.0
STALL_CALL_S = 900.0   # a single call whose Ollama-side time exceeds this is a stall, logged and not counted as work


# ------------------------------------------------------------------------------------------------ power guard gate
def guard_status() -> tuple[bool, str]:
    """The gate the task requires before ANY Mac chat-model call. Read-only: never starts or stops the guard."""
    try:
        pid = int((ROOT / "var/power_guard.pid").read_text().strip())
    except Exception as e:  # noqa: BLE001
        return False, "no readable var/power_guard.pid: %r" % e
    try:
        st = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except Exception:  # noqa: BLE001
        return False, "guard pid %d is not alive" % pid
    if st == "Z":
        return False, "guard pid %d is a zombie" % pid
    if "power_guard.sh" not in cmd:
        return False, "pid %d is not power_guard.sh (%s)" % (pid, cmd[:60])
    state = (ROOT / "var/power_state").read_text().strip() if (ROOT / "var/power_state").exists() else ""
    if state != "running":
        return False, "var/power_state is %r, not 'running'" % state
    try:
        last = BATTERY.read_text().strip().splitlines()[-1]
        ts = datetime.strptime(last.split()[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except Exception as e:  # noqa: BLE001
        return False, "cannot read battery.log: %r" % e
    age = (datetime.now(timezone.utc) - ts).total_seconds()
    if age > STALE_S:
        return False, "battery.log last line is %.0f s old (limit %.0f)" % (age, STALE_S)
    return True, "ok (guard pid %d, state running, battery line %.0f s old)" % (pid, age)


class GateClosed(RuntimeError):
    pass


def require_gate():
    ok, why = guard_status()
    if not ok:
        raise GateClosed(why)
    return why


# ------------------------------------------------------------------------------------------------ ledger
class Ledger:
    """Work seconds per task, persisted after every call (runs/sm1/compute.json), so caps carry across restarts."""

    def __init__(self, path: Path = RUNS / "compute.json"):
        self.path = path
        self.lock = threading.Lock()

    def read(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def total(self, phase: str | None = None) -> float:
        d = self.read()
        return sum(v["work_s"] for k, v in d.items() if phase is None or v.get("phase") == phase)

    def task(self, task: str) -> float:
        return self.read().get(task, {}).get("work_s", 0.0)

    def add(self, task: str, phase: str, work_s: float, stalled_s: float = 0.0):
        with self.lock:
            d = self.read()
            e = d.setdefault(task, {"phase": phase, "work_s": 0.0, "stalled_s": 0.0, "calls": 0, "cached_calls": 0})
            e["work_s"] = round(e["work_s"] + work_s, 2)
            e["stalled_s"] = round(e["stalled_s"] + stalled_s, 2)
            e["calls"] += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(d, indent=1))

    def add_cached(self, task: str):
        with self.lock:
            d = self.read()
            if task in d:
                d[task]["cached_calls"] += 1
                self.path.write_text(json.dumps(d, indent=1))


def work_of(comp) -> tuple[float, float]:
    if comp.cached:
        return 0.0, 0.0
    m = comp.meta or {}
    s = m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)
    return (0.0, s) if s > STALL_CALL_S else (s, 0.0)


class Strong:
    """qwen3.8:27b through Ollama native chat, cached, serialised, gate-checked before every uncached call."""

    def __init__(self, task: str, phase: str, think: bool, cap_s: float | None, cache: Path = VAR / "llm_calls.sqlite",
                 model: str = STRONG, gate: bool = True):
        self.task, self.phase, self.think, self.cap_s, self.gate = task, phase, think, cap_s, gate
        self.ledger = Ledger()
        self.chat = CachedChat(OllamaNative(model, config.MODEL_URL, timeout=1800.0, attempts=2), CallCache(cache),
                               threading.Semaphore(1))
        (VAR / "calls").mkdir(parents=True, exist_ok=True)

    def over_cap(self) -> bool:
        return self.cap_s is not None and self.ledger.task(self.task) >= self.cap_s

    def ask(self, key: str, messages: list[dict], *, max_tokens: int, json_mode: bool = False) -> dict:
        """One call. Returns dict(text, cached, work_s, prompt_tokens, completion_tokens, tok_s, think_chars, finish)."""
        params = dict(max_tokens=max_tokens, json_mode=json_mode, think=self.think, temperature=0.0)
        hit = self.chat.cache.get(self._key(messages, params))
        if hit is None:
            if self.gate:
                require_gate()
            if self.over_cap():
                raise CapReached(self.task)
        t0 = time.time()
        c = self.chat.complete(messages, max_tokens=max_tokens, json_mode=json_mode, think=self.think, temperature=0.0)
        w, st = work_of(c)
        m = c.meta or {}
        ev = m.get("eval_s", 0.0)
        rec = {"key": key, "task": self.task, "think": self.think, "cached": c.cached, "work_s": round(w, 2),
               "stalled_s": round(st, 2), "wall_s": round(time.time() - t0, 2), "prompt_tokens": c.prompt_tokens,
               "completion_tokens": c.completion_tokens, "load_s": m.get("load_s"), "prefill_s": m.get("prompt_eval_s"),
               "eval_s": ev, "tok_s": round(c.completion_tokens / ev, 2) if ev else None,
               "prefill_tok_s": round(c.prompt_tokens / m["prompt_eval_s"], 1) if m.get("prompt_eval_s") else None,
               "think_chars": m.get("thinking_chars", 0), "finish": c.finish_reason, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(VAR / "calls" / f"{self.task}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if c.cached:
            self.ledger.add_cached(self.task)
        else:
            self.ledger.add(self.task, self.phase, w, st)
        rec["text"] = c.text
        return rec

    def _key(self, messages, params):
        return CallCache.key(self.chat.identity(), messages, params)


class CapReached(RuntimeError):
    pass


def jsonl_load(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def jsonl_append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def file_sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
