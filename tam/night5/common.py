"""NIGHT5 shared helpers (VG2, EV2): stall-protected chat (client timeout 600 s, 2 retries, stalls logged, stalled time excluded from the compute counter)
and a multi-arm changed-prompt runner with per-arm reader budgets. Reuses tam.night4 / tam.night3 unchanged."""
from __future__ import annotations

import json
import time
from pathlib import Path

from tam import config
from tam.night3 import common as N
from tam.night3.common import ROOT, boot_ci, load_rows, log  # noqa: F401
from tam.night4 import common as C
from tam.tier1.backends import CachedChat, CallCache, OllamaNative
from tam.tier1.run import RunSpec, items_sha256, judge_question, read_question

CACHE = ROOT / "var" / "night5" / "llm_calls.sqlite"
STALLS = ROOT / "var" / "night5" / "stalls.jsonl"
TIMEOUT, ATTEMPTS, STALL_CALL_S = 600.0, 3, 400.0  # 3 attempts = first try + 2 retries


class GuardedOllama(OllamaNative):
    def request(self, messages, **kw):
        t0 = time.time()
        try:
            comp = super().request(messages, **kw)
        except Exception as e:  # noqa: BLE001
            self._log(time.time() - t0, 0.0, "error " + repr(e)[:120])
            raise
        wall = time.time() - t0
        tot = (comp.meta or {}).get("total_s", 0.0)
        if wall - tot > 60 or tot > STALL_CALL_S or wall > STALL_CALL_S:
            self._log(wall, tot, "slow")
        return comp

    def _log(self, wall, tot, kind):
        STALLS.parent.mkdir(parents=True, exist_ok=True)
        with open(STALLS, "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": self.model, "wall_s": round(wall, 1), "ollama_total_s": round(tot, 1), "kind": kind}) + "\n")


def chats(cache_path: Path = CACHE):
    import threading
    cache = CallCache(cache_path)
    sem = threading.Semaphore(1)
    mk = lambda m: CachedChat(GuardedOllama(m, config.MODEL_URL, timeout=TIMEOUT, attempts=ATTEMPTS), cache, sem)  # noqa: E731
    return mk(N.READER), mk(N.JUDGE)


def secs_of_call(c) -> tuple:
    """(work seconds, stalled seconds): a call whose Ollama-side time exceeds STALL_CALL_S is a stall, not work."""
    if not c or c.get("cached"):
        return 0.0, 0.0
    m = c.get("meta") or {}
    s = m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)
    return (0.0, s) if s > STALL_CALL_S else (s, 0.0)


def row_secs(r: dict) -> tuple:
    w = st = 0.0
    for c in [r.get("reader_call")] + list((r.get("judge") or {}).get("calls", [])):
        a, b = secs_of_call(c)
        w += a; st += b
    return w, st


def run_multi(exp: str, arms: list, qs: dict, items: dict, budget_of, order: list, *, var: Path, runs: Path, cap_s: float, chunk: int = 2) -> dict:
    """items: arm -> qid -> list[Item]; budget_of(arm, ds). Compute (work seconds, stalls excluded) in runs/<exp>/compute.json; stops before a chunk when work >= cap_s."""
    reader, judge = chats()
    (var / "answers").mkdir(parents=True, exist_ok=True)
    have = {a: load_rows(var / "answers" / f"{a}.jsonl") for a in arms}
    comp_p = runs / "compute.json"
    tok, specs, done = {}, {}, 0
    for i in range(0, len(order), chunk):
        comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
        total = sum(v["compute_s"] for v in comp.values())
        ids = order[i:i + chunk]
        if all(all(q in have[a] for a in arms) for q in ids):
            done = i + len(ids); continue
        if total >= cap_s:
            log("cap reached", total, "before chunk", i // chunk)
            return {"stopped": True, "questions_finished": done}
        for q in ids:
            for a in arms:
                its = items[a][q]
                h = have[a].get(q)
                if h and (not h.get("error") or h["error"].startswith("judge-parse")) and h.get("items_sha256") == items_sha256(its):
                    continue
                t0 = time.time()
                ds = qs[q]["_dataset"]
                sp = specs.setdefault((a, ds), RunSpec(dataset=ds, arm=a, budget=budget_of(a, ds), concurrency=1, top_k=100))
                row = judge_question(sp, qs[q], read_question(sp, qs[q], its, reader, tok), judge)
                with open(var / "answers" / f"{a}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                have[a][q] = row
                comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
                e = comp.setdefault(a, {"compute_s": 0.0, "stall_s": 0.0, "wall_s": 0.0, "rows": 0, "error_rows": 0})
                w, s = row_secs(row)
                e["compute_s"] = round(e["compute_s"] + w, 1); e["stall_s"] = round(e.get("stall_s", 0.0) + s, 1)
                e["wall_s"] = round(e["wall_s"] + time.time() - t0, 1); e["rows"] += 1
                e["error_rows"] += int(bool(row.get("error")) and not row["error"].startswith("judge-parse"))
                comp_p.write_text(json.dumps(comp, indent=1))
        done = i + len(ids)
        log(exp, "chunk", i // chunk, "work %.0f" % sum(v["compute_s"] for v in json.loads(comp_p.read_text()).values()))
    return {"stopped": False, "questions_finished": done}


def changed_split(arms, qs, items, order, budget_of, base="S1"):
    tc: dict = {}
    changed, unchanged = [], []
    for q in order:
        ds = qs[q]["_dataset"]
        b = C.prompt_info(ds, qs[q], items[base][q], budget_of(base, ds), tok_cache=tc)[1]
        if any(C.prompt_info(ds, qs[q], items[a][q], budget_of(a, ds), tok_cache=tc)[1] != b for a in arms if a != base):
            changed.append(q)
        else:
            unchanged.append(q)
    return changed, unchanged
