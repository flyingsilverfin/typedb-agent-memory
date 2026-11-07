"""CO1 answer runs: reader + judge over the pre-registered nested question order, chunk by chunk (docs/CO1.md).

Run it under the Mac chat lock, as a nohup job, so the lock is held for the job's duration:

    flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/co1_run.py ...

Every model call goes through the Tier 1 cache (var/co1/work/llm_calls.sqlite), so a pause resumes for free. A chunk is
CHUNK questions (runs/co1/sample.json) x the arms; its reader calls run first, then its judge calls (one model swap
per chunk). Model time is the sum of the server-side durations of the uncached calls (Ollama total_duration), which a
SIGSTOP pause of this process does not inflate. Phases (pre-registered):

  primary    arms today, chrono, session, whole chunks in order, until model time >= --primary-seconds
  secondary  arm mm on the LoCoMo and LongMemEval questions of the chunks done, in order, until --total-seconds

No score is printed or logged by this script.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.tier1 import items as items_mod  # noqa: E402
from tam.tier1.backends import CachedChat, CallCache, make_backend  # noqa: E402
from tam.tier1.run import RunSpec, judge_question, read_question, items_sha256  # noqa: E402

WORK = ROOT / "var" / "co1" / "work"
ANS = WORK / "answers"
DS_FILES = ("locomo_refined", "beam_100k", "longmemeval_s")
NO_CUT = 1_000_000          # the retrieved set was cut once, before the arms; the reader keeps every item


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_rows(path: Path) -> dict[str, dict]:
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["qa_id"]] = r
    return rows


ACCOUNT = "server"      # "server": sum of Ollama total_duration (counts queueing); "compute": load + prompt eval + eval


def row_model_seconds(r: dict) -> float:
    s = 0.0
    for c in [r.get("reader_call")] + list((r.get("judge") or {}).get("calls", [])):
        if c and not c.get("cached"):
            m = c.get("meta") or {}
            if ACCOUNT == "compute":
                s += m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)
            else:
                s += m.get("total_s", c.get("seconds", 0.0))
    return s


def spent_so_far() -> float:
    """compute accounting only: seconds already spent, read back from every row ever written (timing fields only)."""
    tot = 0.0
    for p in sorted(ANS.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                tot += row_model_seconds(json.loads(line))
    return tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default=config.CHAT_MODEL)
    ap.add_argument("--judge", default="qwen3:14b-q8_0")
    ap.add_argument("--url", default=config.MODEL_URL)
    ap.add_argument("--primary-arms", default="today,chrono,session")
    ap.add_argument("--secondary-arms", default="mm")
    ap.add_argument("--primary-seconds", type=float, default=5400.0)
    ap.add_argument("--total-seconds", type=float, default=6600.0)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-chunks", type=int, default=10**6, help="smoke tests only")
    ap.add_argument("--account", choices=["server", "compute"], default="server",
                    help="model-time accounting; 'compute' is Amendment 1 of docs/CO1.md (the server total counts "
                         "the time a request waits behind the other in-flight request)")
    a = ap.parse_args()

    global ACCOUNT
    ACCOUNT = a.account
    sample = json.loads((ROOT / "runs" / "co1" / "sample.json").read_text())
    questions = {}
    for ds in DS_FILES:
        for line in open(ROOT / "data" / "prepared" / ds / "questions.jsonl"):
            q = json.loads(line)
            questions[q["qa_id"]] = (ds, q)
    arms_p = a.primary_arms.split(",")
    arms_s = [x for x in a.secondary_arms.split(",") if x]
    items = {arm: items_mod.load_items(WORK / "items" / ("%s.jsonl" % arm)) for arm in arms_p + arms_s}
    ANS.mkdir(parents=True, exist_ok=True)
    state_path = WORK / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"model_seconds": 0.0, "chunks": {}, "sec": {}}

    if ACCOUNT == "compute":
        state.setdefault("server_seconds_before_amendment_1", state.get("model_seconds"))
        state["accounting"] = "compute"
        state["model_seconds"] = spent_so_far()      # the budget below is then in compute seconds, all rows so far
        log("compute-second accounting: %.0f s already spent" % state["model_seconds"])
    cache = CallCache(WORK / "llm_calls.sqlite")
    sem = threading.Semaphore(a.concurrency)
    reader = CachedChat(make_backend("ollama", a.reader, a.url), cache, sem)
    judge = CachedChat(make_backend("ollama", a.judge, a.url), cache, sem)
    log("reader", reader.identity(), "judge", judge.identity())
    tok_cache: dict[str, int] = {}

    def save():
        state_path.write_text(json.dumps(state, indent=1))

    def run_tasks(tasks: list[tuple[str, dict, dict]]) -> tuple[float, int]:
        """tasks: (arm, sample row, question). Reader phase then judge phase; rows appended per (dataset, arm)."""
        todo = []
        for arm, sq, q in tasks:
            ds = sq["dataset"]
            path = ANS / ("%s_%s.jsonl" % (ds, arm))
            have = load_rows(path).get(q["qa_id"])
            its = items[arm][q["qa_id"]]
            if have and (not have.get("error") or have["error"].startswith("judge-parse")) \
                    and have.get("items_sha256") == items_sha256(its):
                continue
            todo.append((arm, sq, q, its, path))
        specs = {}

        def spec_for(arm, ds):
            return specs.setdefault((arm, ds), RunSpec(dataset=ds, arm=arm, budget=NO_CUT, concurrency=a.concurrency,
                                                       top_k=NO_CUT))

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
            futs = [pool.submit(read_question, spec_for(arm, sq["dataset"]), q, its, reader, tok_cache)
                    for arm, sq, q, its, path in todo]
            rows = [f.result() for f in futs]
            log("  readers done: %d calls in %.0f s" % (len(rows), time.time() - t0))
            t1 = time.time()
            futs = [pool.submit(judge_question, spec_for(arm, sq["dataset"]), q, r, judge)
                    for (arm, sq, q, its, path), r in zip(todo, rows)]
            rows = [f.result() for f in futs]
            log("  judges done: %d calls in %.0f s" % (len(rows), time.time() - t1))
        secs = 0.0
        for (arm, sq, q, its, path), r in zip(todo, rows):
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            secs += row_model_seconds(r)
        errs = sum(1 for r in rows if r.get("error") and not r["error"].startswith("judge-parse"))
        if errs:
            log("  rows with errors (a rerun retries them):", errs)
        return secs, errs

    def run_with_retry(tasks) -> tuple[float, int]:
        total, errs = 0.0, 0
        for attempt in range(3):
            secs, errs = run_tasks(tasks)
            total += secs
            if not errs:
                break
            log("  retry %d after %d errored rows" % (attempt + 1, errs))
            time.sleep(60)
        return total, errs

    n_chunks = max(r["chunk"] for r in sample["questions"]) + 1
    # ---- primary
    for c in range(min(n_chunks, a.max_chunks)):
        if str(c) in state["chunks"]:
            continue
        if state["model_seconds"] >= a.primary_seconds:
            log("primary budget reached (%.0f s model time); stopping before chunk %d" % (state["model_seconds"], c))
            break
        qs = [r for r in sample["questions"] if r["chunk"] == c]
        tasks = [(arm, sq, questions[sq["qa_id"]][1]) for sq in qs for arm in arms_p]
        log("chunk %d: %d questions x %d arms" % (c, len(qs), len(arms_p)))
        secs, errs = run_with_retry(tasks)
        state["model_seconds"] += secs
        state["chunks"][str(c)] = {"model_seconds": round(secs, 1), "unresolved_error_rows": errs, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        save()
        log("  chunk %d model time %.0f s; total %.0f s" % (c, secs, state["model_seconds"]))
    # ---- secondary (arm mm): LoCoMo and LongMemEval questions of the finished chunks
    done_chunks = sorted(int(k) for k in state["chunks"])
    if arms_s and done_chunks and not (a.max_chunks < 10**6):
        for c in done_chunks:
            if str(c) in state["sec"]:
                continue
            if state["model_seconds"] >= a.total_seconds:
                log("total budget reached (%.0f s); stopping before secondary chunk %d" % (state["model_seconds"], c))
                break
            qs = [r for r in sample["questions"] if r["chunk"] == c and r["dataset"] in ("locomo_refined", "longmemeval_s")]
            tasks = [(arm, sq, questions[sq["qa_id"]][1]) for sq in qs for arm in arms_s]
            if not tasks:
                state["sec"][str(c)] = {"model_seconds": 0.0}
                continue
            log("secondary chunk %d: %d questions x %d arms" % (c, len(qs), len(arms_s)))
            secs, errs = run_with_retry(tasks)
            state["model_seconds"] += secs
            state["sec"][str(c)] = {"model_seconds": round(secs, 1), "unresolved_error_rows": errs, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            save()
            log("  secondary chunk %d model time %.0f s; total %.0f s" % (c, secs, state["model_seconds"]))
    save()
    log("done: model time %.0f s, primary chunks %s, secondary chunks %s" % (
        state["model_seconds"], sorted(map(int, state["chunks"])), sorted(map(int, state["sec"]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
