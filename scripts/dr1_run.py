"""DR1 answer runs: reader + judge over the pre-registered nested question order, chunk by chunk (docs/DR1.md).

Run it under the Mac chat lock, as a nohup job, so the lock is held for the job's duration:

    . var/dr1/env.sh
    flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/dr1_run.py ...

Every model call goes through the Tier 1 cache (var/dr1/work/llm_calls.sqlite), so a pause resumes for free and an arm whose
prompt equals another arm's prompt costs nothing. A chunk is CHUNK questions (runs/dr1/sample.json) x the arms that apply to
each question; its reader calls run first, one at a time, question by question in the order of --primary-arms (so consecutive
prompts that share a prefix can reuse the server's prompt cache), then its judge calls. Model time is the compute of the
uncached calls (model load + prompt evaluation + generation, Ollama's own durations, the accounting of docs/CO1.md
Amendment 1), which neither queueing nor a SIGSTOP pause by the power guard inflates. Phases (pre-registered):

  primary    --primary-arms on whole chunks in order, until model time >= --primary-seconds (checked before each chunk)
  secondary  --secondary-arms on the questions of the finished chunks they apply to, in order, until --total-seconds

Arm applicability: PACK and CTRL only BEAM 1M; DATES only questions of group T. No score is printed or logged.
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

WORK = config.VAR_DIR / "work"
ANS = WORK / "answers"
ITEMS = config.VAR_DIR / "items"
DS_FILES = ("locomo_refined", "beam_100k", "longmemeval_s", "beam_1m")
ARM_ORDER = ["S0", "PACK", "CTRL", "DATES", "BOTH", "A1"]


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


def row_compute_seconds(r: dict) -> float:
    s = 0.0
    for c in [r.get("reader_call")] + list((r.get("judge") or {}).get("calls", [])):
        if c and not c.get("cached"):
            m = c.get("meta") or {}
            s += m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)
    return s


def spent_so_far() -> float:
    tot = 0.0
    for p in sorted(ANS.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                tot += row_compute_seconds(json.loads(line))
    return tot


def applies(arm: str, sq: dict) -> bool:
    if arm in ("PACK", "CTRL"):
        return sq["dataset"] == "beam_1m"
    if arm == "DATES":
        return "T" in sq["groups"]
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default=config.CHAT_MODEL)
    ap.add_argument("--judge", default="qwen3:14b-q8_0")
    ap.add_argument("--url", default=config.MODEL_URL)
    ap.add_argument("--primary-arms", default="S0,BOTH,A1")
    ap.add_argument("--secondary-arms", default="")
    ap.add_argument("--primary-seconds", type=float, default=21600.0)
    ap.add_argument("--total-seconds", type=float, default=28800.0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-chunks", type=int, default=10**6, help="smoke tests only")
    ap.add_argument("--pilot", action="store_true", help="run the pilot questions (timing only) and stop")
    ap.add_argument("--pilot-datasets", default="", help="with --pilot: only these datasets (comma-separated)")
    a = ap.parse_args()

    sample = json.loads((ROOT / "runs" / "dr1" / "sample.json").read_text())
    questions = {}
    for ds in DS_FILES:
        for line in open(ROOT / "data" / "prepared" / ds / "questions.jsonl"):
            q = json.loads(line)
            questions[q["qa_id"]] = (ds, q)
    arms_p = [x for x in a.primary_arms.split(",") if x]
    arms_s = [x for x in a.secondary_arms.split(",") if x]
    items = {arm: items_mod.load_items(ITEMS / ("%s.jsonl" % arm)) for arm in set(arms_p + arms_s)}
    ANS.mkdir(parents=True, exist_ok=True)
    state_path = WORK / ("state_pilot.json" if a.pilot else "state.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {"model_seconds": 0.0, "chunks": {}, "sec": {}}
    state["accounting"] = "compute"
    state["model_seconds"] = spent_so_far() if not a.pilot else state.get("model_seconds", 0.0)
    log("compute-second accounting: %.0f s already spent" % state["model_seconds"])
    cache = CallCache(WORK / "llm_calls.sqlite")
    sem = threading.Semaphore(a.concurrency)
    reader = CachedChat(make_backend("ollama", a.reader, a.url), cache, sem)
    judge = CachedChat(make_backend("ollama", a.judge, a.url), cache, sem)
    log("reader", reader.identity(), "judge", judge.identity())
    tok_cache: dict[str, int] = {}

    def save():
        state_path.write_text(json.dumps(state, indent=1))

    def run_tasks(tasks):
        todo = []
        for arm, sq, q in tasks:
            ds = sq["dataset"]
            ans_dir = ANS if not a.pilot else WORK / "answers_pilot"
            ans_dir.mkdir(parents=True, exist_ok=True)
            path = ans_dir / ("%s_%s.jsonl" % (ds, arm))
            have = load_rows(path).get(q["qa_id"])
            its = items[arm].get(q["qa_id"])
            if its is None:
                log("  no items for %s %s" % (arm, q["qa_id"]))
                continue
            if have and (not have.get("error") or have["error"].startswith("judge-parse")) \
                    and have.get("items_sha256") == items_sha256(its):
                continue
            todo.append((arm, sq, q, its, path))
        specs = {}

        def spec_for(arm, sq):
            ds = sq["dataset"]
            return specs.setdefault((arm, ds), RunSpec(dataset=ds, arm=arm, budget=sample["budget"][ds],
                                                       concurrency=a.concurrency, top_k=100))

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
            futs = [pool.submit(read_question, spec_for(arm, sq), q, its, reader, tok_cache)
                    for arm, sq, q, its, path in todo]
            rows = [f.result() for f in futs]
            log("  readers done: %d calls in %.0f s wall" % (len(rows), time.time() - t0))
            t1 = time.time()
            futs = [pool.submit(judge_question, spec_for(arm, sq), q, r, judge)
                    for (arm, sq, q, its, path), r in zip(todo, rows)]
            rows = [f.result() for f in futs]
            log("  judges done: %d calls in %.0f s wall" % (len(rows), time.time() - t1))
        secs = 0.0
        for (arm, sq, q, its, path), r in zip(todo, rows):
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=True) + "\n")
            secs += row_compute_seconds(r)
        errs = sum(1 for r in rows if r.get("error") and not r["error"].startswith("judge-parse"))
        if errs:
            log("  rows with errors (a rerun retries them):", errs)
        return secs, errs, time.time() - t0

    def run_with_retry(tasks):
        total, errs, wall = 0.0, 0, 0.0
        for attempt in range(3):
            secs, errs, w = run_tasks(tasks)
            total += secs
            wall += w
            if not errs:
                break
            log("  retry %d after %d errored rows" % (attempt + 1, errs))
            time.sleep(60)
        return total, errs, wall

    def order_tasks(qs, arms):
        arms = sorted(arms, key=ARM_ORDER.index)
        return [(arm, sq, questions[sq["qa_id"]][1]) for sq in qs for arm in arms if applies(arm, sq)]

    if a.pilot:
        keep_ds = {x for x in a.pilot_datasets.split(",") if x}
        qs = [dict(p, groups=[], chunk=0) for p in sample["pilot"] if not keep_ds or p["dataset"] in keep_ds]
        for q in qs:
            q["groups"] = [g for g, lst in sample["groups"].items() if [q["dataset"], q["category"]] in lst]
        log("pilot: %d questions x %s" % (len(qs), arms_p))
        secs, errs, wall = run_with_retry(order_tasks(qs, arms_p))
        state["model_seconds"] = secs
        state["pilot"] = {"compute_s": round(secs, 1), "wall_s": round(wall, 1), "errors": errs}
        save()
        log("pilot done: compute %.0f s, wall %.0f s" % (secs, wall))
        return 0

    n_chunks = max(r["chunk"] for r in sample["questions"]) + 1
    for c in range(min(n_chunks, a.max_chunks)):
        if str(c) in state["chunks"]:
            continue
        if state["model_seconds"] >= a.primary_seconds:
            log("primary budget reached (%.0f s model time); stopping before chunk %d" % (state["model_seconds"], c))
            break
        qs = [r for r in sample["questions"] if r["chunk"] == c]
        tasks = order_tasks(qs, arms_p)
        log("chunk %d: %d questions, %d arm runs" % (c, len(qs), len(tasks)))
        secs, errs, wall = run_with_retry(tasks)
        state["model_seconds"] += secs
        state["chunks"][str(c)] = {"model_seconds": round(secs, 1), "wall_seconds": round(wall, 1),
                                   "unresolved_error_rows": errs,
                                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        save()
        log("  chunk %d model time %.0f s (wall %.0f s); total %.0f s" % (c, secs, wall, state["model_seconds"]))
    done_chunks = sorted(int(k) for k in state["chunks"])
    if arms_s and done_chunks and not (a.max_chunks < 10**6):
        for c in done_chunks:
            if str(c) in state["sec"]:
                continue
            if state["model_seconds"] >= a.total_seconds:
                log("total budget reached (%.0f s); stopping before secondary chunk %d" % (state["model_seconds"], c))
                break
            qs = [r for r in sample["questions"] if r["chunk"] == c]
            tasks = order_tasks(qs, arms_s)
            if not tasks:
                state["sec"][str(c)] = {"model_seconds": 0.0}
                continue
            log("secondary chunk %d: %d arm runs" % (c, len(tasks)))
            secs, errs, wall = run_with_retry(tasks)
            state["model_seconds"] += secs
            state["sec"][str(c)] = {"model_seconds": round(secs, 1), "wall_seconds": round(wall, 1),
                                    "unresolved_error_rows": errs,
                                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            save()
            log("  secondary chunk %d model time %.0f s (wall %.0f s); total %.0f s" % (c, secs, wall, state["model_seconds"]))
    save()
    log("done: model time %.0f s, primary chunks %s, secondary chunks %s" % (
        state["model_seconds"], sorted(map(int, state["chunks"])), sorted(map(int, state["sec"]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
