"""NIGHT3 shared helpers: a resumable reader+judge arm runner (Tier 1 reader and judge as DR1/UB1), compute accounting,
paired user-clustered bootstrap. No dataset text is written outside var/<exp>/."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tam import config  # noqa: E402
from tam.tier1 import items as items_mod  # noqa: E402
from tam.tier1.backends import CachedChat, CallCache, make_backend  # noqa: E402
from tam.tier1.run import RunSpec, judge_question, read_question, items_sha256  # noqa: E402

READER, JUDGE = config.CHAT_MODEL, "qwen3:14b-q8_0"
DS = ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m")
BUDGET = {"locomo_refined": 24000, "longmemeval_s": 30000, "beam_100k": 30000, "beam_1m": 30000}
LOCK = ROOT / "var" / "mac_chat.lock"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def secs_of_call(c) -> float:
    if not c or c.get("cached"):
        return 0.0
    m = c.get("meta") or {}
    return m.get("load_s", 0.0) + m.get("prompt_eval_s", 0.0) + m.get("eval_s", 0.0)


def row_secs(r: dict) -> float:
    return sum(secs_of_call(c) for c in [r.get("reader_call")] + list((r.get("judge") or {}).get("calls", [])))


def question(ds: str, qid: str) -> dict:
    for line in open(ROOT / "data/prepared" / ds / "questions.jsonl"):
        if f'"{qid}"' in line[:200]:
            q = json.loads(line)
            q["_dataset"] = ds
            return q
    raise KeyError(qid)


def chats(cache_path: Path):
    cache = CallCache(cache_path)
    sem = threading.Semaphore(1)
    return (CachedChat(make_backend("ollama", READER, config.MODEL_URL), cache, sem),
            CachedChat(make_backend("ollama", JUDGE, config.MODEL_URL), cache, sem))


def run_arm(exp: str, arm: str, qs: dict, items: dict, budgets: dict, *, var: Path, runs: Path, cache_path: Path,
            cap_s: float | None = None, chunk: int = 8, order: list | None = None) -> dict:
    """qs: qid -> question dict with _dataset; items: qid -> list[Item]. Rows -> var/answers/<arm>.jsonl (resumable);
    compute per arm -> runs/compute.json. Stops before a chunk if the experiment's compute total >= cap_s."""
    reader, judge = chats(cache_path)
    (var / "answers").mkdir(parents=True, exist_ok=True)
    path = var / "answers" / f"{arm}.jsonl"
    have = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            have[r["qa_id"]] = r
    comp_path = runs / "compute.json"
    todo = []
    for qid in (order or list(items)):
        its = items[qid]
        h = have.get(qid)
        if h and (not h.get("error") or h["error"].startswith("judge-parse")) and h.get("items_sha256") == items_sha256(its):
            continue
        todo.append(qid)
    log(exp, arm, "todo", len(todo))
    specs, tok = {}, {}

    def spec(ds):
        return specs.setdefault(ds, RunSpec(dataset=ds, arm=arm, budget=budgets[ds], concurrency=1, top_k=100))

    stopped = False
    for i in range(0, len(todo), chunk):
        comp = json.loads(comp_path.read_text()) if comp_path.exists() else {}
        total = sum(v["compute_s"] for v in comp.values())
        if cap_s is not None and total >= cap_s:
            log("cap reached", total, "stopping before chunk", i // chunk)
            stopped = True
            break
        ids = todo[i:i + chunk]
        t0 = time.time()
        rows = [read_question(spec(qs[q]["_dataset"]), qs[q], items[q], reader, tok) for q in ids]
        rows = [judge_question(spec(qs[q]["_dataset"]), qs[q], r, judge) for q, r in zip(ids, rows)]
        with open(path, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=True) + "\n")
        comp = json.loads(comp_path.read_text()) if comp_path.exists() else {}
        e = comp.setdefault(arm, {"compute_s": 0.0, "wall_s": 0.0, "rows": 0, "error_rows": 0})
        e["compute_s"] = round(e["compute_s"] + sum(row_secs(r) for r in rows), 1)
        e["wall_s"] = round(e["wall_s"] + time.time() - t0, 1)
        e["rows"] += len(rows)
        e["error_rows"] += sum(1 for r in rows if r.get("error") and not r["error"].startswith("judge-parse"))
        comp_path.write_text(json.dumps(comp, indent=1))
        log(" %s chunk %d compute total %.0f s" % (arm, i // chunk, sum(v["compute_s"] for v in comp.values())))
    return {"stopped": stopped}


def load_rows(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            out[r["qa_id"]] = r
    return out


def boot_ci(diffs, users, n_boot=10000, seed=20261110):
    diffs, users = np.asarray(diffs, float), np.asarray(users)
    if len(diffs) == 0:
        return {"n": 0, "n_users": 0, "mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(users, return_inverse=True)
    s = np.bincount(inv, weights=diffs, minlength=len(uniq))
    c = np.bincount(inv, minlength=len(uniq)).astype(float)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(diffs)), "n_users": int(len(uniq)), "mean": round(100 * float(diffs.mean()), 2),
            "lo": round(100 * float(lo), 2), "hi": round(100 * float(hi), 2)}
