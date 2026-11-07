#!/usr/bin/env python
"""R1 latency gate for the cross-encoder arm: the time to rerank 100 candidates per Search, one request at a time and
with 16 Searches in flight, on this container's CPU. Runs only in the isolated virtualenv:

    var/r1/.venv/bin/python scripts/r1_latency.py --dataset beam_1m --model BAAI/bge-reranker-base --max-length 128

Each request = tokenise + score the 100 candidates of one registered question (as scripts/r1_rerank.py does), inside
one process whose torch intra-op pool (all cores) the 16 request threads share, as a single-process service would.
Writes runs/r1/latency.json (p50 / p99 / max per concurrency). Gate: p99 at 16 in flight must be <= 2.0 s.
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/home/user/typedb-agent-memory")
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HOME", str(ROOT / "var" / "r1" / "hf"))
import torch  # noqa: E402
from r1_rerank import load_model, score_pairs  # noqa: E402


def pct(xs, p):
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(-(-p / 100 * len(xs) // 1)) - 1))   # nearest rank
    return xs[k]


def stats(xs):
    return {"n": len(xs), "p50_s": round(pct(xs, 50), 3), "p99_s": round(pct(xs, 99), 3), "max_s": round(max(xs), 3),
            "mean_s": round(sum(xs) / len(xs), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beam_1m")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--waves", type=int, default=2, help="requests per thread at the high concurrency")
    ap.add_argument("--serial", type=int, default=4)
    ap.add_argument("--budget-s", type=float, default=2.0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sub = set(json.loads((ROOT / "runs" / "r1" / "subsample.json").read_text())["datasets"][a.dataset])
    reqs = []
    for line in open(ROOT / "var" / "r1" / "cand" / ("%s.jsonl" % a.dataset)):
        d = json.loads(line)
        if d["qa_id"] in sub:
            reqs.append((d["query"], d["texts"]))
        if len(reqs) >= a.concurrency * a.waves + a.serial + 1:
            break
    tok, model = load_model(a.model, "fp16")
    score_pairs(tok, model, reqs[0][0], reqs[0][1], a.max_length, a.batch)   # warm-up, not timed
    serial = []
    for q, docs in reqs[1:1 + a.serial]:
        t = time.perf_counter()
        score_pairs(tok, model, q, docs, a.max_length, a.batch)
        serial.append(time.perf_counter() - t)
    lat, lock = [], threading.Lock()
    work = reqs[1 + a.serial:]
    barrier = threading.Barrier(a.concurrency)

    def worker(i):
        barrier.wait()
        for w in range(a.waves):
            q, docs = work[(i * a.waves + w) % len(work)]
            t = time.perf_counter()
            score_pairs(tok, model, q, docs, a.max_length, a.batch)
            dt = time.perf_counter() - t
            with lock:
                lat.append(dt)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(a.concurrency)]
    t0 = time.perf_counter()
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = time.perf_counter() - t0
    hi = stats(lat)
    res = {"dataset": a.dataset, "model": a.model, "max_length": a.max_length, "dtype": "fp16", "batch": a.batch,
           "torch_threads": a.threads, "candidates_per_search": 100, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "concurrency_1": stats(serial), "concurrency_%d" % a.concurrency: hi,
           "wall_s_for_concurrent_run": round(wall, 1),
           "gate": {"p99_s": hi["p99_s"], "budget_s": a.budget_s, "concurrency": a.concurrency,
                    "pass": hi["p99_s"] <= a.budget_s}}
    Path(ROOT / "runs" / "r1" / "latency.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
