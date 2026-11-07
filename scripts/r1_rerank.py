#!/usr/bin/env python
"""R1: score the top-100 candidates of the registered questions with a local cross-encoder (CPU, fp16).

Runs ONLY in the isolated virtualenv (path must end in .venv/bin/python so the power guard can pause it):

    var/r1/.venv/bin/python scripts/r1_rerank.py --dataset beam_1m --model BAAI/bge-reranker-base --max-length 192

Reads var/r1/cand/<dataset>.jsonl (scripts/r1_candidates.py) and the registered questions of runs/r1/subsample.json;
appends one line per question to runs/r1/ce/<dataset>.scores.jsonl (qa_id, message ids, scores; resumable) and writes
runs/r1/ce/<dataset>.summary.json (model, tokens, wall and CPU seconds). Dataset text never leaves the machine; the
only network access is the model download from Hugging Face. No tam import: numpy-free apart from torch.
"""
import argparse
import json
import os
import resource
import time
from pathlib import Path

ROOT = Path("/home/user/typedb-agent-memory")
os.environ.setdefault("HF_HOME", str(ROOT / "var" / "r1" / "hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402


def load_model(name: str, dtype: str):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, dtype=torch.float16 if dtype == "fp16" else torch.float32)
    model.eval()
    return tok, model


def score_pairs(tok, model, query: str, docs: list, max_length: int, batch: int) -> tuple:
    """(scores in input order, number of tokens). Batches are length-sorted; truncation is on the document."""
    enc = tok([query] * len(docs), docs, truncation="only_second", max_length=max_length, padding=False)
    lens = [len(x) for x in enc["input_ids"]]
    order = sorted(range(len(docs)), key=lambda i: lens[i])
    out = [0.0] * len(docs)
    with torch.inference_mode():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            b = tok.pad({"input_ids": [enc["input_ids"][i] for i in idx],
                         "attention_mask": [enc["attention_mask"][i] for i in idx]}, return_tensors="pt")
            logits = model(**b).logits.float()[:, 0]
            for i, v in zip(idx, logits.tolist()):
                out[i] = v
    return out, sum(lens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="speed test: first N registered questions, not written")
    ap.add_argument("--shard", type=int, default=0, help="this process handles registered questions with index %% nshards == shard")
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sub = json.loads((ROOT / "runs" / "r1" / "subsample.json").read_text())["datasets"][a.dataset]
    want = set(sub)
    out_dir = ROOT / "runs" / "r1" / "ce"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if a.nshards == 1 else ".%dof%d" % (a.shard, a.nshards)
    path = out_dir / ("%s.scores%s.jsonl" % (a.dataset, tag))
    done = set()
    if path.exists() and not a.limit:
        done = {json.loads(l)["qa_id"] for l in open(path)}
    tok, model = load_model(a.model, a.dtype)
    t0 = time.time()
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    n = tokens = 0
    f = None if a.limit else open(path, "a")
    reg = 0
    for line in open(ROOT / "var" / "r1" / "cand" / ("%s.jsonl" % a.dataset)):
        d = json.loads(line)
        if d["qa_id"] not in want:
            continue
        reg += 1
        if (reg - 1) % a.nshards != a.shard or d["qa_id"] in done:
            continue
        sc, nt = score_pairs(tok, model, d["query"], d["texts"], a.max_length, a.batch)
        tokens += nt
        n += 1
        if f:
            f.write(json.dumps({"qa_id": d["qa_id"], "mids": d["mids"], "scores": [round(x, 5) for x in sc]}) + "\n")
            f.flush()
        if n % 10 == 0 or a.limit:
            el = time.time() - t0
            print("%s %d questions (%d registered, %d already done), %.1f s/q, %.0f tokens/s" % (
                time.strftime("%H:%M:%S"), n, len(want), len(done), el / n, tokens / el), flush=True)
        if a.limit and n >= a.limit:
            break
    wall = time.time() - t0
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    summ = {"dataset": a.dataset, "model": a.model, "dtype": a.dtype, "max_length": a.max_length, "batch": a.batch,
            "threads": a.threads, "shard": "%d of %d" % (a.shard, a.nshards), "questions_scored_in_this_call": n, "tokens": tokens, "wall_s": round(wall, 1),
            "cpu_user_s": round(r1.ru_utime - r0.ru_utime, 1), "cpu_sys_s": round(r1.ru_stime - r0.ru_stime, 1),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    print("SUMMARY", json.dumps(summ), flush=True)
    if not a.limit:
        sp = out_dir / ("%s.summary%s.json" % (a.dataset, tag))
        prev = json.loads(sp.read_text()) if sp.exists() else {"calls": []}
        prev["calls"].append(summ)
        sp.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
