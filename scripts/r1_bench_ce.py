#!/usr/bin/env python
"""R1: cross-encoder speed on this CPU (no scoring of any arm). Runs in the isolated venv var/r1/.venv.

Times `n_q` pseudo-questions of 100 candidates each: the query is a real question of the dataset, the candidates are
100 random messages of its user (the length distribution matters here, not the relevance).
"""
import argparse, json, os, random, sys, time
os.environ.setdefault("HF_HOME", "/home/user/typedb-agent-memory/var/r1/hf")
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--threads", type=int, default=10)
ap.add_argument("--n-q", type=int, default=3)
ap.add_argument("--dataset", default="beam_1m")
a = ap.parse_args()
torch.set_num_threads(a.threads)
root = "/home/user/typedb-agent-memory/data/prepared/" + a.dataset
msgs = {}
for line in open(root + "/adds.jsonl"):
    d = json.loads(line)
    msgs.setdefault(d["user_id"], []).extend(m["content"] for m in d["messages"])
qs = [json.loads(l) for l in open(root + "/questions.jsonl")]
qs = [q for q in qs if q["evidence"]]
rnd = random.Random(0)
rnd.shuffle(qs)
tok = AutoTokenizer.from_pretrained(a.model)
t0 = time.time()
model = AutoModelForSequenceClassification.from_pretrained(a.model, torch_dtype=torch.float16 if a.dtype == "fp16" else torch.float32)
model.eval()
print("load %.1f s" % (time.time() - t0), flush=True)
tot_tok = 0
tot_t = 0.0
for q in qs[:a.n_q]:
    pool = msgs[q["user_id"]]
    cand = rnd.sample(pool, min(100, len(pool)))
    enc = tok([q["query"]] * len(cand), cand, truncation="only_second", max_length=a.max_length, padding=False)
    lens = [len(x) for x in enc["input_ids"]]
    order = sorted(range(len(cand)), key=lambda i: lens[i])
    t = time.time()
    with torch.inference_mode():
        for s in range(0, len(order), a.batch):
            idx = order[s:s + a.batch]
            batch = tok.pad({"input_ids": [enc["input_ids"][i] for i in idx], "attention_mask": [enc["attention_mask"][i] for i in idx]}, return_tensors="pt")
            out = model(**batch).logits
    dt = time.time() - t
    tot_tok += sum(lens)
    tot_t += dt
    print("q: %d pairs, %d tokens (mean %.0f, max %d), %.2f s" % (len(cand), sum(lens), sum(lens) / len(lens), max(lens), dt), flush=True)
print("RESULT model=%s dtype=%s max_len=%d: %.2f s/question, %.0f tokens/s" % (a.model, a.dtype, a.max_length, tot_t / a.n_q, tot_tok / tot_t))
