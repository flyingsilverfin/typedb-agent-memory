"""Tier 0: evidence recall with no reader and no judge.

For each question, rank the user's messages, render the top_k items the way Search would return them, and
check whether the labelled evidence messages land inside the reader's token budget. This measures retrieval
alone, so it runs in minutes and needs only the embedder.

Backends:
  numpy   exact cosine over this user's messages (the reference)
  typedb  the same ranking computed inside TypeDB (Stage 0 data-flow check; see tam/tier0_typedb.py)

    python -m tam.tier0 locomo_refined [--backend numpy] [--limit-users N]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tiktoken

from tam import config
from tam.models import Embedder

BUDGETS = (8_192, 32_768, 117_760)  # 117,760 = AML's answer-context input budget
TOP_K = 100                         # AML formal runs use top_k = 100
RECALL_AT = (10, 25, 50, 100)

_enc = tiktoken.get_encoding("o200k_base")  # gpt-4o-mini's tokenizer


@dataclass
class Message:
    mid: str
    user_id: str
    session_id: str
    content: str
    timestamp: int | None
    order: int


def base_id(mid: str) -> str:
    """Split parts of one long source turn share the source id."""
    return mid.split("#p", 1)[0]


def render(m: Message) -> str:
    """What a backbone Search item's content looks like: date and time, then the platform's labelled text."""
    if m.timestamp is not None:
        ts = datetime.fromtimestamp(m.timestamp / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        return f"[{ts}] {m.content}"
    return m.content


def load_prepared(dataset: str):
    root = config.DATA_DIR / "prepared" / dataset
    msgs: list[Message] = []
    with open(root / "adds.jsonl") as f:
        for line in f:
            add = json.loads(line)
            for m, mid in zip(add["messages"], add["_message_ids"]):
                msgs.append(Message(mid, add["user_id"], add["session_id"], m["content"], m.get("timestamp"),
                                    len(msgs)))
    questions = [json.loads(line) for line in open(root / "questions.jsonl")]
    manifest = json.loads((root / "manifest.json").read_text())
    return msgs, questions, manifest


class NumpyRanker:
    def __init__(self, msgs: list[Message], vecs: np.ndarray):
        self.by_user: dict[str, tuple[list[Message], np.ndarray]] = {}
        idx = defaultdict(list)
        for i, m in enumerate(msgs):
            idx[m.user_id].append(i)
        for u, ids in idx.items():
            self.by_user[u] = ([msgs[i] for i in ids], vecs[ids])

    def rank(self, user_id: str, qvec: np.ndarray, k: int) -> list[tuple[Message, float]]:
        ms, mat = self.by_user[user_id]
        sims = mat @ qvec
        top = np.argsort(-sims, kind="stable")[:k]
        return [(ms[i], float(sims[i])) for i in top]


def score_question(q: dict, ranked: list[tuple[Message, float]], tok_cache: dict[str, int]) -> dict:
    evidence = {base_id(e) for e in q["evidence"]}
    first_rank: dict[str, int] = {}
    for r, (m, _) in enumerate(ranked):
        b = base_id(m.mid)
        if b in evidence and b not in first_rank:
            first_rank[b] = r
    out = {"qa_id": q["qa_id"], "category": q.get("category"), "governance": q.get("governance"),
           "n_evidence": len(evidence)}
    for k in RECALL_AT:
        out[f"recall@{k}"] = sum(1 for r in first_rank.values() if r < k) / len(evidence)
    # Token-counted prefix of the rendered items, as AML's Answer stage does.
    cum, positions = 0, []
    for m, _ in ranked:
        if m.mid not in tok_cache:
            tok_cache[m.mid] = len(_enc.encode(render(m), disallowed_special=())) + 4  # small per-item framing allowance
        cum += tok_cache[m.mid]
        positions.append(cum)
    for budget in BUDGETS:
        inside = {b for b, r in first_rank.items() if positions[r] <= budget}
        out[f"budget{budget}"] = len(inside) / len(evidence)
        out[f"budget{budget}_all"] = float(len(inside) == len(evidence))
    out["tokens_top_k"] = positions[-1] if positions else 0
    out["tokens_to_first_evidence"] = min((positions[r] for r in first_rank.values()), default=None)
    return out


def summarise(rows: list[dict]) -> dict:
    keys = [f"recall@{k}" for k in RECALL_AT] + [f"budget{b}" for b in BUDGETS] + [f"budget{b}_all" for b in BUDGETS]
    def agg(rs):
        d = {k: round(100 * statistics.fmean(r[k] for r in rs), 1) for k in keys}
        d["n"] = len(rs)
        d["median_tokens_top_k"] = int(statistics.median(r["tokens_top_k"] for r in rs))
        firsts = [r["tokens_to_first_evidence"] for r in rs if r["tokens_to_first_evidence"] is not None]
        d["median_tokens_to_first_evidence"] = int(statistics.median(firsts)) if firsts else None
        return d
    by_cat = defaultdict(list)
    by_gov = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
        if r["governance"]:
            by_gov[r["governance"]].append(r)
    return {"all": agg(rows), "by_category": {c: agg(rs) for c, rs in sorted(by_cat.items(), key=lambda x: str(x[0]))},
            "by_governance": {g: agg(rs) for g, rs in sorted(by_gov.items())}}


def run(dataset: str, backend: str = "numpy", limit_users: int | None = None, ranker=None, embedder=None,
        write: bool = True) -> dict:
    t0 = time.time()
    msgs, questions, manifest = load_prepared(dataset)
    if limit_users:
        keep = list(dict.fromkeys(m.user_id for m in msgs))[:limit_users]
        keep_set = set(keep)
        msgs = [m for m in msgs if m.user_id in keep_set]
        questions = [q for q in questions if q["user_id"] in keep_set]
    scored_qs = [q for q in questions if q["evidence"]]
    print(f"{dataset}: {len(msgs)} messages, {len(questions)} questions, {len(scored_qs)} with evidence", flush=True)

    emb = embedder or Embedder()
    vecs = emb.embed([m.content for m in msgs], progress=True)
    t_embed = time.time() - t0
    qvecs = emb.embed_queries([q["query"] for q in scored_qs])

    if ranker is None:
        if backend != "numpy":
            raise ValueError("pass a ranker for non-numpy backends")
        ranker = NumpyRanker(msgs, vecs)
    elif hasattr(ranker, "load"):
        ranker.load(msgs, vecs)
    tok_cache: dict[str, int] = {}
    t1 = time.time()
    rows = [score_question(q, ranker.rank(q["user_id"], qv, TOP_K), tok_cache) for q, qv in zip(scored_qs, qvecs)]
    t_rank = time.time() - t1

    result = {"dataset": dataset, "backend": backend, "embed_model": emb.model, "top_k": TOP_K,
              "budgets": BUDGETS, "manifest_revision": manifest.get("revision"),
              "limit_users": limit_users, "messages": len(msgs), "questions_scored": len(rows),
              "questions_without_evidence": len(questions) - len(scored_qs),
              "seconds_embed": round(t_embed, 1), "seconds_rank": round(t_rank, 2),
              "summary": summarise(rows), "rows": rows}
    if write:
        out_dir = config.RUNS_DIR / "tier0"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{dataset}_{backend}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(result, indent=1))
        result["path"] = str(path)
    return result


def print_summary(result: dict) -> None:
    s = result["summary"]
    cols = ["n", "recall@10", "recall@100", "budget8192", "budget32768", "budget117760", "budget8192_all",
            "median_tokens_top_k"]
    print(f"\n{result['dataset']} ({result['backend']}): embed {result['seconds_embed']} s, rank {result['seconds_rank']} s")
    print("  " + " | ".join(["group".ljust(28)] + [c.rjust(12) for c in cols]))
    def line(name, d):
        print("  " + " | ".join([str(name)[:28].ljust(28)] + [str(d.get(c)).rjust(12) for c in cols]))
    line("ALL", s["all"])
    for c, d in s["by_category"].items():
        line(c, d)
    for g, d in s["by_governance"].items():
        line("gov:" + g, d)
    print("  wrote", result["path"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--backend", default="numpy", choices=["numpy"])
    ap.add_argument("--limit-users", type=int)
    args = ap.parse_args()
    for ds in args.datasets:
        print_summary(run(ds, args.backend, args.limit_users))


if __name__ == "__main__":
    main()
