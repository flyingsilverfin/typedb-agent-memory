"""NIGHT4 shared helpers (RR1, VG1, EV1): S1 lists, offline prompt hashing, changed-prompt runner, embeddings.
S1 = the current default service rendering (TAM_DATES on). Reader budgets: LoCoMo 24000, others 12000 (prefill-cost cut, see docs/NIGHT4_HANDOFF.md).
No dataset text is written outside var/<exp>/."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from tam.night3 import common as N
from tam.night3.common import ROOT, boot_ci, load_rows, log  # noqa: F401
from tam.tier1 import items as items_mod
from tam.tier1 import reader as reader_mod
from tam.tier1.items import Item
from tam.tier1.run import RunSpec, items_sha256, judge_question, read_question
from tam.ub1 import common as UC

BUDGET = {"locomo_refined": 24000, "longmemeval_s": 12000, "beam_100k": 12000, "beam_1m": 12000}
CACHE = ROOT / "var" / "night4" / "llm_calls.sqlite"
PREFIX = re.compile(r"^\[(\d{4}-\d\d-\d\d) (\d\d:\d\d)\] ")
ANN = re.compile(r" \[= [^\]]*\]")
SEED = 20261110


def load_items_file(path: Path) -> dict:
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["qa_id"]] = [Item(**i) for i in r["items"]]
    return out


def s1_dr1() -> dict:
    """S1 lists of DR1's 136 questions: DR1's served TAM_DATES-only captures (the service's current default rendering)."""
    return load_items_file(ROOT / "var/dr1/items/DATES.jsonl")


def user_of(q):
    return q["user_id"]


def prompt_info(ds: str, q: dict, items: list, budget: int | None = None, tok_cache=None):
    rp = reader_mod.build_prompt(ds, q, items, budget or BUDGET[ds], scope="prompt", top_k=100, tok_cache=tok_cache)
    return rp, hashlib.sha256(rp.prompt.encode()).hexdigest()[:16]


def evidence_kept(q: dict, rp) -> float | None:
    from tam.tier1.run import evidence_in_context
    return evidence_in_context(q, rp.kept_message_ids)


def run_changed(exp: str, arms: list, qs: dict, items: dict, order: list, *, cap_s: float, chunk: int = 2,
                var: Path | None = None, runs: Path | None = None, base: str = "S1") -> dict:
    """items: arm -> qid -> list[Item]; arm `base` must be present. A question is run only if some arm's reader prompt
    differs from the base prompt (an unchanged prompt has an identical answer: temperature 0, cached). Returns
    {"changed": [...], "unchanged": [...], "stopped": bool}. Rows in var/answers/<arm>.jsonl; compute in runs/compute.json."""
    from tam.night3.multi import run_multi
    var = var or ROOT / "var" / exp
    runs = runs or ROOT / "runs" / exp
    tc: dict = {}
    changed, unchanged = [], []
    for q in order:
        ds = qs[q]["_dataset"]
        b = prompt_info(ds, qs[q], items[base][q], tok_cache=tc)[1]
        if any(prompt_info(ds, qs[q], items[a][q], tok_cache=tc)[1] != b for a in arms if a != base):
            changed.append(q)
        else:
            unchanged.append(q)
    log(exp, "changed", len(changed), "unchanged", len(unchanged))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    r = run_multi(exp, arms, qs, items, BUDGET, changed, var=var, runs=runs, cache_path=CACHE, cap_s=cap_s, chunk=chunk)
    r.update(changed=changed, unchanged=unchanged)
    (runs / "changed.json").write_text(json.dumps({"changed": changed, "unchanged": unchanged}))
    return r


def embedder():
    from tam.models import Embedder
    return Embedder()


def strip_item(content: str, cap: int = 1500) -> str:
    t = ANN.sub("", content)
    m = PREFIX.match(t)
    if m:
        t = t[m.end():]
    return t[:cap]
