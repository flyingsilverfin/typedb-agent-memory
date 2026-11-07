#!/usr/bin/env python
"""DT1 answer runs: does appending resolved dates to returned messages lift temporal answers? Pre-registered in docs/DT1.md.

    .venv/bin/python scripts/dt1_answers.py sample              # seeded strata, ids only          -> runs/dt1/sample.json
    .venv/bin/python scripts/dt1_answers.py plan --hours 2.0    # prompts, estimated Mac seconds, sizes -> runs/dt1/plan.json
    flock var/mac_chat.lock .venv/bin/python scripts/dt1_answers.py read     # reader calls     -> var/dt1/rows/answers.jsonl
    flock var/mac_chat.lock .venv/bin/python scripts/dt1_answers.py judge    # judge calls      -> var/dt1/rows/judged.jsonl
    .venv/bin/python scripts/dt1_answers.py report              # metrics only                    -> runs/dt1/metrics.json, report.md

Arms: `off` = the service's 32k Search list as it is; `on` = the same list with every item run through
tam.dt1.resolver.annotate_item (relative rules only). Both go through AML's answer template and judge via the Tier 1
code (tam.tier1.run.read_question / judge_question) at a reader budget of 8,192 o200k tokens, the rank-order prefix of
the annotated list. Reader qwen3:30b-a3b-instruct-2507-q4_K_M, judge qwen3:14b-q8_0 (local stand-ins). Every model
reply is cached in var/dt1/llm_calls.sqlite and every finished row is appended to its JSONL, so a pause resumes.
Rows hold model output about dataset text and stay under var/dt1; runs/dt1 gets ids and metrics only.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.dt1 import dates as D  # noqa: E402
from tam.dt1 import resolver as RS  # noqa: E402
from tam.tier1 import reader as R  # noqa: E402
from tam.tier1.backends import CachedChat, CallCache, OllamaNative  # noqa: E402
from tam.tier1.items import Item  # noqa: E402
from tam.tier1.run import RunSpec, judge_question, read_question  # noqa: E402

SEED = 20261107
VAR = Path(os.environ.get("TAM_VAR_DIR", ROOT / "var" / "dt1"))
RUNS = ROOT / "runs" / "dt1"
ROWS = VAR / "rows"
CACHE_PATH = VAR / "llm_calls.sqlite"
PREP = ROOT / "data" / "prepared"
DUMPS = {
    "locomo_refined": ROOT / "runs/arms/t1items/items/A2_fitw0@32768_locomo_refined.jsonl",
    "longmemeval_s": ROOT / "runs/arms/longmemeval_s_full/items/A2_fitw0@32768_longmemeval_s.jsonl",
    "beam_100k": ROOT / "runs/arms/t1items/items/A2_fitw0@32768_beam_100k.jsonl",
}
READER_BUDGET = 8_192            # o200k tokens of prompt (Tier 1 default); the 32k list is cut to its rank-order prefix
READER_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
JUDGE_MODEL = "qwen3:14b-q8_0"
READER_CTX = 16_384
READER_BATCH = 2_048
ARMS = ("off", "on")
RELATIVE_KINDS = {"yesterday", "tomorrow", "last_night", "day_before_yesterday", "day_after_tomorrow", "last_weekday",
                  "last_weekend", "this_weekend", "last_week", "next_week", "last_month", "next_month", "last_year",
                  "next_year", "last_month_name", "last_season", "vague_ago", "n_days_ago", "n_weeks_ago",
                  "n_months_ago", "n_years_ago"}
# targets before the time trim: (stratum -> n). T = temporal, C = control (other categories)
TARGETS = {"T_locomo_refined": 70, "T_longmemeval_s": 45, "T_beam_100k": 35,
           "C_locomo_refined": 20, "C_longmemeval_s": 15, "C_beam_100k": 15}
PREFILL_A, PREFILL_B = 1.59e-3, 6.1e-8       # reader prefill seconds: a*new + b*(total^2 - cached^2), measured for D2
QWEN_PER_O200K = {"locomo_refined": 1.16, "longmemeval_s": 1.06, "beam_100k": 1.05}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict, lock: threading.Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def perm(ids: list, key: str) -> list:
    out = sorted(ids)
    random.Random(f"{SEED}:{key}").shuffle(out)
    return out


# ================================================================================================ data
def load_questions(ds: str) -> list[dict]:
    return read_jsonl(PREP / ds / "questions.jsonl")


def is_temporal(q: dict) -> bool:
    return q.get("governance") == "temporal"


def stratum_pool(ds: str, qs: list[dict], dumped: set[str]) -> dict[str, list[str]]:
    """Eligible ids per stratum: has a Search list in the dump; a control is any non-temporal question that is not an
    abstention item (abstention golds say nothing was said, so dates cannot matter)."""
    t = [q["qa_id"] for q in qs if is_temporal(q) and q["qa_id"] in dumped]
    c = [q["qa_id"] for q in qs if not is_temporal(q) and not q.get("_abstention") and q["qa_id"] in dumped]
    return {"T_" + ds: t, "C_" + ds: c}


def dumped_ids(ds: str) -> set[str]:
    ids = set()
    with open(DUMPS[ds], encoding="utf-8") as f:
        for line in f:
            # cheap: the qa_id is the first key of every record
            i = line.index('"qa_id": "') + 10
            ids.add(line[i:line.index('"', i)])
    return ids


def load_items(ds: str, want: set[str]) -> dict[str, list[Item]]:
    out = {}
    with open(DUMPS[ds], encoding="utf-8") as f:
        for line in f:
            i = line.index('"qa_id": "') + 10
            qa = line[i:line.index('"', i)]
            if qa in want:
                rec = json.loads(line)
                out[qa] = [Item(it["content"], it["message_ids"], it.get("score")) for it in rec["items"]][:100]
    return out


def arm_items(items: list[Item], arm: str) -> list[Item]:
    if arm == "off":
        return items
    return [Item(RS.annotate_item(it.content, kinds=RELATIVE_KINDS)[0], it.message_ids, it.score) for it in items]


def dataset_of(qa: str) -> str:
    return qa.split(":", 1)[0]


class Data:
    def __init__(self, sample: dict | None = None):
        self.q: dict[str, dict] = {}
        self.items: dict[str, list[Item]] = {}
        sel = defaultdict(set)
        if sample:
            for s, ids in sample["order"].items():
                for qa in ids:
                    sel[dataset_of(qa)].add(qa)
        for ds in DUMPS:
            for q in load_questions(ds):
                self.q[q["qa_id"]] = q
            if sel.get(ds):
                self.items.update(load_items(ds, sel[ds]))


# ================================================================================================ sample + plan
def cmd_sample(args) -> None:
    order = {}
    for ds in DUMPS:
        qs = load_questions(ds)
        pools = stratum_pool(ds, qs, dumped_ids(ds))
        for s, ids in pools.items():
            order[s] = perm(ids, s)
        log(ds, {s: len(v) for s, v in pools.items()})
    sample = {"seed": SEED, "targets": TARGETS, "order": {s: order[s][:TARGETS[s]] for s in TARGETS},
              "pool_sizes": {s: len(order[s]) for s in order}}
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "sample.json").write_text(json.dumps(sample, indent=1) + "\n")
    log("sample written")


def merged_order(sizes: dict[str, int], order: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Strata interleaved in proportion to their sizes, so any prefix covers every stratum evenly."""
    keyed = []
    for s, n in sizes.items():
        for i, qa in enumerate(order[s][:n]):
            keyed.append(((i + 0.5) / n, s, qa))
    keyed.sort(key=lambda t: (t[0], t[1]))
    return [(s, qa) for _, s, qa in keyed]


def prefill_s(new: int, cached: int = 0) -> float:
    tot = new + cached
    return PREFILL_A * new + PREFILL_B * (tot * tot - cached * cached)


def common_prefix_items(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def plan_one(data: Data, qa: str) -> dict:
    q = data.q[qa]
    ds = dataset_of(qa)
    spec = RunSpec(ds, "off", READER_BUDGET)
    tc: dict[str, int] = {}
    prompts = {}
    for arm in ARMS:
        its = arm_items(data.items[qa], arm)
        rp = R.build_prompt(ds, q, its, READER_BUDGET, scope=spec.scope, tok_cache=tc)
        prompts[arm] = (rp, its)
    off, on = prompts["off"][0], prompts["on"][0]
    same = off.prompt == on.prompt
    ratio = QWEN_PER_O200K[ds]
    kind = R.kind_of(ds)
    out_tokens = 250 if kind == "beam" else 40
    judge_s = 3.0 if kind == "binary" else 20.0 + (14.0 if q.get("category") == "event_ordering" else 0.0)
    dec = out_tokens / 35.0
    t_off = prefill_s(int(off.prompt_tokens * ratio)) + dec
    # the 'on' prompt shares the template header and the items before the first annotated one with 'off'
    k_same = common_prefix_items([it.content for it in prompts["off"][1][:off.n_kept]],
                                 [it.content for it in prompts["on"][1][:on.n_kept]])
    shared = 300 + sum(tc.get(it.content, 0) + 1 for it in prompts["off"][1][:k_same])
    t_on = 0.0 if same else prefill_s(int((on.prompt_tokens - shared) * ratio), int(shared * ratio)) + dec
    return {"qa_id": qa, "identical_prompts": same, "tokens_off": off.prompt_tokens, "tokens_on": on.prompt_tokens,
            "kept_off": off.n_kept, "kept_on": on.n_kept, "reader_s": round(t_off + t_on, 1),
            "judge_s": round(judge_s * (1 if same else 2), 1)}


def cmd_plan(args) -> None:
    sample = json.loads((RUNS / "sample.json").read_text())
    data = Data(sample)
    per = {}
    for s, ids in sample["order"].items():
        for qa in ids[:TARGETS[s]]:
            per[qa] = plan_one(data, qa)
    order = merged_order(TARGETS, sample["order"])
    cap = args.hours * 3600 - 60 * 4          # four model (re)loads
    tot, n_keep = 0.0, 0
    for i, (s, qa) in enumerate(order):
        c = per[qa]["reader_s"] + per[qa]["judge_s"]
        if tot + c > cap:
            break
        tot += c
        n_keep = i + 1
    kept = order[:n_keep]
    sizes = Counter(s for s, _ in kept)
    full = sum(per[qa]["reader_s"] + per[qa]["judge_s"] for _, qa in order)
    summ = {}
    for s in TARGETS:
        rows = [per[qa] for qa in sample["order"][s][:TARGETS[s]]]
        summ[s] = {"n": len(rows), "identical_prompts": sum(r["identical_prompts"] for r in rows),
                   "mean_tokens_off": round(float(np.mean([r["tokens_off"] for r in rows])), 0),
                   "mean_token_overhead": round(float(np.mean([r["tokens_on"] - r["tokens_off"] for r in rows])), 1),
                   "est_reader_s": round(sum(r["reader_s"] for r in rows)), "est_judge_s": round(sum(r["judge_s"] for r in rows))}
    plan = {"hours_cap": args.hours, "estimated_seconds_all_targets": round(full), "estimated_seconds_kept": round(tot),
            "questions_kept": n_keep, "sizes": dict(sizes), "per_stratum_all_targets": summ,
            "model": {"prefill_a": PREFILL_A, "prefill_b": PREFILL_B, "qwen_per_o200k": QWEN_PER_O200K}}
    (RUNS / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps(plan, indent=1))
    if args.write:
        sample["sizes"] = dict(sizes)
        sample["sizes_set"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        sample["run_order"] = [qa for _, qa in kept]
        sample["run_strata"] = {qa: s for s, qa in kept}
        (RUNS / "sample.json").write_text(json.dumps(sample, indent=1) + "\n")
        log("sizes and run order written to runs/dt1/sample.json")


# ================================================================================================ read / judge
def _ollama_request_with_batch(self, messages, *, max_tokens, json_mode, think, temperature):
    """OllamaNative.request plus options.num_batch (as scripts/d2_answers.py)."""
    from tam.models import ModelError, _post
    from tam.tier1.backends import _OVERFLOW_RE, Completion
    options: dict = {"temperature": temperature}
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    if self.num_ctx:
        options["num_ctx"] = self.num_ctx
    if getattr(self, "_batch", None):
        options["num_batch"] = self._batch
    body: dict = {"model": self.model, "messages": messages, "stream": False, "options": options, "truncate": False}
    if think is not None:
        body["think"] = think
    if json_mode:
        body["format"] = "json"
    t0 = time.time()
    try:
        resp = _post(self.root + "/api/chat", body, "", self.timeout, self.attempts)
    except ModelError as e:
        m = _OVERFLOW_RE.search(str(e))
        if not m:
            raise
        return Completion(text="", seconds=time.time() - t0, finish_reason="context_overflow",
                          meta={"model_prompt_tokens": int(m.group(1)), "ctx": int(m.group(2)), "error": str(e)[-200:]})
    wall = time.time() - t0
    msg = resp.get("message") or {}
    ns = 1e9
    meta = {"total_s": round(resp.get("total_duration", 0) / ns, 3), "load_s": round(resp.get("load_duration", 0) / ns, 3),
            "prompt_eval_s": round(resp.get("prompt_eval_duration", 0) / ns, 3),
            "eval_s": round(resp.get("eval_duration", 0) / ns, 3)}
    return Completion(text=msg.get("content") or "", prompt_tokens=int(resp.get("prompt_eval_count", 0)),
                      completion_tokens=int(resp.get("eval_count", 0)), seconds=wall,
                      finish_reason=resp.get("done_reason"), meta=meta)


def reader_chat() -> CachedChat:
    backend = OllamaNative(READER_MODEL, num_ctx=READER_CTX, timeout=3600, attempts=6)
    backend._batch = READER_BATCH
    backend.request = _ollama_request_with_batch.__get__(backend)
    return CachedChat(backend, CallCache(CACHE_PATH))


def judge_chat() -> CachedChat:
    backend = OllamaNative(JUDGE_MODEL, timeout=3600, attempts=6)
    backend.request = _ollama_request_with_batch.__get__(backend)
    return CachedChat(backend, CallCache(CACHE_PATH))


def load_plan_sample() -> dict:
    s = json.loads((RUNS / "sample.json").read_text())
    if "run_order" not in s:
        raise SystemExit("no run_order in runs/dt1/sample.json (run: plan --write)")
    return s


def cmd_read(args) -> None:
    sample = load_plan_sample()
    data = Data(sample)
    chat = reader_chat()
    path = ROWS / "answers.jsonl"
    done = {(r["qa_id"], r["arm"]) for r in read_jsonl(path) if r.get("answer") is not None}
    tasks = [(qa, arm) for qa in sample["run_order"] for arm in ARMS if (qa, arm) not in done]
    if args.limit:
        tasks = tasks[:args.limit]
    lock = threading.Lock()
    tok_cache: dict[str, int] = {}
    spent = sum(float((r.get("reader_call") or {}).get("seconds") or 0) for r in read_jsonl(path))
    cap = args.max_hours * 3600
    log("read: %d calls to run, %.0f s already spent, cap %.0f s" % (len(tasks), spent, cap))
    t_start = time.time()
    for n, (qa, arm) in enumerate(tasks):
        if spent > cap:
            log("time cap reached after %d calls" % n)
            break
        ds = dataset_of(qa)
        its = arm_items(data.items[qa], arm)
        spec = RunSpec(ds, arm, READER_BUDGET)
        row = read_question(spec, data.q[qa], its, chat, tok_cache)
        row["stratum"] = sample["run_strata"][qa]
        row["position"] = sample["run_order"].index(qa)
        row.pop("kept_message_ids", None)
        spent += float((row.get("reader_call") or {}).get("seconds") or 0)
        append_jsonl(path, row, lock)
        if n % 10 == 0:
            log("read %d/%d  spent %.0f s  last %s %s %.1f s%s" % (n + 1, len(tasks), spent, qa.split(":", 1)[0], arm,
                (row.get("reader_call") or {}).get("seconds", 0), " (error)" if row.get("error") else ""))
    log("read done; reader seconds spent (incl. cache hits at their recorded time) %.0f" % spent)


def cmd_judge(args) -> None:
    sample = load_plan_sample()
    data = Data(None)
    chat = judge_chat()
    out = ROWS / "judged.jsonl"
    done = {(r["qa_id"], r["arm"]) for r in read_jsonl(out) if r.get("judge") is not None or r.get("error")}
    rows = [r for r in read_jsonl(ROWS / "answers.jsonl") if (r["qa_id"], r["arm"]) not in done]
    lock = threading.Lock()
    log("judge: %d rows" % len(rows))
    t0 = time.time()

    def one(r):
        ds = dataset_of(r["qa_id"])
        spec = RunSpec(ds, r["arm"], READER_BUDGET)
        res = judge_question(spec, data.q[r["qa_id"]], dict(r), chat)
        append_jsonl(out, res, lock)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, rows))
    log("judge done in %.0f s" % (time.time() - t0))


# ================================================================================================ report
def boot_diff(pairs: list[tuple[str, float]], n_boot: int = 10_000, seed: int = SEED) -> tuple[float, float, float]:
    """pairs = (user_id, on - off). Mean difference and a user-clustered percentile bootstrap 95% interval."""
    if not pairs:
        return (float("nan"),) * 3
    by = defaultdict(list)
    for u, d in pairs:
        by[u].append(d)
    users = sorted(by)
    sums = np.array([sum(by[u]) for u in users])
    cnt = np.array([len(by[u]) for u in users], dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(users), size=len(users))
        means[b] = sums[idx].sum() / cnt[idx].sum()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(sums.sum() / cnt.sum()), float(lo), float(hi)


def mcnemar(on_only: int, off_only: int) -> float:
    import math
    n = on_only + off_only
    if n == 0:
        return 1.0
    k = min(on_only, off_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmd_report(args) -> None:
    sample = json.loads((RUNS / "sample.json").read_text())
    data = Data(sample)
    judged = {(r["qa_id"], r["arm"]): r for r in read_jsonl(ROWS / "judged.jsonl")}
    strata = sample.get("run_strata", {})
    pairs = []
    for qa in sample["run_order"]:
        a, b = judged.get((qa, "off")), judged.get((qa, "on"))
        if a is None or b is None or a.get("judge") is None or b.get("judge") is None:
            continue
        q = data.q[qa]
        alts = D.parse_gold(q["answer"])
        pairs.append({"qa_id": qa, "stratum": strata[qa], "dataset": dataset_of(qa), "user_id": q["user_id"],
                      "temporal": is_temporal(q), "off": a["score"], "on": b["score"],
                      "identical": a["prompt_sha256"] == b["prompt_sha256"],
                      "gold_kind": D.gold_summary_kind(alts), "category": q.get("category"),
                      "tokens_off": a["prompt_tokens_o200k"], "tokens_on": b["prompt_tokens_o200k"],
                      "kept_off": a["n_kept"], "kept_on": b["n_kept"],
                      "ev_off": a.get("evidence_in_context"), "ev_on": b.get("evidence_in_context"),
                      "err_off": bool(a.get("error")), "err_on": bool(b.get("error"))})
    def summ(sel: list[dict], name: str) -> dict:
        if not sel:
            return {"name": name, "n": 0}
        d = [(p["user_id"], 100.0 * (p["on"] - p["off"])) for p in sel]
        m, lo, hi = boot_diff(d)
        on_only = sum(1 for p in sel if p["on"] > p["off"])
        off_only = sum(1 for p in sel if p["on"] < p["off"])
        aff = [p for p in sel if not p["identical"]]
        return {"name": name, "n": len(sel), "users": len({p["user_id"] for p in sel}),
                "off": round(100 * float(np.mean([p["off"] for p in sel])), 2),
                "on": round(100 * float(np.mean([p["on"] for p in sel])), 2),
                "diff": round(m, 2), "ci95_user_clustered": [round(lo, 2), round(hi, 2)],
                "on_better": on_only, "off_better": off_only, "p_sign_exact": round(mcnemar(on_only, off_only), 4),
                "prompt_changed": len(aff),
                "diff_on_changed_prompts_only": round(float(np.mean([100 * (p["on"] - p["off"]) for p in aff])), 2) if aff else None}
    T = [p for p in pairs if p["temporal"]]
    C = [p for p in pairs if not p["temporal"]]
    def evshare(sel, k):
        v = [p[k] for p in sel if p[k] is not None]
        return round(100 * float(np.mean(v)), 2) if v else None
    rep = {"pairs": len(pairs), "temporal": summ(T, "temporal"), "controls": summ(C, "controls"),
           "evidence_in_prompt_pct": {"temporal_off": evshare(T, "ev_off"), "temporal_on": evshare(T, "ev_on"),
                                      "controls_off": evshare(C, "ev_off"), "controls_on": evshare(C, "ev_on")},
           "mean_items_kept": {"off": round(float(np.mean([p["kept_off"] for p in pairs])), 1) if pairs else None,
                               "on": round(float(np.mean([p["kept_on"] for p in pairs])), 1) if pairs else None},
           "errors": {"off": sum(p["err_off"] for p in pairs), "on": sum(p["err_on"] for p in pairs)},
           "by_dataset": {ds: {"temporal": summ([p for p in T if p["dataset"] == ds], ds + " temporal"),
                               "controls": summ([p for p in C if p["dataset"] == ds], ds + " controls")} for ds in DUMPS},
           "locomo_temporal_by_gold_kind": {k: summ([p for p in T if p["dataset"] == "locomo_refined" and p["gold_kind"] == k], k)
                                           for k in sorted({p["gold_kind"] for p in T if p["dataset"] == "locomo_refined"})},
           "beam_temporal_by_category": {k: summ([p for p in T if p["dataset"] == "beam_100k" and p["category"] == k], k)
                                         for k in sorted({p["category"] for p in T if p["dataset"] == "beam_100k"})},
           "token_overhead_mean": round(float(np.mean([p["tokens_on"] - p["tokens_off"] for p in pairs])), 1) if pairs else None}
    # gold-date presence in what the reader actually saw (the 8,192-token prefix), temporal questions with a date gold
    answers = {(r["qa_id"], r["arm"]): r for r in read_jsonl(ROWS / "answers.jsonl")}
    pres = defaultdict(lambda: {"n": 0, "off": 0, "on": 0})
    for p in T:
        qa = p["qa_id"]
        alts = D.parse_gold(data.q[qa]["answer"])
        if not D.date_gold(alts) or (qa, "off") not in answers or (qa, "on") not in answers:
            continue
        got = {}
        for arm in ARMS:
            its = arm_items(data.items[qa], arm)[:answers[(qa, arm)]["n_kept"]]
            got[arm] = bool(D.gold_present(alts, D.text_dates("\n".join(i.content for i in its))))
        for key in (p["dataset"], "pooled"):
            pres[key]["n"] += 1
            pres[key]["off"] += got["off"]
            pres[key]["on"] += got["on"]
    rep["gold_date_in_reader_prefix"] = {k: {"n": v["n"], "off_pct": round(100 * v["off"] / v["n"], 1),
                                             "on_pct": round(100 * v["on"] / v["n"], 1)} for k, v in pres.items() if v["n"]}
    t = rep["temporal"]
    c = rep["controls"]
    if t.get("n"):
        rep["verdict"] = {
            "temporal_diff_at_least_5_and_ci_above_0": bool(t["diff"] >= 5 and t["ci95_user_clustered"][0] > 0),
            "controls_loss_at_most_1": bool(c.get("n") and c["diff"] >= -1.0),
            "temporal_harm_point_estimate_below_minus_2": bool(t["diff"] <= -2.0)}
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "metrics.json").write_text(json.dumps(rep, indent=1) + "\n")
    md = ["# DT1 answer-run metrics (generated; metrics only)", "",
          "| group | n | off | on | diff | 95% CI (user-clustered) | on better | off better | prompt changed |", "|---|---|---|---|---|---|---|---|---|"]
    def line(s):
        if not s.get("n"):
            return "| %s | 0 | | | | | | | |" % s["name"]
        return "| %s | %d | %.1f | %.1f | %+.1f | [%+.1f, %+.1f] | %d | %d | %d |" % (
            s["name"], s["n"], s["off"], s["on"], s["diff"], s["ci95_user_clustered"][0], s["ci95_user_clustered"][1],
            s["on_better"], s["off_better"], s["prompt_changed"])
    md.append(line(rep["temporal"]))
    md.append(line(rep["controls"]))
    for ds, v in rep["by_dataset"].items():
        md.append(line(v["temporal"]))
        md.append(line(v["controls"]))
    for k, v in rep["locomo_temporal_by_gold_kind"].items():
        md.append(line(v))
    for k, v in rep["beam_temporal_by_category"].items():
        md.append(line(v))
    md += ["", "```", json.dumps(rep.get("verdict"), indent=1), "```"]
    (RUNS / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    p = sub.add_parser("plan")
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--write", action="store_true")
    p = sub.add_parser("read")
    p.add_argument("--max-hours", type=float, default=1.45)
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("judge")
    p.add_argument("--workers", type=int, default=2)
    sub.add_parser("report")
    args = ap.parse_args()
    VAR.mkdir(parents=True, exist_ok=True)
    {"sample": cmd_sample, "plan": cmd_plan, "read": cmd_read, "judge": cmd_judge, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
