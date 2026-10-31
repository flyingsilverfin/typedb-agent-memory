"""Tier 1 orchestration: reader + judge over a set of questions, given each question's retrieved items.

One output file per (dataset, arm, budget): `runs/tier1/<ts>/<dataset>_<arm>_<budget>.jsonl`, one line per
question, appended and flushed as each question finishes, plus `<same stem>.summary.json` and a run-level
`summary.json`. Rerunning into the same directory resumes: questions with a row and no error are skipped, and
every model call is cached (backends.CallCache), so even a fresh directory replays finished work for free.

Concurrency: `concurrency` questions in flight, each question's calls sequential (reader, then judge, then any
event-ordering alignment calls), and a shared semaphore caps model calls in flight at the same number.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

from tam import config
from tam.tier1 import judge as judge_mod
from tam.tier1 import reader as reader_mod
from tam.tier1.items import TOP_K, Item

RUNS_DIR = config.RUNS_DIR / "tier1"
CACHE_PATH = RUNS_DIR / "cache" / "llm_calls.sqlite"


def load_questions(dataset: str) -> list[dict]:
    path = config.DATA_DIR / "prepared" / dataset / "questions.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_questions(questions: list[dict], limit: int | None = None, qa_ids: list[str] | None = None,
                     seed: int = 0) -> list[dict]:
    """`qa_ids` keeps exactly those; `limit` takes a category-stratified sample (seeded shuffle within each
    category, then round-robin over categories), returned in dataset order."""
    if qa_ids:
        want = set(qa_ids)
        out = [q for q in questions if q["qa_id"] in want]
        missing = want - {q["qa_id"] for q in out}
        if missing:
            raise ValueError(f"unknown qa_ids: {sorted(missing)[:5]}")
        return out
    if not limit or limit >= len(questions):
        return list(questions)
    order = {q["qa_id"]: i for i, q in enumerate(questions)}
    groups: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        groups[str(q.get("category"))].append(q)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    picked: list[dict] = []
    names = sorted(groups)
    while len(picked) < limit:
        for n in names:
            if groups[n] and len(picked) < limit:
                picked.append(groups[n].pop())
    return sorted(picked, key=lambda q: order[q["qa_id"]])


def base_id(mid: str) -> str:
    return mid.split("#p", 1)[0]


def evidence_in_context(question: dict, kept_mids: list[str]) -> float | None:
    ev = {base_id(e) for e in question.get("evidence") or []}
    if not ev:
        return None
    kept = {base_id(m) for m in kept_mids}
    return len(ev & kept) / len(ev)


@dataclass
class RunSpec:
    dataset: str
    arm: str
    budget: int
    scope: str = "prompt"
    eo_field: str = "final_score"
    reader_think: bool | None = False
    judge_think: bool | None = False
    concurrency: int = 2
    top_k: int = TOP_K

    @property
    def stem(self) -> str:
        return f"{self.dataset}_{self.arm}_{self.budget}"


def items_sha256(items: list[Item]) -> str:
    blob = json.dumps([i.as_dict() for i in items], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def read_question(spec: RunSpec, q: dict, items: list[Item], reader_chat, tok_cache: dict[str, int]) -> dict:
    """Reader half: the row up to the answer (or a reader error)."""
    row = {"qa_id": q["qa_id"], "dataset": spec.dataset, "arm": spec.arm, "budget": spec.budget,
           "items_sha256": items_sha256(items),
           "category": q.get("category"), "governance": q.get("governance"),
           "abstention": bool(q.get("_abstention")), "question": q["query"], "gold": q.get("answer")}
    try:
        rp, answer, reader_call, fallback = reader_mod.read_within_context(
            reader_chat, spec.dataset, q, items, spec.budget, scope=spec.scope, top_k=spec.top_k,
            think=spec.reader_think, tok_cache=tok_cache)
    except Exception as e:  # noqa: BLE001 - one failed call must not stop the run; the row records it
        rp = reader_mod.build_prompt(spec.dataset, q, items, spec.budget, scope=spec.scope, top_k=spec.top_k,
                                     tok_cache=tok_cache)
        row.update(_prompt_fields(q, rp))
        row.update(answer=None, reader_call=None, judge=None, score=0.0,
                   error=f"reader: {type(e).__name__}: {str(e)[:300]}")
        return row
    row.update(_prompt_fields(q, rp))
    row.update(context_fallback=fallback, answer=answer, reader_call=reader_call)
    return row


def judge_question(spec: RunSpec, q: dict, row: dict, judge_chat) -> dict:
    """Judge half: completes a row from read_question (rows with a reader error pass through)."""
    if row.get("answer") is None:
        return row
    try:
        verdict = judge_mod.judge(judge_chat, reader_mod.kind_of(spec.dataset), q, row["answer"],
                                  eo_field=spec.eo_field, think=spec.judge_think)
    except Exception as e:  # noqa: BLE001
        row.update(judge=None, score=0.0, error=f"judge: {type(e).__name__}: {str(e)[:300]}")
        return row
    row["judge"] = verdict
    row["score"] = verdict["score"]
    row["error"] = f"judge-parse: {verdict['error']}" if verdict.get("error") else None
    return row


def process_question(spec: RunSpec, q: dict, items: list[Item], reader_chat, judge_chat,
                     tok_cache: dict[str, int]) -> dict:
    return judge_question(spec, q, read_question(spec, q, items, reader_chat, tok_cache), judge_chat)


def _prompt_fields(q: dict, rp) -> dict:
    return {"n_items": rp.n_items, "n_kept": rp.n_kept, "prompt_tokens_o200k": rp.prompt_tokens,
            "items_tokens_o200k": rp.items_tokens, "truncated_to_top_k": rp.truncated_to_top_k,
            "evidence_in_context": evidence_in_context(q, rp.kept_message_ids),
            "kept_message_ids": rp.kept_message_ids,
            "prompt_sha256": hashlib.sha256(rp.prompt.encode("utf-8")).hexdigest()[:16]}


def _read_rows(path: Path) -> dict[str, dict]:
    """Last row per qa_id (a retried question appends a newer row)."""
    rows: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["qa_id"]] = r
    return rows


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


def call_stats(calls: list[dict]) -> dict:
    fresh = [c for c in calls if not c.get("cached")]
    out = {"calls": len(calls), "cached": len(calls) - len(fresh), "fresh": len(fresh),
           "safety_cap_hits": sum(1 for c in calls if c.get("safety_cap_hit"))}
    if fresh:
        secs = [c["seconds"] for c in fresh]
        out.update(mean_s=round(statistics.fmean(secs), 2), median_s=round(statistics.median(secs), 2),
                   p90_s=round(_pct(secs, 0.9), 2), max_s=round(max(secs), 2),
                   mean_prompt_tokens=round(statistics.fmean(c["prompt_tokens"] for c in fresh), 1),
                   mean_completion_tokens=round(statistics.fmean(c["completion_tokens"] for c in fresh), 1))
        metas = [c.get("meta") or {} for c in fresh]
        pe = sum(m.get("prompt_eval_s", 0) for m in metas)
        ev = sum(m.get("eval_s", 0) for m in metas)
        tot = sum(m.get("total_s", 0) for m in metas)
        if pe > 0:
            out["prompt_tok_per_s"] = round(sum(c["prompt_tokens"] - (c.get("meta") or {}).get(
                "prompt_cached_tokens", 0) for c in fresh) / pe, 1)
        if ev > 0:
            out["gen_tok_per_s"] = round(sum(c["completion_tokens"] for c in fresh) / ev, 1)
        if tot > 0:
            load = sum(m.get("load_s", 0) for m in metas)
            # Ollama's total includes time queued behind other requests for the same model; compute is
            # load + prompt eval + generation. load_s > 0 on most calls means models are being swapped.
            out["mean_server_s"] = round(tot / len(fresh), 2)
            out["mean_load_s"] = round(load / len(fresh), 2)
            out["mean_compute_s"] = round((load + pe + ev) / len(fresh), 2)
            out["mean_wait_in_server_s"] = round(max(0.0, tot - load - pe - ev) / len(fresh), 2)
            out["calls_with_model_load"] = sum(1 for m in metas if m.get("load_s", 0) > 1.0)
    return out


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def summarise(rows: list[dict], spec: RunSpec | None = None) -> dict:
    def agg(rs: list[dict]) -> dict:
        return {"n": len(rs), "score": _mean([r["score"] for r in rs]),
                "score_0_100": round(100 * statistics.fmean(r["score"] for r in rs), 1) if rs else None}

    by_cat, by_gov, by_abs = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category"))].append(r)
        if r.get("governance"):
            by_gov[r["governance"]].append(r)
        by_abs["abstention" if r.get("abstention") else "answerable"].append(r)
    reader_calls = [r["reader_call"] for r in rows if r.get("reader_call")]
    judge_calls, eq_calls = [], []
    for r in rows:
        for c in (r.get("judge") or {}).get("calls", []):
            (eq_calls if c["kind"] == "equivalence" else judge_calls).append(c)
    ratios = [c["prompt_tokens"] / r["prompt_tokens_o200k"] for r in rows
              if (c := r.get("reader_call")) and c.get("prompt_tokens") and r.get("prompt_tokens_o200k")]
    ev = [r["evidence_in_context"] for r in rows if r.get("evidence_in_context") is not None]
    out = {
        **({"dataset": spec.dataset, "arm": spec.arm, "budget": spec.budget, "scope": spec.scope}
           if spec else {}),
        "overall": agg(rows),
        "by_category": {k: agg(v) for k, v in sorted(by_cat.items())},
        "by_governance": {k: agg(v) for k, v in sorted(by_gov.items())},
        "by_abstention": {k: agg(v) for k, v in sorted(by_abs.items())},
        "errors": {"reader": sum(1 for r in rows if (r.get("error") or "").startswith("reader")),
                   "judge": sum(1 for r in rows if (r.get("error") or "").startswith("judge:")),
                   "judge_parse": sum(1 for r in rows if (r.get("error") or "").startswith("judge-parse"))},
        "context": {"mean_items_offered": _mean([r["n_items"] for r in rows]),
                    "mean_items_kept": _mean([r["n_kept"] for r in rows]),
                    "median_prompt_tokens_o200k": int(statistics.median(r["prompt_tokens_o200k"] for r in rows))
                    if rows else None,
                    "max_prompt_tokens_o200k": max((r["prompt_tokens_o200k"] for r in rows), default=None),
                    "mean_evidence_in_context": _mean(ev), "n_with_evidence": len(ev),
                    "reader_tokens_per_o200k_token": _mean(ratios),
                    "context_fallbacks": sum(1 for r in rows if r.get("context_fallback"))},
        "timing": {"reader": call_stats(reader_calls), "judge": call_stats(judge_calls),
                   "equivalence": call_stats(eq_calls)},
    }
    if rows and reader_mod.kind_of(rows[0]["dataset"]) == "beam":
        alt = {}
        for field in judge_mod.EO_SCORE_FIELDS:
            vals = []
            for r in rows:
                j = r.get("judge") or {}
                if r.get("category") == "event_ordering" and j.get("event_ordering") is not None:
                    v = j.get("llm_judge_score") if field == "llm_judge_score" else j["event_ordering"][field]
                else:
                    v = r["score"]
                vals.append(v if v is not None else 0.0)
            alt[f"event_ordering_scored_by_{field}"] = _mean(vals)
        out["beam_alternatives"] = alt
    return out


class Tier1Runner:
    def __init__(self, reader_chat, judge_chat, out_dir: Path, progress: bool = True, phased: bool = True):
        self.phased = phased
        self.reader_chat = reader_chat
        self.judge_chat = judge_chat
        self.out_dir = Path(out_dir)
        self.progress = progress
        self.tok_cache: dict[str, int] = {}

    def run(self, spec: RunSpec, questions: list[dict], items_by_qa: dict[str, list[Item]],
            items_source: str = "") -> dict:
        reader_mod.kind_of(spec.dataset)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{spec.stem}.jsonl"
        cfg_path = self.out_dir / f"{spec.stem}.config.json"
        cfg = {"spec": asdict(spec), "reader": self.reader_chat.identity(), "judge": self.judge_chat.identity(),
               "items_source": items_source}
        if cfg_path.exists():
            old = json.loads(cfg_path.read_text())

            def key(c: dict) -> dict:  # concurrency may change between invocations; nothing else may
                return {"spec": {k: v for k, v in c["spec"].items() if k != "concurrency"},
                        "reader": c["reader"], "judge": c["judge"]}
            if key(old) != key(cfg):
                raise ValueError(f"{cfg_path} was written with a different configuration; use a new --out")
        else:
            cfg_path.write_text(json.dumps(cfg, indent=1))
        missing = [q["qa_id"] for q in questions if q["qa_id"] not in items_by_qa]
        if missing:
            raise ValueError(f"{len(missing)} questions have no items, e.g. {missing[:3]}")
        # A row is reused only if it finished (a judge-parse error is a final verdict) and was made from the same
        # items; otherwise the question runs again and its new row supersedes the old one.
        current = {q["qa_id"]: items_sha256(items_by_qa[q["qa_id"]]) for q in questions}
        done = {k: r for k, r in _read_rows(path).items()
                if (not r.get("error") or r["error"].startswith("judge-parse"))
                and r.get("items_sha256") == current.get(k)}
        todo = [q for q in questions if q["qa_id"] not in done]
        if self.progress:
            print(f"{spec.stem}: {len(questions)} questions, {len(questions) - len(todo)} already done, "
                  f"{len(todo)} to run (concurrency {spec.concurrency})", flush=True)
        lock = threading.Lock()
        t0 = time.time()
        state = {"done": 0, "score": 0.0}
        with open(path, "a", encoding="utf-8") as fh:
            def emit(row: dict) -> None:
                with lock:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    state["done"] += 1
                    state["score"] += row["score"]
                    if self.progress:
                        self._progress(row, state, len(todo), t0)

            with ThreadPoolExecutor(max_workers=spec.concurrency) as pool:
                if self.phased:
                    # All reader calls, then all judge calls: Ollama on the Mac keeps two models resident and one
                    # slot is the embedder, so alternating reader and judge reloads a model on almost every call.
                    futs = [pool.submit(read_question, spec, q, items_by_qa[q["qa_id"]], self.reader_chat,
                                        self.tok_cache) for q in todo]
                    partial = []
                    for i, fut in enumerate(as_completed(futs), 1):
                        partial.append(fut.result())
                        if self.progress and (i % 10 == 0 or i == len(futs)):
                            print(f"  reader {i}/{len(futs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                    by_id = {q["qa_id"]: q for q in todo}
                    futs = [pool.submit(judge_question, spec, by_id[r["qa_id"]], r, self.judge_chat)
                            for r in partial]
                else:
                    futs = [pool.submit(process_question, spec, q, items_by_qa[q["qa_id"]], self.reader_chat,
                                        self.judge_chat, self.tok_cache) for q in todo]
                for fut in as_completed(futs):
                    emit(fut.result())
        rows_by_qa = _read_rows(path)
        wanted = [q["qa_id"] for q in questions]
        rows = [rows_by_qa[k] for k in wanted if k in rows_by_qa]
        summary = summarise(rows, spec)
        summary["wall_seconds_this_invocation"] = round(time.time() - t0, 1)
        summary["models"] = {"reader": cfg["reader"], "judge": cfg["judge"]}
        summary["items_source"] = items_source
        summary["file"] = str(path)
        (self.out_dir / f"{spec.stem}.summary.json").write_text(json.dumps(summary, indent=1))
        self.write_run_summary()
        return summary

    @staticmethod
    def _progress(row: dict, state: dict, total: int, t0: float) -> None:
        rc = row.get("reader_call") or {}
        jc = (row.get("judge") or {}).get("calls", [])
        js = sum(c["seconds"] for c in jc if not c.get("cached"))
        n = state["done"]
        eta = (time.time() - t0) / n * (total - n)
        print(f"  [{n}/{total}] {row['qa_id']} s={row['score']:.2f} kept={row['n_kept']}/{row['n_items']} "
              f"tok={row['prompt_tokens_o200k']} reader={rc.get('seconds', 0):.1f}s{'(c)' if rc.get('cached') else ''} "
              f"judge={js:.1f}s/{len(jc)}calls mean={state['score'] / n:.3f} eta={eta / 60:.1f}min"
              + (f" ERR {row['error'][:80]}" if row.get("error") else ""), flush=True)

    def write_run_summary(self) -> None:
        out = {}
        for p in sorted(self.out_dir.glob("*.summary.json")):
            s = json.loads(p.read_text())
            out[p.name[:-len(".summary.json")]] = {"overall": s["overall"], "by_category": s["by_category"],
                                                   "by_governance": s["by_governance"],
                                                   "errors": s["errors"], "timing": s["timing"],
                                                   **({"beam_alternatives": s["beam_alternatives"]}
                                                      if "beam_alternatives" in s else {})}
        (self.out_dir / "summary.json").write_text(json.dumps(out, indent=1))
