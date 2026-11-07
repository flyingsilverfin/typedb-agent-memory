"""RD1 Part B: the resumable, chunked reader+judge run and the paired report.

`run_loop` takes the next CHUNK questions of the pre-registered order that still miss a row, does all their reader
calls (a question's arms N, T, S one after the other so Ollama's KV prefix is reused; an arm whose prompt hash equals
an earlier arm's reuses that arm's answer and verdict), then all their judge calls, then appends one row per
(qa_id, arm) to rows.jsonl. Every model call goes through CachedChat + CallCache, so a rerun costs nothing. Nothing
here kills, restarts or times out a stalled call. Rows with text live under var/ only; `build_metrics` returns numbers
and qa_ids only.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from tam.tier1 import run as t1
from tam.tier1.backends import CachedChat, CallCache, Completion, OllamaNative
from tam.tier1.compare import bootstrap_ci
from tam.tier1.items import Item

DS = "beam_100k"
ARMS = ("N", "T", "S")
CHUNK = 6
BUDGET = 12_288            # o200k tokens of the whole prompt: items (<= 8,192 prompt) + up to ~1,500 of lines
TOP_K = 150                # build_prompt's item cap (AML's 100 would cut the appended lines if 100 items fit)
READER_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
JUDGE_MODEL = "qwen3:14b-q8_0"
READER_CTX = 40_960        # as scripts/d2_answers.py
READER_BATCH = 2_048
N_BOOT, BOOT_SEED = 10_000, 0


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ backends
class OllamaBatch(OllamaNative):
    """OllamaNative plus options.num_batch (READER_BATCH), as scripts/d2_answers.py builds its reader."""
    batch: Optional[int] = None

    def request(self, messages, *, max_tokens, json_mode, think, temperature) -> Completion:
        if not self.batch:
            return super().request(messages, max_tokens=max_tokens, json_mode=json_mode, think=think,
                                   temperature=temperature)
        # the same body as OllamaNative.request with one more option; copied from scripts/d2_answers.py
        from tam.models import ModelError, _post
        from tam.tier1.backends import _OVERFLOW_RE
        options: dict = {"temperature": temperature, "num_batch": self.batch}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        body: dict = {"model": self.model, "messages": messages, "stream": False, "options": options,
                      "truncate": False}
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
                              meta={"model_prompt_tokens": int(m.group(1)), "ctx": int(m.group(2)),
                                    "error": str(e)[-200:]})
        msg = resp.get("message") or {}
        ns = 1e9
        meta = {"total_s": round(resp.get("total_duration", 0) / ns, 3),
                "load_s": round(resp.get("load_duration", 0) / ns, 3),
                "prompt_eval_s": round(resp.get("prompt_eval_duration", 0) / ns, 3),
                "eval_s": round(resp.get("eval_duration", 0) / ns, 3)}
        if resp.get("prompt_eval_cached_count") is not None:
            meta["prompt_cached_tokens"] = resp["prompt_eval_cached_count"]
        return Completion(text=msg.get("content") or "", prompt_tokens=int(resp.get("prompt_eval_count", 0)),
                          completion_tokens=int(resp.get("eval_count", 0)), seconds=time.time() - t0,
                          finish_reason=resp.get("done_reason"), meta=meta)


def make_chats(cache_path: Path) -> tuple[CachedChat, CachedChat]:
    """(reader, judge) on the local Ollama, both cached in one sqlite file (the Mac is touched only by calls)."""
    cache = CallCache(cache_path)
    rb = OllamaBatch(READER_MODEL, num_ctx=READER_CTX, timeout=3600, attempts=6)
    rb.batch = READER_BATCH
    jb = OllamaNative(JUDGE_MODEL, timeout=3600, attempts=6)
    return CachedChat(rb, cache), CachedChat(jb, cache)


# ------------------------------------------------------------------------------------------------ rows
def is_final(row: dict) -> bool:
    """A finished row: no error, or a judge-parse error (a final verdict, scored 0, as Tier 1)."""
    e = row.get("error")
    return not e or e.startswith("judge-parse")


def read_rows(path: Path) -> dict:
    """(qa_id, arm) -> last final row."""
    rows = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if is_final(r):
                    rows[(r["qa_id"], r["arm"])] = r
    return rows


def append(path: Path, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def arm_items(ctx: dict, arm: str) -> list[Item]:
    """The kept A2 items followed by the arm's memory lines."""
    its = [Item(i["content"], list(i["message_ids"]), i.get("score")) for i in ctx["items"]]
    its += [Item(l["content"], list(l["message_ids"]), l.get("score")) for l in ctx["lines"][arm]]
    return its


def judge_status(row: dict) -> str:
    e = row.get("error")
    if not e:
        return "ok"
    return "parse_error" if e.startswith("judge-parse") else ("reader_error" if e.startswith("reader") else "error")


def fresh_seconds(calls: Sequence[dict]) -> float:
    return round(sum(c.get("seconds", 0.0) for c in calls if not c.get("cached")), 3)


def decorate(row: dict, entry: dict, chunk_no: int) -> dict:
    row = dict(row)
    j = row.get("judge") or {}
    row.update(kind=entry["kind"], cls=entry["class"], position=entry["position"], chunk=chunk_no,
               judge_status=judge_status(row),
               t_reader_s=0.0 if row.get("reused_from") else fresh_seconds(
                   [row["reader_call"]] if row.get("reader_call") else []),
               t_judge_s=0.0 if row.get("reused_from") else fresh_seconds(j.get("calls") or []),
               reader_cached=bool((row.get("reader_call") or {}).get("cached")))
    return row


# ------------------------------------------------------------------------------------------------ the loop
class RunAborted(RuntimeError):
    pass


def _spec(arm: str, concurrency: int) -> t1.RunSpec:
    return t1.RunSpec(dataset=DS, arm=arm, budget=BUDGET, concurrency=concurrency, top_k=TOP_K)


def run_chunk(entries: Sequence[dict], contexts: dict, questions: dict, reader_chat, judge_chat, rows: dict,
              concurrency: int, chunk_no: int, tok_cache: dict) -> tuple[list[dict], list[dict]]:
    """Reader calls for every question of the chunk, then judge calls. Returns (final rows, failed rows); `rows`
    (qa_id, arm) -> final row is updated with the new final rows."""
    t0 = time.time()
    plan = []
    for e in entries:
        ctx = contexts[e["qa_id"]]
        shas = ctx["prompt_sha"]
        arms = [a for a in e["arms"] if (e["qa_id"], a) not in rows]
        src = {}
        for i, a in enumerate(e["arms"]):
            earlier = [b for b in e["arms"][:i] if shas[b] == shas[a]]
            if earlier:
                src[a] = earlier[0]
        plan.append((e, arms, src))

    def read_unit(item):
        e, arms, src = item
        q, ctx = questions[e["qa_id"]], contexts[e["qa_id"]]
        out = {}
        for a in arms:                                   # N, T, S one after the other: the KV prefix is shared
            if a in src:
                continue
            row = t1.read_question(_spec(a, concurrency), q, arm_items(ctx, a), reader_chat, tok_cache)
            if row.get("answer") is not None and row["prompt_sha256"] != ctx["prompt_sha"][a]:
                row.update(answer=None, score=0.0, error=f"drift: prompt sha {row['prompt_sha256']} != "
                                                         f"{ctx['prompt_sha'][a]} recorded by `lines`")
            out[a] = row
        return out

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        read = list(pool.map(read_unit, plan))
    n_reader = sum(len(r) for r in read)

    def judge_unit(item):
        (e, arms, src), got = item
        q = questions[e["qa_id"]]
        for a, row in got.items():
            if row.get("answer") is not None:
                got[a] = t1.judge_question(_spec(a, concurrency), q, row, judge_chat)
        return got

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        judged = list(pool.map(judge_unit, list(zip(plan, read))))

    final, failed = [], []
    for (e, arms, src), got in zip(plan, judged):
        made = {}
        for a in arms:
            if a in src:
                base = got.get(src[a]) or rows.get((e["qa_id"], src[a]))
                if base is None or not is_final(base):
                    failed.append({"qa_id": e["qa_id"], "arm": a, "error": f"reuse source {src[a]} failed"})
                    continue
                row = copy.deepcopy(base)
                row.update(arm=a, reused_from=src[a])
            else:
                row = got[a]
            made[a] = row
        for a in arms:
            row = made.get(a)
            if row is None:
                continue
            row = decorate(row, e, chunk_no)
            if is_final(row):
                final.append(row)
                rows[(row["qa_id"], row["arm"])] = row
            else:
                failed.append(row)
    n_judge = sum(1 for r in final if not r.get("reused_from") and r.get("judge"))
    log(f"chunk {chunk_no}: {len(entries)} questions, {n_reader} reader and {n_judge} judge calls issued, "
        f"{len(final)} rows, {len(failed)} failed, {time.time() - t0:.0f} s")
    return final, failed


def run_loop(order: Sequence[dict], contexts: dict, questions: dict, reader_chat, judge_chat, rows_path: Path,
             errors_path: Path, chunk: int = CHUNK, concurrency: int = 1, max_minutes: Optional[float] = None,
             limit: Optional[int] = None, clock: Callable[[], float] = time.time) -> dict:
    rows = read_rows(rows_path)
    todo = [e for e in order if any((e["qa_id"], a) not in rows for a in e["arms"])]
    if limit is not None:
        todo = todo[:limit]
    log(f"run: {len(order)} questions in the order, {len(todo)} still to do (chunk {chunk}, concurrency {concurrency})")
    start, tok_cache, done_q, chunk_no, failed_all = clock(), {}, 0, 0, 0
    for i in range(0, len(todo), chunk):
        if max_minutes is not None and (clock() - start) / 60.0 >= max_minutes:
            log(f"run: stopping at a chunk boundary after {(clock() - start) / 60.0:.1f} min (--max-minutes {max_minutes})")
            break
        part = todo[i:i + chunk]
        chunk_no += 1
        final, failed = run_chunk(part, contexts, questions, reader_chat, judge_chat, rows, concurrency, chunk_no,
                                  tok_cache)
        for r in final:
            append(rows_path, r)
        for r in failed:
            append(errors_path, r)
        failed_all += len(failed)
        done_q += len(part)
        if failed and not final:
            raise RunAborted(f"chunk {chunk_no} produced no row ({len(failed)} failures, first: "
                             f"{str(failed[0].get('error'))[:200]}); fix the cause and rerun to resume")
    left = [e for e in order if any((e["qa_id"], a) not in rows for a in e["arms"])]
    return {"chunks": chunk_no, "questions_attempted": done_q, "failed_rows": failed_all, "questions_left": len(left)}


# ------------------------------------------------------------------------------------------------ report
CONTRASTS = (("S-T", "S", "T"), ("T-N", "T", "N"), ("S-N", "S", "N"))


def completed_prefix(order: Sequence[dict], rows: dict) -> int:
    """Number of leading questions of the order whose arms all have a final row."""
    n = 0
    for e in order:
        if all((e["qa_id"], a) in rows for a in e["arms"]):
            n += 1
        else:
            break
    return n


def question_scores(entry: dict, rows: dict) -> dict:
    """arm -> s_i for the arms the question has; a class-I question's T and S are its N (identical prompts)."""
    s = {a: rows[(entry["qa_id"], a)]["score"] for a in entry["arms"] if (entry["qa_id"], a) in rows}
    if entry["class"] == "I" and "N" in s:
        s["T"] = s["S"] = s["N"]
    return s


def _ci(d: np.ndarray) -> list:
    lo, hi = bootstrap_ci(d, N_BOOT, BOOT_SEED)
    return [round(100 * lo, 2), round(100 * hi, 2)]


def contrast_block(diffs: dict) -> dict:
    """diffs: qa_id -> difference in s_i (not yet x100)."""
    ids = sorted(diffs)
    d = np.array([diffs[i] for i in ids], dtype=float)
    if not len(d):
        return {"n": 0}
    return {"n": len(d), "mean_x100": round(100 * float(d.mean()), 2), "ci95_x100": _ci(d),
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "same": int((d == 0).sum()),
            "better_ids": [i for i in ids if diffs[i] > 0], "worse_ids": [i for i in ids if diffs[i] < 0]}


def build_metrics(order: Sequence[dict], rows: dict) -> dict:
    P = completed_prefix(order, rows)
    prefix = list(order[:P])
    D_all = [e for e in order if e["class"] == "D"]
    D_done = [e for e in prefix if e["class"] == "D"]
    I_all = [e for e in order if e["class"] == "I"]
    scores = {e["qa_id"]: question_scores(e, rows) for e in prefix}
    groups = {"TARGET": lambda e: e["kind"] in ("ku", "cr"), "KU": lambda e: e["kind"] == "ku",
              "CR": lambda e: e["kind"] == "cr", "CONTROL": lambda e: e["kind"] == "control"}
    contrasts, contrasts_d = {}, {}
    for g, sel in groups.items():
        contrasts[g], contrasts_d[g] = {}, {}
        for name, x, y in CONTRASTS:
            dd = {e["qa_id"]: scores[e["qa_id"]][x] - scores[e["qa_id"]][y] for e in D_done if sel(e)}
            di = {e["qa_id"]: 0.0 for e in I_all if sel(e)}       # class I: identical prompts, difference 0
            contrasts_d[g][name] = contrast_block(dd)
            contrasts[g][name] = contrast_block({**dd, **di})
    levels = {}
    for label, es in (("class_D_run", D_done), ("all_run_class_I_copied", [e for e in prefix])):
        if es:
            levels[label] = {"n": len(es), **{a: round(100 * float(np.mean([scores[e["qa_id"]][a] for e in es])), 2)
                                              for a in ARMS}}
    run_N = [e for e in order if (e["qa_id"], "N") in rows]
    if run_N:
        levels["N_all_rows"] = {"n": len(run_N), "N": round(100 * float(np.mean(
            [rows[(e["qa_id"], "N")]["score"] for e in run_N])), 2)}

    def differ(a, b):
        return sum(1 for e in D_done if (rows[(e["qa_id"], a)].get("answer") or "").strip() !=
                   (rows[(e["qa_id"], b)].get("answer") or "").strip())
    allrows = [r for r in rows.values()]
    by_arm = {a: [r for r in allrows if r["arm"] == a] for a in ARMS}
    return {
        "order_n": len(order), "class_D_total": len(D_all), "class_I_total": len(I_all),
        "completed_prefix": P, "class_D_done": len(D_done), "complete": len(D_done) == len(D_all) and P == len(order),
        "class_D_complete": len(D_done) == len(D_all),
        "rows": {a: len(by_arm[a]) for a in ARMS},
        "reused_rows": sum(1 for r in allrows if r.get("reused_from")),
        "judge_parse_errors": {a: sum(1 for r in by_arm[a] if r.get("judge_status") == "parse_error") for a in ARMS},
        "context_fallbacks": sum(1 for r in allrows if r.get("context_fallback")),
        "levels_x100": levels,
        "answers_differ": {"n_class_D_done": len(D_done), "N_vs_T": differ("N", "T") if D_done else 0,
                           "T_vs_S": differ("T", "S") if D_done else 0, "N_vs_S": differ("N", "S") if D_done else 0},
        "contrasts_all": contrasts,           # class D done + class I at difference 0
        "contrasts_class_D_only": contrasts_d,
        "per_question": [{"qa_id": e["qa_id"], "kind": e["kind"], "class": e["class"], "position": e["position"],
                          **{f"s_{a}": scores[e["qa_id"]].get(a) for a in ARMS}} for e in prefix],
        "seconds": {"reader_fresh": round(sum(r.get("t_reader_s", 0) for r in allrows), 1),
                    "judge_fresh": round(sum(r.get("t_judge_s", 0) for r in allrows), 1)},
    }


def render_report(m: dict) -> str:
    """Markdown with numbers and qa_ids only."""
    L = ["# RD1 Part B: rendering of links (BEAM 100K, local stand-in models; directional)", "",
         f"Completed prefix of the pre-registered order: {m['completed_prefix']} of {m['order_n']} questions; "
         f"class D done {m['class_D_done']} of {m['class_D_total']}; class I (arm N only, difference 0 by construction) "
         f"{m['class_I_total']}. Complete: {m['complete']}.", "",
         "Rows: " + ", ".join(f"{a} {n}" for a, n in m["rows"].items()) + f"; reused (identical prompt): {m['reused_rows']}; "
         f"judge parse errors: {m['judge_parse_errors']}; context fallbacks: {m['context_fallbacks']}.", "",
         "## Paired differences, s_i x 100, 95% bootstrap interval over questions (10,000 resamples, seed 0)", "",
         "Class I questions enter at difference 0. `n` counts them.", "",
         "| group | contrast | n | mean | 95% CI | better | worse | same |", "|---|---|---|---|---|---|---|---|"]
    for g, cs in m["contrasts_all"].items():
        for name, b in cs.items():
            if b["n"]:
                L.append(f"| {g} | {name} | {b['n']} | {b['mean_x100']:+.2f} | [{b['ci95_x100'][0]:+.2f}, "
                         f"{b['ci95_x100'][1]:+.2f}] | {b['better']} | {b['worse']} | {b['same']} |")
    L += ["", "Class D only (the questions whose prompts differ):", "",
          "| group | contrast | n | mean | 95% CI | better | worse | same |", "|---|---|---|---|---|---|---|---|"]
    for g, cs in m["contrasts_class_D_only"].items():
        for name, b in cs.items():
            if b["n"]:
                L.append(f"| {g} | {name} | {b['n']} | {b['mean_x100']:+.2f} | [{b['ci95_x100'][0]:+.2f}, "
                         f"{b['ci95_x100'][1]:+.2f}] | {b['better']} | {b['worse']} | {b['same']} |")
    L += ["", "## Absolute levels (s_i x 100)", ""]
    for k, v in m["levels_x100"].items():
        L.append(f"- {k}: " + ", ".join(f"{a} {b}" for a, b in v.items()))
    ad = m["answers_differ"]
    L += ["", f"## Answers that differ (class D done: {ad['n_class_D_done']})", "",
          f"N vs T: {ad['N_vs_T']}; T vs S: {ad['T_vs_S']}; N vs S: {ad['N_vs_S']}.", "",
          "## qa_ids that moved", ""]
    for g in ("TARGET", "CONTROL"):
        for name, b in m["contrasts_all"][g].items():
            if b["n"]:
                L.append(f"- {g} {name} better: {', '.join(b['better_ids']) or 'none'}")
                L.append(f"- {g} {name} worse: {', '.join(b['worse_ids']) or 'none'}")
    return "\n".join(L) + "\n"
