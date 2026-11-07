#!/usr/bin/env python
"""RD1 Part C: read-time selection among the top-15 memories of E0's 80 BEAM update pairs (diagnostic).
Spec: var/rd1/spec_C.md. Pure rules and the frozen prompts live in tam/rd1/select.py.

    .venv/bin/python scripts/rd1_c.py prepare              # folds, top-15, prompts (no model; cached embeddings only)
    .venv/bin/python scripts/rd1_c.py baselines            # B1, B2, latest-of-15, oracle on both folds (no model)
    .venv/bin/python scripts/rd1_c.py dev [--limit N] [--concurrency C] [--dry-run]    # V1 and V2 on DEV: 80 chat calls
    .venv/bin/python scripts/rd1_c.py choose               # writes runs/rd1/c_choice.json (refuses to overwrite)
    .venv/bin/python scripts/rd1_c.py report_fold [--limit N] [--concurrency C] [--dry-run]   # chosen variant on REPORT: 40 calls
    .venv/bin/python scripts/rd1_c.py report               # runs/rd1/c_metrics.json

Needs one reader call at Search time (the model lists the memories; the latest of the listed is picked in code).
Chat calls go through CachedChat + CallCache (var/rd1/c/llm_calls.sqlite); every finished row is appended to
var/rd1/c/rows.jsonl, so a pause or a crash resumes without repeating a call. The script never takes the Mac lock (wrap it
with flock). Text lives in var/rd1/c/ only; runs/rd1/ gets numbers and ids.

Protocol: `report_fold` and `report` refuse until runs/rd1/c_choice.json exists. `baselines` is model-free and fixed code, so
it covers both folds (the spec asks for it); it never reads a model output.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Optional  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.rd1 import select as SEL  # noqa: E402

PAIRS_PATH = ROOT / "bench" / "extraction" / "relation_pairs.json"
QUESTIONS_PATH = ROOT / "data" / "prepared" / "beam_100k" / "questions.jsonl"
ADDS_PATH = ROOT / "data" / "prepared" / "beam_100k" / "adds.jsonl"
E1_DIR = ROOT / "runs" / "e1" / "v5_final_all"
RUNS = ROOT / "runs" / "rd1"
VAR = ROOT / "var" / "rd1" / "c"
MAX_EMBED_MISSES = 50

# Reader, as scripts/d2_answers.py constructs it (constants and the num_batch request copied, so the Mac keeps one loaded model)
READER_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
READER_CTX = 40_960
READER_BATCH = 2_048


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")


# ================================================================================================ paths and world
@dataclass
class Ctx:
    runs: Path = RUNS
    var: Path = VAR
    world: Optional["World"] = None     # injected by tests; loaded from disk otherwise

    @property
    def folds(self) -> Path: return self.runs / "c_folds.json"
    @property
    def choice(self) -> Path: return self.runs / "c_choice.json"
    @property
    def baselines(self) -> Path: return self.runs / "c_baselines.json"
    @property
    def metrics(self) -> Path: return self.runs / "c_metrics.json"
    @property
    def prompts(self) -> Path: return self.var / "prompts.jsonl"
    @property
    def top15(self) -> Path: return self.var / "top15.json"
    @property
    def rows(self) -> Path: return self.var / "rows.jsonl"
    @property
    def cache(self) -> Path: return self.var / "llm_calls.sqlite"

    def get_world(self) -> "World":
        if self.world is None:
            self.world = load_world()
        return self.world


@dataclass
class World:
    pairs: list                                   # the 80 BEAM pairs, file order
    questions: dict                               # qa_id -> query text
    mems: dict                                    # user -> live memories (normalised)
    superseded: dict                              # user -> set of superseded mids
    pos: dict                                     # user -> {message id: stream position}
    by_mid: dict = field(default_factory=dict)    # user -> {mid: memory}

    def __post_init__(self):
        self.by_mid = {u: {m["mid"]: m for m in ms} for u, ms in self.mems.items()}


def stream_positions(users) -> dict:
    """user -> {message id: position in the user's message stream} (prepared adds in file order, as scripts/typed_smoke.py's
    `positions`); a split message's base id resolves to its first part."""
    users = set(users)
    pos = {u: {} for u in users}
    cnt = defaultdict(int)
    with ADDS_PATH.open(encoding="utf-8") as f:
        for line in f:
            i = line.find('"user_id": "')
            if i < 0:
                continue
            uid = line[i + 12: line.find('"', i + 12)]
            if uid not in users:
                continue
            for mid in json.loads(line)["_message_ids"]:
                pos[uid][mid] = cnt[uid]
                if "#" in mid:
                    pos[uid].setdefault(SEL.base_id(mid), cnt[uid])
                cnt[uid] += 1
    return pos


def load_world() -> World:
    from tam.bench import stores as ST
    pairs = [p for p in json.loads(PAIRS_PATH.read_text())["pairs"] if p["dataset"] == "beam_100k"]
    questions = {}
    for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        questions[q["qa_id"]] = q["query"]
    users = sorted({p["user"] for p in pairs}, key=SEL.conv_no)
    dumps = ST.load_store_dir(E1_DIR, users=users)
    missing = [u for u in users if u not in dumps]
    if missing:
        raise SystemExit(f"no E1 store for {missing}")
    return World(pairs=pairs, questions=questions,
                 mems={u: ST.live(dumps[u]) for u in users},
                 superseded={u: SEL.superseded_mids(dumps[u]) for u in users},
                 pos=stream_positions(users))


def load_json(path: Path, what: str):
    if not Path(path).exists():
        raise SystemExit(f"{path} does not exist; run `{what}` first")
    return json.loads(Path(path).read_text())


# ================================================================================================ prepare (no model)
def embed_world(world: World, emb, max_miss: int = MAX_EMBED_MISSES) -> tuple[dict, dict]:
    """user -> (n, d) memory vectors and qa_id -> question vector, through the cached embedder (documents for memories,
    embed_queries for questions). Stops when more than `max_miss` texts are not in the on-disk cache."""
    from tam.lex.data import uncached
    mem_texts = [m["text"] for ms in world.mems.values() for m in ms]
    qids = [p["qa_id"] for p in world.pairs]
    q_texts = [f"Instruct: {emb.query_task}\nQuery:{world.questions[q]}" for q in qids]
    miss = uncached(emb, mem_texts) + uncached(emb, q_texts)
    log(f"embedding cache: {len(set(mem_texts))} distinct memory texts and {len(set(q_texts))} question texts, {miss} not cached")
    if miss > max_miss:
        raise SystemExit(f"{miss} texts miss the embedding cache (limit {max_miss}); stopping, not embedding")
    vecs = {u: emb.embed([m["text"] for m in ms]) for u, ms in world.mems.items()}
    qv = emb.embed_queries([world.questions[q] for q in qids])
    return vecs, dict(zip(qids, qv))


def compute_top15(world: World, vecs: dict, qvecs: dict) -> dict:
    out = {}
    for p in world.pairs:
        u = p["user"]
        mems = world.mems[u]
        scores = vecs[u] @ qvecs[p["qa_id"]]
        idx, dups = SEL.top_k(mems, scores, SEL.TOP_K)
        out[p["qa_id"]] = {"mids": [mems[i]["mid"] for i in idx], "cos": [round(float(scores[i]), 6) for i in idx],
                           "dups_skipped": dups, "n_memories": len(mems)}
    return out


def prompt_rows(world: World, folds: dict, top15: dict) -> list[dict]:
    rows = []
    for p in world.pairs:
        t = top15[p["qa_id"]]
        texts = [world.by_mid[p["user"]][mid]["text"] for mid in t["mids"]]
        for v in SEL.VARIANTS:
            rows.append({"qa_id": p["qa_id"], "user": p["user"], "kind": p["kind"],
                         "fold": SEL.fold_of(folds, p["user"]), "variant": v, "n_memories": len(texts),
                         "mids": t["mids"], "prompt": SEL.build_prompt(world.questions[p["qa_id"]], texts, v)})
    return rows


def cmd_prepare(ctx: Ctx, emb=None) -> None:
    world = ctx.get_world()
    folds = SEL.make_folds()
    npairs = {f: sum(p["user"] in folds[f] for p in world.pairs) for f in ("dev", "report")}
    assert npairs == {"dev": 40, "report": 40}, npairs
    assert not set(folds["dev"]) & set(SEL.make_folds()["excluded"]) and not set(folds["dev"]) & set(folds["report"])
    if emb is None:
        from tam.models import Embedder
        emb = Embedder()
    vecs, qvecs = embed_world(world, emb)
    top15 = compute_top15(world, vecs, qvecs)
    assert all(len(t["mids"]) == SEL.TOP_K for t in top15.values())
    rows = prompt_rows(world, folds, top15)
    if ctx.prompts.exists() and ctx.rows.exists() and ctx.rows.stat().st_size:
        old = {(r["qa_id"], r["variant"]): r["prompt"] for r in read_jsonl(ctx.prompts)}
        if any(old.get((r["qa_id"], r["variant"])) != r["prompt"] for r in rows):
            raise SystemExit("prompts changed but chat rows already exist; refusing to overwrite (delete var/rd1/c/rows.jsonl on purpose)")
    write_json(ctx.folds, dict(folds, pairs_per_fold=npairs))
    write_json(ctx.top15, top15)
    ctx.prompts.parent.mkdir(parents=True, exist_ok=True)
    ctx.prompts.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    log(f"folds -> {ctx.folds}; top-15 -> {ctx.top15}; {len(rows)} prompts -> {ctx.prompts}")
    log(f"dev users {[SEL.conv_no(u) for u in folds['dev']]}; report users {[SEL.conv_no(u) for u in folds['report']]}")
    log(f"duplicate texts skipped while filling top-15: {sum(t['dups_skipped'] for t in top15.values())} over {len(top15)} questions")


# ================================================================================================ outcomes (no model)
def model_free_rows(ctx: Ctx, folds: dict, top15: dict) -> list[dict]:
    """One row per pair: where it is, and which rules' returned memory cites side_b (no model output used)."""
    world = ctx.get_world()
    out = []
    for p in world.pairs:
        u = p["user"]
        mems, by_mid = world.mems[u], world.by_mid[u]
        top = [by_mid[mid] for mid in top15[p["qa_id"]]["mids"]]
        r = SEL.pair_outcomes(top, mems, world.superseded[u], p["side_b"], world.pos[u])
        in_b = [m for m in mems if SEL.cites(m, p["side_b"])]
        in_a = [m for m in mems if SEL.cites(m, p["side_a"])]
        slot_head = SEL.slot_head(top[0], mems, world.superseded[u], world.pos[u])
        alt = SEL.pair_outcomes(top, mems, world.superseded[u], p["side_b"], world.pos[u], key=SEL.latest_key_pos_only)
        r.update({"qa_id": p["qa_id"], "user": u, "kind": p["kind"], "fold": SEL.fold_of(folds, u),
                  "side_order": SEL.side_order(p["side_a"], p["side_b"], world.pos[u]),
                  "b1_pos_only": alt["b1"], "b2_pos_only": alt["b2"], "latest15_pos_only": alt["latest15"],
                  "side_b_empty": not p["side_b"],
                  "n_mem_cite_b": len(in_b), "n_mem_cite_a": len(in_a),
                  "no_mem_cites_b": not in_b, "no_mem_cites_a": not in_a,
                  "merged_mem": any(SEL.cites(m, p["side_a"]) and SEL.cites(m, p["side_b"]) for m in mems),
                  "top1_cites_a": SEL.cites(top[0], p["side_a"]),
                  "b2_head_is_top1": slot_head["mid"] == top[0]["mid"],
                  "b2_head_mid": slot_head["mid"],
                  "top1_slot_size": sum(m["slot"] == top[0]["slot"] for m in mems)})
        out.append(r)
    return out


RULES = ("b1", "b2", "latest15", "top1", "oracle15")


def summarise(rows: list[dict], keys: tuple[str, ...]) -> dict:
    """{"all"|kind: {key: {k, n, rate}}} over rows."""
    out = {}
    for name, sel in (("all", lambda r: True), ("knowledge_update", lambda r: r["kind"] == "knowledge_update"),
                      ("contradiction", lambda r: r["kind"] == "contradiction")):
        rs = [r for r in rows if sel(r)]
        out[name] = {k: SEL.mean_rate(rs, k) for k in keys}
    return out


def diagnostics(rows: list[dict]) -> dict:
    n = len(rows)
    c = lambda f: sum(bool(f(r)) for r in rows)      # noqa: E731
    return {"n": n,
            "side_b_has_no_message": c(lambda r: r["side_b_empty"]),
            "no_memory_in_store_cites_side_b": c(lambda r: r["no_mem_cites_b"]),
            "no_memory_in_store_cites_side_a": c(lambda r: r["no_mem_cites_a"]),
            "top15_has_no_side_b_memory": c(lambda r: not r["oracle15"]),
            "side_b_memory_exists_but_outside_top15": c(lambda r: r["n_mem_cite_b"] and not r["oracle15"]),
            "memory_cites_both_sides": c(lambda r: r["merged_mem"]),
            "top1_cites_side_a": c(lambda r: r["top1_cites_a"]),
            "b2_head_is_top1": c(lambda r: r["b2_head_is_top1"]),
            "mean_side_b_memories_in_top15": round(sum(r["n_hit_in_top15"] for r in rows) / n, 3) if n else None}


def cmd_baselines(ctx: Ctx) -> dict:
    folds = load_json(ctx.folds, "prepare")
    top15 = load_json(ctx.top15, "prepare")
    rows = model_free_rows(ctx, folds, top15)
    out = {"about": "model-free: B1 = latest of top 3 by cosine; B2 = E1 slot head of the top-1 hit; latest15 = latest of the "
                    "top 15; top1 = the top-1 by cosine; oracle15 = any of the top 15 cites side_b (ceiling). 'Exactly "
                    "latest' = the returned memory cites a side_b message.",
           "folds": {f: [SEL.conv_no(u) for u in folds[f]] for f in ("dev", "report")}}
    for f in ("dev", "report"):
        rs = [r for r in rows if r["fold"] == f]
        out[f] = {"summary": summarise(rs, RULES), "diagnostics": diagnostics(rs),
                  "side_order_counts": dict(Counter(r["side_order"] for r in rs)),
                  "summary_ordered_pairs_only": summarise([r for r in rs if r["side_order"] == "ok"], RULES)["all"],
                  "sensitivity_position_only_key": {k: SEL.mean_rate(rs, k + "_pos_only") for k in ("b1", "b2", "latest15")}}
    rep = [r for r in rows if r["fold"] == "report"]
    out["report_by_user_group"] = {g: {"n_pairs": sum(r["user"] in folds[f"report_{g}"] for r in rep),
                                       "summary": summarise([r for r in rep if r["user"] in folds[f"report_{g}"]], RULES)["all"]}
                                   for g in ("clean", "excluded")}
    out["pairs"] = [{k: r[k] for k in ("qa_id", "user", "kind", "fold", "b1", "b2", "latest15", "top1", "oracle15",
                                       "first_hit_rank", "n_hit_in_top15", "n_mem_cite_b", "n_mem_cite_a", "side_b_empty",
                                       "merged_mem", "b2_head_mid", "top1_slot_size", "side_order")} for r in rows]
    write_json(ctx.baselines, out)
    return out


# ================================================================================================ chat
def _ollama_request_with_batch(self, messages, *, max_tokens, json_mode, think, temperature):
    """OllamaNative.request plus options.num_batch (copied from scripts/d2_answers.py)."""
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
                          meta={"model_prompt_tokens": int(m.group(1)), "ctx": int(m.group(2)),
                                "error": str(e)[-200:]})
    wall = time.time() - t0
    msg = resp.get("message") or {}
    ns = 1e9
    meta = {"total_s": round(resp.get("total_duration", 0) / ns, 3), "load_s": round(resp.get("load_duration", 0) / ns, 3),
            "prompt_eval_s": round(resp.get("prompt_eval_duration", 0) / ns, 3),
            "eval_s": round(resp.get("eval_duration", 0) / ns, 3)}
    if resp.get("prompt_eval_cached_count") is not None:
        meta["prompt_cached_tokens"] = resp["prompt_eval_cached_count"]
    return Completion(text=msg.get("content") or "", prompt_tokens=int(resp.get("prompt_eval_count", 0)),
                      completion_tokens=int(resp.get("eval_count", 0)), seconds=wall,
                      finish_reason=resp.get("done_reason"), meta=meta)


def make_chat(cache_path: Path):
    from tam.tier1.backends import CachedChat, CallCache, OllamaNative
    backend = OllamaNative(READER_MODEL, num_ctx=READER_CTX, timeout=3600, attempts=6)
    backend._batch = READER_BATCH
    backend.request = _ollama_request_with_batch.__get__(backend)
    return CachedChat(backend, CallCache(cache_path))


def one_call(chat, prompt_row: dict) -> dict:
    """One listing call: the exact stored prompt as a single user message; temperature 0, think off, JSON mode, 256 tokens."""
    comp = chat.complete([{"role": "user", "content": prompt_row["prompt"]}], **SEL.CHAT_PARAMS)
    return {"qa_id": prompt_row["qa_id"], "variant": prompt_row["variant"], "fold": prompt_row["fold"],
            "reply": comp.text, "finish_reason": comp.finish_reason,
            "selected": SEL.parse_selection(comp.text, prompt_row["n_memories"]),
            "prompt_tokens": comp.prompt_tokens, "completion_tokens": comp.completion_tokens,
            "seconds": round(comp.seconds, 3), "cached": comp.cached}


def run_calls(chat, tasks: list[dict], out_path: Path, concurrency: int = 1) -> dict:
    """Run the listing calls for `tasks` (prompt rows); append each finished row to out_path. Returns call stats."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = {"done": 0, "cached": 0, "empty_reply": 0, "no_parse": 0, "length": 0, "overflow": 0}

    def work(t):
        r = one_call(chat, t)
        if r["finish_reason"] == "context_overflow":
            raise RuntimeError(f"context overflow for {t['qa_id']} {t['variant']}: raise READER_CTX")
        with lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats["done"] += 1
            stats["cached"] += bool(r["cached"])
            stats["empty_reply"] += not r["reply"].strip()
            stats["length"] += r["finish_reason"] == "length"
            stats["no_parse"] += not r["selected"] and '"memories"' not in r["reply"]
            if stats["done"] % 10 == 0 or stats["done"] == len(tasks):
                log(f"{stats['done']}/{len(tasks)} calls ({stats['cached']} cached)")
        return r

    if concurrency <= 1:
        for t in tasks:
            work(t)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            list(ex.map(work, tasks))
    return stats


def latest_rows(path: Path) -> dict:
    """(qa_id, variant) -> the last row written."""
    return {(r["qa_id"], r["variant"]): r for r in read_jsonl(path)}


def pending_tasks(ctx: Ctx, fold: str, variants) -> list[dict]:
    done = latest_rows(ctx.rows)
    return [r for r in read_jsonl(ctx.prompts)
            if r["fold"] == fold and r["variant"] in variants and (r["qa_id"], r["variant"]) not in done]


def _calls(ctx: Ctx, fold: str, variants, args, chat=None) -> dict:
    tasks = pending_tasks(ctx, fold, variants)
    total = sum(1 for r in read_jsonl(ctx.prompts) if r["fold"] == fold and r["variant"] in variants)
    log(f"{fold}: {total} calls planned for {list(variants)}, {total - len(tasks)} already done, {len(tasks)} to do")
    if getattr(args, "limit", None):
        tasks = tasks[: args.limit]
    if getattr(args, "dry_run", False) or not tasks:
        log("dry run" if getattr(args, "dry_run", False) else "nothing to do")
        return {"planned": total, "to_do": len(tasks)}
    chat = chat or make_chat(ctx.cache)
    stats = run_calls(chat, tasks, ctx.rows, max(1, getattr(args, "concurrency", 1) or 1))
    log("finished:", stats)
    return stats


def cmd_dev(ctx: Ctx, args, chat=None) -> dict:
    return _calls(ctx, "dev", SEL.VARIANTS, args, chat)


def cmd_report_fold(ctx: Ctx, args, chat=None) -> dict:
    choice = SEL.require_choice(ctx.choice)
    return _calls(ctx, "report", (choice["variant"],), args, chat)


# ================================================================================================ method outcomes
def method_rows(ctx: Ctx, folds: dict, top15: dict, fold: str, variant: str) -> list[dict]:
    """Per pair of the fold: model-free outcomes plus the method's (needs one finished call per pair for `variant`)."""
    world = ctx.get_world()
    done = latest_rows(ctx.rows)
    out = []
    for p in world.pairs:
        u = p["user"]
        if SEL.fold_of(folds, u) != fold:
            continue
        row = done.get((p["qa_id"], variant))
        if row is None:
            raise SystemExit(f"missing {fold} call for {p['qa_id']} {variant}; run the chat step first")
        by_mid = world.by_mid[u]
        top = [by_mid[mid] for mid in top15[p["qa_id"]]["mids"]]
        r = SEL.pair_outcomes(top, world.mems[u], world.superseded[u], p["side_b"], world.pos[u], row["selected"])
        r.update({"qa_id": p["qa_id"], "user": u, "kind": p["kind"], "fold": fold, "variant": variant,
                  "side_order": SEL.side_order(p["side_a"], p["side_b"], world.pos[u]),
                  "finish_reason": row["finish_reason"]})
        out.append(r)
    return out


def cmd_choose(ctx: Ctx) -> dict:
    if ctx.choice.exists():
        raise SystemExit(f"{ctx.choice} already exists ({ctx.choice.read_text().strip()[:200]}...); the choice is frozen. "
                         "Delete the file on purpose to redo it.")
    folds = load_json(ctx.folds, "prepare")
    top15 = load_json(ctx.top15, "prepare")
    rows = []
    for v in SEL.VARIANTS:
        rows += method_rows(ctx, folds, top15, "dev", v)
    choice = SEL.choose_variant(rows)
    choice.update({"folds_file": "c_folds.json", "reader": READER_MODEL,
                   "dev_extra": {v: {"any_selected_cites_b": SEL.mean_rate([r for r in rows if r["variant"] == v], "any_selected_cites_b"),
                                     "mean_set_size": round(sum(r["set_size"] for r in rows if r["variant"] == v) / choice["n_dev_pairs"], 3),
                                     "empty_fallback": sum(r["empty_fallback"] for r in rows if r["variant"] == v)}
                                 for v in SEL.VARIANTS},
                   "chosen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    write_json(ctx.choice, choice)
    log("DEV exactly-latest:", {v: choice["dev_exactly_latest"][v] for v in SEL.VARIANTS}, "-> chosen", choice["variant"])
    return choice


# ================================================================================================ metrics
METHOD_KEYS = ("method", "b1", "b2", "latest15", "top1", "oracle15", "any_selected_cites_b")


def fold_metrics(rows: list[dict], resamples: int) -> dict:
    """Everything the spec lists for one fold's rows (all carry the method)."""
    out = {"n_pairs": len(rows), "n_users": len({r["user"] for r in rows}),
           "exactly_latest": summarise(rows, ("method", "b1", "b2", "latest15", "top1", "oracle15")),
           "any_selected_cites_side_b": summarise(rows, ("any_selected_cites_b",)),
           "selection": {"mean_set_size": round(sum(r["set_size"] for r in rows) / len(rows), 3),
                         "empty_fallback": sum(r["empty_fallback"] for r in rows),
                         "size_by_kind": {k: round(sum(r["set_size"] for r in rows if r["kind"] == k) /
                                                   max(1, sum(r["kind"] == k for r in rows)), 3)
                                          for k in ("knowledge_update", "contradiction")},
                         "length_cut_replies": sum(r.get("finish_reason") == "length" for r in rows)}}
    ordered = [r for r in rows if r["side_order"] == "ok"]
    out["exactly_latest_ordered_pairs_only"] = dict(
        summarise(ordered, ("method", "b1", "b2", "latest15"))["all"],
        note="descriptive: pairs whose side_b has a later stream message than side_a (drops same-message, side_b-earlier, "
             "empty-side_b pairs)", n_pairs=len(ordered))
    bb = SEL.better_baseline(rows)
    out["better_baseline_on_this_fold"] = bb
    out["paired_difference_method_minus"] = {
        name: SEL.compare(rows, "method", base, resamples)
        for name, base in (("better_baseline", bb), ("b1", "b1"), ("b2", "b2"), ("latest15", "latest15"))}
    out["paired_difference_by_kind"] = {
        k: {name: SEL.compare([r for r in rows if r["kind"] == k], "method", base, resamples)
            for name, base in (("better_baseline", bb), ("b1", "b1"), ("b2", "b2"))}
        for k in ("knowledge_update", "contradiction")}
    m, b = out["exactly_latest"]["all"]["method"]["rate"], out["exactly_latest"]["all"][bb]["rate"]
    out["bar"] = {"rule": "method >= better baseline + 15 points", "method": m, "better_baseline_rate": b,
                  "margin": round(m - b, 4), "met": bool(m - b >= SEL.BAR_POINTS - 1e-9)}
    return out


def cmd_report(ctx: Ctx, resamples: int = SEL.BOOTSTRAPS) -> dict:
    choice = SEL.require_choice(ctx.choice)
    folds = load_json(ctx.folds, "prepare")
    top15 = load_json(ctx.top15, "prepare")
    v = choice["variant"]
    dev = method_rows(ctx, folds, top15, "dev", v)
    rep = method_rows(ctx, folds, top15, "report", v)
    out = {"variant": v, "choice": {k: choice[k] for k in ("variant", "dev_exactly_latest", "rule")},
           "reader": READER_MODEL, "chat_calls_at_search_time": 1,
           "dev": dict(fold_metrics(dev, resamples), note="the fold the variant was chosen on: optimistic for the method"),
           "dev_both_variants": {w: summarise(method_rows(ctx, folds, top15, "dev", w), ("method",)) for w in SEL.VARIANTS},
           "report": fold_metrics(rep, resamples)}
    out["report"]["by_user_group"] = {
        g: {"n_pairs": sum(r["user"] in folds[f"report_{g}"] for r in rep),
            "share_of_report_pairs": round(sum(r["user"] in folds[f"report_{g}"] for r in rep) / len(rep), 3),
            "exactly_latest": summarise([r for r in rep if r["user"] in folds[f"report_{g}"]],
                                        ("method", "b1", "b2", "latest15", "oracle15"))["all"],
            "users": [SEL.conv_no(u) for u in folds[f"report_{g}"]]}
        for g in ("clean", "excluded")}
    out["pairs"] = [{k: r[k] for k in ("qa_id", "user", "kind", "fold", "method", "b1", "b2", "latest15", "oracle15",
                                       "any_selected_cites_b", "set_size", "empty_fallback", "returned_mid")}
                    for r in dev + rep]
    write_json(ctx.metrics, out)
    return out


# ================================================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "baselines", "choose", "report"):
        sub.add_parser(name)
    for name in ("dev", "report_fold"):
        s = sub.add_parser(name)
        s.add_argument("--limit", type=int, default=None, help="run at most N calls (smoke test)")
        s.add_argument("--concurrency", type=int, default=1)
        s.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    ctx = Ctx()
    if a.cmd == "prepare":
        cmd_prepare(ctx)
    elif a.cmd == "baselines":
        res = cmd_baselines(ctx)
        print(json.dumps({f: res[f] for f in ("dev", "report")}, indent=1))
    elif a.cmd == "dev":
        cmd_dev(ctx, a)
    elif a.cmd == "choose":
        print(json.dumps(cmd_choose(ctx), indent=1))
    elif a.cmd == "report_fold":
        cmd_report_fold(ctx, a)
    elif a.cmd == "report":
        res = cmd_report(ctx)
        print(json.dumps({"variant": res["variant"], "dev": res["dev"]["exactly_latest"]["all"],
                          "report": res["report"]["exactly_latest"]["all"], "bar": res["report"]["bar"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
