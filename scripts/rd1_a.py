#!/usr/bin/env python
"""RD1 Part A: how to show updates, with exact keys (MemoryAgentBench FactConsolidation, single-hop, 6k and 32k).

    .venv/bin/python scripts/rd1_a.py build                  # parse, questions, retrieval, noisy link sets, prompts (no chat model)
    .venv/bin/python scripts/rd1_a.py run --stages S1,S2 --max-minutes 40 --concurrency 2     # chat model; run under flock
    .venv/bin/python scripts/rd1_a.py report                 # metrics only -> runs/rd1/a_metrics.json, a_report.md

Design and bars: docs/RD1.md (pre-registered before any answer was read). Dataset text lives under data/ and var/rd1/a/
(git-ignored); runs/rd1/ gets counts, ids and metrics only. Every reader reply is cached in var/rd1/a/llm_calls.sqlite and
every finished call is appended to var/rd1/a/rows.jsonl, so a pause or a crash resumes without repeating a call.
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
from collections import defaultdict  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.d2.stats import paired_bootstrap, wilson  # noqa: E402
from tam.rd1 import fc  # noqa: E402

PARQUET_JSONL = ROOT / "data" / "rd1_mab" / "Conflict_Resolution.jsonl"
VAR = ROOT / "var" / "rd1" / "a"
RUNS = ROOT / "runs" / "rd1"
CACHE_PATH = VAR / "llm_calls.sqlite"
ROWS = VAR / "rows.jsonl"
PROMPTS = VAR / "prompts.jsonl"
CONTEXTS = {"sh_6k": 4, "sh_32k": 5}     # row index of the benchmark's Conflict_Resolution split
K = 10                                   # retrieved facts per question
N_HIST = 50                              # generated "what was it before" questions per context
LEVELS = (1.0, 0.9, 0.72, 0.52)          # link precision
READER_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
MAX_TOKENS = 128                         # AML sends none; a local latency guard (short entity answers; flagged if hit)

# Pre-registered run order. Each stage is question-major (all of a question's arms in a row), questions in a seeded order.
STAGES = {
    "S1": ("cur", ["a", "b100", "c100"]),
    "S2": ("hist", ["a", "b100", "c100"]),
    "S3": ("cur", ["b72", "c72"]),
    "S4": ("cur", ["b52", "c52"]),
    "S5": ("hist", ["b72", "b52"]),
    "S6": ("cur", ["b90", "c90"]),
    "S7": ("hist", ["b90"]),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def perm(items: list, key: str) -> list:
    out = sorted(items)
    random.Random(f"{fc.SEED}:rd1a:{key}").shuffle(out)
    return out


def level_tag(p: float) -> str:
    return str(round(p * 100))


# ================================================================================================ build
def build():
    from tam.models import Embedder
    from tam.tier1 import reader as R

    VAR.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in PARQUET_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    emb = Embedder()
    questions, prompts, metrics = [], [], {"contexts": {}}
    for ctx, idx in CONTEXTS.items():
        r = rows[idx]
        assert r["metadata"]["source"] == f"factconsolidation_{ctx}", r["metadata"]["source"]
        facts = fc.parse_facts(r["context"])
        by_serial = {f.serial: f for f in facts}
        assert [f.serial for f in facts] == list(range(len(facts)))
        ch = fc.chains(facts)
        tl = fc.true_links(facts)
        vecs = emb.embed([f.text for f in facts])
        # ---- current questions: the benchmark's own, mapped to a key whose newest value is the gold answer
        cur, excluded = [], []
        for qi, (q, gold) in enumerate(zip(r["questions"], r["answers"])):
            key = fc.map_question(q, list(gold), ch)
            qid = f"{ctx}:cur:{qi}"
            if key is None:
                excluded.append(qid)
                continue
            versions = ch[key]
            cur.append({"qid": qid, "ctx": ctx, "kind": "cur", "question": q, "gold": list(gold), "key": list(key),
                        "other": [v.value for v in versions[:-1]], "serials": [v.serial for v in versions]})
        # ---- historical questions: the value before the newest version, for keys of the current questions
        chained = [c for c in cur if len(c["serials"]) >= 2
                   and fc.normalize_answer(by_serial[c["serials"][-2]].value) != fc.normalize_answer(by_serial[c["serials"][-1]].value)]
        pick = perm([c["qid"] for c in chained], f"{ctx}:hist")[:N_HIST]
        byq = {c["qid"]: c for c in chained}
        hist = []
        for j, qid in enumerate(sorted(pick, key=lambda x: int(x.split(":")[-1]))):
            c = byq[qid]
            newest, prev = by_serial[c["serials"][-1]], by_serial[c["serials"][-2]]
            hist.append({"qid": f"{ctx}:hist:{c['qid'].split(':')[-1]}", "ctx": ctx, "kind": "hist",
                         "question": fc.historical_question(newest), "gold": [prev.value], "key": c["key"],
                         "other": [newest.value], "serials": c["serials"]})
        qs = cur + hist
        qv = emb.embed_queries([q["question"] for q in qs])
        # ---- retrieval: top-K by cosine, ties by lower serial
        retr = {}
        for q, v in zip(qs, qv):
            sc = vecs @ v
            order = sorted(range(len(facts)), key=lambda i: (-float(sc[i]), i))
            retr[q["qid"]] = order[:K]
            q["retrieved"] = [facts[i].serial for i in order[:K]]
            rank_of = {facts[i].serial: rk for rk, i in enumerate(order)}
            q["rank_of_serials"] = [rank_of[s] for s in q["serials"]]
        # ---- link sets per precision level (nested wrong links)
        cand = fc.wrong_link_candidates(facts, tl, ctx)
        graphs, lvl = {}, {}
        for p in LEVELS:
            w = min(fc.wrong_count(len(tl), p), len(cand))
            links = list(tl) + cand[:w]
            graphs[p] = fc.LinkGraph(links)
            lvl[level_tag(p)] = {"true_links": len(tl), "wrong_links": w, "precision": round(len(tl) / (len(tl) + w), 4)}
        # ---- prompts
        stats = {level_tag(p): {"hit_retire": 0, "hit_attach": 0, "n_cur": 0, "wrong_in_view": 0, "gold_in_wrong_comp": 0}
                 for p in LEVELS}
        for q in qs:
            ret = [facts[i] for i in retr[q["qid"]]]
            gold_head = q["serials"][-1]
            for p in LEVELS:
                t = level_tag(p)
                g = graphs[p]
                tlset = set(tl)
                if q["kind"] == "cur":
                    s = stats[t]
                    s["n_cur"] += 1
                    wr = [(a, b) for (a, b) in g.links if (a, b) not in tlset]
                    s["hit_retire"] += any(a == gold_head for a, _ in wr)
                    s["hit_attach"] += any(b == gold_head for _, b in wr)
                    view = {x.serial for x in ret}
                    comp = set()
                    for x in view:
                        comp.update(g.component(x))
                    s["wrong_in_view"] += sum(1 for (a, b) in wr if a in comp and b in comp)
                    s["gold_in_wrong_comp"] += any((a == gold_head or b == gold_head) for (a, b) in wr)
            arms = {"a": fc.render_a(ret)}
            for p in LEVELS:
                t = level_tag(p)
                arms["b" + t] = fc.render_b(ret, graphs[p], by_serial)
                arms["c" + t] = fc.render_c(ret, graphs[p], by_serial)
            for arm, lines in arms.items():
                record = R.answer_record("longmemeval_s", {"qa_id": q["qid"], "query": q["question"], "user_id": "rd1"}, lines)
                prompt = R.render_answer("longmemeval_s", record)
                prompts.append({"id": f"{q['qid']}|{arm}", "qid": q["qid"], "arm": arm, "prompt": prompt,
                                "prompt_sha": sha(prompt), "n_lines": len(lines)})
        questions.extend(qs)
        metrics["contexts"][ctx] = {
            "facts": len(facts), "keys": len(ch), "keys_with_two_versions": sum(1 for v in ch.values() if len(v) == 2),
            "max_versions": max(len(v) for v in ch.values()), "true_links": len(tl),
            "dataset_questions": len(r["questions"]), "current_questions_mapped": len(cur), "excluded_unmapped": excluded,
            "historical_questions": len(hist), "levels": lvl,
            "retrieval_K": K,
            "gold_newest_in_topK": round(float(np.mean([any(f.serial == c["serials"][-1] for f in [facts[i] for i in retr[c["qid"]]]) for c in cur])), 4),
            "all_versions_in_topK": round(float(np.mean([all(s in c["retrieved"] for s in c["serials"]) for c in cur])), 4),
            "hit_rates_current": {t: {k: (round(v / max(s["n_cur"], 1), 4) if k != "n_cur" else v) for k, v in s.items()}
                                  for t, s in stats.items()}}
        log(ctx, "facts", len(facts), "cur", len(cur), "hist", len(hist), "levels", lvl)
    # ---- the pre-registered run order
    plan = []
    for st, (kind, arms) in STAGES.items():
        qids = perm([q["qid"] for q in questions if q["kind"] == kind], f"order:{st}")
        for qid in qids:
            for arm in arms:
                plan.append({"stage": st, "id": f"{qid}|{arm}"})
    VAR.mkdir(parents=True, exist_ok=True)
    with open(PROMPTS, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(VAR / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    with open(VAR / "plan.jsonl", "w", encoding="utf-8") as f:
        for p in plan:
            f.write(json.dumps(p) + "\n")
    metrics["n_prompts"] = len(prompts)
    metrics["plan_calls_by_stage"] = {st: sum(1 for p in plan if p["stage"] == st) for st in STAGES}
    metrics["distinct_prompts"] = len({p["prompt_sha"] for p in prompts})
    (RUNS / "a_build.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    ids = {"cur": [q["qid"] for q in questions if q["kind"] == "cur"], "hist": [q["qid"] for q in questions if q["kind"] == "hist"]}
    (RUNS / "a_questions.json").write_text(json.dumps(ids), encoding="utf-8")
    log("built", metrics["n_prompts"], "prompts;", metrics["distinct_prompts"], "distinct; plan", metrics["plan_calls_by_stage"])


# ================================================================================================ run
def reader_chat():
    from tam.tier1.backends import CachedChat, CallCache, OllamaNative
    return CachedChat(OllamaNative(READER_MODEL, timeout=3600, attempts=6), CallCache(CACHE_PATH))


def run(stages: list[str], max_minutes: float, concurrency: int, limit: int | None):
    prompts = {p["id"]: p for p in read_jsonl(PROMPTS)}
    plan = [p for p in read_jsonl(VAR / "plan.jsonl") if p["stage"] in stages]
    done = {r["id"] for r in read_jsonl(ROWS)}
    todo = [p for p in plan if p["id"] not in done]
    if limit:
        todo = todo[:limit]
    log(f"{len(plan)} calls in stages {stages}; {len(done)} rows exist; {len(todo)} to do; concurrency {concurrency}")
    if not todo:
        return
    chat = reader_chat()
    deadline = time.time() + max_minutes * 60 if max_minutes else None
    lock = threading.Lock()
    state = {"n": 0, "t0": time.time(), "stop": False}

    def one(p):
        if state["stop"]:
            return
        if deadline and time.time() > deadline:
            state["stop"] = True
            return
        pr = prompts[p["id"]]
        comp = chat.complete([{"role": "user", "content": pr["prompt"]}], max_tokens=MAX_TOKENS, think=False, temperature=0.0)
        row = {"id": p["id"], "stage": p["stage"], "answer": comp.text.strip(), "finish": comp.finish_reason,
               "prompt_tokens": comp.prompt_tokens, "completion_tokens": comp.completion_tokens,
               "seconds": round(comp.seconds, 3), "cached": comp.cached, "prompt_sha": pr["prompt_sha"],
               "meta": comp.meta}
        with lock:
            with open(ROWS, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            state["n"] += 1
            if state["n"] % 50 == 0:
                el = time.time() - state["t0"]
                log(f"{state['n']} calls in {el/60:.1f} min ({el/state['n']:.2f} s/call); last stage {p['stage']}")

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        list(ex.map(one, todo))
    el = time.time() - state["t0"]
    log(f"finished {state['n']} calls in {el/60:.1f} min; stopped_by_deadline={state['stop']}")


# ================================================================================================ report
def load_scored():
    qs = {q["qid"]: q for q in read_jsonl(VAR / "questions.jsonl")}
    rows = {r["id"]: r for r in read_jsonl(ROWS)}
    out = {}
    for rid, r in rows.items():
        qid, arm = rid.split("|")
        q = qs[qid]
        s = fc.score_answer(r["answer"], q["gold"], q["other"])
        out[(qid, arm)] = dict(s, tokens=r["completion_tokens"], capped=(r["finish"] == "length"))
    return qs, out


def acc(vals):
    return round(100 * sum(vals) / len(vals), 1) if vals else None


def report():
    qs, sc = load_scored()
    build_m = json.loads((RUNS / "a_build.json").read_text(encoding="utf-8"))
    kinds = {"cur": [q for q in qs.values() if q["kind"] == "cur"], "hist": [q for q in qs.values() if q["kind"] == "hist"]}
    arms = sorted({a for (_, a) in sc})
    M = {"arms": {}, "paired": {}, "by_context": {}, "capped_answers": sum(1 for v in sc.values() if v["capped"])}

    def have(kind, *arm_list):
        return [q["qid"] for q in kinds[kind] if all((q["qid"], a) in sc for a in arm_list)]

    for kind in ("cur", "hist"):
        for arm in arms:
            ids = [q["qid"] for q in kinds[kind] if (q["qid"], arm) in sc]
            if not ids:
                continue
            st = [sc[(i, arm)]["strict"] for i in ids]
            M["arms"][f"{kind}:{arm}"] = {"n": len(ids), "strict": acc(st), "strict_ci": wilson(sum(st), len(st)),
                                          "lenient": acc([sc[(i, arm)]["lenient"] for i in ids]),
                                          "clash": acc([sc[(i, arm)]["clash"] for i in ids]),
                                          "mean_answer_tokens": round(float(np.mean([sc[(i, arm)]["tokens"] for i in ids])), 1)}

    def pair(kind, x, y, metric="strict"):
        ids = have(kind, x, y)
        a = [float(sc[(i, x)][metric]) for i in ids]
        b = [float(sc[(i, y)][metric]) for i in ids]
        r = paired_bootstrap(b, a)        # mean of (x - y) in points
        r["x"], r["y"], r["kind"], r["metric"] = x, y, kind, metric
        return r

    wanted = [("cur", "b100", "a"), ("cur", "c100", "a"), ("cur", "b100", "c100"), ("hist", "b100", "c100"),
              ("hist", "b100", "a"), ("hist", "a", "c100")]
    for p in ("90", "72", "52"):
        wanted += [("cur", f"b{p}", f"c{p}"), ("cur", f"b{p}", "b100"), ("cur", f"c{p}", "c100"), ("hist", f"b{p}", "b100")]
    for kind, x, y in wanted:
        if have(kind, x, y):
            M["paired"][f"{kind}:{x}-{y}"] = pair(kind, x, y)
            if kind == "cur" and (x, y) in (("b100", "a"), ("b100", "c100")):
                M["paired"][f"{kind}:{x}-{y}:lenient"] = pair(kind, x, y, "lenient")
    for ctx in ("sh_6k", "sh_32k"):
        for kind in ("cur", "hist"):
            for arm in arms:
                ids = [q["qid"] for q in kinds[kind] if q["ctx"] == ctx and (q["qid"], arm) in sc]
                if ids:
                    M["by_context"][f"{ctx}:{kind}:{arm}"] = {"n": len(ids), "strict": acc([sc[(i, arm)]["strict"] for i in ids])}
    for arm in arms:
        for name, pred in (("chained", lambda q: len(q["serials"]) >= 2), ("unchained", lambda q: len(q["serials"]) < 2)):
            ids = [q["qid"] for q in kinds["cur"] if pred(q) and (q["qid"], arm) in sc]
            if ids:
                M["by_context"][f"cur:{name}:{arm}"] = {"n": len(ids), "strict": acc([sc[(i, arm)]["strict"] for i in ids])}
    # ---- bars (pre-registered)
    bars = {}
    g = M["paired"]
    if "cur:b100-a" in g:
        bars["A1_b_minus_a_current_ge_10"] = {"value": g["cur:b100-a"]["diff"], "ci": g["cur:b100-a"]["ci"], "met": (g["cur:b100-a"]["diff"] or -99) >= 10}
    if "cur:b100-c100" in g:
        d = g["cur:b100-c100"]
        bars["A2_b_ge_c_minus_3_current"] = {"value": d["diff"], "ci": d["ci"], "met": d["diff"] >= -3,
                                           "b_exceeds_c_by_more_than_3": d["diff"] > 3}
    if "hist:b100-c100" in g:
        d = g["hist:b100-c100"]
        bars["A3_b_minus_c_historical_ge_30"] = {"value": d["diff"], "ci": d["ci"], "met": d["diff"] >= 30}
    M["bars"] = bars
    # ---- noise: accuracy by level and the crossing of resolved-only and timelines
    curve = []
    for p, tag in ((100, "100"), (90, "90"), (72, "72"), (52, "52")):
        ids = have("cur", f"b{tag}", f"c{tag}")
        if len(ids) < 20:
            continue
        b = [float(sc[(i, f"b{tag}")]["strict"]) for i in ids]
        c = [float(sc[(i, f"c{tag}")]["strict"]) for i in ids]
        curve.append({"precision": p, "n": len(ids), "b": acc(b), "c": acc(c), "b_minus_c": round(100 * (sum(b) - sum(c)) / len(ids), 1),
                      "ci": paired_bootstrap(c, b)["ci"]})
    M["noise_curve_current"] = curve
    cross = None
    for hi, lo in zip(curve, curve[1:]):
        if hi["b_minus_c"] <= 0 < lo["b_minus_c"] or hi["b_minus_c"] < 0 <= lo["b_minus_c"]:
            f = (0 - hi["b_minus_c"]) / (lo["b_minus_c"] - hi["b_minus_c"])
            cross = round(hi["precision"] + f * (lo["precision"] - hi["precision"]), 1)
            break
    M["crossing_precision"] = cross
    M["crossing_note"] = ("linear interpolation of (b - c) between adjacent levels; null when (b - c) does not change sign "
                          "(resolved-only never loses to timelines in range, or loses at every level)")
    # ---- by what happened to the gold fact: wrong link on it or not (current questions, per level)
    hit = {}
    for tag in ("90", "72", "52"):
        ids = have("cur", f"b{tag}", f"c{tag}")
        if not ids:
            continue
        # a hit is recomputed from the build: the newest version of the question's key is the older end of a wrong link
        hit[tag] = _hit_split(qs, sc, ids, tag)
    M["by_gold_hit"] = hit
    # ---- hit rate at which (c) and (b) cross, pooled over the noisy levels; observed and with (c) idealised to 100% on clean questions
    pool = {"hit": {"n": 0, "b": 0, "c": 0}, "clean": {"n": 0, "b": 0, "c": 0}}
    for tag in ("90", "72", "52"):
        ids = have("cur", f"b{tag}", f"c{tag}")
        wf = _wrong_from(tag)
        for i in ids:
            k = "hit" if (qs[i]["ctx"], qs[i]["serials"][-1]) in wf else "clean"
            pool[k]["n"] += 1
            pool[k]["b"] += sc[(i, f"b{tag}")]["strict"]
            pool[k]["c"] += sc[(i, f"c{tag}")]["strict"]
    if pool["hit"]["n"] and pool["clean"]["n"]:
        bh, ch = 100 * pool["hit"]["b"] / pool["hit"]["n"], 100 * pool["hit"]["c"] / pool["hit"]["n"]
        bc, cc = 100 * pool["clean"]["b"] / pool["clean"]["n"], 100 * pool["clean"]["c"] / pool["clean"]["n"]

        def hstar(c_clean):
            num, den = c_clean - bc, (c_clean - bc) + (bh - ch)
            return round(100 * num / den, 2) if num > 0 and den > 0 else None
        M["h_star"] = {"pooled_levels": ["90", "72", "52"], "n_hit": pool["hit"]["n"], "n_clean": pool["clean"]["n"],
                       "b_hit": round(bh, 1), "c_hit": round(ch, 1), "b_clean": round(bc, 1), "c_clean": round(cc, 1),
                       "h_star_pct_observed": hstar(cc), "h_star_pct_if_c_clean_100": hstar(100.0),
                       "note": "share of questions whose newest gold fact is wrongly retired below which resolved-only beats timelines; "
                               "null when timelines already beat resolved-only on clean questions"}
    # ---- retrieval context for the reader of the report
    M["retrieval"] = {c: {k: v for k, v in m.items() if k in ("gold_newest_in_topK", "all_versions_in_topK", "levels",
                                                              "hit_rates_current", "current_questions_mapped", "historical_questions",
                                                              "true_links", "facts")}
                      for c, m in build_m["contexts"].items()}
    (RUNS / "a_metrics.json").write_text(json.dumps(M, indent=1), encoding="utf-8")
    (RUNS / "a_report.md").write_text(_md(M), encoding="utf-8")
    log("wrote", RUNS / "a_metrics.json")


def _hit_split(qs, sc, ids, tag):
    """Accuracy of b and c at a level, split by whether a wrong link retires the question's newest fact."""
    wrong_from = _wrong_from(tag)
    out = {"hit": {"n": 0, "b": [], "c": []}, "clean": {"n": 0, "b": [], "c": []}}
    for i in ids:
        q = qs[i]
        k = "hit" if (q["ctx"], q["serials"][-1]) in wrong_from else "clean"
        out[k]["n"] += 1
        out[k]["b"].append(sc[(i, f"b{tag}")]["strict"])
        out[k]["c"].append(sc[(i, f"c{tag}")]["strict"])
    res = {}
    for k, v in out.items():
        res[k] = {"n": v["n"], "b": acc(v["b"]), "c": acc(v["c"])}
    return res


_WF: dict = {}


def _wrong_from(tag):
    if tag in _WF:
        return _WF[tag]
    rows = [json.loads(line) for line in PARQUET_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    s = set()
    for ctx, idx in CONTEXTS.items():
        facts = fc.parse_facts(rows[idx]["context"])
        tl = fc.true_links(facts)
        cand = fc.wrong_link_candidates(facts, tl, ctx)
        p = int(tag) / 100
        w = min(fc.wrong_count(len(tl), p), len(cand))
        s.update((ctx, a) for a, _ in cand[:w])
    _WF[tag] = s
    return s


def _md(M):
    L = ["# RD1 Part A metrics (numbers only; generated by scripts/rd1_a.py report)", ""]
    L += ["| arm | n | strict % [Wilson] | lenient % | clash % | answer tokens |", "|---|---:|---|---:|---:|---:|"]
    for k, v in M["arms"].items():
        L.append(f"| {k} | {v['n']} | {v['strict']} {v['strict_ci']} | {v['lenient']} | {v['clash']} | {v['mean_answer_tokens']} |")
    L += ["", "| paired (x - y, points) | n | diff | 95% CI | better/worse |", "|---|---:|---:|---|---|"]
    for k, v in M["paired"].items():
        L.append(f"| {k} | {v['n']} | {v['diff']} | {v['ci']} | {v.get('better')}/{v.get('worse')} |")
    L += ["", "bars: " + json.dumps(M["bars"]), "", "noise curve (current): " + json.dumps(M["noise_curve_current"]),
          "", f"crossing precision: {M['crossing_precision']}", "", "by gold hit: " + json.dumps(M["by_gold_hit"])]
    return "\n".join(L) + "\n"


# ================================================================================================ pilot (synthetic facts)
def pilot(n_q: int, concurrency: int, offset: int = 0):
    """Plumbing and throughput on invented facts in the benchmark's sentence frames, not on the benchmark: answers here are not
    results. Runs arms a, b, c for n_q questions at the given concurrency and prints seconds per call."""
    from tam.tier1 import reader as R
    rng = random.Random(7 + offset)
    names = [f"Zorvan{n + offset} Quillet" for n in range(60)]
    cities = ["Lund", "Oulu", "Brno", "Graz", "Tartu", "Split", "Porto", "Bergen"]
    lines = ["Here is a list of facts:"]
    s = 0
    spec = []
    for n in names:
        lines.append(f"{s}. {n} was born in the city of {rng.choice(cities)}."); spec.append((n, s)); s += 1
    for n, _ in spec[:30]:
        lines.append(f"{s}. {n} was born in the city of {rng.choice(cities)}."); s += 1
    facts = fc.parse_facts("\n".join(lines))
    by = {f.serial: f for f in facts}
    graph = fc.LinkGraph(fc.true_links(facts))
    chat = reader_chat()
    jobs = []
    for i in range(n_q):
        ret = [facts[(i * 7 + j * 3) % len(facts)] for j in range(K)] + []
        ret = [by[spec[i][1]], by[60 + i]] + [f for f in ret if f.serial not in (spec[i][1], 60 + i)][:K - 2]
        for arm, render in (("a", fc.render_a(ret)), ("b", fc.render_b(ret, graph, by)), ("c", fc.render_c(ret, graph, by))):
            rec = R.answer_record("longmemeval_s", {"qa_id": f"pilot{i}", "query": f"In which city was {spec[i][0]} born?", "user_id": "x"}, render)
            jobs.append(R.render_answer("longmemeval_s", rec))
    t0 = time.time()

    def one(prompt):
        c = chat.complete([{"role": "user", "content": prompt}], max_tokens=MAX_TOKENS, think=False, temperature=0.0)
        return c

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        out = list(ex.map(one, jobs))
    el = time.time() - t0
    pt = [c.prompt_tokens for c in out]
    ev = [c.meta.get("prompt_eval_s", 0) for c in out]
    pj = RUNS / "a_pilot.json"
    prev = json.loads(pj.read_text()) if pj.exists() else {}
    prev[str(concurrency)] = round(el / len(jobs), 3)
    RUNS.mkdir(parents=True, exist_ok=True)
    pj.write_text(json.dumps(prev), encoding="utf-8")
    log(f"pilot: {len(jobs)} calls, concurrency {concurrency}: {el:.1f} s total = {el/len(jobs):.2f} s/call; "
        f"prompt tokens mean {np.mean(pt):.0f}; cached-prefix tokens mean {np.mean([c.meta.get('prompt_cached_tokens', 0) for c in out]):.0f}; "
        f"prompt_eval_s mean {np.mean(ev):.2f}; completion tokens mean {np.mean([c.completion_tokens for c in out]):.1f}")


# ================================================================================================ diagnose (post hoc, after the results)
def diagnose():
    """Counts behind docs/RD1.md section 2.2 (written after the first results were read; labelled post hoc there): which values an
    answer named, whether the older value's string was in the (c) prompt, and whether the newest gold fact is shown in (b)."""
    qs = {q["qid"]: q for q in read_jsonl(VAR / "questions.jsonl")}
    rows = {r["id"]: r for r in read_jsonl(ROWS)}
    prompts = {p["id"]: p["prompt"] for p in read_jsonl(PROMPTS)}

    def cls(q, ans):
        g = any(fc.contains(ans, x) for x in q["gold"])
        o = any(fc.contains(ans, x) for x in q["other"]
                if not any(fc.normalize_answer(x) in fc.normalize_answer(y) or fc.normalize_answer(y) in fc.normalize_answer(x) for y in q["gold"]))
        return "gold+other" if g and o else "gold only" if g else "other only" if o else "neither"

    out = {"named": {}, "c100_other_only_value_in_prompt": {}, "b_gold_shown": {}}
    for kind in ("cur", "hist"):
        for arm in ("a", "b100", "c100", "b52", "c52"):
            c = defaultdict(int)
            for qid, q in qs.items():
                r = rows.get(f"{qid}|{arm}")
                if q["kind"] == kind and r:
                    c[cls(q, r["answer"])] += 1
            if c:
                out["named"][f"{kind}:{arm}"] = dict(c)
    n_in, n_out = 0, 0
    for qid, q in qs.items():
        r = rows.get(f"{qid}|c100")
        if q["kind"] == "cur" and r and cls(q, r["answer"]) == "other only":
            lines = prompts[f"{qid}|c100"].split("<memories>")[1]
            if any(fc.contains(lines, x) for x in q["other"]):
                n_in += 1
            else:
                n_out += 1
    out["c100_other_only_value_in_prompt"] = {"value_string_in_prompt": n_in, "not_in_prompt": n_out}
    for kind in ("cur", "hist"):
        for tag in ("100", "90", "72", "52"):
            wf = _wrong_from(tag)
            tot = {"hit": [0, 0, 0], "clean": [0, 0, 0]}      # n, gold_hidden, correct_when_hidden
            for qid, q in qs.items():
                if q["kind"] != kind or f"{qid}|b{tag}" not in rows:
                    continue
                k = "hit" if (q["ctx"], q["serials"][-1]) in wf else "clean"
                sc_ = fc.score_answer(rows[f"{qid}|b{tag}"]["answer"], q["gold"], q["other"])["strict"]
                target = q["serials"][-1] if kind == "cur" else q["serials"][-2]
                hidden = f"[#{target}] " not in prompts[f"{qid}|b{tag}"]
                tot[k][0] += 1
                tot[k][1] += hidden
                tot[k][2] += hidden and sc_
            out["b_gold_shown"][f"{kind}:b{tag}"] = {k: {"n": v[0], "target_fact_not_shown": v[1], "correct_when_not_shown": v[2]} for k, v in tot.items()}
    (RUNS / "a_diagnosis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log("wrote", RUNS / "a_diagnosis.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run")
    r.add_argument("--stages", default="S1,S2")
    r.add_argument("--max-minutes", type=float, default=0)
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("report")
    sub.add_parser("diagnose")
    pl = sub.add_parser("pilot")
    pl.add_argument("--questions", type=int, default=8)
    pl.add_argument("--concurrency", type=int, default=1)
    pl.add_argument("--offset", type=int, default=0)
    sub.add_parser("best-concurrency")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "diagnose":
        diagnose()
    elif a.cmd == "pilot":
        pilot(a.questions, a.concurrency, a.offset)
    elif a.cmd == "best-concurrency":
        pj = json.loads((RUNS / "a_pilot.json").read_text())
        base = pj.get("1")
        best = min(pj, key=lambda c: pj[c])
        print(best if base and pj[best] < 0.8 * base else 1)
    elif a.cmd == "run":
        run(a.stages.split(","), a.max_minutes, a.concurrency, a.limit or None)
    else:
        report()


if __name__ == "__main__":
    main()
