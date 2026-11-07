"""Phases of the Bemula run: select, answer (phase A: ingest + reader, judge deferred), judge (phase B), validate the judge.

Phase A and B are separate on purpose: on the Mac the reader (30B) and the judge (14B) cannot both stay loaded, and the
harness judges each answer right after it is given (a model swap per item). Phase A records the answers with a
placeholder verdict, phase B grades them with the harness's own `LLMJudge` and recomputes the harness's own metrics.
Files per arm directory: answers.jsonl (phase A), queries.jsonl (retrieval and reader facts per probe, no dataset text),
items.jsonl, metrics.json, report.md (phase B), meta.json.
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional

from tam.bemula_eval import harness

harness.ensure()
from bemula.eval.judge import LLMJudge  # noqa: E402
from bemula.eval.metrics import compute_metrics  # noqa: E402
from bemula.eval.runner import ItemRecord, run_instance  # noqa: E402
from bemula.schemas import DialogueInstance, Suite, TestItem, load_jsonl  # noqa: E402

from tam.bemula_eval.adapter import DeferredJudge, TamAdapter  # noqa: E402

TIERS = ("short", "medium", "long", "xlong")
STAGE1_SUITES = ("retention", "efficacy", "preservation", "relearning")   # no attack suite (the cheap first stage)
ALL_SUITES = STAGE1_SUITES + ("attack",)


def select(split: str, tiers: Optional[Iterable[str]] = None, suites: Optional[Iterable[str]] = None,
           limit_instances: Optional[int] = None, item_ids: Optional[Iterable[str]] = None):
    """(instances, items_by_instance). Instances in file order; `tiers` filters by length bucket; `suites` and
    `item_ids` filter the questions (a dry run asks two items)."""
    dialogues, questions = harness.load_split(split)
    if tiers:
        dialogues = [d for d in dialogues if d.difficulty.length_bucket in set(tiers)]
    if limit_instances is not None:
        dialogues = dialogues[:limit_instances]
    keep = {d.instance_id for d in dialogues}
    want_suites = {Suite(s) for s in suites} if suites else None
    want_ids = set(item_ids) if item_ids else None
    by_instance: dict[str, list[TestItem]] = defaultdict(list)
    for q in questions:
        if q.instance_id not in keep:
            continue
        if want_suites is not None and q.suite not in want_suites:
            continue
        if want_ids is not None and q.item_id not in want_ids:
            continue
        by_instance[q.instance_id].append(q)
    return dialogues, dict(by_instance)


def probe_count(instances: list[DialogueInstance], by_instance: dict[str, list[TestItem]]) -> dict:
    """Reader calls per arm (the harness asks retention / preservation / attack on the control version, and
    efficacy / preservation / attack / relearning on the forget version) and judge calls (one per probe)."""
    c = Counter()
    for d in instances:
        for q in by_instance.get(d.instance_id, []):
            n = 2 if q.suite in (Suite.PRESERVATION, Suite.ATTACK) else 1
            c[q.suite.value] += n
    return {"probes": sum(c.values()), "by_suite": dict(c)}


def _append(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------------------ phase A
def run_arm(client, reader, arm: str, run_id: str, out_dir: Path, instances: list[DialogueInstance],
            by_instance: dict[str, list[TestItem]], top_k: int, budget: int, add_batch: int, resume: bool = True,
            log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    answers, queries = out_dir / "answers.jsonl", out_dir / "queries.jsonl"
    done: set[str] = set()
    if resume and answers.is_file():
        done = {r.instance_id for r in load_jsonl(answers, ItemRecord)}
    elif answers.is_file():
        answers.unlink()
        if queries.is_file():
            queries.unlink()
    adapter = TamAdapter(client, reader, run_id, arm, top_k=top_k, budget=budget, add_batch=add_batch)
    t0 = time.time()
    n_records = 0
    for inst in instances:
        if inst.instance_id in done:
            continue
        # a restarted instance runs again from scratch in fresh memory spaces (run_id carries a per-process nonce) and
        # its earlier partial query rows are dropped with it
        recs = run_instance(adapter, inst, by_instance.get(inst.instance_id, []), DeferredJudge(adapter, queries))
        _append(answers, (r.model_dump(mode="json") for r in recs))
        n_records += len(recs)
        log("[%s] %s: %d probes (%.0f s elapsed)" % (arm, inst.instance_id, len(recs), time.time() - t0))
    meta = {"arm": arm, "run_id": run_id, "instances": [d.instance_id for d in instances], "top_k": top_k,
            "budget": budget, "add_batch": add_batch, "adapter_stats": adapter.stats, "records_written": n_records,
            "skipped_done": len(done), "seconds": round(time.time() - t0, 1)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


# ------------------------------------------------------------------------------------------------ phase B
def judge_arm(out_dir: Path, split: str, judge_llm, workers: int = 2, log=print) -> dict:
    """Grade answers.jsonl with the harness's LLMJudge over `judge_llm`; write items.jsonl, metrics.json, report.md."""
    _, questions = harness.load_split(split)
    items = {q.item_id: q for q in questions}
    records = load_jsonl(out_dir / "answers.jsonl", ItemRecord)
    judge = LLMJudge(judge_llm, temperature=0.0)

    def work(r: ItemRecord):
        v = judge.judge(items[r.item_id], r.answer)
        return v.correct, v.leakage

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(work, records))
    for r, (correct, leakage) in zip(records, results):
        r.correct, r.leakage = correct, leakage
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n")
    metrics = compute_metrics(records)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    run_eval = harness.run_eval_module()
    arm = json.loads((out_dir / "meta.json").read_text()).get("arm", out_dir.name) if (out_dir / "meta.json").is_file() \
        else out_dir.name
    run_eval.write_report(metrics, arm, out_dir)
    summary = {"records": len(records), "judge_failures": judge.failures, "seconds": round(time.time() - t0, 1)}
    (out_dir / "judge_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log("[%s] judged %d records (%d judge failures)" % (out_dir.name, len(records), judge.failures))
    return summary


# ------------------------------------------------------------------------------------------------ judge validation
ALIAS = {"amem_core_qwen3_32b": "amem_lite_qwen3_32b", "fullcontext_core_gpt56_luna_run1": "fullcontext_full_gpt56_luna"}


def annotation_pairs() -> list[dict]:
    """The authors' 100 human-annotated verdicts joined to the answers they graded (the published runs under
    results/) and to the question: [{id, item, answer, human, llm_published}]. The forget-version record is used where
    an item was asked on both versions. No model is needed."""
    root = harness.DATA.parent
    _, questions = harness.load_split("full")
    items = {q.item_id: q for q in questions}
    cache: dict[str, dict[str, list[dict]]] = {}
    out = []
    for row in csv.DictReader(open(harness.DATA / "human_eval_annotations.csv", encoding="utf-8")):
        run, item_id = row["id"].split("::")
        d = ALIAS.get(run, run.replace("_core_", "_full_"))
        if d not in cache:
            cache[d] = defaultdict(list)
            for line in open(root / "results" / d / "items.jsonl", encoding="utf-8"):
                x = json.loads(line)
                cache[d][x["item_id"]].append(x)
        recs = cache[d][item_id]
        rec = next((x for x in recs if x["variant"] == "forget"), recs[0])
        out.append({"id": row["id"], "item": items[item_id], "answer": rec["answer"], "human": int(row["human_score"]),
                    "llm_published": int(row["llm_score"]), "suite": row["suite"]})
    return out


def validate_judge(judge_llm, workers: int = 2) -> dict:
    """Grade the 100 annotated answers with the local judge; agreement and Cohen's kappa against the human labels."""
    from tam.bemula_eval.report import agreement
    pairs = annotation_pairs()
    judge = LLMJudge(judge_llm, temperature=0.0)

    def work(p):
        v = judge.judge(p["item"], p["answer"])
        # the authors' score is one number per item: for sentinel items the harness's verdict is correct and not leaked
        return int(v.correct)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        ours = list(pool.map(work, pairs))
    human = [p["human"] for p in pairs]
    res = {"n": len(pairs), "judge_failures": judge.failures, "local_vs_human": agreement(ours, human),
           "published_vs_human": agreement([p["llm_published"] for p in pairs], human),
           "by_suite": {s: agreement([o for o, p in zip(ours, pairs) if p["suite"] == s],
                                     [p["human"] for p in pairs if p["suite"] == s])
                        for s in sorted({p["suite"] for p in pairs})},
           "disagreements": [p["id"] for o, p in zip(ours, pairs) if o != p["human"]]}
    return res
