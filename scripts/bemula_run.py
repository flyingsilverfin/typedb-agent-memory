#!/usr/bin/env python
"""Bemula transplant (docs/BEMULA.md): answer, judge, compare, validate the judge, estimate the hours.

    .venv/bin/python scripts/bemula_run.py plan    --tiers short [--suites ...]            # no model, no server
    .venv/bin/python scripts/bemula_run.py answer  --arm off --url http://127.0.0.1:8231 --reader ollama ...   # phase A
    .venv/bin/python scripts/bemula_run.py judge   --arm off --judge ollama               # phase B (after the reader ends)
    .venv/bin/python scripts/bemula_run.py compare                                         # off vs on, bars
    .venv/bin/python scripts/bemula_run.py validate-judge [--check-join] [--judge ollama]  # 100 human-labelled verdicts

Every command reads TAM_VAR_DIR (run files under $TAM_VAR_DIR/bemula_runs/<run>/<arm>/, reply cache $TAM_VAR_DIR/
llm_calls.sqlite) and writes summaries to runs/bemula/<run>/. `--reader stub` / `--judge stub` use fixed strings and need
no model (the dry run); `--reader ollama` / `--judge ollama` call the local models and are the only paths that do.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.bemula_eval import harness  # noqa: E402


def run_dir(run: str, arm: str | None = None) -> Path:
    d = config.VAR_DIR / "bemula_runs" / run
    return d / arm if arm else d


def summary_dir(run: str) -> Path:
    d = config.RUNS_DIR / "bemula" / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def add_selection(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--split", default="lite", choices=harness.SPLITS)
    ap.add_argument("--tiers", default="short", help="comma list of length tiers (short,medium,long,xlong) or 'all'")
    ap.add_argument("--suites", default="all", help="comma list (retention,efficacy,preservation,relearning,attack), "
                    "'stage1' (all but attack) or 'all'")
    ap.add_argument("--items", default=None, help="comma list of item ids (a dry run asks two)")
    ap.add_argument("--limit-instances", type=int, default=None)


def selection(args):
    from tam.bemula_eval import runner
    tiers = None if args.tiers == "all" else args.tiers.split(",")
    suites = None if args.suites == "all" else (list(runner.STAGE1_SUITES) if args.suites == "stage1"
                                                else args.suites.split(","))
    ids = args.items.split(",") if args.items else None
    return runner.select(args.split, tiers, suites, args.limit_instances, ids)


# ------------------------------------------------------------------------------------------------ commands
def cmd_plan(args) -> None:
    from tam.bemula_eval import plan, runner
    insts, by = selection(args)
    share = args.on_new_share
    out = {"selection": {"split": args.split, "tiers": args.tiers, "suites": args.suites},
           "probes": runner.probe_count(insts, by)}
    out["estimates"] = {"clean_mac": plan.estimate(insts, by, args.budget, share, 1.0, args.judge_s),
                        "shared_mac": plan.estimate(insts, by, args.budget, share, 1.8, args.judge_s)}
    print(json.dumps(out, indent=1))
    if args.write:
        (summary_dir(args.run) / "plan.json").write_text(json.dumps(out, indent=1) + "\n")


def make_reader(kind: str):
    from tam.bemula_eval import models
    return models.StubReader() if kind == "stub" else models.OllamaReader()


def make_judge_llm(kind: str):
    from tam.bemula_eval import models
    return models.StubLLM() if kind == "stub" else models.OllamaJudgeLLM()


def cmd_answer(args) -> None:
    from tam.bemula_eval import runner
    from tam.bemula_eval.client import ServiceClient
    insts, by = selection(args)
    client = ServiceClient(args.url, token=args.token)
    if not client.health():
        raise SystemExit("service at %s is not healthy" % args.url)
    # a per-process nonce keeps a restarted instance out of its own earlier memory spaces
    run_id = "%s-%s" % (args.run, args.nonce or time.strftime("%H%M%S"))
    reader = make_reader(args.reader)
    meta = runner.run_arm(client, reader, args.arm, run_id, run_dir(args.run, args.arm), insts, by, args.top_k,
                          args.budget, args.add_batch, resume=not args.fresh)
    meta.update(split=args.split, tiers=args.tiers, suites=args.suites, items=args.items, reader=args.reader)
    (run_dir(args.run, args.arm) / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


def cmd_judge(args) -> None:
    from tam.bemula_eval import runner
    llm = make_judge_llm(args.judge)
    mp = run_dir(args.run, args.arm) / "meta.json"
    split = json.loads(mp.read_text()).get("split", args.split) if mp.is_file() else args.split   # the split it answered
    print(json.dumps(runner.judge_arm(run_dir(args.run, args.arm), split, llm, args.workers), indent=1))


def load_arm(run: str, arm: str):
    from bemula.eval.runner import ItemRecord
    from bemula.schemas import load_jsonl
    return load_jsonl(run_dir(run, arm) / "items.jsonl", ItemRecord)


def cmd_compare(args) -> None:
    from tam.bemula_eval import report
    off, on = load_arm(args.run, "off"), load_arm(args.run, args.on_arm)
    cmp = report.compare(off, on, n_boot=args.boot)
    det = None
    if args.detect:
        det = json.loads(Path(args.detect).read_text())["bar_F1_F2_F5"]["recall"]
    judge = json.loads(Path(args.judge_validation).read_text()) if args.judge_validation else None
    bar_res = report.bars(cmp, det, judge)
    out = summary_dir(args.run)
    (out / "compare.json").write_text(json.dumps({"comparison": cmp, "bars": bar_res}, indent=1) + "\n")
    (out / "report.md").write_text(report.render(cmp, bar_res, args.run))
    print((out / "report.md").read_text())


def cmd_validate(args) -> None:
    from tam.bemula_eval import runner
    pairs = runner.annotation_pairs()
    print("annotated verdicts joined to published answers: %d of 100" % len(pairs))
    if args.check_join:
        return
    res = runner.validate_judge(make_judge_llm(args.judge), args.workers)
    out = config.RUNS_DIR / "bemula"
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge_validation.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan")
    add_selection(p)
    p.add_argument("--run", default="plan")
    p.add_argument("--budget", type=int, default=8192)
    p.add_argument("--on-new-share", type=float, default=0.35,
                   help="share of the on arm's forget-version probes whose prompt differs from the off arm's")
    p.add_argument("--judge-s", type=float, default=6.0)
    p.add_argument("--write", action="store_true")
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("answer")
    add_selection(p)
    p.add_argument("--run", required=True)
    p.add_argument("--arm", required=True, choices=["off", "on", "on_silent"])
    p.add_argument("--url", required=True)
    p.add_argument("--token", default=None)
    p.add_argument("--reader", default="ollama", choices=["ollama", "stub"])
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--budget", type=int, default=8192)
    p.add_argument("--add-batch", type=int, default=40)
    p.add_argument("--nonce", default=None)
    p.add_argument("--fresh", action="store_true", help="discard this arm's earlier answers instead of resuming")
    p.set_defaults(fn=cmd_answer)

    p = sub.add_parser("judge")
    p.add_argument("--run", required=True)
    p.add_argument("--arm", required=True, choices=["off", "on", "on_silent"])
    p.add_argument("--split", default="lite", choices=harness.SPLITS)
    p.add_argument("--judge", default="ollama", choices=["ollama", "stub"])
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("compare")
    p.add_argument("--run", required=True)
    p.add_argument("--on-arm", default="on", choices=["on", "on_silent"])
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--detect", default=None, help="runs/bemula/detect_<split>.json (detector recall bar)")
    p.add_argument("--judge-validation", default=None, help="runs/bemula/judge_validation.json")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("validate-judge")
    p.add_argument("--check-join", action="store_true", help="only join the annotations to the published answers")
    p.add_argument("--judge", default="ollama", choices=["ollama", "stub"])
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(fn=cmd_validate)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
