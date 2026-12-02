#!/usr/bin/env python3
"""Collect metrics-only result files from runs/ into results/ for the repository.

Only summaries and comparison tables are copied: never per-question rows with dataset text, model answers,
extracted memories or Search contents (the datasets carry licences that do not allow republishing). The set
of sources is an explicit list below; add to it as experiments finish. Standard library only, so it runs with
the system python3 (the power guard pauses virtualenv pythons).

    python3 scripts/collect_results.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "results"


def latest(pattern: str) -> Path | None:
    hits = sorted(glob.glob(str(RUNS / pattern)))
    return Path(hits[-1]) if hits else None


def write_json(dest: Path, obj) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n")


def copy(src: Path | None, dest: Path) -> bool:
    if not src or not src.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return True


def tier0_summary(src: Path | None, dest: Path) -> bool:
    """Tier 0 run files carry per-question rows (qa ids and metrics); keep only the summary and run facts."""
    if not src:
        return False
    d = json.loads(src.read_text())
    keep = {k: d.get(k) for k in ("dataset", "backend", "embed_model", "top_k", "budgets", "messages",
                                  "questions_scored", "questions_without_evidence", "summary")}
    keep["source_file"] = src.name
    write_json(dest, keep)
    return True


def typedb_check(src: Path | None, dest: Path) -> bool:
    if not src:
        return False
    d = json.loads(src.read_text())
    d.pop("examples", None)
    d["source_file"] = src.name
    write_json(dest, d)
    return True


def tier1_compare(a: Path | None, b: Path | None, dest: Path) -> bool:
    """Paired comparison text from scripts/tier1.py compare (metrics only)."""
    if not (a and b and a.exists() and b.exists()):
        return False
    py = ROOT / ".venv" / "bin" / "python"
    state = (ROOT / "var" / "power_state")
    if state.exists() and state.read_text().strip() != "running":
        return dest.exists()  # the venv python would be frozen; keep the previous copy
    try:
        out = subprocess.run([str(py), str(ROOT / "scripts" / "tier1.py"), "compare", str(a), str(b)],
                             capture_output=True, text=True, timeout=300, cwd=ROOT).stdout
    except (OSError, subprocess.TimeoutExpired):
        return dest.exists()
    if not out.strip():
        return dest.exists()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(out.replace(str(ROOT) + "/", ""))
    return True


def main() -> int:
    done: list[str] = []

    def note(ok: bool, path: Path) -> None:
        if ok:
            done.append(str(path.relative_to(OUT)))

    # Stage 0: Tier 0 baselines (plain cosine over single messages) and the TypeDB ranking check
    for ds in ("locomo_refined", "beam_100k", "beam_1m", "longmemeval_s"):
        p = OUT / "stage0" / f"tier0_{ds}.json"
        note(tier0_summary(latest(f"tier0/{ds}_numpy_*.json"), p), p)
    p = OUT / "stage0" / "typedb_ranking_check_locomo.json"
    note(typedb_check(latest("tier0/locomo_refined_typedb_check_*.json"), p), p)

    # Stage 1: contract check, soak gates, restart timings
    p = OUT / "stage1" / "contract_check.json"
    note(copy(latest("contract/*.json"), p), p)
    for name, run in (("soak_12h_stopped_at_7h", "soak/stage1_20261031_031503"),
                      ("soak_first_attempt_20min", "soak/stage1_20261031_025122")):
        for f in ("gate.json", "config.json"):
            p = OUT / "stage1" / name / f
            note(copy(RUNS / run / f, p), p)
    p = OUT / "stage1" / "restart_cycle.log"
    note(copy(ROOT / "var" / "restart_cycle.log", p), p)

    # Stage 2: retrieval arm comparisons (Tier 0 v2) and answer accuracy (Tier 1)
    for ds, run in (("locomo_refined", "arms/stage2_final"), ("beam_100k", "arms/stage2_final"),
                    ("beam_1m", "arms/beam_1m_full"), ("longmemeval_s", "arms/longmemeval_s_full")):
        for ext in ("md", "json"):
            p = OUT / "stage2" / f"retrieval_{ds}.{ext}"
            note(copy(RUNS / run / f"compare_{ds}.{ext}", p), p)
    for f in sorted(glob.glob(str(RUNS / "arms" / "granularity" / "compare_*.md"))):
        p = OUT / "stage2" / ("granularity_" + Path(f).name)
        note(copy(Path(f), p), p)
    for ds in ("locomo_refined", "beam_100k"):
        for cmp in ("compare_vs_A1.json", "compare_vs_A2fitw0.json"):
            p = OUT / "stage2" / f"granularity_answers_{ds}_{cmp}"
            note(copy(RUNS / "tier1" / f"granularity_{ds}_A2fitw0c320" / cmp, p), p)
    for ds in ("locomo_refined", "beam_100k"):
        for arm in ("A1", "A2fitw0"):
            p = OUT / "stage2" / f"answers_{ds}_{arm}_8192.summary.json"
            note(copy(latest(f"tier1/stage2_{ds}_{arm}/{ds}_{arm}_8192.summary.json"), p), p)
        p = OUT / "stage2" / f"answers_{ds}_A1_vs_A2fitw0_8192.txt"
        note(tier1_compare(latest(f"tier1/stage2_{ds}_A1/{ds}_A1_8192.jsonl"),
                           latest(f"tier1/stage2_{ds}_A2fitw0/{ds}_A2fitw0_8192.jsonl"), p), p)

    # P1: the real reader (gpt-4o-mini) on Stage 2's arms at three budgets
    for src, name in (("tier1/p1_tables.md", "p1_real_reader_tables.md"), ("tier1/p1_analysis.json", "p1_real_reader_analysis.json")):
        p = OUT / "stage2" / name
        note(copy(RUNS / src, p), p)

    # Stage 3: summaries live in docs/STAGE3.md and docs/STAGE3_ONTOLOGY.md; add metric files here as they
    # appear (never review notes: they quote dataset text).
    p = OUT / "stage3" / "b1_timelines_beam_100k.json"
    note(copy(RUNS / "typed" / "b1" / "report.json", p), p)
    p = OUT / "stage3" / "t1_tags_report.md"
    note(copy(RUNS / "tags" / "report.md", p), p)
    p = OUT / "stage3" / "t1_tags_typedb.json"
    note(copy(RUNS / "tags" / "typedb.json", p), p)
    for src, name in (("norm/blind_pooled.json", "n2_norm_blind_pooled.json"),
                      ("norm/blind/score.json", "n2_norm_blind_round1.json"),
                      ("norm/blind2/score.json", "n2_norm_blind_round2.json")):
        p = OUT / "stage3" / name
        note(copy(RUNS / src, p), p)
    p = OUT / "stage3" / "p2_real_models_report.md"
    note(copy(RUNS / "typed" / "p2" / "report.md", p), p)
    for f in sorted(glob.glob(str(RUNS / "graph" / "eval" / "crossfit_*.md"))):
        p = OUT / "night" / ("n3_graph_" + Path(f).name)
        note(copy(Path(f), p), p)
    for f in sorted(glob.glob(str(RUNS / "lex" / "report*.md"))):
        p = OUT / "night" / ("n1_lex_" + Path(f).name)
        note(copy(Path(f), p), p)
    for src, name in (("probes/baseline/summary.md", "d0_forget_baseline.md"), ("probes/baseline/summary.json", "d0_forget_baseline.json")):
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    for src, name in (("forget/live_probes/report.json", "d1_forget_probes_report.json"),
                      ("forget/live_probes/summary.md", "d1_forget_probes_summary.md"),
                      ("forget/live_pm/summary.json", "d1_forget_personamem_summary.json"),
                      ("forget/sim_cv_heldout.json", "d1_forget_heldout.json")):
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    e1 = [("e1/scores/table_b1_20b_p2_20b_v5_final_20b_p2_20b6l_v5_final_26.md", "e1_full_run_table.md"),
          ("e1/scores/v5_final_20b.json", "e1_score_v5_20beam.json"),
          ("e1/scores/v5_final_26.json", "e1_score_v5_26users.json"),
          ("e1/scores/b1_20b.json", "e1_score_b1_20beam.json"),
          ("e1/scores/p2_20b.json", "e1_score_p2_20beam.json"),
          ("e1/blind/v5_protocol/scores.json", "e1_blind_protocol.json"),
          ("e1/blind/v5b_3u/scores.json", "e1_blind_3users.json")]
    e1 += [(f"e1/scores/{Path(f).name}", "e1_ablation_" + Path(f).name[len("abl_"):])
           for f in sorted(glob.glob(str(RUNS / "e1" / "scores" / "abl_*.json")))]
    for src, name in e1:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    e2 = [("e2/e2_table.md", "e2_full_table.md"), ("e2/metrics.json", "e2_metrics.json"),
          ("e2/selection.json", "e2_selection.json"), ("e2/scores/crossfit.json", "e2_score_crossfit.json"),
          ("e2/blind/scores.json", "e2_blind_update_precision.json"), ("e2/v5t_diag.json", "e2_v5t_diagnostic.json"),
          ("e2/diag_grain.json", "e2_diag_grain.json"), ("e2/prereg.json", "e2_prereg.json")]
    for src, name in e2:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    e2b = [("e2b/e2b_table.md", "e2b_tables.md"), ("e2b/metrics.json", "e2b_metrics.json"),
           ("e2b/fit.json", "e2b_fit.json"), ("e2b/blind/scores.json", "e2b_blind_fresh_round.json"),
           ("e2b/prereg.json", "e2b_prereg.json"), ("e2b/parity_final.json", "e2b_parity.json")]
    for src, name in e2b:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    d2 = [("d2/report.md", "d2_report.md"), ("d2/metrics.json", "d2_metrics.json"),
          ("d2/judge_agreement.json", "d2_judge_agreement.json"), ("d2/failure_typing.json", "d2_failure_typing.json"),
          ("d2/pm_evidence_status.json", "d2_personamem_evidence_status.json"), ("d2/plan.json", "d2_plan.json")]
    for src, name in d2:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    e2c = [("e2c/e2c_table.md", "e2c_table.md"), ("e2c/metrics.json", "e2c_metrics.json"),
           ("e2c/blind/scores.json", "e2c_blind.json"), ("e2c/prereg.json", "e2c_prereg.json"),
           ("e2c/exclusions.json", "e2c_exclusions.json"), ("e2c/yield_calibration.json", "e2c_yield_calibration.json")]
    for src, name in e2c:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    r1 = [("r1/results.md", "r1_results.md"), ("r1/results.json", "r1_results.json"), ("r1/latency.json", "r1_latency.json"),
          ("r1/candidate_ceiling.json", "r1_candidate_ceiling.json"), ("r1/prereg.json", "r1_prereg.json")]
    for src, name in r1:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    dt1 = [("dt1/report.md", "dt1_report.md"), ("dt1/metrics.json", "dt1_metrics.json"),
           ("dt1/metrics_posthoc.json", "dt1_metrics_posthoc.json"), ("dt1/zero_model.json", "dt1_zero_model.json"),
           ("dt1/event_time_check.md", "dt1_event_time_check.md"), ("dt1/prereg.json", "dt1_prereg.json")]
    for src, name in dt1:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    r2 = [("r2/results.md", "r2_results.md"), ("r2/results.json", "r2_results.json"), ("r2/latency.json", "r2_latency.json"),
          ("r2/candidate_ceiling.json", "r2_candidate_ceiling.json"), ("r2/prereg.json", "r2_prereg.json")]
    for src, name in r2:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    s0fv2 = [("s0/summary.json", "s0_summary.json"), ("s0/analysis_32768.json", "s0_analysis_32768.json"),
             ("s0/analysis_8192.json", "s0_analysis_8192.json"), ("s0/latency_inprocess_warm.json", "s0_latency.json"),
             ("fv2/report.md", "fv2_report.md"), ("fv2/summary.json", "fv2_summary.json"),
             ("fv2/audit_counts.json", "fv2_audit_counts.json"), ("fv2/detect_test.json", "fv2_detect_test.json"),
             ("fv2/answers.json", "fv2_answers.json"), ("fv2/prereg.json", "fv2_prereg.json")]
    for src, name in s0fv2:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    co1 = [("co1/report.md", "co1_report.md"), ("co1/metrics.json", "co1_metrics.json"),
           ("co1/context_diagnostics.json", "co1_context_diagnostics.json"), ("co1/prereg.json", "co1_prereg.json")]
    for src, name in co1:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    rd1 = [("rd1/a_report.md", "rd1_a_report.md"), ("rd1/a_metrics.json", "rd1_a_metrics.json"),
           ("rd1/a_diagnosis.json", "rd1_a_diagnosis.json"), ("rd1/b_report.md", "rd1_b_report.md"),
           ("rd1/b_metrics.json", "rd1_b_metrics.json"), ("rd1/c_metrics.json", "rd1_c_metrics.json"),
           ("rd1/c_choice.json", "rd1_c_choice.json"), ("rd1/prereg.json", "rd1_prereg.json")]
    for src, name in rd1:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    sh1 = [("sh1/summary.json", "sh1_summary.json"), ("sh1/analysis_8192.json", "sh1_analysis_8192.json"),
           ("sh1/analysis_32768.json", "sh1_analysis_32768.json"), ("sh1/latency_inprocess_warm.json", "sh1_latency.json"),
           ("sh1/verify.json", "sh1_verify.json")]
    for src, name in sh1:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    dr1 = [("dr1/metrics.json", "dr1_metrics.json"), ("dr1/prereg.json", "dr1_prereg.json"),
           ("dr1/ops_restart.json", "dr1_ops_restart.json"), ("dr1/contract_both.json", "dr1_contract_both.json"),
           ("dr1/capture_both_30000.json", "dr1_capture_both_30000.json"), ("dr1/capture_s0_30000.json", "dr1_capture_s0_30000.json")]
    dr1 += [(f"dr1/ingest_{d}.json", f"dr1_ingest_{d}.json")
            for d in ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m")]
    for src, name in dr1:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    for src, name in [("el1/results.json", "el1_results.json"), ("el1/prereg.json", "el1_prereg.json")]:
        p = OUT / "next" / name
        note(copy(RUNS / src, p), p)
    for name in ("prereg.json", "probe_output.txt", "question_mix.json", "anchor_check.json", "grammar_eval.json",
                 "computed.json", "typeql_parity.json"):
        p = OUT / "next" / ("dg1_" + name)
        note(copy(RUNS / "dg1" / name, p), p)
    for name in ("prereg.json", "results.json", "ablation.json", "exploratory_pick_source.json"):
        p = OUT / "next" / ("dg2_" + name)
        note(copy(RUNS / "dg2" / name, p), p)
    for name in ("prereg.json", "metrics.json", "scores.csv", "compute.json", "extract_stats.json"):
        p = OUT / "next" / ("ub1_" + name)
        note(copy(RUNS / "ub1" / name, p), p)
    for exp in ("pr1", "dt3", "qd1", "vf1"):
        for name in ("prereg.json", "metrics.json", "compute.json") + (("classifier.json",) if exp == "vf1" else ()):
            p = OUT / "next" / (exp + "_" + name)
            note(copy(RUNS / exp / name, p), p)
    for name in ("prereg.json", "results.json", "edge_quality.json"):
        p = OUT / "next" / ("kr1_" + name)
        note(copy(RUNS / "kr1" / name, p), p)
    for exp in ("rr1", "vg1", "ev1", "vg2", "ev2"):
        for name in ("prereg.json", "metrics.json", "compute.json"):
            p = OUT / "next" / (exp + "_" + name)
            note(copy(RUNS / exp / name, p), p)
    for name in ("prereg.json", "metrics.json", "parity.json", "ops_latency.json", "ops_restart.json"):
        p = OUT / "next" / ("dr2_" + name)
        note(copy(RUNS / "dr2" / name, p), p)
    for name in ("prereg.json", "prereg_p2.json", "phase1_metrics.json", "p2_links_metrics.json", "compute.json", "config.json"):
        p = OUT / "next" / ("sm1_" + name)
        note(copy(RUNS / "sm1" / name, p), p)
    p = OUT / "stage3" / "o1_pilot_metrics.md"
    note(copy(RUNS / "onto" / "pilot" / "metrics.md", p), p)
    for pat, name in (("typed/b1/*summary*.json", "b1"), ("onto/*metrics*.json", "o1")):
        for src in sorted(glob.glob(str(RUNS / pat))):
            p = OUT / "stage3" / name / Path(src).name
            note(copy(Path(src), p), p)

    index = ["# Results", "",
             "Metrics-only outputs collected from local runs by `scripts/collect_results.py`. Per-question rows,",
             "model answers and anything quoting dataset text stay out of the repository. See the main README for",
             "the summary and docs/ for methods. Git history records when each file changed.", ""]
    index += [f"- `{f}`" for f in sorted(done)]
    (OUT / "README.md").write_text("\n".join(index) + "\n")
    print(f"collected {len(done)} files into {OUT.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
