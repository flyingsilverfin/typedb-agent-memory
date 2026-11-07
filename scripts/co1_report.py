"""CO1: render runs/co1/report.md (metrics only) from runs/co1/metrics.json and the timing state."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
m = json.loads((ROOT / "runs" / "co1" / "metrics.json").read_text())
st = json.loads((ROOT / "var" / "co1" / "work" / "state.json").read_text())
ctx = json.loads((ROOT / "runs" / "co1" / "context_diagnostics.json").read_text())
L = []
a = L.append
a("# CO1 results (metrics only)\n")
c = m["composition"]
a("Analysis set: %d questions (whole chunks 0 to %d of the nested order), %d users; LoCoMo-Refined %d, LongMemEval-S %d, "
  "BEAM 100K %d; temporal group T %d, event ordering %d, explicit recall R %d. Reader/judge errors scored 0: %s; judge-parse "
  "scored 0: %s. Model compute time %.0f s (first-driver chunks 0 to 6 plus secondary, then the Amendment 1 continuation)."
  % (m["n_analysis"], max(m["chunks_done"]), c["users"], c["by_dataset"]["locomo_refined"], c["by_dataset"]["longmemeval_s"],
     c["by_dataset"]["beam_100k"], c["temporal_group"], c["event_ordering"], c["recall_group"],
     m["errors_scored_zero"], m["judge_parse_scored_zero"], st["model_seconds"]))
a("\nMean items-in-prompt size (o200k tokens, whole prompt): %s. Questions whose prompt is byte-identical to `today`: %s.\n"
  % (m["prompt_tokens_o200k_mean"], m["questions_with_prompt_identical_to_today"]))
a("## Judged accuracy by arm (x100)\n")
names = ["overall", "dataset:locomo_refined", "dataset:longmemeval_s", "dataset:beam_100k", "group:temporal", "group:ordering", "group:recall"]
a("| stratum | n | today | chrono | session |\n|---|---|---|---|---|")
cn = m["contrasts"]["chrono_minus_today"]["strata"]
for s in names:
    a("| %s | %d | %.1f | %.1f | %.1f |" % (s, cn[s]["n"], m["arm_means"]["today"][s], m["arm_means"]["chrono"][s], m["arm_means"]["session"][s]))
for key, title in (("chrono_minus_today", "chrono minus today (order effect)"), ("session_minus_today", "session minus today"),
                   ("session_minus_chrono", "session minus chrono (secondary, not a verdict contrast)")):
    con = m["contrasts"][key]
    a("\n## %s\n" % title)
    a("Paired difference, 95%% user-clustered bootstrap interval (%d users resampled 10,000 times), better/worse/same counts, exact sign test p.\n" % c["users"])
    a("| stratum | n | diff | 95% interval | better / worse / same | p |\n|---|---|---|---|---|---|")
    for s in names:
        x = con["strata"][s]
        a("| %s | %d | %+.2f | [%+.2f, %+.2f] | %d / %d / %d | %s |" % (s, x["n"], x["mean"], x["lo"], x["hi"], x["better"], x["worse"], x["same"], x["p"]))
    if "verdict" in con:
        v = con["verdict"]
        a("\nVerdict: **%s** (overall bar %s, temporal bar %s; strata below -2 among gated: %s)." % (
            v["label"], v["overall_bar"], v["temporal_bar"], v["strata_below_minus_2"] or "none"))
    cats = [k for k in con["strata"] if k.startswith("cat:")]
    a("\nBy dataset-category (n is small; for completeness, nothing here is gated unless n >= 8):\n")
    a("| category | n | today | arm | diff | 95% interval |\n|---|---|---|---|---|---|")
    for k in cats:
        x = con["strata"][k]
        a("| %s | %d | %.1f | %.1f | %+.1f | [%+.1f, %+.1f] |" % (k[4:], x["n"], x["mean_b"], x["mean_a"], x["mean"], x["lo"], x["hi"]))
s = m.get("secondary_mm")
if s:
    a("\n## Exploratory arm mm (MemMachine's line format), LoCoMo and LongMemEval questions only (n=%d)\n" % s["n"])
    a("Means x100: today %.1f, chrono %.1f, mm %.1f.\n" % (s["arm_means"]["today"], s["arm_means"]["chrono"], s["arm_means"]["mm"]))
    a("| contrast | diff | 95% interval | better / worse / same | p |\n|---|---|---|---|---|")
    for k in ("mm_minus_chrono", "mm_minus_today", "chrono_minus_today_same_questions"):
        x = s[k]
        a("| %s | %+.2f | [%+.2f, %+.2f] | %d / %d / %d | %s |" % (k, x["mean"], x["lo"], x["hi"], x["better"], x["worse"], x["same"], x["p"]))
a("\n## What this n resolved\n")
a("Two projections of the questions needed to resolve a true +3 or +8 (95%% interval above 0, 80%% power). 'Binary' assumes every "
  "scored difference is plus or minus 1 (a binary-judged follow-up such as LoCoMo alone): n = 7.84 d / delta^2 with d the share of "
  "questions scored differently. 'Scaled' keeps this run's mix (BEAM rubric scores are fractional) and scales its observed "
  "standard error: n = %d x (2.8 SE / delta)^2.\n" % m["n_analysis"])
a("| contrast | observed SE | half-width of 95% interval | smallest effect seen with 80% power | share scored differently | binary: +3 / +8 | scaled: +3 / +8 |\n|---|---|---|---|---|---|---|")
for arm, r in m["resolution"].items():
    se = r["observed_se_points"]
    sc = lambda d: int(round(m["n_analysis"] * (2.8 * se / d) ** 2))
    a("| %s minus today | %.2f | %.1f | %.1f | %.3f | %d / %d | %d / %d |" % (arm, se, r["ci_half_width_points"],
        r["min_detectable_effect_80pct_power"], m["discordance_vs_today"][arm], r["n_questions_for_plus3_at_this_discordance"],
        r["n_questions_for_plus8_at_this_discordance"], sc(3), sc(8)))
t = m["contrasts"]["chrono_minus_today"]["strata"]["group:temporal"]
a("\nGroup T alone (chrono minus today): n=%d, SE %.2f, so about %d temporal questions would resolve a true +8 at the same "
  "scoring mix.\n" % (t["n"], t["se"], int(round(t["n"] * (2.8 * t["se"] / 8) ** 2))))
a("\n## Where the evidence sits in the context (descriptive, computed from the item files, no answers)\n")
a("Over the %d of the 150 sampled questions that have labelled evidence (%d have all of it inside the 8k prefix; 127 have some of it). Relative position = midpoint of the item holding "
  "evidence as a share of the context tokens.\n" % (ctx["n_with_evidence"], ctx["evidence_fully_in_context"]))
a("| arm | questions | mean position of evidence items | share with first evidence item in first quarter | share with last evidence item in final quarter |\n|---|---|---|---|---|")
for arm, x in ctx["by_arm"].items():
    a("| %s | %d | %.3f | %.3f | %.3f |" % (arm, x["n"], x["mean_relative_position_of_evidence_items"],
        x["share_with_first_evidence_item_in_first_quarter"], x["share_with_last_evidence_item_in_final_quarter"]))
(ROOT / "runs" / "co1" / "report.md").write_text("\n".join(L) + "\n")
print("\n".join(L)[:600])
