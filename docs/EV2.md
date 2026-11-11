# EV2: event-extraction answer test, rerun at size (NIGHT5 experiment 2)

Local stand-in reader (qwen3:30b-a3b-instruct-2507-q4_K_M) and judge (qwen3:14b-q8_0); directional, not AML scores. No new extraction: EV1's events from both extractors (Sonnet subagents S, qwen3:30b local L) and EV1's frozen rendering are reused.

<!-- PREREG-START -->
## 1. Pre-registration (frozen before any EV2 answer exists on disk; `runs/ev2/prereg.json`)

**Question.** EV1's extraction was good (S 86.7% good events, L 83.3%) but only 17 targets finished, so the answer effect of a retrieved, sorted "Dated events" block was unresolved (EV-S -3.4 [-30.2, +22.5], EV-L -0.3, controls -14.3 on 7). Does it help temporal and ordering questions at size?

**Sample** (`scripts/ev2_sample.py`, `runs/ev2/sample.json`, ids only, seed 20261111): the 31 users EV1 extracted events for (LoCoMo-Refined 10, LongMemEval-S 11, BEAM 100K 10). **Targets 69** (all that exist for LongMemEval: 10 non-abstention temporal-reasoning questions; LoCoMo temporal 28 and BEAM 100K temporal_reasoning + event_ordering 31 drawn at random from 299 and 40; EV1's questions are eligible, its answers are not reused). The plan asked for at least 60: 69 drawn. **Controls 30:** answerable non-temporal, non-summarization questions of the same users (LoCoMo 12, BEAM 100K 18; LongMemEval users have one question each). Order: shuffled within role, 7 targets : 3 controls repeating.

**S1 lists.** Fresh Search per question (`scripts/vg2_capture.py`) on the NIGHT3 service copy, TAM_DATES on, budget 30,000, top_k 100.

**Arms (code frozen).** S1; EV-S and EV-L = S1 with EV1's block prepended: the 15 events of the question's user with highest cosine (qwen3-embedding:0.6b, event phrase vs query-instruction question) from the S or L event table, sorted by first day, rendered by `tam/ev1/lib.py::render_block` (unchanged). Nothing removed from the folder.

**Runs.** Reader budget as EV1 (LoCoMo 24,000, others 12,000). Only questions whose arm prompts differ from S1 are run (others exactly 0). Stall protection as VG2 (timeout 600 s, 2 retries, stalls logged and excluded from the counter). **Work cap 12,000 s**, never changed after an EV2 answer exists; at the cap the finished prefix of the order is analysed. If fewer than 60 targets finish, the report says so plainly.

**Analysed set, estimates.** Finished prefix of the order, unchanged questions inside it exact 0; paired EV-S - S1, EV-L - S1, EV-L - EV-S (x100), user-clustered 95% percentile bootstrap (10,000, seed 20261110); strata targets / controls, per dataset, per category; flips.

**Bars and labels (harm clause first), as EV1.** HARM: targets upper bound < 0, or controls point < -3 with upper bound < 0. WIN: EV-S targets >= +10 with lower bound > 0 and controls point >= -3. Otherwise NO EFFECT (or DIRECTIONAL as EV1 defined it: point >= +10 with the interval including 0, or controls < -3 with targets > 0, or lower bound > 0 below +10; said plainly).
<!-- PREREG-END -->

## 2. Results (section 1 unchanged)

Recompute: `.venv/bin/python scripts/ev2_analyse.py --check`; rows `var/ev2/answers/{S1,EVS,EVL}.jsonl`; `runs/ev2/metrics.json`. Work 12,202 s (S1 4,028 + EVS 4,280 + EVL 3,894), cap 12,000 s reached and unchanged; **no stalls** (`var/night5/stalls.jsonl` empty). All 99 prompts differ from S1. 92 of 99 questions finished (prefix): **65 targets** (LoCoMo 26, LongMemEval 10, BEAM 100K 29; the plan asked for at least 60: met) and **27 controls** (LoCoMo 10, BEAM 100K 17; the plan asked for 30: 3 short).

| Stratum | n | EV-S - S1 | EV-L - S1 | EV-L - EV-S |
|---|---|---|---|---|
| **targets** | 65 | **-1.5 [-10.5, +7.8]** (9 up / 14 down) | **-5.3 [-12.9, +2.3]** (9 / 14) | -3.8 [-13.0, +4.1] |
| LoCoMo | 26 | -7.7 [-23.8, +6.3] | -7.7 [-22.2, +7.7] | |
| LongMemEval-S | 10 | +20.0 [-20, +60] | 0.0 [-30, +30] | |
| BEAM 100K | 29 | -3.4 [-9.8, +1.2] | -5.1 [-10.7, -0.7] | |
| temporal / temporal_reasoning / event_ordering (BEAM) | 26 / 12 / 17 | -7.7 / -4.2 / -2.9 | -7.7 / -8.3 / -2.8 | |
| **controls** | 27 | +8.8 [-3.2, +21.4] | +11.9 [+1.5, +22.1] | +3.1 [-8.3, +13.2] |

Means on the questions run: targets S1 40.9, EV-S 39.4, EV-L 35.6; controls S1 54.8, EV-S 63.6, EV-L 66.7.

**Labels (rule as written): EV-S NO EFFECT, EV-L NO EFFECT.** Plainly: **the dated-events block does not help temporal and ordering questions**: EV-S -1.5 [-10.5, +7.8] misses the +10 bar and the interval excludes a gain above +8; EV-L is slightly negative (-5.3 [-12.9, +2.3]; BEAM 100K -5.1 [-10.7, -0.7]). More targets lose than gain (14 vs 9). Controls go up (EV-L +11.9 [+1.5, +22.1]), which is noise or an incidental effect of an extra block, not something the design predicted; with 27 controls it is not a result. EV-L - EV-S -3.8 [-13.0, +4.1]: the strong extractor does not matter. LongMemEval +20 [-20, +60] rests on 10 questions.

**Limits.** Local reader and judge; 12,000-token reader budget so the block costs tail items; controls short of 30; no oracle timeline here. **Recommendation.** Drop the event-block as built. EV1's extraction is good, but at 65 targets it does not move answers.

## 3. Review corrections (independent review, 2026-11-11; sections 1 and 2 left as written)

An independent script (outside `scripts/`, own bootstrap checked against `tam.night3.common.boot_ci`) recomputed every table number from the raw rows. **All estimates, intervals, n, flips, means and compute totals reproduce; both labels (EV-S NO EFFECT, EV-L NO EFFECT) follow `tam/night4/stats.py::label` with bar 10** (no harm clause fires: target upper bounds +7.76 and +2.26 are above 0 and controls are positive; no WIN or DIRECTIONAL: target points are below +10 and lower bounds below 0). Corrections and additions:

1. **Stalls file.** `var/night5/stalls.jsonl` does not exist (section 2 says "empty"). The logger only creates it on a slow or failed call, so the conclusion stands: no stall. Longest single call in the rows: 46 s; `stall_s` is 0.
2. **Users.** EV1 extracted events for 31 users, but the 99 sampled questions come from 29 of them (one LoCoMo and one LongMemEval user have no sampled question). The bootstrap clusters are 29 users for targets and 16 for controls.
3. **Cache reuse.** 3 S1 reader calls were served from the NIGHT5 cache (6 EV2 questions are also in the VG2 sample, with the same S1 prompt and budget). Same prompt, same answer, so no effect on scores; the work counter (12,202 s) leaves these calls out.
4. **Judge-parse row.** One BEAM 100K target has a judge-parse error in its EV-L row (scored 0; S1 and EV-S are also 0, so every difference is 0). Not disclosed in section 2; dropping it gives EV-S -1.6 [-10.7, +7.9] and EV-L -5.4 [-13.1, +2.3].
5. **Freeze.** The design block hash matches and all 9 hashed files are unchanged (frozen 07:57:46 UTC; run started 07:57:54, first answer after 08:00). The cap is 12,000 s in `scripts/ev2_run.py` (last written 03:13:43), section 1, prereg.json and the run log. Three files the run depends on are not in the EV2 hash list: `scripts/vg2_capture.py` (same hash as in the VG2 freeze), `scripts/vg2_prereg.py` (same) and `tam/night4/stats.py` (committed, unmodified).
6. **Not in the table.** Controls by dataset: LoCoMo (n 10) EV-S +10.0 [0, +27.3], EV-L +10.0 [0, +27.3]; BEAM 100K (n 17) EV-S +8.0 [-8.1, +25.7], EV-L +12.9 [0, +26.0]. Control flips: EV-S 4 up / 2 down, EV-L 4 / 0.
7. **Checked and correct:** 99 sampled (69 targets 28 / 10 / 31, 30 controls 12 / 18); all 99 prompts differ from S1; prefix 92 = 65 targets (26 / 10 / 29) + 27 controls (10 / 17); compute 12,202 s re-summed from rows; no dataset text in this file or in `runs/ev2/` (ids, categories and numbers only).
