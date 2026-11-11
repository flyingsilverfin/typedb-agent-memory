# VG2: confirmation of version groups on a fresh sample (NIGHT5 experiment 1)

Local stand-in reader (qwen3:30b-a3b-instruct-2507-q4_K_M) and judge (qwen3:14b-q8_0); directional, not AML scores.

<!-- PREREG-START -->
## 1. Pre-registration (frozen before any VG2 answer exists on disk; `runs/vg2/prereg.json` holds the hash and the UTC time)

**Question.** Does VG1's version-group block (VG1: +13.3 [+4.2, +24.4] on 45 update/contradiction questions, 6 flips, 0 losses; controls -1.3 [-10.1, +8.3]) replicate on questions it was not tuned on?

**Sample** (`scripts/vg2_sample.py`, `runs/vg2/sample.json`, ids only, seed 20261111): disjoint from VG1's 130 and DR1's 136 + 5 pilot questions. **Targets (148, all that remain):** BEAM 100K knowledge_update + contradiction_resolution 55, BEAM 1M (the 12 DR1-ingested users) 36, LongMemEval-S knowledge-update (non-abstention) 57. LoCoMo has no category that marks changed statements, so it has no targets (the plan allowed "none"). **Controls (100):** other categories, stratified round-robin over categories within dataset: LoCoMo 20, LongMemEval-S 24, BEAM 100K 28, BEAM 1M 28, abstention questions included as their own stratum. Order: shuffled within role, 3 targets then 2 controls repeating, so every prefix keeps the 3:2 mix.

**S1 lists.** One Search per question (`scripts/vg2_capture.py`) against the NIGHT3 service copy of the current default (TAM_DATES on, answer budget 30,000, top_k 100, TAM_TAIL_PACK off); fresh capture for all 248.

**Arms (code frozen: sha256 in prereg.json).**
* S1 = served list.
* VG = S1 with up to 3 version-group blocks prepended, exactly VG1's winning arm (`tam/vg1/lib.py` unchanged; floor 0.55, tau 0.30, top 30 items, <= 6 members, latest marked) with the line "These statements differ." removed (`tam/vg2/lib.py::vg_items`).
* VG-gated (VGG) = VG, but a block is emitted only if the question matches the cue regex `tam/vg2/lib.py::CUE` (current / now / latest / still / no longer / change / switch / update / used to / previously / instead / new / recent / already / never / ever / contradict / conflict ...) or the block's members differ (VG1's `block_differs`: negation words differ, or number/month sets differ, between members with different dates). The rule was fixed before any answer; no-model counts: blocks on 75.7% of targets and 47% of controls for VGG vs 86.5% and 72% for VG.
* Nothing is removed from the folder; the reader keeps the first items that fit its budget, so blocks cost tail items.

**Reader budgets.** Main run as VG1 (12,000 tokens; LoCoMo 24,000), arms S1, VG, VGG. Second run ("big", arms S1_BIG, VG_BIG): the first 40 targets and first 20 non-LoCoMo controls of the order at the service's shipped answer budget **30,000** (not 32,768: the local reader's context is 32,768 Qwen tokens, about 34,000 o200k tokens would not fit; 30,000 is what the service ships). Oracle-VG (groups from gold evidence): not run (compute).

**Runs.** A question is run only if some arm's reader prompt differs from S1 (otherwise its difference is exactly 0). Sample order, chunks of 2. Chat calls: client timeout 600 s, 3 attempts (2 retries), stalls logged to `var/night5/stalls.jsonl`; a call whose Ollama-side time exceeds 400 s is a stall and is excluded from the compute counter. **Work caps (counter of non-stalled model seconds): main 13,000 s, big 4,000 s**; a cap is checked per chunk and never changed after any answer of the stage is on disk. If a cap is hit the run stops and the analysis uses the finished prefix. Expect roughly 100 of the 248 questions (about 60 targets) in the main run: an effect under about 12 points is not resolvable with that n.

**Analysed set.** Questions in the finished prefix of the order (everything before the first unfinished changed question), unchanged-prompt questions inside the prefix counting as exact 0 (unchanged questions after the stop point are not counted: VG1's review showed they dilute controls).

**Estimates.** Paired VG - S1 and VGG - S1 and VGG - VG (x100), user-clustered 95% percentile bootstrap (10,000 resamples, seed 20261110). Strata: targets, controls; targets by dataset and by category (knowledge update vs contradiction separately); controls by dataset and abstention; flips each way (arm score above / below S1, any size); share of analysed questions with a block (VG, VGG); block tokens (o200k); big-budget subset as its own contrast.

**Bars and labels (controls tested first).** CONFIRMED = VG - S1 on targets >= +8 with the lower bound > 0, **and** the controls' lower bound > -5. Otherwise NOT CONFIRMED (the report says which part failed, and states plainly a controls interval that includes harm). The same rule is applied to VGG; the headline label is VG's.
<!-- PREREG-END -->

## 2. Results (section 1 unchanged; analysis after both caps were hit)

Recompute: `.venv/bin/python scripts/vg2_analyse.py --check`; rows `var/vg2/{main,big}/answers`; metrics `runs/vg2/metrics.json`. Reader/judge compute (non-stalled model seconds): main 13,067 s (cap 13,000, S1 6,767 + VG 6,301 + VGG 0 because its prompt always equals VG's or S1's, so the cache served it), big 4,048 s (cap 4,000). **Stalls: none** (`var/night5/stalls.jsonl` is empty; no call exceeded the 600 s timeout). Neither cap was changed.

**What ran.** Main: the first 182 of 248 questions in order are analysed (146 changed-prompt questions run, 36 unchanged counted as exact 0): **109 targets** (BEAM 100K 40, BEAM 1M 30, LongMemEval 39) and **73 controls**. Big (30,000 budget): 31 questions (20 targets, 11 controls).

| Stratum (VG - S1, points) | n | VG - S1 | flips up / down | VGG - S1 |
|---|---|---|---|---|
| **targets** | 109 | **+6.65 [+0.61, +12.62]** | 14 / 5 | +6.65 [+1.24, +12.27] |
| BEAM 100K | 40 | +7.5 [-2.3, +17.6] | 5 / 1 | +5.0 [-3.7, +14.7] |
| BEAM 1M | 30 | +7.5 [+1.9, +12.9] | 5 / 2 | +7.5 [+1.9, +12.9] |
| LongMemEval-S knowledge-update | 39 | +5.1 [-7.7, +17.9] | 4 / 2 | +7.7 [-2.6, +17.9] |
| BEAM knowledge_update | 31 | +13.7 [0.0, +27.2] | 6 / 1 | +10.5 [-3.0, +23.4] |
| BEAM contradiction_resolution | 39 | +2.6 [-1.4, +7.9] | 4 / 2 | +2.6 [-1.4, +7.9] |
| **controls** | 73 | **+0.9 [-5.2, +6.9]** | 10 / 7 | -0.6 [-6.1, +4.8] |
| controls BEAM 100K / BEAM 1M | 22 / 23 | +5.1 [0, +16.3] / -2.2 [-15.5, +10.6] | | |
| controls LongMemEval-S | 19 | -5.3 [-15.8, 0.0] | 0 / 1 | -5.3 [-15.8, 0.0] |
| controls LoCoMo | 9 | +11.1 [0, +30] | 1 / 0 | 0.0 |
| controls abstention | 8 | +12.5 [0, +37.5] | 1 / 0 | +12.5 |

Means on the changed-prompt questions only (targets): S1 47.8, VG 55.7, VGG 55.7; controls: S1 40.5, VG 41.7, VGG 39.7.

**Label: VG NOT CONFIRMED** (and VGG NOT CONFIRMED). Plainly: **the effect on update/contradiction questions is real but small, about +7 points [+0.6, +12.6], not the +13 of VG1**; it misses the +8 bar by point estimate, and the lower bound (+0.6) is barely above 0. The control check fails narrowly: lower bound -5.2 against the -5 line, point +0.9 (no harm in expectation, harm not excluded; LongMemEval controls -5.3 [-15.8, 0.0]). Flips: 14 up, 5 down on targets (VG1: 6 up, 0 down), 10 up, 7 down on controls. Knowledge-update (BEAM) is where the gain concentrates (+13.7 [0.0, +27.2], n 31); contradiction_resolution gains little (+2.6 [-1.4, +7.9], n 39). LongMemEval knowledge-update, VG1's best stratum (+30 on 10), is +5.1 [-7.7, +17.9] on 39: VG1's headline was mostly a small-sample overestimate.

**Blocks.** Share of analysed questions with a block: VG 84.4% of targets, 74% of controls; VG-gated 73.4% and 53.4%. Block size when present: about 200 o200k tokens (VG 203 targets / 192 controls). VG-gated vs VG: targets 0.0 [-2.6, +2.8], controls -1.5 [-4.6, 0.0]; the gate removes blocks from 21% of controls but does not remove the harm-sized noise, and it keeps 87% of the target gain.

**30,000 budget (what ships).** 31 questions only (cap): targets +6.3 [0.0, +17.1] n 20 (2 up, 0 down), controls +9.1 [0, +23.1] n 11. Too small to resolve; consistent in sign with the main run, so the block does not seem to depend on tail-item displacement at 12,000 tokens.

**Offline cost (not shipped).** Group building takes about 1 ms; the dominating cost is embedding the top-30 items' user sentences with qwen3-embedding:0.6b, about 1.1 s per Search (mean 80 sentences for targets, 116 for controls) on the Mac, on top of the 0.22 s mean Search. A service would reuse the stored message embeddings, not recompute.

**Not done.** Oracle-VG (compute); LoCoMo targets (no category marks changed statements); no integration plan, since the result is NOT CONFIRMED. Unfinished questions (66 of 248, later in a randomised order) are excluded.

**Disclosure.** The 30,000 reader budget replaced the requested 32,768 (local context). `scripts/vg2_analyse.py` and `scripts/vg2_items.py` outputs were produced after the freeze; the frozen design text and the arm code did not change after the freeze (`runs/vg2/prereg.json`, 03:10:09 UTC; the freeze was re-run once at 03:10:09 after editing the cap constants, before any answer existed).

**Recommendation.** Do not ship on this evidence. If anything, the gated version for knowledge-update-type queries; expected gain about +5 to +7 points on such questions and nothing elsewhere.

## 3. Review corrections (independent review, 2026-11-11; sections 1 and 2 left as written)

An independent script (outside `scripts/`, own bootstrap checked against `tam.night3.common.boot_ci`) recomputed every table number from the raw rows. **All estimates, intervals, n, flips, means, block shares and compute totals reproduce; both labels (VG NOT CONFIRMED, VGG NOT CONFIRMED) follow the pre-registered rule.** VG fails two parts: target point +6.65 < +8, and controls lower bound -5.20 <= -5 (target lower bound +0.61 > 0 passes). VGG fails the same two (+6.65; controls lower bound -6.14). Corrections and additions:

1. **Stalls file.** `var/night5/stalls.jsonl` does not exist (section 2 says "is empty"). The logger only creates it on a slow or failed call, so the conclusion stands: no stall. From the rows: longest single call 47 s (main) and 116 s (big); `stall_s` is 0 in both compute files.
2. **"Keeps 87% of the target gain" is wrong.** VG-gated's target gain equals VG's (+6.65 vs +6.65, VGG - VG 0.0 [-2.6, +2.8]), i.e. 100% of the point estimate. 87% is the share of target *blocks* the gate keeps (73.4 / 84.4).
3. **Flip comparison with VG1 is not like for like.** "14 up, 5 down" counts score changes of any size; VG1's "6 up, 0 down" are full 0-to-1 changes (VG1 by the any-size count: 7 up, 1 down on its 40 finished changed targets). Full 0/1 changes on VG2 targets: 9 up, 3 down.
4. **Analysis script and the freeze.** `scripts/vg2_analyse.py` is not in the hash list of `runs/vg2/prereg.json` and was last modified at 07:57:41 UTC, after all VG2 answers existed (the disclosure mentions only its outputs). The label rule it applies is the one in the frozen text, and the independent recomputation gives the same numbers, so nothing changes. The design block hash matches, and all 11 hashed files are unchanged since the freeze (03:10:09; first answer after 03:10:53). Caps agree everywhere (script constants, section 1, prereg.json, handoff note, run logs: main 13,000 s, big 4,000 s); `scripts/vg2_run.py` was last written at 03:10:03, before the freeze and any answer. The statement that the cap constants were edited before the re-freeze cannot be checked from disk (no earlier copy).
5. **Judge-parse row.** One control question has a judge-parse error in the VG and VGG rows (scored 0; S1 also 0, so its difference is 0). Not disclosed in section 2; dropping it leaves controls at +0.9 [-5.3, +6.9].
6. **Flips missing from the table.** VGG - S1: targets 13 up / 4 down, controls 8 / 6. VG - S1 controls BEAM 100K 3 / 1, BEAM 1M 6 / 5. Controls without abstention (n 65): VG -0.6 [-6.6, +5.5], VGG -2.2 [-7.7, +3.0].
7. **Order wording.** The realised order repeats target, control, target, target, control (3:2 in every block of five), not literally "3 targets then 2 controls".
8. **Checked and correct:** 248 sampled (148 targets 55 / 36 / 57, 100 controls 20 / 24 / 28 / 28), no overlap with VG1's sample; prefix 182 (146 run + 36 unchanged), 109 targets (40 / 30 / 39), 73 controls; big 31 (20 + 11; 24 run); compute 13,067 s and 4,048 s re-summed from rows; VGG prompt equals VG's on 119 and S1's on 27 of the 146 run questions; every question with a block has a changed prompt; no dataset text in this file or in `runs/vg2/` (ids, categories and numbers only).
