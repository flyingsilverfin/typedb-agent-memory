# QD1: question decomposition (NIGHT3 experiment 3)

**Status.** Pre-registered before any QD1 answer or sub-query was read (`runs/qd1/prereg.json`). Local stand-in models: directional, not AML scores.

<!-- PREREG-START -->
## 1. Pre-registration (frozen)

**Question.** For questions that need several facts (date sums G4_TCALC, multi-item synthesis G7_AGG, partial evidence G2_PARTIAL), does retrieving per sub-question and merging help the reader?

**Questions.** From DR1's 136: all 27 questions of G4 (13), G7 (8), G2 (6), all answered wrongly by S0 (targeted), plus 27 no-harm controls S0 answered correctly, one per targeted question matched on (dataset, category), relaxed to dataset when none is left (seed 20261110, `scripts/qd1_sample.py`, `runs/qd1/sample.json`; 12 of 27 match category exactly). Baseline = DR1's S0 answers (reused).

**Arm QD.** The local reader model rewrites the question into at most 3 short search queries (JSON, told not to answer; unparseable or empty output falls back to the original question as the only sub-query). Each sub-query goes to today's service (flags off, `TAM_ANSWER_BUDGET` = the reader budget, `top_k` 100, same user) on a copy of DR1's database. The lists are merged round robin by rank (sub-query 1 rank 1, sub-query 2 rank 1, ..., rank 2, ...), duplicates (same item id or same text) removed, at most 100 items, and the reader keeps the token prefix within the same budget as S0 (24,000 LoCoMo, 30,000 others). The original question text is not retrieved as such and is what the reader answers. Reader, judge, prompts as DR1.

**Run order and cap.** Targeted and control questions alternate; the arm stops before a chunk of 8 when total compute (decomposition included) reaches **4,500 s** (trimmed from 5,400 s to fit the night); unfinished questions are not analysed.

**Measures.** Score x100, evidence kept (Tier 1 `evidence_in_context`), paired QD - S0 with user-clustered 95% interval (10,000 resamples, seed 20261110): targeted, controls, targeted by group, and by dataset.

**Bar.** WIN: targeted >= +10 with lower bound > 0 and controls >= -3 (point estimate). DIRECTIONAL: targeted point >= +10, interval includes 0, or the targeted bar is met but controls < -3. HARM: controls' interval entirely below -3, or targeted interval entirely below 0. NO EFFECT otherwise.

**Known bias, stated in advance.** The targeted questions were chosen because S0 got them wrong, so any change of the prompt can raise their score by regression to the mean; no null-perturbation control is run, so a gain below about +10 should be read as unproven even if the interval excludes 0, and the matched controls (chosen as correct) can only lose.
<!-- PREREG-END -->

## 2. Results (analysis run after the job ended; section 1 unchanged, hashes match)

Judged accuracy x100, local stand-ins, **directional, not AML scores**. Recompute: `.venv/bin/python scripts/qd1_analyse.py --check`; metrics `runs/qd1/metrics.json`.

### 2.1 What ran
Decomposition: 54 questions, 48 s, 2.85 sub-queries on average, no fallback to the original question. Sub-queries retrieved through the live service (flags off, DR1's database copy), merged to 100 items. The cap (4,500 s, checked before each chunk of 8) stopped the run after **48 of 54 questions** (24 targeted + 24 controls, alternating): compute **5,017 s (answers) + 48 s = 5,065 s = 1.41 h**. No errors.

### 2.2 Results (QD minus S0)
| Stratum | n | S0 | QD | Difference [95% CI] | Evidence kept S0 -> QD |
|---|---|---|---|---|---|
| Targeted (G4, G7, G2) | 24 | 7.8 | 19.4 | **+11.6 [-0.8, +27.1]** | 0.90 -> 0.81 |
| G4 date sums | 11 | 0.0 | 18.2 | +18.2 [0.0, +45.5] | 1.00 -> 1.00 |
| G7 synthesis | 7 | 5.4 | 22.5 | +17.1 [0.0, +50.0] | 1.00 -> 0.87 |
| G2 partial evidence | 6 | 24.9 | 18.1 | -6.8 [-18.5, +3.2] | 0.62 -> 0.40 |
| LongMemEval-S (targeted) | 5 | 0.0 | 60.0 | +60.0 [+20, +100] | |
| BEAM 100K / 1M (targeted) | 11 / 5 | 15.2 / 4.0 | 12.4 / 5.9 | -2.8 / +1.9 | 0.87 -> 0.70 / 0.83 -> 0.77 |
| **Controls (S0 correct)** | 24 | 100.0 | 81.3 | **-18.8 [-34.0, -4.4]** | 1.00 -> 1.00 |

### 2.3 Verdict
**HARM** under the pre-registered rule (controls' whole interval is below -3), although the targeted point estimate (+11.6) clears +10 with an interval that includes 0. Disclosure: the analysis script first printed DIRECTIONAL because it tested the targeted bar before the harm clause; the pre-registration lists both conditions without a precedence, and the credible-harm-first order is the one DR1 used, so the script was changed to test harm first and the label is HARM. The numbers did not change.

### 2.4 Recommendation
Do not ship decomposition as the default retrieval. It helps date-sum and some synthesis questions on LongMemEval-S (0 to 60 on 5 questions), and costs 19 points on questions the plain pipeline already gets right, where the sub-query lists drop evidence the original query finds (G2: 0.62 -> 0.40). If revisited: keep the original query's list as one more list in the interleave, and apply it only to question types where S0 lacks a count or sum (a gate, not a default). Controls are chosen as S0-correct and can only fall, targeted are chosen as S0-wrong and can only rise, so both numbers carry regression to the mean; their sum (net about -3.6 per question over 48) is the fairer read.

### 2.5 Caveats
48 of 54 questions; local decomposer and reader; no null-perturbation control; the sub-query lists are fitted by the reader's token prefix (merging can push the original-question hits down); BEAM questions dominate the targeted set (16 of 24) and show no gain.
