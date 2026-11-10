# PR1: pruning (send less, but cleaner) - NIGHT3 experiment 1

**Status.** Pre-registered before any PR1 answer or selection output was read (hash and time in `runs/pr1/prereg.json`). Local stand-in models only: directional, not AML scores.

<!-- PREREG-START -->
## 1. Pre-registration (frozen)

**Question.** UB1 showed that handing the reader only the gold evidence raised BEAM by 26 to 34 points although today's folder already holds about 93% of that evidence. Does sending a shorter or cleaner folder (same retrieval, only what is sent changes) recover part of that?

**Questions.** The 136 DR1 questions (LoCoMo 43, LongMemEval-S 31, BEAM 100K 30, BEAM 1M 32; 14 abstention). Baseline R0 = DR1's S0 answers (same list, same reader/judge, reused, not re-run). Reader `qwen3:30b-a3b-instruct-2507-q4_K_M`, judge `qwen3:14b-q8_0`, Tier 1 prompts, budgets 24,000 (LoCoMo) and 30,000 (others), temperature 0, thinking off.

**Arms (6, fixed).**
* K5, K10, K20: the first k items of S0's ranked list (no model).
* T8192: S0's list, reader budget 8,192 (prefix cut by tokens; no model).
* SEL: the local model sees the top 30 items (each clipped to 500 characters, numbered) and the question, returns JSON `{"ids": [...]}` of relevant items; it is told not to answer. Only the selected items go to the reader, in rank order, unclipped; if none is selected (or the reply does not parse) the top 5.
* SELT: SEL's selected items rendered as a timeline: sorted by their time prefix (ties by rank), each shown as `day N . Weekday DD Mon YYYY HH:MM` plus the item text without its bracketed time prefix, relative phrases followed by the DG1 grammar's resolved date (as UB1's R3); day 1 is the earliest selected item.
Run order SEL, SELT, K10, K5, K20, T8192; a cap of **10,800 s** total Mac compute (selection calls included) is checked before every chunk of 8 questions; an arm the cap stops is reported as partial (paired contrasts on the questions it finished) or not run.

**Measures.** Score x100 per question (judge). Evidence kept = Tier 1's `evidence_in_context` (share of gold evidence messages inside the items the reader saw), folder tokens = o200k tokens of the items sent, abstention questions (14) reported separately and excluded from "evidence". Paired arm-minus-S0 differences with 95% percentile intervals from a user-clustered bootstrap (10,000 resamples, seed 20261110). Strata: overall, each dataset, BEAM (100K + 1M pooled, primary), LoCoMo + LongMemEval pooled, abstention.

**Bar.** A candidate is the best model-free arm (K5, K10, K20, T8192; chosen by its BEAM point estimate, which favours it, so this is disclosed) or SEL (SELT is exploratory, also reported). WIN: BEAM difference >= +8 with the interval's lower bound > 0 and LoCoMo + LongMemEval pooled difference >= -3. DIRECTIONAL: BEAM point >= +8 but the interval includes 0, or the BEAM bar is met but LoCoMo + LongMemEval is below -3. HARM: BEAM interval entirely below 0, or LoCoMo + LongMemEval interval entirely below -3. NO EFFECT otherwise. Recommendation: WIN means worth a design for a served prune; DIRECTIONAL means hold; otherwise no.

**Limits.** n = 58 BEAM questions from 12+30 users, so the bar can only detect large effects; the selector is a local stand-in for the gpt-4o-mini pass AML allows inside Search; selection sees S0's top 30 which at 24,000+ budget are a subset of what the reader sees today.
<!-- PREREG-END -->

## 2. Results (analysis run once after the job ended; section 1 unchanged, `scripts/pr1_prereg.py`-style check: text and code hashes match)

Numbers are judged accuracy x100, local stand-in models, **directional, not AML scores**. Recompute everything with `.venv/bin/python scripts/pr1_analyse.py --check` (rows: `var/pr1/answers/`, `var/pr1/selection.jsonl`, DR1's S0 rows); metrics in `runs/pr1/metrics.json`.

### 2.1 What ran
136 questions (BEAM 62 incl. 8 abstention, LoCoMo + LongMemEval 74 incl. 6 abstention; 69 users). Arms finished on all 136: SEL, SELT, K10, K5. **K20 finished only 32 questions** and **T8192 did not run**: the 10,800 s cap was reached (11,040 s used, overshoot by one chunk = 3.07 h; selection 690 s, SEL 1,350, SELT 1,540, K10 3,680, K5 2,420, K20 ~1,400). No reader or judge error. Because K20 and T8192 are incomplete the "best model-free arm" is chosen among K5 and K10 (K10).

### 2.2 Results (arm minus S0, user-clustered 95% interval)
| Arm | BEAM (n 62) | LoCoMo+LME (n 74) | Abstention (n 14) | Overall | Folder tokens | Evidence kept (BEAM / LoCoMo+LME) |
|---|---|---|---|---|---|---|
| S0 | 38.0 | 51.4 | 35.7 | 45.3 | 19,700 | 0.85 / 1.00 |
| K5 | -2.0 [-7.9, +3.9] | -2.7 [-10.3, +5.9] | +7.1 [0, +21] | -2.4 | 5,300 | 0.47 / 0.84 |
| K10 | +1.0 [-5.8, +8.3] | +1.4 [-6.4, +9.2] | +7.1 [0, +21] | +1.2 | 8,400 | 0.55 / 0.90 |
| K20 (32 q only) | +4.3 [-2.4, +13.6] (n 16) | 0.0 [-18.8, +18.8] (n 16) | n 3 | +2.2 | 11,100 | 0.56 / 0.93 |
| SEL | -9.6 [-21.8, +3.1] | -4.1 [-14.5, +5.9] | +35.7 [+14.3, +64.3] | -6.6 | 2,100 | 0.15 / 0.63 |
| SELT | -8.6 [-22.5, +5.3] | +4.1 [-7.9, +15.1] | +14.3 [-21.4, +50] | -1.7 | 2,100 | 0.15 / 0.63 |

Selection diagnostics: the model selected 3.7 items on average (11 questions none, so the top-5 fallback); the top 30 held 0.83 of the gold evidence but the selected items only 0.42, so the selector throws away evidence the reader needs. Selection compute 690 s for 136 questions.

### 2.3 Verdict
Best model-free arm (K10): BEAM +1.0 [-5.8, +8.3], LoCoMo+LME +1.4: **NO EFFECT** against the +8 bar. SEL: BEAM -9.6 [-21.8, +3.1]: labelled NO EFFECT by the pre-registered rule (the interval includes 0) but the point estimate is harmful and the mechanism is visible (evidence kept falls from 0.85 to 0.15 on BEAM). SELT (exploratory): NO EFFECT; the timeline rendering gave +5.4 over SEL on LoCoMo+LME but nothing on BEAM. No arm reaches +8 on BEAM and none is WIN or DIRECTIONAL.
The abstention cell is the one clear signal: SEL +35.7 [+14.3, +64.3] on 14 questions (the reader says "I don't know" when it sees almost nothing), with the cost on answerable questions (BEAM answerable 39.9 to 21.5). It confirms that the abstention result of a prune is a side effect of withholding, not of better evidence.

### 2.4 Recommendation
Do not ship a served prune. Cutting to the top 10 is harmless but not helpful (and costs 57% fewer tokens, which matters for paid-reader cost only). The UB1 gap on BEAM is not reachable by cutting the rank list or by a one-pass 30-item relevance filter with this local model; the gold evidence sits among noise that this selector cannot tell from signal (recall 0.42). A stronger selector (gpt-4o-mini allowed in Search) or a recall-oriented prompt (select generously, drop only obvious noise) remains untested; the 0.83 evidence-in-top-30 bounds what any selector over the top 30 can achieve.

### 2.5 Caveats
Local stand-in selector and reader; n = 62 BEAM questions from 28 users, so only a large effect could be detected (interval half-widths about 7 to 13); K20 is a 32-question partial and T8192 is missing (cap); "best model-free arm" is chosen by BEAM point estimate (favouring it) and still shows nothing; selection reads the top 30 clipped to 500 characters, so evidence deeper in an item was invisible to it; the reader budget for S0 is 24,000/30,000 so K arms also shorten the prompt, confounding length with content.

### Review corrections (Fable)
Independent recompute from the row files (`var/pr1/answers/*.jsonl`, `var/pr1/selection.jsonl`, DR1 S0 rows) on 2026-11-10. Every number in the section 2.2 table, the selection diagnostics, the labels and `runs/pr1/metrics.json` reproduce exactly (own bootstrap implementation, also with a different seed: intervals move by < 0.5 points). Pre-registration text matches `runs/pr1/prereg_doc.md`; freeze 04:35:38Z precedes the first model call (04:35:59Z) and the first selection/answer row. Corrections and clarifications:
1. **Per-arm compute in 2.1 was misreported.** `runs/pr1/compute.json` (and the rows' reader + judge seconds) give: selection 690 s, SEL 1,853, SELT 1,521, K10 3,712, K5 2,140, K20 1,125 (not SEL 1,350 / SELT 1,540 / K10 3,680 / K5 2,420 / K20 ~1,400). The total 11,040 s = 3.07 h and the one-chunk overshoot of the 10,800 s cap (chunk started at 10,772 s) are correct.
2. **2.3: SELT over SEL on LoCoMo+LME is +8.1, not +5.4** (55.4 vs 47.3; contrasts +4.05 vs -4.05).
3. **Best model-free arm.** The frozen rule picks among K5, K10, K20, T8192 by BEAM point estimate; the analysis restricted the choice to arms that finished all 136 questions (disclosed in 2.1). Under the literal rule the partial K20 (BEAM +4.3 [-2.4, +13.6], n 16) would have been chosen; it is also NO EFFECT, so the verdict does not depend on this. The label code's DIRECTIONAL clause `b.mean >= 8 or (b.mean >= 8 and l.mean < -3)` is redundant but equivalent to the frozen text; no label changes.
4. The frozen Limits paragraph says "n = 58 BEAM questions from 12+30 users"; the actual DR1 sample has 62 BEAM questions from 28 users (100K 16, 1M 12), as section 2 states. Pre-registration wording error, not a results error.
5. For 11 questions the selector chose nothing, so SEL's fallback (top 5) equals K5's prompt exactly; those 11 K5 reader calls were served from cache (0 s compute), which is why K5 is cheaper than SEL per question.
6. No dataset text (gold, answers, questions, judge output from the rows) occurs in `docs/PR1.md` or `runs/pr1/`.
