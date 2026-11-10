# DT3: can the resolved-dates flag go on by default? (NIGHT3 experiment 2)

**Status.** Pre-registered before any DT3 answer was read (hash and time in `runs/dt3/prereg.json`). Local stand-in models only: directional, not AML scores.

<!-- PREREG-START -->
## 1. Pre-registration (frozen)

**Question.** DR1 found `TAM_DATES` lifted LoCoMo temporal by about +30 but flagged a watch-list dip on LongMemEval and abstention when combined with the tail pack. Is `TAM_DATES` alone safe enough to ship on by default, and does a grammar fallback (DG1) for phrases DT1 does not parse change that?

**Sample.** 148 questions, none in DR1's sample or pilot, fixed seed 20261110 (`scripts/dt3_sample.py`, `runs/dt3/sample.json`): LongMemEval-S 66 (14 abstention, 14 temporal-reasoning, 10 knowledge-update, 12 multi-session, 16 single-session), BEAM 100K abstention 8 and BEAM 1M abstention 8, non-temporal answerable controls LoCoMo 18, BEAM 100K 14, BEAM 1M 14, LoCoMo temporal 12, BEAM temporal 4 + 4. One question per user first, then the rest. The run order interleaves the 13 strata round robin, so any prefix is a balanced mix.

**Arms (same reader, judge, Tier 1 prompts, budgets 24,000 LoCoMo / 30,000 others as DR1; temperature 0).**
* S0: the served service, flags off, `TAM_ANSWER_BUDGET` = the reader budget. Captured over HTTP (own TypeDB copy of DR1's database, development mode, own ports).
* DATES: `TAM_DATES=1` only, same service otherwise (assembler counts the annotated tokens; docs/SH1.md). "Served-equivalent offline rendering" is replaced by the live service, which is what ships.
* DG: DATES' list with the annotations removed and re-rendered by DT1's resolver first and DG1's grammar for relative phrases ("anchor" expressions) whose span DT1 did not resolve, in the same ` [= ...]` format (`tam/dt3/render.py`). The list is not re-fitted to the budget; the reader drops tail items if the longer text exceeds it.
Questions are run in the sample order, three arms per question, so an unchanged prompt reuses the cached answer exactly (zero difference, zero compute). Cap **9,000 s** of Mac compute, checked before every chunk of 4 questions; the analysis uses the questions finished by all three arms.

**Measures.** Paired arm-minus-S0 differences x100, user-clustered bootstrap (10,000, seed 20261110), 95% percentile interval. Primary stratum: every finished question except LoCoMo temporal ("non-LoCoMo-temporal"). Also reported: LoCoMo temporal (not required), abstention, LongMemEval-S, LME temporal, BEAM, LoCoMo non-temporal, answerable non-temporal controls, and the questions whose prompt differs from S0.

**Bar and labels (per arm DATES, DG, against S0).** WIN = primary stratum's lower bound > -3 (no meaningful harm). DIRECTIONAL = lower bound <= -3 but point estimate >= -3 (inconclusive). HARM = point < -3 and upper bound < 0. NO EFFECT = answers identical on every finished question. Recommendation: WIN supports default-on for that arm (DATES vs DG decided by whichever is WIN with the higher point estimate on the LoCoMo-temporal cell, ties DATES); DIRECTIONAL means keep off, collect more; HARM means keep off.

**Limits.** n is cut by the compute cap; most prompts are unchanged by dates so the paired difference is concentrated on few questions; the interval is therefore a statement about this sample's mix, not the AML mix.
<!-- PREREG-END -->

## 2. Results (analysis run once after the job ended; section 1 unchanged, hashes of text and code match)

Judged accuracy x100, local stand-in models, **directional, not AML scores**. Recompute: `.venv/bin/python scripts/dt3_analyse.py --check` (rows `var/dt3/answers/{S0,DATES,DG}.jsonl`; metrics `runs/dt3/metrics.json`).

### 2.1 What ran
Live service (TypeDB copy, development mode, ports 60629/61629/8330), 4 captures (S0 and DATES at 24,000 and 30,000), 0 failures. The cap stopped the run after **48 of 148 questions** (46 users; 12 chunks of 4; 3 arms each): compute **9,449 s = 2.62 h** (cap 9,000 checked before each chunk). The nested order gave: LongMemEval-S 20, BEAM 21, LoCoMo 7 of which **only 3 are LoCoMo temporal**, abstention 12 (LongMemEval and BEAM). So the LoCoMo-temporal cell (reported, not required) has n = 3 and says nothing. DATES changed the list (hence the prompt) in 36 of 48 questions and DG in 45 of 48, so cached answers helped little. No reader/judge errors.

### 2.2 Results (arm minus S0, user-clustered 95% interval)
| Stratum | n | S0 | DATES | DATES - S0 | DG | DG - S0 |
|---|---|---|---|---|---|---|
| **Primary: all but LoCoMo temporal** | 45 | 41.9 | 44.6 | **+2.6 [0.0, +7.7]** | 46.4 | **+4.4 [0.0, +11.4]** |
| LoCoMo temporal | 3 | 0.0 | 66.7 | +66.7 [0, +100] | 66.7 | +66.7 [0, +100] |
| LongMemEval-S | 20 | 45.0 | 45.0 | 0.0 [0, 0] | 50.0 | +5.0 [0, +15] |
| LME temporal | 5 | 20.0 | 20.0 | 0.0 | 20.0 | 0.0 |
| BEAM | 21 | 32.7 | 33.6 | +0.9 [0, +2.8] | 32.7 | 0.0 |
| Abstention | 12 | 8.3 | 8.3 | 0.0 | 16.7 | +8.3 [0, +25] |
| Answerable non-temporal controls | 23 | 71.2 | 76.4 | +5.2 [0, +14.7] | 75.5 | +4.3 [0, +13.0] |
| Questions whose prompt changed | 36 / 45 | | | +8.9 [+0.5, +18.4] | | +8.9 [+2.2, +17.8] |
Answer text differs from S0 in 16 (DATES) and 17 (DG) of 48 questions.

### 2.3 Verdict
Primary bar (lower bound > -3 on the non-LoCoMo-temporal questions): **DATES WIN (lower 0.0), DG WIN (lower 0.0)**. Neither arm shows harm in any stratum; the DR1 watch-list dip on LongMemEval was not reproduced (DATES 0.0 on 20 questions, DG +5.0). Abstention is unchanged under DATES (+0.0) and not hurt under DG. The point estimates are positive everywhere, led by LoCoMo-like conversational questions where relative dates occur.

### 2.4 Recommendation
`TAM_DATES=1` can go on by default on this evidence: no harm detected (lower bound 0.0 against a -3 floor) with a small positive drift. The tie-break rule picks DATES (both arms have the same LoCoMo-temporal cell, 3 questions); the grammar fallback adds a few points on the same sample (DG - DATES = +1.8 overall) but with n = 48 that is not distinguishable, and it adds code and tokens (LongMemEval DG lists carry 6 extra annotations per question), so ship DATES now and consider DG as a follow-up with its own test.

### 2.5 Caveats
n = 48 of the planned 148 (cap), so the interval lower bound mostly reflects how few answers changed (36 of 48 prompts changed but only 16 answers) rather than a tight estimate; the LoCoMo-temporal cell is n = 3; local reader and judge; the 12 abstention questions score 8% for S0 because the stand-in judge is strict, leaving little to lose; the sample is weighted to LongMemEval and controls by design, not to the AML mix. The DG renderer was pre-registered as running DT1 first and DG1's `anchor` expressions otherwise; its re-annotation was done offline on the DATES list, without re-fitting the token budget.

### Review corrections (Fable)
Independent recompute from `var/dt3/answers/{S0,DATES,DG}.jsonl` and `runs/dt3/sample.json` on 2026-11-10. All means, paired differences, intervals, n, changed-prompt counts and labels in section 2.2 and `runs/dt3/metrics.json` reproduce exactly (own bootstrap implementation; a different seed moves bounds by < 0.5 points). Pre-registration text matches `runs/dt3/prereg_doc.md`; freeze 07:46:52Z precedes the first model call (07:47:45Z); the 48 finished questions are the sample's first 48. Corrections and clarifications:
1. **What the WIN lower bound of 0.0 means.** No finished question scored lower under DATES or DG than under S0, in any stratum. Only 4 of 48 scores changed under DATES (3 LoCoMo, 1 BEAM 1M; 2 of them in the primary stratum) and 4 under DG (2 in the primary stratum). With no negative difference the percentile bootstrap cannot produce a value below 0, so "lower bound > -3" was met by construction, not by precision: had a single primary-stratum question dropped from 1.0 to 0.0 the DATES lower bound would be about -6.1 (two such questions: about -9.9), i.e. DIRECTIONAL. The WIN labels are correct under the frozen rule, but they state "0 of 45 questions got worse", not "harm is bounded at 3 points". The user-clustered bootstrap is appropriate but nearly moot here (45 primary questions from 44 users).
2. **2.4: DG - DATES = +1.7 overall, not +1.8** (47.66 - 45.96; contrasts 8.33 - 6.64 = 1.69).
3. **2.3: "point estimates are positive everywhere" should read non-negative.** DATES is exactly 0.0 on LongMemEval-S, LME temporal and abstention; DG is exactly 0.0 on BEAM and LME temporal.
4. **LongMemEval-S under DATES.** The scores are identical to S0 on all 20 questions (so "0.0 [0, 0]" is right), but the prompt changed on all 20 and the answer text differs on 5 of 20; identical scores, not identical answers.
5. **"Answerable non-temporal controls" (n 23)** as computed includes LongMemEval-S non-temporal answerable questions (knowledge-update, multi-session, single-session). The frozen Sample paragraph used the phrase for LoCoMo 18 + BEAM 14 + 14 only; on that narrower set (n 11 finished) DATES is +10.8 [0, +29.0] and DG +9.1 [0, +27.3]. Neither reading shows harm.
6. **DG construction verified** (suspicion that re-annotation hit the wrong items): for all 148 sample lists DG has the same items and message ids as DATES, the same text once ` [= ...]` annotations are stripped, and DT1 re-resolution reproduces the service's annotation count exactly (631 / 26 / 29 / 714 per dataset); DG only adds grammar annotations (421 / 84 / 97 / 76), never fewer. Separately, in 5 of 148 sample lists (1 of the 48 finished: `longmemeval_s:q360`) the DATES capture returned different items from S0, not just annotated text, so the live service's ranking is not fully invariant to the flag; that question's score was unchanged.
7. No dataset text (gold, answers, questions, judge output from the rows) occurs in `docs/DT3.md` or `runs/dt3/` (`sample.json` holds ids and categories only).
