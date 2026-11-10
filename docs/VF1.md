# VF1: verification note for "I don't know" (NIGHT3 experiment 4)

**Status.** Pre-registered before any VF1 classifier output or answer was read (`runs/vf1/prereg.json`). Local stand-in models: directional, not AML scores.

<!-- PREREG-START -->
## 1. Pre-registration (frozen)

**Question.** Abstention questions ask about something the user never said. If a classifier reads the S0 folder and finds the asked-for thing not covered, does a one-line note "No stored memory mentions <thing>." make the reader abstain correctly, without making it refuse answerable questions?

**Population** (metadata only, seed 20261110, `scripts/vf1_sample.py`, `runs/vf1/sample.json`; chosen before looking at any score of these questions beyond those already read in PR1/DT3). Abstention: every abstention question that has an S0 row: DR1's 14 plus DT3's 12 that finished = 26 (LongMemEval-S 10, BEAM 100K 8, BEAM 1M 8; LoCoMo-Refined has no abstention questions). Controls: 40 answerable questions with S0 rows (DR1 or DT3), matched to abstention questions by dataset then category (relaxed to dataset for BEAM, whose abstention is its own category). Baseline = the existing S0 answers (DR1 or DT3).

**Classifier.** The local reader model, with the first 8,192 o200k tokens of the question's S0 folder (rank-order prefix, whole items; cut from the full folder to fit the hour) and the question, replies exactly `covered` or `not covered` (told not to answer). For "not covered" a second call sees the question only and writes the noun phrase of the thing asked about (told not to answer); the note is `No stored memory mentions <phrase>.`.

**Stop rule before any reader call.** Precision of "not covered" = (flagged abstention questions) / (all flagged questions, abstention + controls); recall = flagged abstention / 26. If precision < 0.8 or nothing is flagged, the experiment stops there and reports the classifier only (this is the pre-registered reading of "precision for not covered on controls below 0.8").

**Arm VF.** For flagged questions only: the note is prepended as the first item of S0's list (nothing else changes), same reader, judge, budgets as S0. Unflagged questions keep S0's answer (the prompt is identical). Abstention questions run before controls in alternation; cap on total VF1 compute **3,000 s** (classifier included).

**Measures.** Paired VF - S0 differences x100, user-clustered 95% interval (10,000 resamples, seed 20261110) on abstention and on controls; counts of correct abstentions gained and false refusals caused (S0 correct, VF wrong) on controls; classifier precision, recall and per-dataset flag rates.

**Bar.** WIN: abstention >= +15 with lower bound > 0 and controls >= -3 (point). DIRECTIONAL: abstention point >= +15 with the interval including 0, or the abstention bar met with controls < -3 but not credibly. HARM: controls' interval entirely below -3. NO EFFECT otherwise. HARM is tested first.
<!-- PREREG-END -->

## 2. Results (classifier only; section 1 unchanged, hashes match)

Local stand-ins, **directional**. Recompute: `.venv/bin/python scripts/vf1_analyse.py --check`; `runs/vf1/classifier.json`, `runs/vf1/metrics.json`; rows `var/vf1/classify.jsonl`.

### 2.1 What ran
66 questions (26 abstention: LongMemEval-S 10, BEAM 100K 8, BEAM 1M 8; 40 controls: 16/12/12). The classifier (first 8,192 tokens of the S0 folder) took 847 s of Mac compute (0.24 h) and every reply parsed. It flagged "not covered" on 11 questions: 8 abstention and 3 controls.

| | value |
|---|---|
| Precision of "not covered" (abstention flagged / all flagged) | 8/11 = **0.727** (bar to continue: 0.8) |
| Recall (abstention flagged / 26) | 8/26 = 0.308 |
| LongMemEval-S: abstention flagged / controls flagged | 7 of 10 / 1 of 16 |
| BEAM 100K: abstention / controls flagged | 0 of 8 / 2 of 12 |
| BEAM 1M: abstention / controls flagged | 1 of 8 / 0 of 12 |

### 2.2 Verdict
**Stopped by the pre-registered rule** (precision 0.727 < 0.8): no reader call was made, so there are no answer scores, no abstention gain and no false-refusal counts. Label: not testable (STOPPED); treated as NO EFFECT for the decision.

### 2.3 Recommendation
Do not build the note with this classifier. Exploratory only (looked at after the stop, not pre-registered): on LongMemEval-S alone precision was 7/8 = 0.875 and recall 0.70, which suggests a note could work where the folder is a clean set of sessions; on BEAM the classifier fails (it flags answerable questions and misses 7 of 8 abstention questions, since BEAM's abstention questions mention plausible topics the folder does cover loosely). A LongMemEval-only follow-up (about 30 abstention + 60 controls, full reader run) is the cheapest next test; a 117k-token folder read by the paid classifier may also behave differently.

### 2.4 Caveats
n = 26 + 40; the classifier saw only the first 8,192 tokens of a 20,000+ token folder (evidence deeper in the folder was invisible, which can only add false "not covered" flags); local stand-in model; LoCoMo-Refined has no abstention questions; the stop rule interprets "precision on controls" as precision over abstention + controls pooled.
