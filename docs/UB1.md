# UB1: upper-bound ladder

Status: finished 2026-11-10. Prereg frozen 2026-11-10T01:00:07Z (`runs/ub1/prereg.json`, sha256 900291c2...), before any new answer was read. Numbers: `runs/ub1/metrics.json`, recomputed by `scripts/ub1_analyse.py --check`.

## 1. Question

Hand the same local reader progressively better folders on the same questions and measure where answers are lost: in
retrieval (R0 to R1), in sentence selection (R1 to R2), in missing date structure (R2 to R3), in missing date arithmetic (R3 to
R4), or in the reader and judge themselves (R5). A second, small part asks whether model-based event extraction from our real
folder helps (X-strong, X-local).

<!-- PREREG-START -->
## 2. Pre-registration (frozen before any new answer was read)

**Questions.** The 136 questions analysed in DR1 (LoCoMo-Refined 43, LongMemEval-S 31, BEAM 100K 30, BEAM 1M 32; 69 users;
14 abstention). Same reader (qwen3:30b-a3b-instruct-2507-q4_K_M, thinking off), same judge (qwen3:14b-q8_0), same Tier 1
prompts, same per-dataset token budgets as DR1 (24000 LoCoMo, 30000 others), score x100 (binary CORRECT; BEAM rubric mean,
event ordering by final_score). A judge-parse failure scores 0 and is not retried (as in DR1); counts are reported.

**Rungs** (each rung's folder is a list of items in the order shown; chronological = timestamp, then message order):

* R0: DR1 arm S0 answers, reused unchanged.
* R1: the gold evidence messages only, one item each, rendered as the service renders messages (`[YYYY-MM-DD HH:MM] ` prefix,
  speaker in the text), chronological.
* R2: per evidence message the 2 sentences most similar to the question (cosine of qwen3-embedding:0.6b embeddings computed
  for this job; query side with the model's query instruction), kept in message order, as one dated line
  (`[date] Speaker: sentence sentence`, each sentence cut at 400 characters), chronological. A message with 2 or fewer sentences
  is kept whole.
* R3: R2 lines sorted by date, each rendered `day N · Weekday DD Mon YYYY: Speaker: text`, N counted from the first line (the
  first line is day 1); relative phrases that the DG1 grammar resolves against the message date are followed by ` [= date]` or
  ` [= first..last]` (only phrases whose expression is anchored on the message date).
* R4: R3, every line prefixed `Line k · `, plus a final item with day differences between the message dates of the lines
  (`line 2 → line 5: 4 days`): all pairs up to 6 lines (at most 15), only consecutive pairs above 6 lines. No event
  identification and no answer.
* R5: R1 plus a last item `Memory note: the answer to this question is: <gold>` (ceiling for reader and judge, not a design).
* Abstention questions (no evidence): R1 to R4 give an empty folder (not S0's top item); R5 gives the note
  `Memory note: no memory mentions this.`

**Extraction ceiling** (subset frozen in `runs/ub1/subset.json`, rule in `tam/ub1/extract.py::pick_subset`: non-abstention
duration questions, BEAM event-ordering questions, then BEAM summarization questions in sha256(qa_id) order, 30 at most).
Input per question: S0's top 20 retrieved items (never the gold), the question, and the one prompt in `tam/ub1/extract.py`.
X-strong: one subagent with model "sonnet" fills the JSON. X-local: the reader model under the lock at temperature 0. Events
with a date become R3-style lines (`tam/ub1/extract.py::build_timeline`; dates from the extractor's resolved field, else the
grammar on its date expression); events without a date are dropped and counted. The reader then answers from that timeline
alone. Compared with R0 and R3 on the same questions. gpt-4o-mini is what a real entry would use; the local model is its
stand-in.

**Duration questions** are the non-abstention questions whose text matches `DURATION_RX` in `tam/ub1/common.py` (21 of the
136 before the abstention filter).

**Estimates.** Mean per rung per dataset, per failure group (`deck/failures.csv` group of the DR1 S0 failure; questions S0
answered correctly form the group NONE_S0_OK) and overall. Paired differences R1-R0, R2-R1, R3-R2, R4-R3, R5-R1,
X-strong-R0, X-local-X-strong, each overall and by dataset and group, with user-clustered 95% percentile intervals (users
resampled, 10,000 resamples, seed 20261107, the DR1 bootstrap). Group results with fewer than 5 questions are shown but never
used for a rule. Failure groups were chosen because S0 failed, so R1-R0 inside a group is biased upward by regression to the
mean; it is reported with that warning.

**Decision rules.**

1. If R4 - R3 on duration questions is under 3 points, or its interval includes 0, the rule-safe timeline (R3) is enough
   and the day-difference table is not worth building.
2. If R5 - R1 exceeds 20 points in a group of at least 5 questions, the reader, not retrieval, limits that group.
3. Date-anchored event extraction is worth building if X-strong - R0 >= +8 on the extraction subset with the interval above
   0, and X-local >= X-strong - 5 (point estimates).

**Compute.** About 2 hours of Mac chat-model compute (Ollama load + prompt evaluation + generation of uncached calls, as in
docs/CO1.md Amendment 1), hard cap 3 hours, logged per rung in `runs/ub1/compute.json`; the embedding pass is counted as wall
time. Stop and hand off at 50% weekly usage.
<!-- PREREG-END -->

## 3. Method

Code: `tam/ub1/` (common, extract), `scripts/ub1_build.py` (items; embedding pass 6,450 texts, 50 s), `ub1_run.py` (Tier 1 reader and judge as
DR1, under `flock var/mac_chat.lock`), `ub1_extract.py`, `ub1_analyse.py`, `ub1_prereg.py`. Rows with dataset text are in `var/ub1/`;
`runs/ub1/` holds metrics only (`metrics.json`, `scores.csv`, `compute.json`, `subset.json`, `extract_stats.json`, `build.json`).
The extraction subset has 30 questions (18 duration, 8 event ordering, 4 summarization-or-overlap; 26 users). X-strong ran as a
Sonnet subagent over the same 30 prompts as X-local (193 events, 3 undated; X-local 191 events, 1 undated). Disclosure: the subagent
reported skimming parts of 16 long prompts (grep or user turns only), so X-strong is a slightly weakened strong extractor.
Two small build choices not in the prereg text: R4 lines carry a `Line k · ` prefix so the table can refer to them; the day
numbering starts at 1.

## 4. Results

Scores x100. Groups are the DR1 S0 failure groups; NONE_S0_OK are the 55 questions S0 answered correctly (R0 is 100 there by
construction). Tables are generated from `metrics.json`; the XS and XL columns cover only the 30 extraction-subset questions
(their n is in the Contrast table; compare them with the `extraction_subset` row).

| Stratum | n | R0 | R1 | R2 | R3 | R4 | R5 | XS | XL |
|---|---|---|---|---|---|---|---|---|---|
| overall | 136 | 45.27 | 62.5 | 57.12 | 60.88 | 60.38 | 86.13 | 37.14 | 32.68 |
| dataset:locomo_refined | 43 | 46.51 | 55.81 | 51.16 | 65.12 | 65.12 | 95.35 | 33.33 | 33.33 |
| dataset:longmemeval_s | 31 | 58.06 | 61.29 | 61.29 | 61.29 | 58.06 | 87.1 | 60.0 | 60.0 |
| dataset:beam_100k | 30 | 30.03 | 64.11 | 54.57 | 54.29 | 55.51 | 77.42 | 24.35 | 22.76 |
| dataset:beam_1m | 32 | 45.5 | 71.14 | 63.47 | 60.98 | 60.8 | 80.99 | 42.2 | 30.74 |
| group:G10_RUBRIC | 3 | 11.11 | 61.11 | 44.44 | 36.11 | 36.11 | 100.0 |  |  |
| group:G11_JUDGE | 5 | 35.0 | 70.0 | 70.0 | 70.0 | 70.0 | 50.0 | 50.0 | 0.0 |
| group:G1_MISS | 6 | 35.19 | 87.57 | 66.29 | 54.94 | 54.24 | 100.0 | 24.41 | 21.41 |
| group:G2_PARTIAL | 6 | 24.94 | 71.98 | 45.76 | 46.95 | 39.26 | 96.67 | 12.36 | 20.77 |
| group:G3_TREL | 13 | 0.0 | 15.38 | 7.69 | 46.15 | 46.15 | 92.31 |  |  |
| group:G4_TCALC | 13 | 0.0 | 19.23 | 19.23 | 26.92 | 30.77 | 61.54 | 40.91 | 40.91 |
| group:G5_UPDATE | 5 | 0.0 | 80.0 | 80.0 | 80.0 | 80.0 | 80.0 |  |  |
| group:G6_CONTRA | 6 | 4.17 | 4.17 | 4.17 | 4.17 | 4.17 | 25.0 |  |  |
| group:G7_AGG | 8 | 7.88 | 52.17 | 58.88 | 60.68 | 62.5 | 83.46 | 15.2 | 9.8 |
| group:G8_READER | 7 | 0.0 | 42.86 | 28.57 | 28.57 | 28.57 | 85.71 | 0.0 | 0.0 |
| group:G9_ABS | 9 | 0.0 | 66.67 | 66.67 | 66.67 | 66.67 | 88.89 |  |  |
| group:NONE_S0_OK | 55 | 100.0 | 87.58 | 83.03 | 82.73 | 81.21 | 97.58 | 80.0 | 60.0 |
| duration | 18 | 30.56 | 38.89 | 38.89 | 44.44 | 47.22 | 75.0 | 50.0 | 41.67 |
| abstention | 14 | 35.71 | 64.29 | 64.29 | 64.29 | 64.29 | 85.71 |  |  |
| extraction_subset | 30 | 30.13 | 55.57 | 45.61 | 45.73 | 48.7 | 82.42 | 37.14 | 32.68 |

Compute seconds per rung: {'R1': 1527.3, 'R2': 713.2, 'R3': 802.3, 'R4': 804.6, 'R5': 2608.9, 'X-local-extraction': 1097.8, 'XS': 497.0, 'XL': 486.1} total 8537

| Contrast | Stratum | n | diff | 95% CI |
|---|---|---|---|---|
| R1-R0 | overall | 136 | +17.2 | [+9.7, +24.6] |
| R1-R0 | dataset:locomo_refined | 43 | +9.3 | [-5.3, +20.4] |
| R1-R0 | dataset:longmemeval_s | 31 | +3.2 | [-12.9, +19.4] |
| R1-R0 | dataset:beam_100k | 30 | +34.1 | [+19.2, +48.3] |
| R1-R0 | dataset:beam_1m | 32 | +25.6 | [+15.3, +36.9] |
| R1-R0 | duration | 18 | +8.3 | [+0.0, +21.1] |
| R1-R0 | extraction_subset | 30 | +25.4 | [+14.4, +37.1] |
| R2-R1 | overall | 136 | -5.4 | [-9.1, -2.2] |
| R2-R1 | dataset:locomo_refined | 43 | -4.7 | [-13.6, +0.0] |
| R2-R1 | dataset:longmemeval_s | 31 | +0.0 | [+0.0, +0.0] |
| R2-R1 | dataset:beam_100k | 30 | -9.5 | [-16.8, -2.7] |
| R2-R1 | dataset:beam_1m | 32 | -7.7 | [-12.7, -2.1] |
| R2-R1 | duration | 18 | +0.0 | [+0.0, +0.0] |
| R2-R1 | extraction_subset | 30 | -10.0 | [-17.9, -2.9] |
| R3-R2 | overall | 136 | +3.8 | [-0.6, +8.3] |
| R3-R2 | dataset:locomo_refined | 43 | +13.9 | [+4.5, +25.0] |
| R3-R2 | dataset:longmemeval_s | 31 | +0.0 | [-9.7, +9.7] |
| R3-R2 | dataset:beam_100k | 30 | -0.3 | [-4.0, +4.0] |
| R3-R2 | dataset:beam_1m | 32 | -2.5 | [-4.6, -0.4] |
| R3-R2 | duration | 18 | +5.6 | [+0.0, +17.6] |
| R3-R2 | extraction_subset | 30 | +0.1 | [-5.5, +8.6] |
| R4-R3 | overall | 136 | -0.5 | [-3.3, +2.1] |
| R4-R3 | dataset:locomo_refined | 43 | +0.0 | [+0.0, +0.0] |
| R4-R3 | dataset:longmemeval_s | 31 | -3.2 | [-9.7, +0.0] |
| R4-R3 | dataset:beam_100k | 30 | +1.2 | [-8.4, +10.6] |
| R4-R3 | dataset:beam_1m | 32 | -0.2 | [-2.5, +1.2] |
| R4-R3 | duration | 18 | +2.8 | [+0.0, +8.8] |
| R4-R3 | extraction_subset | 30 | +3.0 | [-4.3, +11.7] |
| R5-R1 | overall | 136 | +23.6 | [+16.6, +30.7] |
| R5-R1 | dataset:locomo_refined | 43 | +39.5 | [+29.4, +51.2] |
| R5-R1 | dataset:longmemeval_s | 31 | +25.8 | [+9.7, +41.9] |
| R5-R1 | dataset:beam_100k | 30 | +13.3 | [+0.7, +24.9] |
| R5-R1 | dataset:beam_1m | 32 | +9.8 | [+3.5, +19.8] |
| R5-R1 | duration | 18 | +36.1 | [+16.7, +58.8] |
| R5-R1 | extraction_subset | 30 | +26.9 | [+13.8, +41.3] |
| XS-R0 | overall | 30 | +7.0 | [-6.6, +21.7] |
| XS-R0 | duration | 18 | +19.4 | [-2.8, +41.2] |
| XS-R0 | extraction_subset | 30 | +7.0 | [-6.6, +21.7] |
| XL-XS | overall | 30 | -4.5 | [-17.7, +8.0] |
| XL-XS | duration | 18 | -8.3 | [-27.8, +11.1] |
| XL-XS | extraction_subset | 30 | -4.5 | [-17.7, +8.0] |

| Group | n | R1-R0 | R5-R1 [CI] | reader-limited (>20) |
|---|---|---|---|---|
| group:G11_JUDGE | 5 | +35.0 | -20.0 [-60.0, +0.0] | False |
| group:G1_MISS | 6 | +52.4 | +12.4 [+2.1, +23.3] | False |
| group:G2_PARTIAL | 6 | +47.0 | +24.7 [+5.4, +45.8] | True |
| group:G3_TREL | 13 | +15.4 | +76.9 [+46.1, +100.0] | True |
| group:G4_TCALC | 13 | +19.2 | +42.3 [+19.2, +65.4] | True |
| group:G5_UPDATE | 5 | +80.0 | +0.0 [+0.0, +0.0] | False |
| group:G6_CONTRA | 6 | +0.0 | +20.8 [+0.0, +54.2] | True |
| group:G7_AGG | 8 | +44.3 | +31.3 [+4.8, +68.8] | True |
| group:G8_READER | 7 | +42.9 | +42.9 [+11.1, +83.3] | True |
| group:G9_ABS | 9 | +66.7 | +22.2 [+0.0, +55.6] | True |
| group:NONE_S0_OK | 55 | -12.4 | +10.0 [+2.9, +18.6] | False |


Judge parse failures scored 0 (not retried): R0 1, R1 1, R2 1, R3 1, R4 0, R5 2, XS 1, XL 1. No reader error in any rung.

### Ladder in words

* R0 to R1 (oracle retrieval): +17.2 [+9.7, +24.6]. All of it is on BEAM (+34.1 on 100K, +25.6 on 1M); LoCoMo (+9.3) and
  LongMemEval (+3.2) are not resolved. Retrieval is the big loss for BEAM; on LoCoMo and LongMemEval the S0 folder already holds
  most evidence and the reader loses the answer afterwards.
* R1 to R2 (2 sentences per message): -5.4 [-9.1, -2.2]. Cutting messages to 2 sentences by embedding costs accuracy on BEAM
  (-9.5, -7.7); it is neutral on LongMemEval and duration questions.
* R2 to R3 (day numbers, weekday dates, inline resolution): +3.8 [-0.6, +8.3] overall, +14.0 [+4.6, +25.0] on LoCoMo, where
  relative dates ("yesterday", "last year") are the problem (G3_TREL 7.7 to 46.2), and -2.5 on BEAM 1M.
* R3 to R4 (pairwise day table): -0.5 [-3.3, +2.1]; on duration questions +2.8 [0.0, +8.8].
* R5 to R1 (gold note): +23.6 [+16.6, +30.7]; the reader and judge reach 86.1 even when told the answer.

## 5. Decision rules

1. **R4 - R3 on duration questions = +2.8 [0.0, +8.8], n=18: below 3 points and the interval includes 0, so the rule-safe
   timeline (R3) is enough; the day-difference table is not justified.** (The point estimate is close to the bar and the
   interval is wide; an 18-question test cannot exclude a 5-point gain.)
2. **R5 - R1 exceeds 20 points (groups with n >= 5): G3_TREL +76.9, G4_TCALC +42.3, G8_READER +42.9, G7_AGG +31.3,
   G2_PARTIAL +24.7, G9_ABS +22.2, G6_CONTRA +20.8.** The reader or judge limits these groups even with the right messages.
   Interval lower bounds: above 0 for G3, G4, G8, G7, G2; they include 0 for G9 and G6. Not flagged: G1_MISS +12.4, G5_UPDATE 0,
   G11_JUDGE -20.0 (the judge, not the reader, is the problem there), NONE_S0_OK +10.0.
   G3_TREL and G4_TCALC are also where R3 helps (G3 7.7 to 46.2), so part of the "reader limit" is date presentation the
   rule-safe timeline can fix; the rest (G3 still 46 vs 92 with the note) is reader arithmetic and judging.
3. **Extraction: not worth building on this evidence.** X-strong - R0 = +7.0 [-6.6, +21.7] (bar +8 with interval above 0: not
   met); X-local - X-strong = -4.5 [-17.7, +8.0] (within 5, so the stand-in condition would pass). On the subset R0 30.1, R3
   (gold timeline) 45.7, X-strong 37.1, X-local 32.7. By dataset X-strong gains only on LongMemEval (+60, n=5) and duration
   questions (+19.4 [-2.8, +41.2], n=18) and loses on BEAM 1M relative to R3 (-20.5). XS and XL are well below R3 (-8.6 and
   -13.0), so extraction from S0's top 20 is bounded by what retrieval returned, not by the model.

## 6. Mac compute

8,537 s of model compute (2.37 h; the bar was about 2 h and the cap 3 h): R1 1,527 s, R2 713, R3 802, R4 805, R5 2,609
(the long LongMemEval prompts dominate R1 and R5), X-local extraction 1,098, XS 497, XL 486. Embedding pass 50 s wall,
not counted. The first estimate, from R1 alone, had pointed to about 8,000 s; no rung was dropped.

## 7. Caveats

* Local stand-ins (qwen3-30b reader, qwen3-14b judge) are not the gpt-4o-mini and Qwen3-14B of a real entry; the judge also
  has known noise (G11_JUDGE: R5 is below R1 there).
* 136 questions, 69 users; strata of 3 to 13 questions have wide intervals; the extraction subset is 30 questions, XS and XL
  have only 3 LoCoMo and 5 LongMemEval questions.
* Failure groups were defined by S0 failing, so R1-R0 in a group is inflated by regression to the mean, and NONE_S0_OK
  can only fall (it falls 100 to 87.6 at R1, which is reader and judge noise, not harm from oracle retrieval).
* R2 to R4 use oracle sentence choice by embedding similarity (the gold messages, the 2 nearest sentences); a real system
  would not have the gold messages, so these rungs are ceilings for a folder built from retrieval. R2 loses 5 points to
  that choice alone.
* Timeline lines carry the message date, not the date of the event; the grammar resolves only phrases it knows. R4's table
  uses message dates.
* Abstention: R1 to R4 use an empty folder (not S0's top item), R5 the note "no memory mentions this".
* A single run per cell at temperature 0; no repeat for reader or judge variance.
