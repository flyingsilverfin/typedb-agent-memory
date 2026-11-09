# DG1: executable date grammar and computed temporal answers (2026-11-09)

CPU-only, no reader, no judge, no new embeddings. Pre-registration: `runs/dg1/prereg.json` (sha256 of `runs/dg1/DG1_preregistration_snapshot.md`), frozen after steps 0 to 2 and before any grammar-accuracy or computed-answer result. Raw rows with dataset text: `var/dg1/` only.

## Question
Does a grammar that turns loose time language into expressions over an anchor and evaluates them to [start,end) midnight-datetime intervals (plus grain) support (a) correct date resolution and (b) answers computed from stored intervals for duration and ordering questions, including ones a reader gets wrong?

## Step 0: TypeQL probe (TypeDB 3.14.1, `--development-mode.enabled=true`, gRPC 61629 / HTTP 62629, var/dg1; stopped). Output: `runs/dg1/probe_output.txt`
| Test | Result |
| --- | --- |
| datetime + P1D / P7D / P1M / P1Y, datetime - P14D | work, midnight preserved |
| 2024-01-31 + P1M | 2024-02-29 (clamps to month end); 2024-02-29 + P1Y = 2025-02-28; 2024-02-29 - P1Y = 2023-02-28; 2024-03-31 - P1M = 2024-02-29 |
| date + duration | rejected (CEX6), as known |
| datetime - datetime | returns a **calendar duration** (P2M, P1M9D, P1Y1M3D), not a day count; later - earlier is an error (EEV9) |
| duration comparison (`$d > P30D`, `P10D < P1M`) | silently returns no rows: durations of mixed units are not comparable |
| datetime < / > between variables and literals, interval overlap (`$s < Q_end; $e > Q_start`) | work; shift inside a comparison (`$s + P1M <= $e`) works |
| integer subtraction | works |
Consequence: range filters, overlap and +/- duration run natively; **day counts must come from an integer day-ordinal attribute** (`day_ord`, `date.toordinal()`) stored next to the datetimes, not from datetime subtraction.

## Step 1: what temporal questions ask (`scripts/dg1_questions.py`, `tam/dg1/classify.py`, `runs/dg1/question_mix.json`)
Temporal categories only (LoCoMo temporal, LongMemEval temporal-reasoning, BEAM temporal_reasoning and event_ordering).
| Dataset / category | n | point | range | duration | ordering | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo-Refined temporal | 299 | 236 | 17 | 14 | 5 | 27 |
| LongMemEval-S temporal-reasoning | 133 | 2 | 20 | 63 | 43 | 5 |
| BEAM 100K temporal_reasoning | 40 | 0 | 0 | 38 | 1 | 1 |
| BEAM 100K event_ordering | 40 | 0 | 0 | 0 | 39 | 1 |
| BEAM 1M temporal_reasoning | 70 | 0 | 0 | 67 | 3 | 0 |
| BEAM 1M event_ordering | 70 | 0 | 0 | 0 | 70 | 0 |
Self-check: 40 random classifications (seed 20261109, `var/dg1/selfcheck_sample.json`) read by the author, 40 of 40 judged right after two rule fixes made while looking at an earlier 40 (so the check is not independent and not blind). LoCoMo is point questions; LongMemEval and BEAM are durations and orderings. BEAM event ordering is a topic-order list of 5 to 10 items (not a date comparison).

## Step 2: anchor check (`scripts/dg1_anchor.py`, `runs/dg1/anchor_check.json`)
`after_add_index` is null in all prepared data and `question_time` exists only in LongMemEval, so the check is possible only there (proxy = latest user message of the user, as the whole history precedes the question). LoCoMo and BEAM have no question clock: **unverifiable**.
| LongMemEval temporal-reasoning | n | gap 0 days | within 1 | within 7 | median gap | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 133 | 45% | 45% | 60% | 4 d | 35 d |
| relative wording ("ago", "last", "since"...) | 61 | 15% | 15% | 43% | 11 d | 35 d |
The proxy is poor exactly where it matters: for questions with relative wording it is within a week only 43% of the time. Questions anchored on "now" ("two weeks ago", "how many months since") are therefore unreliable unless AML sends a clock.

## Step 3: grammar accuracy (`tam/dg1/grammar.py`, `scripts/dg1_sample_expr.py`, `scripts/dg1_grammar_eval.py`, `runs/dg1/grammar_eval.json`)
139 expressions drawn from user messages by a broad superset regex (not by what either system parses), stratified by dataset (LoCoMo 29, LongMemEval 40, BEAM 100K 35, BEAM 1M 35; LoCoMo has almost no explicit dates in user text so the sample is relative-heavy). One blind sonnet annotator got the sentence, phrase, anchor and weekday only. It judged 104 resolvable, 35 not (habitual, vague, duration).
| System | parsed of 104 resolvable (coverage) | day-overlap with annotator | exact interval | parsed but annotator says unresolvable |
| --- | ---: | ---: | ---: | ---: |
| DG1 grammar | 95 (91.3%) | 94.7% | 93.7% | 5 |
| DT1 resolver | 61 (58.7%) | 98.4% | 96.7% | 3 |
Per dataset grammar day-overlap: LoCoMo 95.0, LongMemEval 96.2, BEAM 100K 91.3, BEAM 1M 96.2. The grammar covers more (explicit dates, "in March", "this week", "in N days"); DT1 is slightly more exact on what it parses. Disagreements are mostly convention: "this week" on a Sunday anchor (annotator took the following Mon-Sun week), "last weekend" on a Sunday, "three years ago" (annotator: the whole year), a year-less date (annotator picked the previous year). Not parsed: bare weekdays ("on Wednesday"), "this Friday", "this summer/winter", "next weekend", "recently". Caveats: one annotator (one model), no second rater, n=139, grammar not tuned after seeing results.

## Step 4: computed answers (`scripts/dg1_compute.py`, `tam/dg1/events.py`, `runs/dg1/computed.json`)
Method as pre-registered: split the question into event phrases, match each to a candidate message by IDF-weighted lexical overlap, take the first one-day grammar mention in the matched message (else the message's own date), compute in the unit asked (unit from gold if the question has none), score within +/-1 unit of any gold number. Two secondary variants run: sentence-level mention (the best-matching sentence) and message date only (no grammar). Ordering is computed only for two-way "A or B" questions; longer lists and BEAM event-order lists are **cut** (unscored = wrong). Embedding matching was cut.

Oracle (gold evidence messages), duration questions, +/-1 unit, unparsed or unmatched counted wrong:
| Dataset | n | computed | exact | +/-1 | message date only (+/-1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 14 | 7 | 6 | 6 (43%) | 4 |
| LongMemEval-S | 63 | 48 | 23 | 24 (38%) | 17 |
| BEAM 100K | 38 | 29 | 21 | 23 (61%) | 4 |
| BEAM 1M | 67 | 52 | 31 | 34 (51%) | 10 |
| all | 182 | 136 | 81 | **87 (47.8%)** | 35 (19%) |
Of the 136 computed, 64% are right; the grammar's mentions are what lift BEAM (message date alone is wrong because BEAM messages carry dates in text). Sentence-level mention was slightly worse (81). Ordering (two-way): 21 of 35 computed right (60%), but only 35 of 161 ordering questions were computable by the rule (LongMemEval 19 of 43; BEAM's are lists).

Real (S0 retrieved items, DR1 sample, 136 questions, 18 duration, 9 ordering): duration 3 of 18 (2 exact); ordering 0 of 9 (1 computed). S0's own judged score on the same 18 duration questions: 5 correct. Computed answers lost to S0 on this set.

The 13 G4_TCALC failures: 12 are duration or ordering questions (the 13th, LoCoMo conv-47 q21, is a point question needing the session date; counted as not computed). Real-hits computed answer correct on **3 of 13** (oracle evidence: 7 of 13). Worked ids: correct in real hits are among the BEAM 100K ones; use `var/dg1/compute_rows.json` (keys oracle_*, real_*) for per-id picks.
No-harm proxy: S0 answered 5 duration questions correctly; the computed answer was right on 0 of them (computed on only 2).

TypeQL parity: 60 oracle duration questions stored as `time_mention` entities and day differences computed in TypeQL = **60 of 60 equal** to Python (`scripts/dg1_typeql.py`, `runs/dg1/typeql_parity.json`); month-range filter and interval overlap queries ran (7 mentions in May 2023).

## Pre-registered verdicts
| Bar | Result | Label |
| --- | --- | --- |
| B1 grammar day-overlap >= 90% on parsed | 94.7% (95 parsed) | PASS |
| B2 oracle +/-1 unit >= 60% of duration questions | 47.8% (87/182) | FAIL |
| B3 real >= 6 of 13 G4 failures | 3 of 13 | FAIL |
| B4 >= 90% agreement on S0-correct duration | 0 of 5 | FAIL |
| B5 TypeQL parity >= 20 questions | 60 of 60 | PASS |

## Verdict
The grammar itself works: 91% coverage and 95% day-overlap against a blind annotator, better coverage than DT1, and its intervals store and compute cleanly in TypeQL. The idea that computing from stored intervals will fix duration questions is **not supported by this implementation**: even with gold evidence only 48% of duration questions are right, and from retrieved items 3 of 18. The loss is in the event-finding step (lexical matching of question halves to messages, 25% of oracle questions not parseable), not the date arithmetic. That step is where an LLM or a trained extractor would be needed, which is outside this test, so this result does not show the computed route is impossible, only that a rule-based matcher is far from enough.

## Recommendation
A reader-level check (about 2 h of Mac time) is not worth running on this design as it stands. If anything is run, run the cheap part: DT1 dates are already in; a grammar swap for the DT1 resolver (more coverage) is a low-risk addition, but it addresses retrieval-side time language, which DT1 found not to be the LoCoMo bottleneck. Computed answers need event extraction (the reader or a small model naming the two events and their message ids) before the arithmetic helps; test that separately. Fix the question anchor first: with no clock the latest-message proxy is within a week for 43% of relative-wording questions.

## Schema and TypeQL that worked
```
define
attribute qid, value string; attribute slot, value string; attribute grain, value string;
attribute start_ts, value datetime; attribute end_ts, value datetime; attribute day_ord, value integer;
entity time_mention, owns qid, owns slot, owns grain, owns start_ts, owns end_ts, owns day_ord;
-- days between two stored events
match $a isa time_mention, has qid $q, has slot "A", has day_ord $x; $b isa time_mention, has qid $q, has slot "B", has day_ord $y;
let $d = $y - $x; select $q, $d;
-- overlap with a query window
match $m isa time_mention, has start_ts $s, has end_ts $e; $s < 2023-06-01T00:00:00; $e > 2023-05-01T00:00:00; select $m;
-- datetime +/- duration (works): let $x = $s + P1M;
```

## Limits and cuts
Not run: reader/judge, embedding-based matching, BEAM event-order list computation, N-way orderings, second annotator, month/week unit variants beyond rounding. Grammar bugs seen after scoring and left unfixed: "last weekend" and "this week" on a Sunday anchor. Self-check of the question classes was by the author. Files: `tam/dg1/{grammar,classify,events}.py`, `scripts/dg1_{probe,probe2,questions,anchor,sample_expr,grammar_eval,compute,typeql}.py`, `tests/test_dg1.py`, `runs/dg1/`, `var/dg1/`.
