# CO1 results (metrics only)

Analysis set: 66 questions (whole chunks 0 to 10 of the nested order), 40 users; LoCoMo-Refined 21, LongMemEval-S 16, BEAM 100K 29; temporal group T 22, event ordering 7, explicit recall R 16. Reader/judge errors scored 0: {'today': 0, 'chrono': 0, 'session': 0}; judge-parse scored 0: {'today': 0, 'chrono': 0, 'session': 0}. Model compute time 5981 s (first-driver chunks 0 to 6 plus secondary, then the Amendment 1 continuation).

Mean items-in-prompt size (o200k tokens, whole prompt): {'today': 7531.0, 'chrono': 7531.0, 'session': 7411.9}. Questions whose prompt is byte-identical to `today`: {'today': 66, 'chrono': 5, 'session': 0}.

## Judged accuracy by arm (x100)

| stratum | n | today | chrono | session |
|---|---|---|---|---|
| overall | 66 | 48.7 | 51.0 | 46.0 |
| dataset:locomo_refined | 21 | 66.7 | 71.4 | 61.9 |
| dataset:longmemeval_s | 16 | 56.2 | 56.2 | 50.0 |
| dataset:beam_100k | 29 | 31.6 | 33.4 | 32.4 |
| group:temporal | 22 | 25.1 | 20.9 | 23.4 |
| group:ordering | 7 | 7.5 | 8.6 | 9.2 |
| group:recall | 16 | 75.0 | 81.2 | 75.0 |

## chrono minus today (order effect)

Paired difference, 95% user-clustered bootstrap interval (40 users resampled 10,000 times), better/worse/same counts, exact sign test p.

| stratum | n | diff | 95% interval | better / worse / same | p |
|---|---|---|---|---|---|
| overall | 66 | +2.31 | [-2.98, +7.08] | 6 / 4 / 56 | 0.7539 |
| dataset:locomo_refined | 21 | +4.76 | [-12.50, +16.67] | 2 / 1 / 18 | 1.0 |
| dataset:longmemeval_s | 16 | +0.00 | [+0.00, +0.00] | 0 / 0 / 16 | None |
| dataset:beam_100k | 29 | +1.80 | [-0.82, +4.35] | 4 / 3 / 22 | 1.0 |
| group:temporal | 22 | -4.21 | [-14.62, +2.14] | 2 / 4 / 16 | 0.6875 |
| group:ordering | 7 | +1.04 | [-6.13, +8.13] | 2 / 3 / 2 | 1.0 |
| group:recall | 16 | +6.25 | [+0.00, +17.65] | 1 / 0 / 15 | 1.0 |

Verdict: **NO EFFECT RESOLVED** (overall bar False, temporal bar False; strata below -2 among gated: {'group:temporal': -4.21}).

By dataset-category (n is small; for completeness, nothing here is gated unless n >= 8):

| category | n | today | arm | diff | 95% interval |
|---|---|---|---|---|---|
| beam_100k/abstention | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/contradiction_resolution | 2 | 25.0 | 25.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/event_ordering | 7 | 7.5 | 8.6 | +1.0 | [-6.1, +8.1] |
| beam_100k/information_extraction | 4 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/instruction_following | 2 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/knowledge_update | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/multi_session_reasoning | 2 | 56.2 | 68.8 | +12.5 | [+0.0, +25.0] |
| beam_100k/preference_following | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/summarization | 2 | 0.0 | 10.0 | +10.0 | [+0.0, +20.0] |
| beam_100k/temporal_reasoning | 4 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| locomo_refined/multi-hop | 5 | 60.0 | 80.0 | +20.0 | [+0.0, +60.0] |
| locomo_refined/open-domain | 3 | 66.7 | 66.7 | +0.0 | [+0.0, +0.0] |
| locomo_refined/single-hop | 7 | 71.4 | 85.7 | +14.3 | [+0.0, +37.5] |
| locomo_refined/temporal | 6 | 66.7 | 50.0 | -16.7 | [-50.0, +0.0] |
| longmemeval_s/knowledge-update | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/multi-session | 3 | 66.7 | 66.7 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-assistant | 2 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-preference | 1 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-user | 3 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/temporal-reasoning | 5 | 20.0 | 20.0 | +0.0 | [+0.0, +0.0] |

## session minus today

Paired difference, 95% user-clustered bootstrap interval (40 users resampled 10,000 times), better/worse/same counts, exact sign test p.

| stratum | n | diff | 95% interval | better / worse / same | p |
|---|---|---|---|---|---|
| overall | 66 | -2.66 | [-7.92, +1.21] | 5 / 7 / 54 | 0.7744 |
| dataset:locomo_refined | 21 | -4.76 | [-16.67, +0.00] | 1 / 2 / 18 | 1.0 |
| dataset:longmemeval_s | 16 | -6.25 | [-18.75, +0.00] | 0 / 1 / 15 | 1.0 |
| dataset:beam_100k | 29 | +0.84 | [-2.77, +4.99] | 4 / 4 / 21 | 1.0 |
| group:temporal | 22 | -1.73 | [-13.24, +7.07] | 4 / 3 / 15 | 1.0 |
| group:ordering | 7 | +1.69 | [-0.82, +4.32] | 3 / 2 / 2 | 1.0 |
| group:recall | 16 | +0.00 | [+0.00, +0.00] | 1 / 1 / 14 | 1.0 |

Verdict: **NO EFFECT RESOLVED** (overall bar False, temporal bar False; strata below -2 among gated: {'dataset:locomo_refined': -4.76, 'dataset:longmemeval_s': -6.25}).

By dataset-category (n is small; for completeness, nothing here is gated unless n >= 8):

| category | n | today | arm | diff | 95% interval |
|---|---|---|---|---|---|
| beam_100k/abstention | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/contradiction_resolution | 2 | 25.0 | 25.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/event_ordering | 7 | 7.5 | 9.2 | +1.7 | [-0.8, +4.3] |
| beam_100k/information_extraction | 4 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/instruction_following | 2 | 100.0 | 87.5 | -12.5 | [-25.0, +0.0] |
| beam_100k/knowledge_update | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/multi_session_reasoning | 2 | 56.2 | 50.0 | -6.2 | [-12.5, +0.0] |
| beam_100k/preference_following | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/summarization | 2 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/temporal_reasoning | 4 | 0.0 | 12.5 | +12.5 | [+0.0, +37.5] |
| locomo_refined/multi-hop | 5 | 60.0 | 60.0 | +0.0 | [+0.0, +0.0] |
| locomo_refined/open-domain | 3 | 66.7 | 66.7 | +0.0 | [+0.0, +0.0] |
| locomo_refined/single-hop | 7 | 71.4 | 71.4 | +0.0 | [+0.0, +0.0] |
| locomo_refined/temporal | 6 | 66.7 | 50.0 | -16.7 | [-50.0, +0.0] |
| longmemeval_s/knowledge-update | 2 | 50.0 | 0.0 | -50.0 | [-100.0, +0.0] |
| longmemeval_s/multi-session | 3 | 66.7 | 66.7 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-assistant | 2 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-preference | 1 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-user | 3 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/temporal-reasoning | 5 | 20.0 | 20.0 | +0.0 | [+0.0, +0.0] |

## session minus chrono (secondary, not a verdict contrast)

Paired difference, 95% user-clustered bootstrap interval (40 users resampled 10,000 times), better/worse/same counts, exact sign test p.

| stratum | n | diff | 95% interval | better / worse / same | p |
|---|---|---|---|---|---|
| overall | 66 | -4.97 | [-10.11, -0.28] | 3 / 8 / 55 | 0.2266 |
| dataset:locomo_refined | 21 | -9.52 | [-17.39, +0.00] | 0 / 2 / 19 | 0.5 |
| dataset:longmemeval_s | 16 | -6.25 | [-18.75, +0.00] | 0 / 1 / 15 | 1.0 |
| dataset:beam_100k | 29 | -0.96 | [-5.07, +2.88] | 3 / 5 / 21 | 0.7266 |
| group:temporal | 22 | +2.48 | [-1.12, +8.06] | 3 / 2 / 17 | 1.0 |
| group:ordering | 7 | +0.65 | [-4.53, +6.82] | 2 / 2 / 3 | 1.0 |
| group:recall | 16 | -6.25 | [-17.65, +0.00] | 0 / 1 / 15 | 1.0 |

By dataset-category (n is small; for completeness, nothing here is gated unless n >= 8):

| category | n | today | arm | diff | 95% interval |
|---|---|---|---|---|---|
| beam_100k/abstention | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/contradiction_resolution | 2 | 25.0 | 25.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/event_ordering | 7 | 8.6 | 9.2 | +0.7 | [-4.5, +6.8] |
| beam_100k/information_extraction | 4 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/instruction_following | 2 | 100.0 | 87.5 | -12.5 | [-25.0, +0.0] |
| beam_100k/knowledge_update | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/multi_session_reasoning | 2 | 68.8 | 50.0 | -18.8 | [-37.5, +0.0] |
| beam_100k/preference_following | 2 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| beam_100k/summarization | 2 | 10.0 | 0.0 | -10.0 | [-20.0, +0.0] |
| beam_100k/temporal_reasoning | 4 | 0.0 | 12.5 | +12.5 | [+0.0, +37.5] |
| locomo_refined/multi-hop | 5 | 80.0 | 60.0 | -20.0 | [-60.0, +0.0] |
| locomo_refined/open-domain | 3 | 66.7 | 66.7 | +0.0 | [+0.0, +0.0] |
| locomo_refined/single-hop | 7 | 85.7 | 71.4 | -14.3 | [-37.5, +0.0] |
| locomo_refined/temporal | 6 | 50.0 | 50.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/knowledge-update | 2 | 50.0 | 0.0 | -50.0 | [-100.0, +0.0] |
| longmemeval_s/multi-session | 3 | 66.7 | 66.7 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-assistant | 2 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-preference | 1 | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/single-session-user | 3 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| longmemeval_s/temporal-reasoning | 5 | 20.0 | 20.0 | +0.0 | [+0.0, +0.0] |

## Exploratory arm mm (MemMachine's line format), LoCoMo and LongMemEval questions only (n=37)

Means x100: today 62.2, chrono 64.9, mm 54.0.

| contrast | diff | 95% interval | better / worse / same | p |
|---|---|---|---|---|
| mm_minus_chrono | -10.81 | [-20.93, +0.00] | 1 / 5 / 31 | 0.2188 |
| mm_minus_today | -8.11 | [-20.00, +3.03] | 2 / 5 / 30 | 0.4531 |
| chrono_minus_today_same_questions | +2.70 | [-6.67, +10.26] | 2 / 1 / 34 | 1.0 |

## What this n resolved

Two projections of the questions needed to resolve a true +3 or +8 (95% interval above 0, 80% power). 'Binary' assumes every scored difference is plus or minus 1 (a binary-judged follow-up such as LoCoMo alone): n = 7.84 d / delta^2 with d the share of questions scored differently. 'Scaled' keeps this run's mix (BEAM rubric scores are fractional) and scales its observed standard error: n = 66 x (2.8 SE / delta)^2.

| contrast | observed SE | half-width of 95% interval | smallest effect seen with 80% power | share scored differently | binary: +3 / +8 | scaled: +3 / +8 |
|---|---|---|---|---|---|---|
| chrono minus today | 2.55 | 5.0 | 7.1 | 0.152 | 1320 / 186 | 374 / 53 |
| session minus today | 2.35 | 4.6 | 6.6 | 0.182 | 1584 / 223 | 318 / 45 |

Group T alone (chrono minus today): n=22, SE 4.62, so about 58 temporal questions would resolve a true +8 at the same scoring mix.


## Where the evidence sits in the context (descriptive, computed from the item files, no answers)

Over the 144 of the 150 sampled questions that have labelled evidence (100 have all of it inside the 8k prefix; 127 have some of it). Relative position = midpoint of the item holding evidence as a share of the context tokens.

| arm | questions | mean position of evidence items | share with first evidence item in first quarter | share with last evidence item in final quarter |
|---|---|---|---|---|
| today | 127 | 0.225 | 0.866 | 0.079 |
| chrono | 127 | 0.434 | 0.504 | 0.299 |
| session | 127 | 0.445 | 0.425 | 0.276 |
| mm | 127 | 0.403 | 0.543 | 0.228 |
