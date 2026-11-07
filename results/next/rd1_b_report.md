# RD1 Part B: rendering of links (BEAM 100K, local stand-in models; directional)

Completed prefix of the pre-registered order: 66 of 115 questions; class D done 40 of 40; class I (arm N only, difference 0 by construction) 75. Complete: False.

Rows: N 66, T 40, S 40; reused (identical prompt): 4; judge parse errors: {'N': 0, 'T': 0, 'S': 0}; context fallbacks: 0.

## Paired differences, s_i x 100, 95% bootstrap interval over questions (10,000 resamples, seed 0)

Class I questions enter at difference 0. `n` counts them.

| group | contrast | n | mean | 95% CI | better | worse | same |
|---|---|---|---|---|---|---|---|
| TARGET | S-T | 80 | -0.62 | [-3.75, +1.25] | 2 | 1 | 77 |
| TARGET | T-N | 80 | +1.25 | [+0.00, +3.75] | 1 | 0 | 79 |
| TARGET | S-N | 80 | +0.62 | [-3.12, +4.38] | 3 | 1 | 76 |
| KU | S-T | 40 | -2.50 | [-7.50, +0.00] | 0 | 1 | 39 |
| KU | T-N | 40 | +2.50 | [+0.00, +7.50] | 1 | 0 | 39 |
| KU | S-N | 40 | +0.00 | [-7.50, +7.50] | 1 | 1 | 38 |
| CR | S-T | 40 | +1.25 | [+0.00, +3.12] | 2 | 0 | 38 |
| CR | T-N | 40 | +0.00 | [+0.00, +0.00] | 0 | 0 | 40 |
| CR | S-N | 40 | +1.25 | [+0.00, +3.12] | 2 | 0 | 38 |
| CONTROL | S-T | 35 | -2.14 | [-6.43, +0.00] | 0 | 1 | 34 |
| CONTROL | T-N | 35 | +1.67 | [+0.00, +5.00] | 1 | 0 | 34 |
| CONTROL | S-N | 35 | -0.48 | [-1.43, +0.00] | 0 | 1 | 34 |

Class D only (the questions whose prompts differ):

| group | contrast | n | mean | 95% CI | better | worse | same |
|---|---|---|---|---|---|---|---|
| TARGET | S-T | 30 | -1.67 | [-10.00, +3.33] | 2 | 1 | 27 |
| TARGET | T-N | 30 | +3.33 | [+0.00, +10.00] | 1 | 0 | 29 |
| TARGET | S-N | 30 | +1.67 | [-8.33, +11.67] | 3 | 1 | 26 |
| KU | S-T | 20 | -5.00 | [-15.00, +0.00] | 0 | 1 | 19 |
| KU | T-N | 20 | +5.00 | [+0.00, +15.00] | 1 | 0 | 19 |
| KU | S-N | 20 | +0.00 | [-15.00, +15.00] | 1 | 1 | 18 |
| CR | S-T | 10 | +5.00 | [+0.00, +12.50] | 2 | 0 | 8 |
| CR | T-N | 10 | +0.00 | [+0.00, +0.00] | 0 | 0 | 10 |
| CR | S-N | 10 | +5.00 | [+0.00, +12.50] | 2 | 0 | 8 |
| CONTROL | S-T | 10 | -7.50 | [-22.50, +0.00] | 0 | 1 | 9 |
| CONTROL | T-N | 10 | +5.83 | [+0.00, +17.50] | 1 | 0 | 9 |
| CONTROL | S-N | 10 | -1.67 | [-5.00, +0.00] | 0 | 1 | 9 |

## Absolute levels (s_i x 100)

- class_D_run: n 40, N 37.08, T 41.04, S 37.92
- all_run_class_I_copied: n 66, N 37.32, T 39.72, S 37.83
- N_all_rows: n 66, N 37.32

## Answers that differ (class D done: 40)

N vs T: 11; T vs S: 8; N vs S: 14.

## qa_ids that moved

- TARGET S-T better: beam_100k:conv-5:contradiction_resolution:0, beam_100k:conv-6:contradiction_resolution:0
- TARGET S-T worse: beam_100k:conv-5:knowledge_update:0
- TARGET T-N better: beam_100k:conv-20:knowledge_update:0
- TARGET T-N worse: none
- TARGET S-N better: beam_100k:conv-20:knowledge_update:0, beam_100k:conv-5:contradiction_resolution:0, beam_100k:conv-6:contradiction_resolution:0
- TARGET S-N worse: beam_100k:conv-5:knowledge_update:0
- CONTROL S-T better: none
- CONTROL S-T worse: beam_100k:conv-19:summarization:0
- CONTROL T-N better: beam_100k:conv-19:summarization:0
- CONTROL T-N worse: none
- CONTROL S-N better: none
- CONTROL S-N worse: beam_100k:conv-19:summarization:0
