# EL1: entity lookup plus one-line rendering, retrieval only

Written 2026-11-09. Numbers: runs/el1/results.json (metrics only); raw rows var/el1/rows_beam_100k.jsonl, rows_beam_1m.jsonl (ids and scores, no text).
Code: tam/el1/arms.py, scripts/el1_run.py, scripts/el1_analyze.py. Design text: tam/el1/design.txt.

## Question
For BEAM long-story questions (event_ordering, summarization, multi_session_reasoning = "target"), does finding the question's subjects in the user's subject registry and rendering the linked messages as one line each put more labelled evidence inside the reader's budget than today's Search?

## Prereg
runs/el1/prereg.json, frozen 2026-11-08T12:12:39Z before any result (design sha256 156a14ea...c46a18). Defect: the HARM sentence is garbled. Read as: HARM = other-question E-T interval wholly below -1.0, or target E-T interval wholly below 0, at a (budget, slice) pair. This changes no verdict below.

## Method (as pre-registered)
- Data: BEAM 100K with the P2 stores (20 users, 355 questions with evidence) and BEAM 1M with the E2c "change" stores (35 users, 609 questions with evidence); all users, nothing fitted (E has no tuned parameter; T uses S0's fixed w/cap). Target questions n=320, others n=644, pooled.
- T: Expander.search userturn at S0 w/cap per budget (8,192 and 32,768). E: lexical match of question tokens to subject names/aliases (all subject tokens present, subjects on more than 40 messages ignored, at most 5 by IDF), linked messages ranked by subject IDF + cosine, one line each "[date] sentence" (cut at 60 tokens), slice 2,000 or 4,000 tokens, chronological, first; rest is T skipping covered items; 100 items total. C: same renderer and slice, filled with the next cosine candidates (top 200, any role) outside T's budget prefix, chronological.
- Metric: Tier 0 v2 budget recall (o200k + 4/item). Bootstrap: resample users, 10,000, seed 0. Strict count: a line must keep at least half of the message's digit/capitalised tokens (a proxy, not an answer-bearing test).
- The registry comes from the stores' subject fields (the same extractions as NIGHT_GRAPH for 100K); the optional "top subjects of top cosine candidates" step was not run.

## Results (pooled, recall % and paired difference in points [95% user-clustered CI])

| budget | slice | group | T | E | C | E-T | C-T | E-C |
|---|---|---|---:|---:|---:|---|---|---|
| 8,192 | 2,000 | target | 45.4 | 45.8 | 51.2 | +0.36 [0.00, 0.86] | +5.82 [3.56, 8.00] | -5.46 [-7.66, -3.22] |
| 8,192 | 2,000 | other | 88.3 | 88.3 | 86.3 | 0.00 [0.00, 0.00] | -2.02 [-3.57, -0.52] | +2.02 [0.52, 3.57] |
| 8,192 | 4,000 | target | 45.4 | 45.8 | 40.9 | +0.36 [0.00, 0.86] | -4.48 [-7.93, -1.16] | +4.84 [1.54, 8.21] |
| 8,192 | 4,000 | other | 88.3 | 88.3 | 68.9 | 0.00 [0.00, 0.00] | -19.38 [-22.97, -15.95] | +19.38 [15.95, 22.97] |
| 32,768 | 2,000 | target | 55.8 | 55.8 | 52.9 | -0.00 [-0.15, 0.18] | -2.93 [-4.79, -1.11] | +2.92 [1.10, 4.77] |
| 32,768 | 2,000 | other | 90.7 | 90.7 | 87.5 | -0.04 [-0.12, 0.00] | -3.26 [-4.56, -2.05] | +3.22 [2.00, 4.52] |
| 32,768 | 4,000 | target | 55.8 | 55.8 | 41.0 | -0.00 [-0.15, 0.18] | -14.84 [-18.23, -11.48] | +14.84 [11.47, 18.23] |
| 32,768 | 4,000 | other | 90.7 | 90.7 | 73.8 | -0.04 [-0.12, 0.00] | -16.97 [-19.58, -14.50] | +16.94 [14.45, 19.56] |

BEAM 100K and 1M separately are in runs/el1/results.json and agree in sign (100K target E-T at 8,192: +1.04 [0.06, 2.35]; 1M: -0.03). Strict-count arms (Es, Cs) are in the same file; E loses ground under the proxy (e.g. 8,192 BEAM 100K 61.0 vs 83.7 on the 20-question probe), since 74-79% of E lines are truncated (share of evidence lines shorter than the message).

Why E does nothing: lexical subject matching finds no subject for 143 of 355 BEAM 100K questions and 538 of 609 BEAM 1M questions (E is a no-op there); where it fires it yields about 2 candidate messages on target questions (mean 1.9), almost all already in T's prefix (4 of 146 evidence lines at 100K 8,192; 1 of 33 at 1M). On target questions E changes recall up on 7 and down on 1 of 320.

C (compact lines of the next cosine candidates) is the one arm that moves things, with a trade: target +5.8 at 8,192 with the 2,000 slice, but other questions -2.0, and larger slices or 32,768 lose, because 100 items total means long runs of lines displace T's list (mean 43 lines at 2,000, 85 at 4,000). This is an unrequested finding and not the question asked; C's gain is not evidence for entity linking.

Speaker role (evidence messages in budget, pooled-by-dataset, 8,192): BEAM 100K evidence is 841 user and 253 assistant; T has 731 user / 32 assistant, E identical (E only reaches user turns, as the stores cite only user turns). C reaches more assistant turns (124 vs 32) and fewer user turns (691 vs 731). At 1M: T 1,795 user / 51 assistant of 3,787 / 1,372; E 1,795 / 51; C 1,728 / 242.

## Verdict: NO EFFECT
Bar: E-T and E-C both at least +3.0 on target at some (budget, slice) with lower bounds above 0. E-T is at most +0.36 everywhere (upper bound 0.86 pooled). Not HARM either (other-question E-T 0.00 to -0.04). Caveats: strict-metric proxy is crude; entity matching was lexical only; this tests the pre-registered matcher, not entity linking in general (a cosine-seeded subject step or an embedding match would reach more questions).

## Recommendation
A reader check of E is not worth about 2 h of Mac time: E leaves the evidence list identical for most questions, so there is nothing for a reader to show. If anything is worth trying, it is a different question (compact rendering of overflow candidates under a lower line cap, since C moved target recall), and it needs a reader check only after a retrieval-level design that does not lose on other questions.
