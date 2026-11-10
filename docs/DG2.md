# DG2: dated sentences, embedding match, date constraints and a confidence gate (2026-11-10)

CPU only plus the repo embedding model (qwen3-embedding:0.6b, Ollama, cached in `var/dg2/embeddings.sqlite`; 8,511 distinct texts, 184 s). No reader, judge or chat model. Pre-registration: `runs/dg2/prereg.json` (sha256 of `runs/dg2/DG2_preregistration_snapshot.md`, frozen 2026-11-10T00:28:29Z before any result). Raw rows with dataset text: `var/dg2/` only.

## Question
DG1 found the date grammar accurate but computed duration answers right on 47.8% of 182 duration questions with gold evidence, and 3 of 13 G4_TCALC failures from real search results; the loss was in matching the two events to messages. Do dates used as constraints and as a gate fix that?

## Method (changes from DG1)
1. Candidates: sentences of each candidate message (oracle = gold evidence; real = DR1 S0 kept messages) that carry a grammar-resolved mention (DT1 resolver used when the grammar finds none), plus one fallback candidate per message dated by its timestamp.
2. Event phrases from DG1 `split_events`, with small cleanup. Phrase and candidates embedded, scored by cosine.
3. Constraints: before/after order, anchor order for "since"/"ago", size cap per unit (day 366, week 104, month 48, year 15; value at least 1), named month/year period (drop pairs with both events outside it), two distinct candidates. Best remaining pair by summed cosine.
4. Gate: each phrase's chosen candidate must beat the best candidate with a different date (among candidates that appear in some valid pair) by margin tau. Tau per arm and class chosen on the dev half (odd index of sorted user ids): smallest tau on grid {0 .. 0.08} with dev precision at least 90%, else the highest-precision tau with coverage at least 10%. Reported on the even half and on the full set.
5. Day counts from integer day ordinals.
Code: `tam/dg2/{core,data}.py`, `scripts/dg2_{cands,run,ablate}.py`, `tests/test_dg2.py` (4 pass). Metrics: `runs/dg2/{results,ablation,exploratory_pick_source}.json`.

## Results
Duration, +-1 unit, unparsed/unmatched counted wrong (n = 182 oracle, 18 real).
| Arm | Dataset | n | computed | right (ungated) | DG1 right |
| --- | --- | ---: | ---: | ---: | ---: |
| oracle | LoCoMo | 14 | 5 | 5 (36%) | 6 (43%) |
| oracle | LongMemEval-S | 63 | 32 | 25 (40%) | 24 (38%) |
| oracle | BEAM 100K | 38 | 29 | 13 (34%) | 23 (61%) |
| oracle | BEAM 1M | 67 | 56 | 18 (27%) | 34 (51%) |
| oracle | all | 182 | 122 | **61 (33.5%)** | 87 (47.8%) |
| real | all | 18 | 14 | 4 (22%) | 3 |

Gated (tau frozen on dev; oracle tau 0.05, real tau 0.0):
| Arm | Set | emitted | correct | coverage | precision |
| --- | --- | ---: | ---: | ---: | ---: |
| oracle duration | dev (90) | 16 | 13 | 18% | 81% |
| oracle duration | even held-out (92) | 16 | 10 | 17% | 63% |
| oracle duration | full (182) | 32 | 23 | 18% | 72% |
| real duration | dev (11) | 7 | 0 | 64% | 0% |
| real duration | even held-out (7) | 3 | 2 | 43% | 67% |
| real duration | full (18) | 10 | 2 | 56% | 20% |
Ordering (two-way "or" only; 161 questions, most are lists): oracle 36 computed, 21 right (13% of all 161; DG1 21 of 35 computed); gated full 18 emitted, 13 right (coverage 11%, precision 72%; even half 6 emitted, 3 right). Real: 1 of 9 computed and right; gated silent. Per-dataset gated precision and the whole margin curve are in `results.json`; the full-set oracle curve never reaches 90% precision (best 72% at tau 0.05, falling to 52% at tau 0).

G4_TCALC (13 failures, 12 duration/ordering): real hits ungated right on **4 of 13** (DG1 3), oracle 5; gated real emitted 8, right 2.
B4: of 5 S0-correct duration questions in the real sample, the ungated output was computed on 2 (1 right); gated emitted on 1 (wrong) and was silent on 4: silent-or-agree 80% (4/5). The ordering S0-correct question (1): silent.

Exploratory (not pre-registered; `ablation.json`, `exploratory_pick_source.json`): oracle duration, candidates of dated sentences only: 86 computed, 75 right (87% of computed, 41% of 182 duration questions; excludes the single-event since/ago questions, which this ablation did not run); timestamp-fallback candidates only: 70 computed, 30 right. In the main run, pairs where both picks are dated sentences: 38 emitted, 33 right (87%); pairs with a fallback pick: 77 emitted, 23 right (30%). Real: both-sentence pairs 5, 1 right. Ceiling: in 94 of 182 questions (52%) some pair of candidates gives a right answer, so the candidate set caps this design near half even with a perfect chooser.

## Pre-registered verdicts
| Bar | Result | Label |
| --- | --- | --- |
| B1 oracle ungated >= 60% | 33.5% (61/182) | FAIL (worse than DG1's 47.8%) |
| B2 real >= 6 of 13 G4 | 4 of 13 | FAIL |
| B3 real gated precision >= 90% at coverage >= 40% | 20% precision at 56% (full); 67% at 43% (even, n=7) | FAIL |
| B4 S0-correct silent or agree >= 90% | 80% (4 of 5) | FAIL |

## Worked examples (ids only)
Right from real hits, G4: `longmemeval_s:q233`, `longmemeval_s:q277`, `longmemeval_s:q355`, `beam_100k:conv-17:temporal_reasoning:0`. Right with oracle evidence, G4: `longmemeval_s:q233`, `q254`, `q277`, `beam_100k:conv-2:temporal_reasoning:1`, `beam_100k:conv-17:temporal_reasoning:0`. Per-id rows with picks and margins: `var/dg2/rows.json`.

## Verdict
Not supported. Dates as constraints and a margin gate did not fix event matching: ungated oracle accuracy fell from 47.8% to 33.5% because embedding similarity picks plausible but wrong sentences, and the added fallback candidates (message timestamps) are usually the wrong date for BEAM, where dates sit in the text; sentence-level candidates helped LongMemEval only slightly. The gate does not separate right from wrong well enough: precision never exceeds 72% at 18% coverage, and the tau chosen on the dev half did not transfer (81% dev, 63% held-out). The real arm has 18 duration questions, so its numbers are anecdotal (the dev half of 11 gave tau 0 and 0 right). The one encouraging pattern is exploratory: when both picks are dated sentences, 87% are right, but that covers only 21% of duration questions on the oracle and is untested on real results.

## Recommendation
Do not run a reader-level test of this design. Computed temporal answers need event extraction that names the two events and their sentences (an LLM or trained extractor); the ceiling here is about 52% of questions even with a perfect chooser. If one thing is kept, try the exploratory rule "emit only when both events are dated sentences" as a pre-registered DG3 on a larger real-results sample than 18 duration questions. The question anchor problem from DG1 (no clock) still stands.

## Limits
Pre-registered tau rule applied to a very small real dev half; DG1 phrase splitting kept (33 oracle duration questions unparsed, 123 of 161 ordering questions are lists and not attempted); embeddings use document mode for phrases (no query instruction); single run, no tuning after results; real-arm G4 count includes one point question that cannot be computed.
