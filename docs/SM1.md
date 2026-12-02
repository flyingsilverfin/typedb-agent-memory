# SM1: a stronger memory-side model (qwen3.8:27b) on the structure experiments

**Status.** Pre-registered; section 1 is frozen by `runs/sm1/prereg.json` (sha256 of this section, the scripts and the config) before any scored strong-model output exists. Local models only. AML requires open-source entries to use gpt-4o-mini for generative calls inside Add and Search, so any gain here applies to the commercial board or to a product, not to our open-source entry.

<!-- PREREG-START -->
## 1. Pre-registration (frozen)

**Question.** Stage 3 concluded that rules and layout over stored messages pay and structure that a small model fills in does not. Every model-judgement step ran on Qwen3-30B-A3B instruct (our stand-in for gpt-4o-mini). If only the memory-side model is much stronger, do those steps start to work? Reader (`qwen3:30b-a3b-instruct-2507-q4_K_M`), judge (`qwen3:14b-q8_0`) and embeddings (`qwen3-embedding:0.6b`) stay fixed. Only the model inside Add/Search (linker, selector, classifier, event matcher) changes to `qwen3.8:27b`.

**Model.** Ollama tag `qwen3.8:27b`, digest `47951e4a666180bc2aedfc93c169472f2de783696fe196efbf063f5730ecf163`: MLX runner, safetensors NVFP4, 27.8 B parameters, 18.2 GB (not the GGUF Q4_K_M the brief named; the pilot ran without errors, so the GGUF build was not pulled). Temperature 0, context 32,768, Mac M1 Max.

**Pilot (10 items per task and mode, items not used for scoring; `var/sm1/calls/pilot_*.jsonl`, 3,126 s of work).**

| Task | thinking off, s/call | thinking on, s/call | completion tokens off / on | note |
|---|---:|---:|---:|---|
| LINK-J (label a pair, ~710 prompt tokens) | 10.0 | 55.5 | 50 / 714 | generation 11-13 tok/s |
| LINK-R (rank 30 earlier memories, ~1,100 tokens) | 14.0 | 71.8 | 7 / 1,073 | |
| PR1 select (top 30 items, ~3,100 tokens) | 45.6 | 49.7 | 21 / 622 | prefill dominates; thinking is nearly free |
| VF1 cover check (~8,700 tokens) | 151 (2 calls, first included a model load) | 86.9 | 1 / 297 | prefill about 60 to 100 tok/s |
| DG match (+ direct answer; ~1,300 tokens each) | 20.5 per call | 86.6 per call | 115 / 1,218 | off run hit the 400-token limit once; limit raised to 900 |

Generation speed is 11 to 16 tok/s and prefill 60 to 150 tok/s, so a call costs roughly its prompt tokens / 90 plus its output tokens / 13 seconds. Thinking is short (300 to 1,100 tokens), so it is affordable where the prompt is long (PR1, VF1) and expensive where the prompt is short (LINK-J, LINK-R, DG).

**Thinking decision (frozen, in `runs/sm1/config.json`).** On for PR1 and VF1. Off for LINK-J, LINK-R and DG: with thinking on, only 20 to 54 of their items would fit the cap, too few to say anything about a 0.55 to 0.75 bar, so coverage was preferred over depth. (In the 10-item LINK-J pilot, thinking on matched the annotators on 3 of 4 clear items against 4 of 6 off; too few to decide anything.) This is a cost-driven departure from "thinking on if affordable".

**Caps (work seconds, carried across restarts; pilot 3,126 s already spent, Phase 1 total 14,400 s including it).** LINK-J 1,300, LINK-R 2,300, PR1 2,600, VF1 2,300, DG 2,400 (sum 10,900). Items run in the seeded order in `runs/sm1/orders.json` (seed 20261201). When a cap stops a task, the metric is computed on the completed prefix (a random sample of the set) and reported with its n; unprocessed items are not counted as failures. Phase 2 cap: 8 h, fixed in an addendum before any Phase 2 output.

**Candidates and Phase 1 measures.**
1. **Update links, LINK-J.** The model labels each blind-reviewed pair of E2 (`runs/e2/blind/pairs_A.md`, E2's rubric, annotator labels as truth). Items: the 104 links plus 10 controls. A link is accepted when the model says update or contradiction. Truth is E2's stricter-of-two (38 of 104 right, 36.5%). **Bar: precision of accepted links >= 0.75** (interval: users resampled). Also reported: recall of the right links, agreement on controls. Small-model references: accept-all 36.5% (E1), E2b change-cue rule 52.4% (22 of 42), 13 of 18 on the cue rule. The E2b 42-link pool is not separately re-scored (its links are E2's); E2b is cited as a comparison only.
   **LINK-R.** For each of the 74 BEAM pairs covered by E1's stores, for up to 3 memories citing the later side, the model ranks up to 5 of the 30 most cosine-similar earlier memories (recorded no later, not citing the later side); the rest follow in cosine order. **Bar: recall@1 >= 0.55 (MRR >= 0.65)**, on covered pairs and scaled by 74/80 for the 6 pairs that have no memory on a side (always misses). Same-pool cosine baseline: 0.4375 / 0.529; the pool holds the earlier memory for 64 of 80 pairs (ceiling 0.80). E1's published 0.500 / 0.620 used a different protocol (best of ten tie-break seeds over all memories) and is quoted for reference only. A re-extraction of users with the strong model is **not run**: the wrong-memory rate needs blind annotators and no external service may see dataset text; the model cannot grade its own memories.
2. **Model-picked pruning, PR1.** PR1's prompt and top-30 clipped items unchanged. **Bars: evidence kept >= 0.90 and folder tokens cut >= 40%.** Documented change forced by the data: the top 30 holds only 0.826 of the gold evidence on the 122 answerable questions, so an absolute 0.90 is unreachable; the bar is the share of the evidence present in the top 30 that the selected items keep (small model: 0.504; absolute kept 0.416). Tokens cut is against the full S0 folder (small model: 90%). Reported also: absolute kept and BEAM only.
3. **Coverage check, VF1.** VF1's classifier prompt and 8,192-token prefix unchanged, on the 66 questions (26 abstention, 40 controls), seeded order. **Bar: precision of "not covered" >= 0.85** (Wilson interval); recall reported (small model 0.727 / 0.308). The cap fits roughly 25 to 30 questions, so this arm can only detect a large effect.
4. **Event matching, DG.** The model names the message and the exact time words for each event; the DG1 grammar and code compute the duration; scored +-1 unit of any gold number as in DG1, parse failures counted wrong, on the 182 duration questions with gold evidence (seeded order). **Bar: computed answers right >= 0.70** (users resampled). Reference in the same run: the model answering directly from the same evidence (same scoring). Baselines: DG1 47.8%, DG2 33.5%.
5. **Forgetting that follows content: skipped.** There are no restatement labels, only rule-derived answer-string matches; a label path would need an external annotator or the model grading itself.

Not run, and why: graph traversal, entity lookup and ranking (N3, EL1, R1, R2: similarity already had the evidence, not a model-quality problem); event timelines (EV1, EV2, UB1 already used a strong extractor and showed no gain); version groups, context order, tail pack (no model involved); question decomposition QD1 (harm looked structural) unless time remains.

**Verdicts (Phase 1).** PASS when the point estimate meets the bar and the interval's lower bound is above bar - 0.10 (lenient, because Phase 1 is a screen); CLEAR PASS when the lower bound meets the bar; FAIL otherwise. LINK-J and LINK-R both must pass for candidate 1's Phase 2. PR1 needs both its bars. Phase 2 runs only for PASS arms.

**Phase 2 bars (fixed now, details in an addendum before any Phase 2 output).** Targets: mean >= +8 with the user-clustered 95% interval above 0. Controls: lower bound above -5 (VG2 style). Reader and judge as in the earlier experiments; the current service (dates on) as baseline.

**Limits.** Strong model is a different size and vendor family from gpt-4o-mini. Phase 1 samples are prefixes of seeded random orders and small for PR1, VF1 and DG; intervals are reported and only large effects are detectable. All blind labels were made on the small model's links (E2), so the strong model is judged on a population those links selected.
<!-- PREREG-END -->

<!-- P2-START -->
## 3. Phase 2 addendum (frozen before any Phase 2 output)

**Which arms.** Phase 1 verdicts by the frozen rule (section 1) are in section 2 below; only candidate 1 (LINK-J and LINK-R) passed, so only it goes to Phase 2. PR1, VF1 and DG did not pass and are not run.

**Design (candidate 1).** RD1 Part B's sample on BEAM 100K (80 targets: 40 knowledge update, 40 contradiction; 35 controls from 7 other categories), the same 115 questions, retrieval and 10 retrieved memories per question from E1's stores (so these are not fresh questions, and the memories are the small model's; only the links change). For each question the strong model (thinking off, one call, cap 4,000 s) reads its 10 retrieved memories oldest first and returns update and contradiction links among them (a listwise prompt, not the pairwise prompt validated in Phase 1; its links are scored against E0's labelled pairs as a side check). Arms: BASE = the current service's items only (the A2 items at 8,192 tokens, dates on, no memory lines); SM = the same items plus RD1's all-timeline lines (`render_t`) built from the strong links. Reader `qwen3:30b-a3b-instruct-2507-q4_K_M`, judge `qwen3:14b-q8_0`, prompt budget 12,288 tokens, RD1's runner, the RD1 order, run until 300 minutes of wall clock; the analysis set is the completed prefix, reported with its n. Small-model references from RD1: all-timeline minus no-links +1.25 on targets (class D +3.3).

**Bars.** Targets (knowledge update + contradiction): SM minus BASE mean >= +8 with the 95% interval (users resampled, 10,000, seed 20261110) above 0. Controls: lower bound above -5. PASS needs both. Code: `scripts/sm1_p2_links.py` (links, build, run, report); metrics `runs/sm1/p2_links_metrics.json`.

**Not run in Phase 2, by choice.** A typed-fact timeline built from a strong-model re-extraction of whole conversations (needs blind annotators for the wrong-memory rate, and about 190 Adds per user); Phase 1 showed the judging step works, not the extraction.
<!-- P2-END -->

<!-- P3-START -->
## 3b. Addendum: VF1 extension (exploratory, frozen before its first output; the Phase 1 verdict stands)

Phase 1's VF1 cap fitted only 20 of the 66 questions: precision 6 of 7 (0.857, Wilson 0.49 to 0.97) met the 0.85 point bar but not the frozen interval rule, so the frozen verdict is FAIL. Because the Phase 2 budget has room, the remaining 46 questions are run with the identical prompt and thinking mode (cap 6,000 s, `--phase p2`, rows `var/sm1/rows/p2_vf1_on.jsonl`, same seeded order after the first 20). The extension is reported as exploratory and cannot change the Phase 1 verdict; if the pooled 66 questions give precision >= 0.85 with a Wilson lower bound >= 0.75, the abstention-note answer test (the note on abstention questions plus controls, VF1's arm VF, reader and judge as before) is a recommended follow-up, not part of SM1. `scripts/sm1_run.py` and `runs/sm1/config.json` were edited after the Phase 1 freeze only to allow `--phase p2` (cap lookup by phase; rows of the same task from Phase 1 count as done); Phase 1 and pilot behaviour is unchanged.
<!-- P3-END -->

## 2. Phase 1 results (section 1 unchanged; numbers recomputed by `.venv/bin/python scripts/sm1_analyse.py [--check]` from `var/sm1/rows/p1_*.jsonl`, metrics `runs/sm1/phase1_metrics.json`)

Local models, qwen3.8:27b (MLX NVFP4) as the memory-side model; directional, not AML scores. Work seconds: pilot 3,126, Phase 1 9,959, total 13,085 of the 14,400 cap.

| Candidate | Metric (n) | Strong model | Small-model reference | Bar | Frozen verdict |
|---|---|---|---|---|---|
| 1 LINK-J (thinking off) | precision of accepted links, 104 blind-reviewed links | **0.826** (38 of 46; Wilson 0.69 to 0.91; users resampled 0.69 to 0.93) | accept-all 0.365 (E1); E2b cue rule 22 of 42 = 0.524 | >= 0.75 | PASS |
| | recall of the 38 right links | 38 of 38 (the model rejected 58 of the 66 wrong links) | - | - | |
| | agreement on the 10 controls | 7 of 10 matched their earlier label | - | - | |
| 1 LINK-R (off) | recall@1, 74 covered pairs / scaled to the 80 pairs | 0.635 [0.52, 0.76] / **0.587** | same pool by cosine 0.473 / 0.4375; E1 0.500 (other protocol) | >= 0.55 | PASS |
| | MRR, covered / scaled | 0.694 [0.59, 0.80] / **0.642** | cosine 0.572 / 0.529; E1 0.620 | >= 0.65 (stated in brackets) | point 0.008 under; informational, the frozen verdict uses recall@1 |
| 2 PR1 (thinking on) | evidence kept / evidence available in the top 30, 30 questions | **0.576** [0.44, 0.72] | 0.504 | >= 0.90 | FAIL |
| | absolute evidence kept; available in top 30 | 0.382; 0.663 (this 30-question sample, pooled) | 0.416; 0.826 (per-question mean over 122; not like for like) | - | |
| | folder tokens cut vs the S0 folder | 0.870 [0.81, 0.92] | 0.90 | >= 0.40 | met |
| 3 VF1 (thinking on) | precision of "not covered", 20 of 66 questions | 6 of 7 = **0.857** (Wilson 0.49 to 0.97) | 8 of 11 = 0.727 | >= 0.85 | point met, interval fails the lenient rule: **FAIL** |
| | recall | 6 of 7 (0.49 to 0.97) | 8 of 26 = 0.308 | - | |
| 4 DG (thinking off) | computed duration answers within +-1 unit, all 182 | **0.665** [0.59, 0.73] (exact 0.604) | DG1 0.478, DG2 0.335 | >= 0.70 | FAIL |
| | the model answering directly from the same evidence | 0.687 [0.62, 0.75] | - | - | |
| 5 Forgetting | skipped (no labels, no non-circular labelling path) | | | | |

Speed (calls in `var/sm1/calls/`): generation 11 to 16 tok/s in the pilot and medians of 13.7 to 23.6 tok/s in Phase 1 (about 24 on DG); prefill 60 to 100 tok/s in the pilot on long prompts and medians of 73 to 216 tok/s in Phase 1 (about 216 on LINK-J). Seconds per call in Phase 1: LINK-J 6.9 (off), LINK-R 14.6 (off), PR1 88 (on, 710 tokens of thinking on average), VF1 117 (on, 8,700-token prompts), DG 5.2 (off, two calls per question). In the pilot thinking on cost 5x more than off on short prompts (LINK-J 55 vs 10 s) and about the same on long ones (PR1 50 vs 46 s).

Notes. (a) PR1: the strong model kept more evidence than the small one (0.576 against 0.504) but still dropped about 4 in 10 of what the top 30 held, and the 0.90 bar is not close; its cut (87% of tokens) is as deep as before. (b) VF1: only 20 of 66 questions fitted the cap, so the result is a promising point estimate (recall 0.86 against 0.31) on 7 abstention questions, not a finding; section 3b extends it. (c) DG: the model's matching beat the rules by 19 points (0.665 against 0.478) but is no better than the same model answering directly (0.687), so the ceiling here is its date reasoning, not the matching; 0.70 would need 3.5 more points. By dataset: BEAM 100K 0.79, BEAM 1M 0.70, LoCoMo 0.57 (14), LongMemEval 0.57. (d) LINK-J's population is the links the small-model rule E2 had selected, so it measures filtering that rule's links, not finding links from scratch; LINK-R's pool holds the earlier memory for only 64 of the 80 pairs (ceiling 0.80).

## 4. Phase 2 results: candidate 1, timelines from strong links (BEAM 100K, RD1 Part B sample, 115 questions, complete)

`scripts/sm1_p2_links.py report`, `runs/sm1/p2_links_metrics.json`; rows `var/sm1/p2/rows.jsonl`. BASE = the current service's items; SM = items plus all-timeline lines from the strong links. Differences in points, 95% interval over users (10,000 resamples).

| Group | n | BASE | SM minus BASE | better / worse |
|---|---:|---:|---|---|
| Targets (knowledge update + contradiction) | 80 | 28.8 | **+0.31 [-3.12, +4.06]** | 4 / 4 |
| Knowledge update | 40 | 47.5 | 0.00 [-7.50, +7.50] | 1 / 1 |
| Contradiction | 40 | 10.0 | +0.62 [-3.12, +4.38] | 3 / 3 |
| Controls | 35 | 53.9 | +2.24 [-3.89, +7.84] | 4 / 2 |

**Verdict: FAIL** (bar: targets >= +8 with an interval above 0; the interval's upper end, +4.06, excludes +8). The judged score changed in only 8 of the 80 target questions (the answer text changed in 29, review). SM differs from BASE by the all-timeline memory lines in every question, including the 71 that have no strong link, and there is no no-links-lines arm, so the contrast mixes the effect of links with the effect of adding memory lines. Where the gap may come from: the strong model produced 70 links in 44 of the 115 questions (1,025 s, one call per question); of the 54 labelled pairs that have both sides among the question's 10 retrieved memories, only 19 were joined by a strong link, which points to link recall inside a small retrieved set rather than link precision (this 19 of 54 count uses RD1's labelling code and was not independently recomputed in review). Five of the 115 link calls did not parse and counted as no links. The same shape as RD1's small-model result (+1.25 on targets).

## 5. Final summary and deviations
See the report that accompanies this file. Deviations from the brief and the freeze: (1) the model is the MLX NVFP4 build, not GGUF Q4_K_M (digest in section 1); (2) the PR1 evidence bar is relative to the top 30 (section 1, forced by the data); (3) thinking off for LINK-J, LINK-R and DG for coverage (section 1); (4) the pilot used 3,126 s, more than the 1,500 s first planned, so Phase 1 caps were set to fit the 14,400 s total; (5) Phase 2 reuses RD1's 115 questions and E1's memories (not fresh), links are a listwise one-call-per-question prompt, not the pairwise prompt validated in Phase 1; (6) a re-extraction check of wrong-memory rate was not run (no non-circular annotators); (7) section 3b and the `--phase p2` edit were made after the Phase 1 freeze; (8) after the freeze `scripts/sm1_p2_links.py` gained the link statistics in `report` (no change to the headline numbers) and `scripts/sm1_analyse.py` gained `vf1_pooled` (the Phase 1 metrics file is regenerated once the extension ends); PR1 had 3 empty selections that fell back to the top 5 (PR1's rule); 21 DG questions take their unit from the gold answer (as DG1); (9) `last_json` in `tam/sm1/tasks.py` was fixed (pilot) before the freeze because it returned an inner object for nested JSON.

## 3c. VF1 extension result (exploratory; all 66 questions, `vf1_pooled_exploratory` in `runs/sm1/phase1_metrics.json`)

The 46 extra questions took 4,290 s. Pooled over all 66 questions (26 abstention, 40 controls): the model flagged 22 as "not covered", 19 of them abstention questions: **precision 0.864 (19 of 22; Wilson 0.67 to 0.95)**, **recall 0.731 (19 of 26; 0.54 to 0.86)**, against the small model's 8 of 11 (0.727) and 8 of 26 (0.308) on the same questions. 3 of 40 answerable controls were wrongly flagged (all in BEAM 1M). By dataset: LongMemEval-S 10 of 10 abstention flagged and 0 of 16 controls; BEAM 100K 4 of 8 and 0 of 12; BEAM 1M 5 of 8 and 3 of 12. The point precision clears 0.85 but the interval's lower bound (0.67) is under 0.75, so by the Phase 1 rule it is still not a pass, and this is an exploratory extension that cannot change the Phase 1 verdict. The change that matters is recall (0.31 to 0.73 at similar precision), which is what the abstention note needs. The answer test (the note on abstention questions plus controls) was not run: no Phase 2 time was reserved for it and the frozen rule did not select it. It is the recommended next test.
