# RR1: redundancy removal (NIGHT4 experiment 1)

Local stand-in reader and judge; every number is directional, not an AML score.

<!-- PREREG-START -->
## 1. Pre-registration (frozen before any RR1 answer was read)

**Hypothesis.** Much folder noise is near-duplicate material; collapsing it frees budget and attention.

**Questions and baseline.** DR1's 136 analysed questions (LoCoMo 43, LongMemEval-S 31, BEAM 100K 30, BEAM 1M 32; BEAM 62 is the primary stratum, LoCoMo+LME 74 the harm stratum). Baseline S1 = the service's current default rendering (TAM_DATES on): DR1's served TAM_DATES-only captures (`var/dr1/items/DATES.jsonl`, 100 items per question, budgets 30000 / 24000 at the service). Reader qwen3:30b-a3b-instruct-2507-q4_K_M, judge qwen3:14b-q8_0, Tier 1 prompts, temperature 0. **Reader budget: LoCoMo 24000, others 12000 tokens** (the reader keeps the first items that fit; chosen to cut prefill cost about 2.5x so the sample is larger; PR1 found top-k cuts to be neutral, so the S1 baseline is little affected). Items are the served list as items; an "item" is the unit of clustering (a window or a single message).

**No-reader diagnostic (run before this freeze, `runs/rr1/diag.json`, `scripts/rr1_diag.py`).** Embeddings: qwen3-embedding:0.6b of the item text without date prefix and `[= ...]` annotations, first 1500 characters. Greedy clustering in rank order: an item joins the highest-similarity earlier representative if cosine >= threshold. Share of the read folder's tokens held by non-representative items: BEAM 4.6% / 0.9% / 0.07% at 0.85 / 0.90 / 0.95; LoCoMo 3.7 / 0.5 / 0.05%; LongMemEval 1.1 / 1.0 / 0.0%. Under 10% at every threshold, so by the rule only **one reader arm** is run. (Over the whole 100-item list BEAM 1M reaches 12.7% at 0.85, but the reader sees only the first part.)

**Offline arm view (no reader; `runs/rr1/offline.json`, `scripts/rr1_items.py`), used to pick the arm.** Evidence kept (Tier 0, share of gold evidence messages inside the read folder): S1 BEAM 0.632, LoCoMo+LME 0.978; a@0.85 0.635 / 0.934; a@0.90 0.660 / 0.971; a@0.95 0.632 / 0.978; MMR (c, lambda 0.7) 0.619 / 0.941. Prompts that change: a@0.90 24 BEAM, 25 other. The arm with the best BEAM evidence and no material LoCoMo+LME loss is **(a) at cosine 0.90**: keep the top-ranked member of each cluster, drop the rest, the reader's budget refills from the following items of the same 100-item list (deeper candidates than 100 are not requested). Arms (b) note and (c) MMR are built and reported offline but are **not run** through the reader.

**Arms run.** S1 and RR1a90 only. A question whose reader prompt is identical under both arms is not run (same prompt, temperature 0, same answer: its paired difference is exactly 0 and counts as a question in n). Run order: changed BEAM questions first, then LongMemEval, then LoCoMo, in sample order; compute cap **4,500 s** (checked per chunk of 2); the analysis uses the questions finished; an unfinished question is excluded and counted.

**Estimates.** Paired RR1a90 - S1, x100, user-clustered 95% percentile bootstrap (10,000 resamples, seed 20261110): BEAM, LoCoMo+LME, per dataset, and on the changed prompts only. Also folder tokens and evidence kept (offline, all 136).

**Bar and labels (harm clause first).** HARM: BEAM upper bound < 0, or LoCoMo+LME point < -3 with upper bound < 0. WIN: BEAM point >= +8, lower bound > 0, LoCoMo+LME point >= -3. DIRECTIONAL: BEAM point >= +8 with interval including 0, or LoCoMo+LME point < -3 with an interval including 0 while BEAM > 0, or BEAM lower bound > 0 below +8. Otherwise NO EFFECT. The experiment cannot resolve a true effect below about 8 points: at most 24 BEAM prompts change, so even a 20-point gain on every changed question moves the BEAM mean by about 8.

**Compute.** Model compute = load + prompt evaluation + generation of uncached calls (docs/CO1.md Amendment 1), `runs/rr1/compute.json`.
<!-- PREREG-END -->

## 2. Results (analysis run after the cap; section 1 unchanged, check with `scripts/night3_prereg.py check rr1`)

Recompute: `.venv/bin/python scripts/rr1_analyse.py --check`; rows `var/rr1/answers/{S1,RR1a90}.jsonl`; metrics `runs/rr1/metrics.json`.

* The cap (4,500 s; used 4,582 s: S1 2,412 s, RR1a90 2,171 s) stopped the run after 42 of the 49 changed prompts: all 24 BEAM, 3 LongMemEval, 15 of 22 LoCoMo; 7 LoCoMo changed prompts are unfinished and excluded. The 87 unchanged questions count as exact 0.
* RR1a90 - S1: BEAM **+2.4 [+0.1, +5.5] (n 62, 24 changed prompts run)**; LoCoMo+LME +0.0 [-4.1, +4.3] (n 67, 18 changed prompts run); BEAM 100K +0.6 [-0.3, +2.3] (n 30, 11 changed prompts run); BEAM 1M +4.0 [+0.0, +9.1] (n 32, 13 changed prompts run); on the 42 changed prompts +3.5 [-4.3, +11.2] (n 42, 42 changed prompts run) (S1 46.9, RR1a90 50.5; 7 of 42 scores differ).
* **Label (rule applied as written): DIRECTIONAL** (BEAM lower bound above 0, point far below the +8 bar). In plain words: **a small effect, +2.4 points on BEAM; no harm on LoCoMo+LME (0.0, interval -4.1..+4.3).** The bar of +8 is not met and could not be met: at most 24 BEAM prompts change, and duplicates are only 0.9% of the read folder's tokens at cosine 0.90 (4.6% at 0.85).
* Not run through the reader (offline numbers only, `runs/rr1/offline.json`): (b) the restated-N note changes about the same prompts as (a); (c) MMR (lambda 0.7) changes 74 prompts and lowers offline evidence kept (BEAM 0.619 vs 0.632 S1; LoCoMo+LME 0.941 vs 0.978), so it is unpromising.
* Limits: item-level clustering only (a duplicate sentence inside a window is not found); refill uses the same 100-item list; reader budget 12,000 (not 30,000) tokens; local reader and judge; single run.

**Recommendation.** Do not build it: near-duplicate removal frees under 5% of the folder and moves BEAM by about 2 points. Evidence kept does not fall at cosine 0.90, so it is safe, but not worth the work for the owner's bar.
