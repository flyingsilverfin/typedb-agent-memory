# EV1: date-anchored event extraction with a strong extractor (NIGHT4 experiment 3)

Local stand-in reader and judge; directional, not AML scores. The strong extractor is Sonnet subagents (measurement only); a real entry would have to use gpt-4o-mini.

<!-- PREREG-START -->
## 1. Pre-registration (frozen before any EV1 answer was read)

**Hypothesis.** Rules find every date mention; a strong model only names the event at that date; a retrieved, sorted "Dated events" block placed before the folder helps temporal and ordering questions (UB1's oracle timeline gave +15 over the folder, its top-20 extraction +7, unresolved).

**Scope** (cost cut, BEAM 1M left out): users of DR1's analysed temporal / event-ordering / summarization questions in LoCoMo-Refined (10 users), LongMemEval-S (11), BEAM 100K (10): 31 users. Mentions: every date mention that `tam/dg1/grammar.py` finds in a non-assistant message of these users (1,520 mentions: LoCoMo 483, LongMemEval 385, BEAM 100K 652; `runs/ev1/mentions_meta.json`). Message date = anchor; interval = grammar's first..last day. DT1's resolver was not used separately (the grammar covers its absolute-date forms).

**Extractors.** One prompt (`tam/ev1/lib.py::SYSTEM`): per numbered mention give a short event phrase (<= 14 words, no date) or "none", from the sentence and its neighbours. (S) 16 Sonnet subagents, 100 mentions each, no code, JSON out. (L) qwen3:30b-a3b-instruct under the lock, temperature 0, JSON mode, 8 mentions per call.

**Sample** (`scripts/ev1_sample.py`, `runs/ev1/sample.json`): targets = temporal / ordering questions of those users: DR1's (LoCoMo 27, LME 11, BEAM100K 10) plus 13 extra LoCoMo temporal and 12 extra BEAM 100K temporal/ordering questions drawn at random (seed 20261110): 73; controls = DR1's other answerable questions of the same users (22). S1 lists as in VG1 (DR1 captures, else a fresh capture at budget 30000).

**Arms.** S1; EV-S and EV-L = S1 with a block prepended: the 15 events of the question's user with highest cosine (qwen3-embedding:0.6b, event phrase vs query-instruction question), sorted by first day, `day N · Weekday DD Mon YYYY: event (said on YYYY-MM-DD)` (ranges: `day a..b · first .. last`), day 1 = earliest line. Nothing removed. Reference only: UB1's oracle timeline R3 on the overlapping finished DR1 targets.

**Quality diagnostics (no answers).** Counts of mentions, events (non-"none"), S-vs-L agreement (both non-none; cosine of paired phrases), and a blind 60-event sample per extractor (shuffled together, labels good / partial / wrong from one separate Sonnet annotator who sees the mention, sentence and phrase but not the extractor).

**Runs.** Only questions whose arm prompts differ from S1 are run (others count as exact 0). Order = sample order (targets with a control after every second or fourth). Reader budget LoCoMo 24000 / others 12000. **Compute cap 7,000 s for the answer runs** plus the local extraction (about 2,000 s, reported separately). Finished questions only.

**Estimates and labels.** EV-S - S1, EV-L - S1, EV-L - EV-S, user-clustered 95% percentile bootstrap (10,000, seed 20261110), strata targets / controls / per dataset. HARM: targets upper bound < 0 or controls point < -3 with upper bound < 0. WIN: EV-S targets point >= +10, lower bound > 0, controls >= -3. DIRECTIONAL: point >= +10 with interval including 0, or controls < -3 with interval including 0 while targets > 0, or lower bound > 0 below +10. Else NO EFFECT. With about 25 finished targets an effect under about 15 points is not resolvable.
<!-- PREREG-END -->

## 2. Results (section 1 unchanged)

Recompute: `.venv/bin/python scripts/ev1_analyse.py --check`; rows `var/ev1/answers/{S1,EVS,EVL}.jsonl`; `runs/ev1/metrics.json`.

**Extraction (no answers).** 1,520 mentions (LoCoMo 483, LongMemEval 385, BEAM 100K 652). Events kept: S (Sonnet) 1,385 (135 "none"), L (qwen3:30b) 1,494 (26 "none"). Agreement: both "none" 15, S-only 11, L-only 120; where both wrote an event (1,374) the phrase cosine averages 0.83 (67% >= 0.8, 85% >= 0.7). Blind sample of 60 events per extractor judged by one separate Sonnet annotator who saw neither label: S good 52 / partial 7 / wrong 1 (86.7% good); L good 50 / partial 7 / wrong 3 (83.3% good). The local model is about as good as Sonnet at naming the event once the rule has found the date; it over-produces events (it rarely says "none"). Local extraction cost 826 s.

**Answers.** Only **24 of 95 questions finished** (17 targets: LoCoMo 10, BEAM 100K 7, no LongMemEval; 7 controls) because of the cap and stalls: compute counter 16,043 s, of which 12,068 s are calls that stalled in Ollama (the machine slept; every call over 400 s). Real work was about 4,000 s. The cap was not amended.

| Stratum | n | EV-S - S1 | EV-L - S1 | EV-L - EV-S |
|---|---|---|---|---|
| targets (temporal + ordering) | 17 | -3.4 [-30.2, +22.5] | -0.3 [-17.4, +17.8] | +3.1 [-12.6, +16.6] |
| LoCoMo targets | 10 | -10.0 [-50.0, +33.3] | +0.0 [-25.0, +33.3] | |
| BEAM 100K targets | 7 | +6.1 [-10.8, +32.8] | -0.6 [-23.1, +11.4] | |
| controls | 7 | -14.3 [-50.0, +0.0] | +0.0 [-42.9, +42.9] | |

UB1 oracle timeline R3 on the 11 overlapping finished DR1 targets: S1 54.2, EV-S 51.2, EV-L 54.3, R3 46.4 (R3 was run at the 30,000-token budget; not comparable in level).

**Label: NO EFFECT for both (rule as written), plainly UNRESOLVED.** With 17 targets the intervals span about +-25 points, so neither a +10 gain nor a -10 loss is excluded. Point estimates: EV-S -3.4, EV-L -0.3 on targets; EV-S -14.3 [-50, 0.0] on 7 controls (a hint of harm, not resolved). EV-L - EV-S +3.1 [-12.6, +16.6]: no sign that the strong extractor matters. The bar (EV-S >= +10, interval above 0) is not met.

**Limits.** n = 17; stalls consumed the budget; reader 12,000 tokens, so the block costs tail items; mention date = the date of the event phrase's resolved interval, rule-found only; local reader and judge; the real entry would use gpt-4o-mini.

**Recommendation.** Do not build on this evidence: the extraction itself is good (87% good, local nearly as good), but the one test of whether the timeline block helps answers is too small to resolve and shows no gain. If retried, run targets only on 60+ questions with no stalls.
