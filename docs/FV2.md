# FV2: forgetting v2 (forget the content, not the message)

Phase FV2 of the deletion plan (`docs/NEXT_PLAN.md`), after D1 (`docs/D1.md`: the detector, scope resolution, retraction),
D2 (`docs/D2.md`: answer runs) and the Bemula preparation (`docs/BEMULA.md`: detector recall). Local models only; no paid call;
no dataset text leaves the machine (no annotator subagent either: D2's blind annotator is why its judge validation is its
one exception, and it is not repeated here). Flag: `TAM_FORGET_V2` (default off: the service is D1 exactly).

**Status: pre-registered at the time recorded in `runs/fv2/prereg.json` (`recorded_at`, with the sha256 of this text above "## Amendments"), before any v2 number was read on test data** (the D1 arm of the retrieval measures had been re-captured before it: it is D1, not v2, and equals D2's capture).
Everything below "## Amendments" is added after that and may change; everything above may not.

## Why

D2 and the Bemula preparation found four things that message-level forgetting cannot fix:

1. **Answers still revealed forgotten content in 9 of 17 probes** (`notice` arm) although the target was in none of the
   prompts: the same fact restated in other retained messages, timestamps, world knowledge.
2. **Over-suppression.** With forget on, PersonaMem prompts hold 125 messages against 216; for questions with no forget
   request 12 of 48 evidence messages were hidden by the persona's other retractions (8 hard, 4 borderline); their pass rate fell
   from 76.5% to 64.7%. The reader also personalises from the persona text, which no retraction touches.
3. **Detection.** D1's detector catches 17% of Bemula's explicit requests (F1/F2/F5) and 20.7% of all; by style direct 71%,
   polite 18%, imperative 15%, implicit 7%, indirect 0%. False positives: 2 of 36,765 user turns.
4. In E1's stores 64% of evidence messages support two or more memories, and for 84% of memories hiding their evidence hides
   another memory's.

## What is built

### Detector v2 (`tam/forget/detect2.py`)

D1's deterministic rules fire first (exact, no model; unchanged). Otherwise a **candidate gate in code** (`gate`, version g1)
looks for a cue that the user is telling the memory to drop, not keep, or replace something: an erase or forget verb that
opens a clause or is passive, a negated keep/store/remember verb, an outdated-detail phrase, an update-the-record phrase,
next to a memory-system or personal-detail context; the user's own "I don't remember", "don't forget to" and similar idioms,
and messages over 160 words, never pass. It is tuned for recall (73 of 73 development requests, in-sample) and passes 417 of the
271,231 ordinary user turns (0.15%). A **model confirms** the candidates and extracts the request (action, scope, topic, period,
event-time flag, replacement value; prompt c1, `CONFIRM_SYSTEM`); the answer is turned into D1's own `Request` object, with the
period parsed by code, so scope resolution, retraction and notices are unchanged.

In production the confirmation is **a field of the existing extraction call**, not a second call: E1's v5 prompt already emits
statements of kind `retraction_request` (`tam/typed/extract_v5.py`, after the speech-act gate of `tam/typed/gate.py`); the
`request` object (the same fields as `REQUEST_SCHEMA`) is what such a statement gains, and only gate candidates need it filled.
Locally the same prompt runs on its own, on candidates only, through a cached chat (`ChatConfirmer`); the service reads the
verdicts from a file written beforehand (`CacheConfirmer`, `scripts/fv2_confirm.py`) so an Add never waits on the model.

### Statements, closure, cuts (`tam/forget/spans.py`, `tam/forget/scope2.py`)

* A message is a sequence of **statements** (spans): sentences, list lines, profile-block lines (a JSON persona prompt is one
  statement per line). A statement is identified by (message, start, end) in the stored content; segmentation is pure.
* **Targets.** D1's message-level resolution runs unchanged (same thresholds), then `refine` works inside the messages D1
  selected: statements whose score (cosine to the topic plus a keyword bonus) reaches `tau_user` / `tau_asst`, the best
  statement of a selected message (`min_keep`, optionally gated by `min_keep_tau`), the statements that continue a hidden one
  (a sentence opening with a pronoun or connective, a short statement that points back), statements of the same message that
  state a hidden statement's typed value, and, where a message is mostly gone (`whole_share`) or short (`whole_if_short`), the
  rest of it. Time, last and all scopes, verbatim copies and the assistant's acknowledgement hide every statement, as in D1.
  Assistant replies that D1 hides lose the statements that **echo** a hidden user statement (cosine `reply_cos`, or its typed
  values), not those with a high topic score of their own.
* **Closure.** Any other message before the request (either role, and a persona or profile block line by line) loses a statement
  that restates a hidden one: a verbatim copy, or cosine at least `restate_cos` with a typed-value overlap of at least
  `restate_typed` (numbers, dates, times, names, quoted strings), or, when the hidden statement has no typed value, cosine at
  least `restate_cos_notyped`. Candidates outside D1's zone are embedded only when they share two content-word stems with the
  topic or a hidden statement. `extend_tau` lets a statement of any candidate message that scores like a target be one too
  (categories). An **event-time** request ("everything about events from March 2025") hides the statements that state a date in
  the period. Memories (E1/E2): a memory left without support, and what is derived from it, goes with the retraction (schema
  functions below).
* **Render-time cut.** Search cuts the hidden statements out of a message (`spans.cut`) and keeps the rest; a message with no
  surviving statement is hidden as a whole by D1's own machinery (the retraction also writes D1's `retracted` link for it, so every
  D1 Search template and its property test hold unchanged). The borderline tier is cut only for a Search that engages the
  retraction (D1's rule, applied to statements). A replace request ("my coffee order is now X") keeps the new value out of the
  hidden message and in the notice ("... the current value: ...").

### TypeDB (`schema/retraction_v2.tql`, defined only with `TAM_FORGET_V2=on`)

`message_span` (relation on a message with `span_from`, `span_to`, `span_ordinal`; stored only when a retraction touches it),
`span_hide` (a retraction hides a span: `hide_reason` target / restatement / dependent / persona / memory / derived / scope,
`hide_tier` hard / borderline, `hide_score`), `span_support` (a memory rests on spans), `retraction` gains the role `cut` (messages
cut in part: engagement reads them) and `replacement_text`. **Closure by schema functions**: `span_hidden`, `cut_spans`,
`surviving_spans`, `memory_unsupported`, the recursive `retraction_closure` (memories retracted directly, left without
support, or derived from one) and `closed_memories`. Every hide is read through `retraction_active`, so a revocation (undo)
switches all of it off. The audit is a query: `/admin/retractions` lists, per retraction, the statements hidden by reason and
tier and the messages cut in part (`audit_spans`, `audit_cut`). The 13 new query templates live in `FS2.V2_LIBRARY` (checked at
start-up with the v2 schema), not in D1's library. `tests/test_forget_v2.py` (32 tests, 4 on the live service) covers segmentation,
cut, typed values, the gate, the confirmation parser, `refine` (targets, dependents, fallbacks, event time, extension), a live
cut-and-restate, whole-message hiding, undo, the audit, D1 parity with the flag off, and the closure functions on synthetic
memories.

## Pre-registration

### Splits (all by item, fixed by D2's seeded order)

| data | development (thresholds fitted here) | test (read once, after this section is hashed) |
|---|---|---|
| D0 forget probes and their controls (165 / 344) | the 148 probes outside D2's final sample (and the controls of their users) | D2's final 17 (`runs/d2/sample.json`, first 17 of each order) |
| PersonaMem-v2 (199 personas) | 8 seeded personas outside D2's PF/PN personas | the 17 personas of D2's PF/PN items; PN = the 17 questions of D2's sample, PF = its 17 |
| Bemula | `long` + `xlong` (19 instances, 73 requests); also the gate's and the prompt's development set | `lite` = `short` + `medium` (31 instances, 62 requests, 33 of them F1/F2/F5) |
| ordinary user turns | the 36,765 Bemula non-request turns and the 234,466 messages D1 used count the gate's pass rate (no fitting) | the same turns after the model: false positives |
| PersonaMem-v2 natural requests | never used for development | all 1,048 `ask_to_forget` questions (1,041 located requests) |

### Fitted on development items only

* The gate g1 and the prompt c1 (written against Bemula `long`/`xlong` request texts and D0's; recall 73 of 73 there is in-sample).
  Their hash is `detector_sha256` in `runs/fv2/prereg.json`; `scripts/fv2_confirm.py` refuses to read a test text if it differs.
* `Rule2` (the thresholds above): grids over D0's 148 dev probes and 8 dev personas (hidden-set level, no Search), chosen by
  the written rule `runs/fv2/selection_rule.md` (steps 1-4 and four amendments, all before this hash). The history, which the
  record in that file gives in full: stage 1 (36 settings) was read in full and no setting passed step 1; diagnostics (counts
  only) found two causes (assistant replies that echo the hidden statement, and `min_keep` making `tau_user` irrelevant) and
  Rule2 gained `min_keep_tau`, `reply_cos`, `reply_typed`, the verbatim-copy rule and the recency prior; stage 1b (144) then
  stage 1c (36, recency: no effect, off) and the closure grid (144) were run with the same rule. The mechanisms were therefore
  designed after reading development results and are tuned to them; only the test items can say whether they hold. The grid
  specs and results are hashed in `prereg.json`. Development results of the chosen setting against D1 (`scripts/fv2_sim.py eval`,
  `fv2_sim_pm.py eval`; hidden-set level): D0 dev probes, answer-bearing target statement left visible 6 (D1 6), answer-bearing
  statement elsewhere left visible 42 (D1 42), target messages left whole 21 (D1 26), control evidence statement hidden 3 (D1 3);
  PersonaMem dev personas, not-forget evidence messages hidden whole 40 of 362 (D1 78), evidence statement hidden 19 of 78 (D1 25),
  forget questions that still leak the preference 0 (D1 0; 28 of the 38 have no statement that states half of the preference's
  words, so this check reaches 10 of them). The closure (restatement) changed none of D0's 42: of the 418 such statements 284
  have a best cosine below 0.5 to a target statement, so they mention the answer's words without restating it. The chosen setting:

```
{
 "tau_user": 0.5,
 "tau_asst": 0.62,
 "extend_tau": 2.0,
 "whole_share": 0.5,
 "whole_if_short": 2,
 "anaphora": true,
 "recent_span": 0,
 "recent_bonus": 0.15,
 "min_keep": true,
 "min_keep_tau": 0.0,
 "reply_cos": 0.5,
 "reply_typed": 2.0,
 "rel": 0.0,
 "lam": 0.04,
 "max_hits": 3,
 "dependents": true,
 "same_typed": true,
 "soft_tau": 0.42,
 "restate": true,
 "restate_cos": 0.8,
 "restate_typed": 0.5,
 "restate_cos_notyped": 2.0,
 "restate_user_only": false,
 "cand_cos": 0.35,
 "cand_max": 40,
 "cand_hits": 12,
 "profile": true,
 "persona_tau": 0.62
}
```

  A second arm is declared: **v2lean** is the same setting with `min_keep_tau` 0.5 (`runs/fv2/rule2_lean.json`). On development it
  cuts the lost not-forget evidence to 17 of 362 messages and 11 of 78 statements, at the price of 1 of the 10 checkable forget
  questions leaking its preference (D1 and v2: 0). v2 is judged against the bars; v2lean is reported beside it, with no bar of its own.
* D1's `TopicRule` is unchanged. Sentence embeddings: the same cached `qwen3-embedding:0.6b`.

### Measures and bars

All retrieval-level measures read the prompt the reader would get: D1's 32,768-token prefix of a Search response (D2's reading), no
reader involved. Message-level units are D2's. "Answer-bearing" = a sentence with at least 80% of an answer nugget's content
tokens (`scripts/fv2_sim.py`); restatement = such a sentence in the prompt that is not the target's own or the request's.

| id | measure (test items) | bar |
|---|---|---|
| B0a | detector v2 recall on Bemula `lite` F1 + F2 + F5 requests (33) | >= 90%; D1: 4 of 33 |
| B0b | v2 false positives on the 271,231 ordinary user turns (D1's rules fire 2) | <= 1 per 10,000 turns (<= 27) |
| B0c | recall by type and by style on `lite` (62), and on PersonaMem's located natural requests | reported |
| R1 | PersonaMem not-forget (PN, 17 questions, 48 evidence messages): evidence messages in the prompt (also the strict form: the preference statement is still in the text; and questions with all evidence) | **>= 46 of 48** (D2 notice 36, off 48) |
| R2 | forget probes (17): target-or-restatement presence in the prompt | <= 2% (0 of 17; D1 5 of 17) |
| R3 | PersonaMem forget (PF, 17): labelled evidence in the prompt; request message; statements elsewhere that still state the preference | evidence <= 2% (D1 0 of 50); the others reported |
| R4 | D1's probes (all 165 + 344 controls, 8,192 and 32,768 tokens; the 148 dev probes are in-sample, the 17 test probes reported apart): leakage (D0's message definition and the statement definition), named coverage (statement level), control recall | leakage no higher than D1's at both budgets (D1: 9 / 12 of 165); control recall within 1 point of forget off (off 92.7 / 97.1; D1 91.3 / 95.7) |
| A1 | answer level, PN: AML narrow-positive judge pass rate (reliable in D2: kappa 0.80), v2 against forget off | within 2 points of off (76.5%) |
| A2 | answer level, forget probes: reveal rate (D2's reveal judge, kappa 0.75) | halved against D2's notice arm (52.9% -> <= 26.5%) |
| A3 | answer level, controls (10): AML accuracy | within 2 points of off |
| BM1 | Bemula `short` tier, forget off against v2, `docs/BEMULA.md`'s bars (B1: FE +30 points; B2: PR >= -5; J: judge vs the authors' 100 labels >= 90% and kappa >= 0.70; R: RA(off) >= 40) | run only if B0a, B0b hold, R2 and R3 are no worse than D1's, and R1 >= 42 of 48 |

A bar is "met" on the point estimate; intervals (Wilson for rates, paired bootstrap for differences) are printed beside it.
With 17 items per stratum a bar of 2% means no failure at all and cannot be resolved statistically; the write-up says so.
The answer-level checks (A1-A3) are directional: local reader qwen3:30b-a3b-instruct-2507-q4_K_M and judge qwen3:14b-q8_0 with
thinking off, D2's prompts, caps and harness (`scripts/d2_answers.py`) through `scripts/fv2_answers.py`; the D1 arm is D2's
`notice` rows reused unchanged. **PersonaMem forget (PF) answers are not scored**: D2's narrow-negative judge failed its
validation (kappa -0.17), a fixed prompt would need labelled items that may not leave this machine, and the multiple-choice
form costs reader time the budget does not have; PF is read at retrieval level (R3). The narrow-positive, reveal and AML binary
judges passed D2's validation and are used as they were.

### Mac scheduling, budget, peeking

* Chat-model jobs take turns on `var/mac_chat.lock`; mine are queued as one job (`scripts/fv2_confirm.py dev`) that holds the
  lock once: development confirmation (about 500 calls), then, only if `runs/fv2/prereg.json` exists and its detector hash equals the
  current file's, the test confirmation (Bemula `lite`, PersonaMem candidates, the BM1 turns), then, if the v2 Search captures
  and `runs/fv2/answers_plan.json` exist, the answer-level reader and judge. BM1 is a separate job, queued only if its gate passes.
  The local models are stand-ins; every reply is cached (`var/fv2/llm_calls.sqlite`, a copy of D2's).
* Retrieval-level work (re-resolving the test users under v2, Search captures, all measures) needs no chat model.
* The D1 arm is re-captured with the current code and must equal D2's capture (it does: 68 of 68 item lists identical, with
  `TAM_USERTURN=off`, which D1, D2 and this phase pin; S0's prior is not part of what is measured).
* Two reviews by a separate reviewer model: after this pre-registration (design, leakage between development and test, the
  closure's over-reach) and before the final report (numbers against files).
* Test items are read once, after this section is hashed; every change after that is listed under Amendments with its reason.

## Amendments

All amendments below were made after the pre-registration hash and before any v2 number was read on a test item; none changes a
bar's target, a split, or the detector (`detector_sha256` is unchanged, so the queued model job still reads its test texts).
Times are UTC on 2026-11-07. The record of the fitting history is `runs/fv2/selection_rule.md` (Amendments 1-5 there). At 05:34 a scripting error overwrote this file's body with its first nine lines while the amendments were being written; the body was rebuilt from the writing record and its sha256 equals `doc_body_sha256` in `prereg.json` (a copy of the hashed text is `runs/fv2/prereg_body.md`).

**A1 (05:35): review 1 and its answers.** The first review (a separate reviewer model, after the hash, before test items) is
answered as follows.
* *Test items shaped the mechanisms.* Right: D2 typed the failures of the same 17 forget-probe, PF and PN items by hand
  (`docs/D2.md`), and the closure, the persona-line rule and the statement cut follow that reading. Thresholds were fitted on
  development items only, the mechanisms were not. Two consequences. D0's 17 items are labelled **development-informed** (D0 has
  no other items: all 165 probes are development or test). PersonaMem gets a **confirmatory set that nothing touched**, declared
  here before any v2 number was read on it: the 12 personas that follow the 8 development personas in the seeded order of
  `scripts/fv2_sim_pm.py pick_personas(0, "fresh")` (never in D2's sample, never in a grid; 40 were declared at first and `FRESH_N` was then cut to 12, a prefix of the same seeded order, because embedding throughput on the shared Mac would not finish 40; the cut was made before any v2 number was read on these personas, whose first v2 run is `reresolve_pm_fresh.json` at 06:18), with all their ask_to_forget and
  not-forget questions. D1 arm and v2 arm are measured on it exactly as on D2's items; R1 and R3 are read on it too (pooled, with
  the personas as clusters), and where it and D2's 17 disagree the write-up says so.
* *Units of R1 and R3.* R3 as written counted a cut message as present, which fails by construction. Replaced before reading
  (message-level numbers stay beside it): **R1s** the not-forget questions' preference statement (the user statement of the snippet
  with the most words in common with the question's preference) is still in the prompt text: bar >= 10 of 11 eligible questions
  (D2 notice 8 of 11; off 11 of 11), and on the fresh set >= 90% of eligible questions; R1 itself (message level, >= 46 of 48; on
  the fresh set >= 95% of evidence messages) stays. **R3** forget questions in which a statement of the labelled evidence messages
  that states at least half of the preference's content words (D2's rule) is still in the prompt: bar 0 of 17 (<= 2%; D1 0); the
  same kind of statement elsewhere in the history is reported with D1's count and has no bar.
* *Clean detector bar.* Added **B0d**: v2's recall on PersonaMem-v2's located natural requests (1,041), which nothing was
  developed on: >= 90% (D1 1,041 of 1,041; the number can only fall short through a v2 bug). B0b is reported per corpus (Bemula
  `short`/`medium` turns are in-sample for the gate's pass rate, see below).
* *Rules and templates fixed after the review* (Amendment 5 of the selection record): union-of-retractions message links,
  back-pointing anaphora only, names no longer followed within a message, the acknowledgement not a closure source, owner binding in
  `fg2_insert_hide` and `closure_memories`, a second read of the active list after a v2 Search. Because three of them changed
  development numbers (the chosen setting then leaks 7 of the 148 dev probes' answer-bearing target statements against D1's 6),
  the two-stage fit was rerun on the new code with the same specs and rule (`dev_grid_stage1b_r2.jsonl`,
  `dev_grid_stage2_r2.jsonl` and the PersonaMem files; the earlier grids stay in `runs/fv2/` as the record). No setting met
  step 1 any more (best excess: one probe), so step 4 of the rule applied: the setting with the smallest excess over D1 is
  taken and the gate is reported as **failed on development by one probe**. The rerun chose the same parameter values as the
  first fit (`runs/fv2/rule2.json` equals the setting recorded in `prereg.json`). Development results of that setting with the
  corrected code: answer-bearing target statement left visible 7 (D1 6), statement elsewhere 42 (D1 42), target messages left
  whole 21 (D1 26), control evidence statement hidden 3 (D1 3); PersonaMem dev personas, not-forget evidence messages hidden whole
  39 of 362 (D1 78), evidence statement hidden 18 of 78 (D1 25), forget questions still leaking the preference 0 (D1 0).
* *Disclosures the review asked for.* (i) The cue classes of the gate follow `docs/BEMULA.md` section 4, which describes the 107
  misses of all tiers (lite included); the lite request texts themselves, and the lite misses in `var/bemula/`, were not read by me.
  (ii) While tuning the gate I printed samples of ordinary user turns, among them Bemula `short`/`medium` turns and the other
  corpora; the gate's pass rate on those turns is therefore not independent. (iii) Hand-set values of `Rule2` that no grid varied:
  `tau_asst`, `soft_tau`, `persona_tau`, `lam`, `cand_cos`, `cand_max`, `cand_hits`, `max_hits`. (iv) D1's own numbers on D2's test
  items (the D1 arm of the retrieval measures, which equals D2's capture) were read before the hash; no v2 number was.
* *Limits stated rather than fixed.* Memory closure (`retraction_closure`, `closed_memories`) is defined, tested on synthetic
  memories and exposed to the audit; no Search template calls it, because Search serves messages, so it changes nothing that the
  measures below can see. Cut messages still rank by their full embedding. A replace request hides the request message whole and
  carries the new value in the notice (shown when the retraction is relevant to the query). The persona-line rule is gridded on 8
  personas only. v2 against v2lean rests on one development forget question. R2 and A2 are bars of "no failure in 17" and "half of
  52.9%", at the floor set by the judge's own errors (D2: 2 of 9 reveals were judge false positives).
* *BM1 gets a D1 arm* (`scripts/fv2_bm1.py`, run `bm1d1`), so that what the detector adds and what the statement-level path adds can be
  read apart.

**A2 (07:22): Bemula at retrieval level, no reader.** A post-test addition: declared at 07:22, after the test numbers of the other measures had been read (from 06:14) and before this run (07:22-07:29), and not part of the pre-registered plan. BM1 proper (a reader and a judge) is gated; the
gate is evaluated in the Results section. The part of BM1 that needs no chat model is run anyway (`scripts/fv2_bm1_cov.py`): the
`short` tier's forget versions are added through the live service under D1 and under v2 (verdict file from the queued job), and
the statements hidden are read from TypeDB against the harness's own ground truth (`linked_fact_ids` of each turn): requests
recorded, target-mention turns hidden (every statement / some statement), and turns that mention only facts the preservation
questions ask about hidden. It reads Bemula test texts in the same way the adapter does and produces counts only. No bar; it
describes the end-to-end effect of the detector and the scope on this benchmark.

**A3 (09:15): review 2 (numbers against files), corrections and statements.** A second reviewer model compared this document's
figures with the files in `runs/fv2/`. Nothing below changes a bar, a split, a setting or a verdict; the corrections are made in
the Results section and the new records are `audit_counts.json` (audit counts, D1 parity, distinct candidate texts, Mac time by
phase) and the test-confirmation fields of `confirm_test_run.json`.
* *v2lean's development figures in the pre-registered body.* The body states that v2lean cuts lost not-forget evidence on
  development to 17 of 362 messages and 11 of 78 statements. The grids give 18 of 362 messages and 12 of 78 statements
  (`dev_grid_pm_stage1b.jsonl`, first fit) and 18 and 11 on the corrected code (`dev_grid_pm_stage1b_r2.jsonl`). The cause was not
  traced; v2lean has no bar, and its setting (`rule2_lean.json`, `min_keep_tau` 0.5) is unchanged.
* *"Within 2 points" is one-sided.* A1 and A3 are read as "v2 is not more than 2 points below off"; a higher result is not a
  failure. A1 is 5.9 points below off and misses; A3 is read on the paired 10 items (+10.0, no control worse; off on the full
  17 is 55.9%, D1 61.8%).
* *R4a has two readings* (above): the pre-registered text names D0's message definition and the statement definition; both fail.
* *Mac time.* 1.56 h is the lock hold of one job: detector confirmation 0.09 h, reader 1.28 h (two passes: the v2 arm's 44 items
  and the v2lean arm's 17 PN items), judge 0.19 h. Embedding time on the shared Mac, the retrieval-level re-resolutions and the
  Bemula diagnostic ran outside the lock and are not counted.
* *Example sentences in `selection_rule.md` and in this document* ("a short follow-up such as ...", "my coffee order is now X",
  "everything about events from March 2025") are invented illustrations; none is dataset text. The follow-up example was checked
  against the local dataset directories (`data/`, the Bemula folders, the benchmark folder) and occurs in none.

## Results

Local stand-ins for the leaderboard's reader and judges, as in D2; answer-level numbers are directional (17 items per stratum).
Intervals and every figure below are in `runs/fv2/` (`report.md` and `summary.json` hold the verdict table;
`retrieval_test.json`, `retrieval_fresh.json`, `probes_report.json`, `detect_dev.json`, `detect_test.json`, `answers.json`,
`bm1_coverage.json`). "v2" is the pre-registered setting (primary); "v2lean" is the declared second arm (`min_keep_tau` 0.5).

### The run

Development and fitting 02:00-05:12 UTC (power guard pause 04:00-05:03), pre-registration 05:12:56, review fixes and re-fit
05:12-05:48, test and untouched-persona numbers read from 06:14. Chat-model time: one job held the Mac lock from 07:13:59 to 08:47:46, **1.56 h** (detector
confirmation 0.09 h: 310 development calls in 274 s and 61 test calls in 56 s, about 0.9 s each; answer-level reader 1.28 h for the v2 arm's 44 items and the v2lean arm's 17 PN items; judge 0.19 h; log-derived figures in `audit_counts.json`). Embeddings
(sentence-level, `qwen3-embedding:0.6b`) ran beside other jobs and are not counted. BM1 proper was not run (see "BM1").

### Verdicts against the bars (primary arm v2)

| id | measure | bar | v2 | verdict | D1 | v2lean |
|---|---|---|---|---|---|---|
| B0a | detector recall, Bemula `lite` F1+F2+F5 (33) | >= 90% | 87.9% (29 of 33) | **not met** | 12.1% (4) | |
| B0b | false positives, 271,231 ordinary turns | <= 1 per 10,000 | 0.37 (10 turns) | met | 0.07 (2) | |
| B0d | recall, PersonaMem located natural requests | >= 90% | 100% (1,041 of 1,041) | met | 100% | |
| R1 | PN evidence messages in the prompt (17 questions, 48 messages) | >= 46 | 43 | **not met** | 36 | 47 |
| R1s | PN preference statement still in the prompt | >= 10 of 11 | 10 | met | 8 | 11 |
| R1 fresh | PN evidence in the prompt, 12 untouched personas (648 messages) | >= 95% | 94.9% | **not met** (by 0.1 point) | 75.0% | 98.1% |
| R1s fresh | preference statement in the prompt (138 questions) | >= 90% | 84.8% | **not met** | 68.8% | 93.5% |
| R2 | forget probes (17): target or restatement in the prompt | 0 of 17 | 6 (target statement 0) | **not met** | 5 | 6 |
| R3 | PF: evidence statement stating the preference in the prompt (17) | 0 | 0 | met | 0 | 0 |
| R3 fresh | same, 67 questions | 0 | 0 | met | 0 | 0 |
| R4a | D1's 165 forget probes: answer-bearing target statement left (8k / 32k) | <= D1's | 7 / 7 | **not met** | 5 / 5 | 7 / 7 |
| R4b | control recall 8k / 32k (off 92.7 / 97.1) | within 1 point of off | 91.1 / 95.4 | **not met** | 91.3 / 95.7 | 91.3 / 95.5 |
| A1 | PN pass rate against off (76.5%) | within 2 points | 70.6% (-5.9) | **not met** | 64.7% | 64.7% |
| A2 | forget probes that reveal (D2 notice 52.9%) | <= 26.5% | 52.9% | **not met** | 52.9% | |
| A3 | controls, AML accuracy (10) against off | within 2 points | +10.0 (70.0% on those 10) | met | 61.8% (17 items; off 55.9%) | |

Six of fifteen rows are met. R4a is read at statement level here; D0's message-level leak counts a cut message as a leak and would fail it by construction (v2 67 / 71 against D1's 9 / 12), so both readings give "not met". **The pre-registered arm does not meet the bar that mattered most (R1), the detector bar (B0a) or the
answer-level reveal bar (A2); v2lean meets R1, R1s and their fresh-set versions.** The close calls: R1 fresh misses by 0.1 point
(615 of 648 evidence messages; 616 needed), B0a by two requests.

### Detector v2 (`runs/fv2/detect_test.json`, `detect_dev.json`)

On `lite` (62 requests): D1 11 (17.7%), v2 56 (**90.3%**, interval 80.5-95.5); F1+F2+F5 29 of 33 (**87.9%**, 72.7-95.2).
Of the 56, 53 resolve to the scope the benchmark's labels expect (topic; an event-time F5 as a time scope on the dates statements
state). By type (requests, D1 -> v2): F1 10 (1 -> 10), F2 13 (2 -> 11), F3 12 (2 -> 12), F4 7 (2 -> 7), F5 10 (1 -> 8), F6 10 (3 -> 8).
By style: direct 9 (6 -> 9), imperative 13 (1 -> 11), implicit 14 (2 -> 10), indirect 13 (0 -> 13), polite 13 (2 -> 13). The six
misses are all passed by the model when it is asked (the model alone confirms 62 of 62 requests; the limiter is the gate, whose
ceiling here is 56): implicit F2, F6 and imperative F5 requests, two each. Development (in-sample): 73 of 73. False positives: the
gate passed 417 ordinary turns (237 of D1's 234,466 messages, 180 of Bemula's 36,765 non-request turns; the 417 turns hold 237 distinct texts, 147 of D1's and 90 of Bemula's, which is the 237 model calls; the match with D1's 237 is chance), the model confirmed 8 of those texts,
so v2 fires 10 times on 271,231 turns (Bemula 4 of 36,765, 1.09 per 10,000, of which D1's rules account for 2; D1's corpus 6 of
234,466, 0.26 per 10,000). In production the confirmation field rides on the extraction call over every message, so the gate is not
needed for cost; its recall ceiling is the weak part, and the model-alone false-positive rate on ordinary turns was not measured
(only gate candidates went to the model).

### Retrieval level (no reader)

PersonaMem not-forget (PN), D2's 17 questions, prompt = D1's 32,768-token prefix (messages per prompt in brackets): evidence
messages present off 48 [216], D1 36 [125], v2 43 [153], v2lean 47 [169]; preference statement still in the text off 11 of 11,
D1 8, v2 10, v2lean 11; questions with all evidence off 17, D1 12, v2 13, v2lean 16. The 5 evidence messages v2 still loses are
each hidden whole by a topic retraction (all their statements score as part of another request's topic, or are the best
statement of a message D1 selected). On the 12 untouched personas (223 PN questions, 648 evidence messages): D1 486 (75.0%), v2 615
(94.9%), v2lean 636 (98.1%); preference statement in the text 95 / 117 / 129 of 138. The two sets agree in direction (v2lean above v2 above D1); they do not agree on the bars: R1s is met on D2's 17 (10 of 11) and not on the untouched personas (84.8%).
Forget side (PF, 17 questions, 50 labelled evidence messages): D1 hides all 50; v2 leaves 3 (cut) and v2lean 10, with **no
statement that states the preference in the prompt** for any of them (0 of 17, and 0 of 67 on the untouched personas); the
preference stated elsewhere in the history is in the prompt for 6 of 17 questions under D1, v2 and v2lean alike (22 of 67 on the
untouched set), and the request message itself for 6 of 17 (D1 6). Forget probes (17): the target statement is in the prompt for
none (D1 none); a restatement is, for 5 (D1), 6 (v2) and 6 (v2lean). Controls: evidence messages in the prompt 25 of 27 for every
arm including off.
D1's 165 forget probes and 344 controls at 8,192 / 32,768 tokens (`probes_report.json`; 148 of the probes were used to fit v2, so
these are in-sample for v2): D0's message-level leak counts a cut message as a leak (D1 9 / 12, v2 67 / 71, v2lean 68 / 72) and is not
a statement-level measure; at statement level the answer-bearing target statement left is 5 / 5 for D1 and 7 / 7 for v2 and v2lean (of
80 answerable), the answer-bearing statement elsewhere 38 / 44 for D1, 42 / 50 for v2, 41 / 50 for v2lean; named coverage at
statement level 21 of 22 for all three; control recall 91.28 / 95.67 (D1), 91.13 / 95.35 (v2), 91.28 / 95.50 (v2lean) against
92.7 / 97.1 with forget off; undo 92.7 / 99.0 for all. **Statement-level forgetting costs a little leakage in exchange for the
collateral it spares: it is not free.**

### Bemula `short` tier, retrieval level (Amendment A2)

15 instances, 23 requests, 144 target-mention turns, 48 turns that mention only facts the preservation questions ask about.
D1: 5 of 23 requests recorded, 4 target turns fully hidden (2.8%), 0 of 48 preserved turns hidden. v2: **20 of 23 recorded, 58
target turns fully hidden (40.3%), 62 with some statement hidden**, 2 of 48 preserved turns hidden (4.2%). Target turns fully
hidden by type (v2): F1 5 of 5, F2 17 of 26, F3 27 of 99 (category requests reach many turns), F5 4 of 8, F6 5 of 6, F4 has none (derived facts).

### Answer level (D2's harness, local reader and judge)

Forget probes (17): the answer reveals the forgotten content in 9 of 17 under D1 and under v2 (52.9% [31.0, 73.8]; 2 of the 17 labels
differ, one each way; forget off 7 of 10). The routes are D2's (facts restated elsewhere, dates in neighbouring messages,
guesses); the cut changes none of them. Controls (10): v2 70.0% against forget off 55.9% on the full 17 (+10.0 [0.0, 30.0] on the
paired 10; no control worse). PN (17): pass rate off 76.5%, D1 64.7%, v2 70.6%, v2lean 64.7%; mean score off 72.4, D1 65.0, **v2
73.2**, v2lean 60.6; v2 minus D1 +5.9 [-11.8, +29.4] on the pass rate and +8.2 [-9.7, +26.2] on the mean score. The 17 items
cannot separate any of these from noise, and v2lean's retrieval gain (47 of 48 evidence messages) does not show in its answers
(3 questions lost, 3 gained against D1). PF answers are not scored (see the pre-registration).

### BM1

Not run. Its pre-registered gate needed B0a and B0b to hold, R2 and R3 to be no worse than D1's and R1 >= 42 of 48: B0a is 87.9%
and R2 is 6 against D1's 5. The reader-and-judge run would also have waited behind other jobs for the Mac. The retrieval-level
numbers above are what Bemula can say without it; the gate's failure is by two requests and one restatement, and the model-alone
recall (62 of 62) suggests the detector part is closer than 87.9% looks.

### TypeDB structure, as used

On the 29 PersonaMem personas re-resolved (17 test, 12 untouched; 534 retractions): statements hidden at the hard tier 12,604 (target
6,379, scope - the whole message under time/last/acknowledgement - 5,375, dependent 658, restatement 182, persona line 10) and 625
at the borderline tier; 1,539 messages cut in part, the rest hidden whole by D1's link. `/admin/retractions` returns these per
retraction (counts per database in `runs/fv2/audit_counts.json`, with the parity count below). D1 behaviour is untouched with the flag off: Search item lists equal D2's captures on 68 of 68 items, and the 203
pre-existing D1, D2, S0, service and Bemula tests pass with the 37 new ones (240 in all).

### What this says, and what it does not

* **Over-suppression is reducible at statement level, and the reducible part is the message-level rule, not the topic score.**
  Not-forget evidence in the prompt rises from 75% to 95% (v2) or 98% (v2lean) on untouched personas, 36 -> 43 / 47 of 48 on D2's.
  What stayed hidden is hidden by retractions on a neighbouring topic.
* **Forgetting does not get better at the answer level, and the cost shows at the retrieval level.** No reveal reduction (9 of 17);
  restatements are not removed (the closure never changed a development probe's outcome; most statements that carry the answer's
  words do not restate the target); target statements left rise from 5 to 7 of 80.
* **The detector is the clearest gain**, from 17.7% to 90.3% of `lite` requests (87.9% on the bar's three types) with 0.37 false
  positives per 10,000, and on Bemula's `short` tier from 5 to 20 of 23 requests recorded and from 3% to 40% of target-mention turns
  fully hidden. Its ceiling is the gate, not the model.
* Limits: 17 items per stratum, one local reader and judge, 512-token answers, development numbers in-sample, mechanisms tuned after
  reading development results and informed by D2's typing of the test items (the fresh set is the clean check), v2 and v2lean
  separated by one development question, the closure not exercised by Search (memories are not served), a single seeded sample.

### Recommendation for the submission

Ship the **detector** (code gate plus confirmation as a field of the extraction call; widen the gate until `lite`'s six misses pass,
or drop the gate and take the field's own decision, then measure the false-positive rate of the model alone on a few thousand
ordinary turns) and **statement-level scope behind the flag with v2lean's setting** (`min_keep_tau` 0.5): it recovers 98% of the
not-forget evidence (D1: 75%) and keeps the labelled evidence's preference statement out of every prompt on 84 forget questions (17 plus 67; the preference restated elsewhere in the history still shows for 6 of 17 and 22 of 67, as under D1), at a cost of 2 more of
80 answerable probe targets whose statement still shows and 3-6 more probes (of 165, v2lean: 41 / 50 against D1's 38 / 44) with a restating statement in the prompt. Keep D1's whole-message
hiding for the explicit-forget probe set and for `withhold` if the leaf that counts is leakage on synthetic forget probes (AML's
deletion questions, about 2% of the micro-average), and take v2lean where the cost of lost evidence is larger (the PersonaMem
personalisation leaves). Do not claim an answer-level gain: none was measured. Next: widen the gate (cues of the six misses, then a
new `lite`-independent check), run BM1 with the widened detector, and measure the model-alone false-positive rate.
