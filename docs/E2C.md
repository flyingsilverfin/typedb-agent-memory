# E2c: does the frozen `change` link rule hold on new users? (2026-11-07)

E1's extractor writes update candidates, and E1's rule retires the older memory on every one; blind labels judged it
right 35 of 99 times (docs/E2.md section 8). E2b tested link rules on E1's 27 users and found that the `change` form
(retire only when the new sentence reports a change or names the old value; otherwise record a `succession` that keeps
both current) was right 13 of 18 times cross-fitted (72%). It was not the pre-registered choice, its `excl` setting
differed between the two folds, and those 27 users' labels are used up (docs/E2B.md section 8). E2c asks one question
on data no earlier phase extracted: **does the frozen `change` rule reach at least 60% precision on the links it
retires?** Extraction is E1's v5 code and prompts, unchanged, with local models; E2b's replay code applies E1's rule and
the frozen rule to the same cached model replies.

## 1. Pre-registration (written before any new extraction or link; frozen)

Frozen at the time recorded in `runs/e2c/prereg.json` (sha256 of this section; a copy is in
`runs/e2c/prereg_E2C_section1.md`, which also holds the title and intro, so the hash is of the text from the "## 1."
heading on). The same file records the sha256 of the sample file and of the code that matters at that moment.
Everything after section 1 was written after it.

### 1.0 What had been looked at, and what is therefore in-sample

* **Looked at before this section:** docs/E1.md, E2.md (sections 8 and 11), E2B.md, E0_BENCHMARK.md, DATASETS.md;
  E2b's tables (`runs/e2b/fit.json`, `e2b_table.md`); the code of the link rules and the replay (`tam/typed/links.py`,
  `scripts/typed_e2b*.py`); the blind rubric and annotator prompts (`runs/e2b/blind/`).
* **Spent data, read for sizing only** (E1's 20 BEAM 100K users, `runs/e2b/stores/e1`): label-free counts of the new
  memories that have update candidates and of those the frozen rule retires, split by whether the new memory's Add holds
  evidence of a BEAM knowledge-update question (`runs/e2c/yield_calibration.json`); and, for the remark on enrichment in
  1.3, the E2 labels of the 16 links the frozen rule retires there (7 in knowledge-update-evidence Adds: 6 right; 9
  elsewhere: 6 right; together E2b's 12 of 16). These users and labels are spent; nothing below is tuned on them.
* **New data, looked at:** only the mapping from BEAM 1M's knowledge-update questions to the Adds that hold their source
  messages (ids and counts: `runs/e2c/sample.json`), and which earlier phases name which conversations
  (`runs/e2c/exclusions.json`). **Not looked at:** the text of any BEAM 1M conversation, any extraction, any memory, any
  link, any label.
* **Consequence.** The rule, its setting and every threshold are fixed here from E2b's numbers. The only numbers wholly
  outside every design step are the blind round's on the new users (1.6).

### 1.1 The frozen rule

* **E1's rule** (policy `e1`, `tam/typed/links.py` with setting `None`): for a new memory n that is not merged into an
  existing one, the candidates are E1's: comparable memories c of n's fine slot, newest first, with compatible kinds,
  that the N2 classifier (v2) labels `update` and that pass E1's same-thing guard. E1 retires the first update candidate
  by a supersession. Conflicts are E1's in every policy and are not part of any measure below.
* **The frozen rule** (the `change` form, setting **`{"form": "change", "base": "cue", "excl": "yes"}`**, label
  `change:cue,excl=yes`): over the same candidates, newest first, the first candidate c for which `(n's sentence has a
  change cue (N2's `change_cue`) or n names c's value as the one it replaces) and not (c and n cite a common user
  message)` holds is retired by a supersession; if none holds, E1's pick gets a `succession` (both memories stay
  current, the older leaves the comparison candidates). At most one supersession or succession per n.
* **Why this setting.** `excl=yes` is the setting the pre-registered fit picks on all 104 labels (in-sample: 16 retired,
  12 right); the two cross-fit folds disagreed (odd fold `excl=no`, even fold `excl=yes`; cross-fitted 18 retired, 13
  right, 72%, Wilson 49-88%). It is frozen now and is not revisited whatever E2c shows. E2b's other forms (`thing`,
  `specific`, `rules`) are not tested here.
* **Frozen code.** `tam/typed/{extract_v5,gate,evidence,registry,memstore,thing,links,resolve}.py`, `tam/norm/`,
  `schema/*.tql` and `runs/e2b/blind/rubric.md` as they are at the freeze (hashes in `runs/e2c/prereg.json`). The only
  edits to existing files are the three backward-compatible additions listed in 1.9 (`--adds-select` in two run
  scripts, a pause file); a test replays an E1 user through the new path and reproduces E1's store exactly
  (`runs/e2c/harness_check_identity_selection.json`).

### 1.2 Data: the pool, what is excluded, and the sample

* **The requested starting point does not exist.** The suggestion was LongMemEval-S knowledge-update questions (q366
  to q443, 78 of them) minus every conversation used before. After the requested exclusions (E0's benchmark labels, E1,
  E2, E2b, the calibration users, D0's probe conversations) one is left (q436); after every earlier use (N1, N2 and
  Stage 3 rounds, the P2 and B1 stores, D2) none (`runs/e2c/exclusions.json`). E2b's 7 LongMemEval-S users also gave
  0 retirements under the frozen rule, so the set would have been a poor source anyway.
* **Pool used: BEAM 1M**, 35 conversations (`beam_1m:conv-1` to `conv-35`; 14,311 Adds in all, ~1,700 words each, the
  same generator and Add size as BEAM 100K). No E0, E1, E2, E2b, D0-probe, N1, N2, Stage 3, P2 or D2 file names one of
  its conversations. Its other mentions are retrieval, graph and soak runs and D1's forget-request detector (a regular
  expression over user messages), which extract no memory and write no link. BEAM 100K (20 conversations) and
  LoCoMo-Refined (10) are excluded: E1/E2/E2b and D0.
* **Where the updates are.** BEAM labels two knowledge-update questions per conversation with the messages that state
  the original information and those that state the update (`source_chat_ids`: `original_info`, `updated_info`). A
  question qualifies when both sides are present and every source id names exactly one message: 64 of 70 do (5 have no
  `updated_info`, 1 names ids that occur in two batches); they are the ground truth for "true updates" in 1.7.
* **The sample** (`runs/e2c/sample.json`; ids only; a script, seeded, no dataset text):
  1. **KU Adds:** for each conversation, every Add that holds a source message of a qualifying question: 199 Adds
     (3 to 9 per user).
  2. **Distractor Adds:** 8 per conversation, drawn by `random.Random("e2c:distractors:<conv number>").sample` from the
     conversation's Adds that hold a user message and are not KU Adds: 280 Adds.
  3. All selected Adds of a user in platform (= time) order; 479 Adds in all. The model sees only these Adds of a user
     (its subject menu and known values are built from them), in that order.
  4. **User order:** `random.Random("e2c:order").shuffle(range(1, 36))`.
* **Enrichment, stated now.** The sample is rich in updates by design, so the precision it gives is for links found where
  an update was planted, with a few unrelated Adds around, not for a natural stream: in E2b's spent data the frozen rule
  was right 6 of 7 times in knowledge-update-evidence Adds and 6 of 9 elsewhere. The write-up reports the two strata
  apart (1.7); the bar is judged on the pooled retired links.

### 1.3 Sample size: the 30-link target is not reachable on unused data

The frozen rule is sparse. Rates from E2b's spent BEAM 100K stores (label-free, `runs/e2c/yield_calibration.json`):

| | Adds | new memories with update candidates | retired by the frozen rule | per Add |
| --- | ---: | ---: | ---: | ---: |
| Adds holding knowledge-update evidence (40 questions) | 80 | 19 | 7 | 0.0875 (0.175 per question) |
| all other Adds | 1,000 | 79 | 9 | 0.009 |

Expected retirements of the sample (199 KU Adds, 64 questions, 280 distractor Adds):

* by Add: 0.0875 x 199 + 0.009 x 280 = 17.4 + 2.5 = **19.9**
* by question: 0.175 x 64 + 0.009 x 280 = 11.2 + 2.5 = **13.7**
* mid-point **16.8**, Poisson 95% interval of that count about 10 to 27, so the chance of 30 or more is below 1%.

To expect 30 retirements one would need about 343 knowledge-update Adds (the pool has 199) or about 3,300 Adds of
natural stream (about 15 hours of Mac model time at E1's 3.7 Adds per minute). Topic neighbours of the update Adds
(top-3 / top-6 / top-12 most similar Adds by user-text TF-IDF) did not carry more retirements in the spent data (0 of
60, 0 of 60, 2 of 120), so there is no cheap way to add dense Adds. **Decision: the sample is every qualifying update
pair of the largest unused pool plus a fixed, small share of context; it is expected to give about 17 retired links,
not 30.** The verdict rules in 1.8 are written for that: a point estimate of 60% or more with fewer than 30 retired
links is "met, thin", never "met", and the write-up says how many more links a firm answer would need.

Mac time: 479 Adds at E1's 3.7 Adds per minute (3 calls in flight) is about 130 minutes; at the 0.9 Adds per minute E2
saw on a shared machine it would be about 9 hours, which the prefix rule (1.4) cuts.

### 1.4 Extraction and budget

* `scripts/typed_e1.py run --users <35 users in the order of 1.2> --out runs/e2c/v5 --db e2c_v5 --threads 3 --adds-select
  runs/e2c/sample.json`: E1's code and prompt v5, the chat model `qwen3:30b-a3b-instruct-2507-q4_K_M` and embeddings
  `qwen3-embedding:0.6b` through Ollama on the Mac (`host.docker.internal:11434`), no other model, no paid API, at most 3
  calls in flight; every reply is cached per Add in `runs/e2c/v5/<user>/extractions.jsonl`, so a pause or a restart
  resumes. TypeDB: `var/e2c`, gRPC 37629, HTTP 44629, `--development-mode.enabled=true`.
* **Scheduling.** No chat-model call starts until D2's judge has logged "judge done" and no `scripts/d2_answers.py`
  read, judge or search process is alive. If one starts again, the workers wait before their next call
  (`scripts/typed_e2c.py guard` keeps the pause file `var/e2c/pause`, which `typed_e1.py` checks between Adds); every change is logged in
  `runs/e2c/logs/guard.log`. The power guard may stop the processes; they are never restarted by hand.
* **Budget and prefix.** At most about 3.5 hours of Mac model time, counted from the first chat call as the wall-clock
  time minus the time paused by the guards. The rate is measured over the first 40 Adds and logged. Extraction runs
  until every user is done or the budget ends. The **analysed sample is the longest prefix of the user order of 1.2
  in which every user is complete**; users beyond it are dropped even if they finished. The prefix depends on time
  only, never on links.
* **Replay.** Then, from the cache and with no model call (E2b's `scripts/typed_e2b.py`, extended only by
  `--adds-select`): policy `e1` (`--policy e1`) and the frozen setting, each into its own database and store directory
  (`runs/e2c/stores/e1`, `runs/e2c/stores/change`). Harness check: the policy-`e1` store equals the store of the
  extraction run (`typed_e2b.py check --against runs/e2c/v5`: memories, evidence, slots, links). A rule's retired links are
  the supersessions of its own store; a pair is identified by (user, text of the older, text of the newer).

### 1.5 The blind round (the only fully held-out numbers)

* **Items.** Let E1R be the pairs E1 retires, FR the pairs the frozen rule retires (the two sets overlap; FR can hold a
  pair E1 did not pick), and REST the other update candidates of the policy-`e1` candidate log (second and later
  candidates that neither rule retires). Item order of priority, at most 120 items besides the controls: (1) all of FR;
  (2) E1R minus FR, all of it if the total fits, else a seeded sample (seed 0) stratified by the classifier rule, keeping
  15 places for (3); (3) REST, all of it or a seeded sample (seed 0) to fill the 120. If E1R minus FR is sampled, E1's
  precision is the weighted estimate and says so.
* **10 controls**: E2's N2 pairs on which both N2 annotators agreed (4 update, 2 restatement, 2 addition, 2 different).
* **Rendering** as E2b (`scripts/typed_e2_blind.py` helpers): "A (said first)" / "B (said later)", the dates, an
  excerpt of each cited user message; no keys, values, rules, tiers, policy or system names; shuffled (seed 0) and
  renamed; each annotator sees all items in its own order. **Two annotator agents, model `sonnet`, blind to the rule**,
  labelling each item update / restatement / addition / contradiction / different / unclear by `runs/e2b/blind/rubric.md`
  (copied unchanged); the annotator prompt is saved. A pair is **right** only when both annotators label it `update`
  (stricter of two). Agreement (same label, Cohen's kappa, same right / wrong decision) and the controls' match with
  their earlier labels are reported.

### 1.6 Quantities

* **N**: the number of links the frozen rule retires in the analysed sample (all labelled). **Precision** = right / N,
  with the Wilson 95% interval.
* **Primary:** precision of the frozen rule's retired links, stricter of two annotators, pooled over the analysed users.
* **Secondary**, each with Wilson 95% where it is a proportion:
  1. E1's retire-everything precision on the same candidates (right / E1R, stricter of two); and the share of E1's right
     retirements that the frozen rule keeps.
  2. The share of each class (update, restatement, addition, contradiction, different, unclear; the stricter label, A's
     when A is not "update", else B's) among E1R, FR and E1R minus FR (the pairs the frozen rule demotes to a
     succession), and the share of REST that is an update.
  3. True-update recall on BEAM's ground truth, for the qualifying questions of the analysed users: a question is a
     **true update retired** when the rule's supersessions give a path from a memory citing a message of its
     `original_info` to a memory citing a message of its `updated_info`; also counted: pairs where both sides have a
     memory (covered), and pairs linked by a supersession or a succession. Reported over all qualifying questions and over
     the covered ones, for both rules.
  4. The strata: precision of FR whose newer memory is in a KU Add against FR in a distractor Add.
  5. The update share of the successions (E1 picks the frozen rule demotes), as E2b did.
  6. Counts: users analysed, Adds, memories, new memories with update candidates, E1R, FR, REST.
  7. Context only, not independent evidence: E2b's cross-fitted 13 of 18, and the pooled (13 + E2c's right) of (18 + N).

### 1.7 Bars, verdicts, and the recommendation

| Bar | Measure | Verdict rule |
| --- | --- | --- |
| Primary: precision >= 60% | precision of the frozen rule's retired links, stricter of two | **met** if the point estimate is >= 0.60 and N >= 30; **met, thin** if >= 0.60 and 10 <= N < 30; **not met** if < 0.60 and N >= 10; **no verdict** if N < 10 |
| Interval: lower bound > 50% | the same Wilson 95% interval | reported yes / no (with N); it is not a condition of the primary bar |
| Secondary | items 1 to 7 of 1.6 | reported with intervals, no threshold; "beats E1" is stated as the difference of the two precisions and the overlap of the intervals |

**Default link policy, decided by this table and not by what looks good afterwards:**

1. Primary met or met-thin, and the lower bound above 50%: recommend `change:cue,excl=yes` as the default (retire only
   on change evidence; otherwise keep both and mark the pair as related, not replaced).
2. Primary met or met-thin, lower bound at or below 50%: recommend it provisionally, say it is unconfirmed, and give
   the number of further retired links needed for a lower bound above 50% at the observed rate.
3. Primary not met: no rule is confirmed. Recommend record-only links (both memories stay current, the relation is
   marked) as the default until a rule clears the bar, and say whether the frozen rule is still above E1's precision.
4. No verdict: say so; the recommendation stays E2b's (post hoc, unconfirmed).

### 1.8 Rules against drift

No rule, setting, threshold, grid, sample, selection or verdict rule changes after a number is seen. A bug found later
is fixed only if the fix cannot depend on a score, and is listed in the write-up. Before the blind items are made, only
counts are looked at (candidates, retirements, users complete); no memory, claim, link text or label is read.
Mac time, pauses, retries and errors are reported as they happened. The write-up marks every in-sample number.

### 1.9 Files and changes to existing files

`docs/E2C.md` (this file), `scripts/typed_e2c.py` (sample, yield calibration, exclusions, guard, replay driver, blind
round, report), `tests/test_e2c.py`, and `runs/e2c/` (metrics only except the blind review files, which hold dataset
text and stay in `runs/`). Existing files changed, all backward-compatible: `scripts/typed_e1.py` (an `ADDS_SELECT`
mapping with `--adds-select`, and a `TAM_PAUSE_FILE` check between Adds, both inert when unset) and
`scripts/typed_e2b.py` (`--adds-select`). Copies of both files before the edit are in `runs/e2c/code_before/`.

## 2. Answer

**The frozen `change` rule retired only 8 links in the 35 new users, so the primary bar has no verdict** (the
pre-registered rule needs 10). Of the 8, 6 were right (75.0%, Wilson 95% 40.9-92.9; the lower bound does not clear
50%), and the point estimate would meet the 60% bar. E1's rule, on the same 35 users, retired 29 links and was right
13 times (44.8%, 28.4-62.5). The write-up's numbers are the stricter of two annotators; the sample is BEAM 1M, 479 Adds
of 35 users, every update pair of the pool plus 8 seeded context Adds per user.

| Bar (section 1.7) | Measure | Result | Verdict |
| --- | --- | --- | --- |
| Primary: precision >= 60% | the frozen rule's retired links, stricter of two | **6 of 8 = 75.0%** [40.9-92.9] | **no verdict** (N = 8 < 10); the point estimate is above the bar |
| Interval: lower bound > 50% | the same Wilson interval | lower bound 40.9% | does not clear (at 75% the bound clears 50% from 12 right of 16) |
| N >= 30 retired links (the sizing target, 1.3) | N | 8 (expected 13.7-19.9) | not reached |
| Secondary 1: E1's retire-everything rule | the 29 links E1 retires, same candidates | 13 of 29 = 44.8% [28.4-62.5] | reported, no threshold |

| Rule | retired links | right | precision [Wilson 95%] | lower bound > 50% | true updates retired (of 64 qualifying; of 43 covered) |
| --- | ---: | ---: | --- | --- | --- |
| E1 (retire every candidate) | 29 | 13 | 44.8% [28.4-62.5] | no | 11 (17%); 11 of 43 |
| frozen `change:cue,excl=yes` | 8 | 6 | 75.0% [40.9-92.9] | no | 7 (11%); 7 of 43 |

What the secondary measures say (all on the 29 pairs E1 retires, which contain the frozen rule's 8; stricter of two):

* **Classes.** Frozen rule's 8: 6 update, 2 different. E1's 29: 13 update, 12 different, 2 contradiction, 1 addition,
  1 unclear (no restatement). The 21 pairs the frozen rule demotes to a succession: 7 update (33.3%, 17.2-54.6), 10
  different, 2 contradiction, 1 addition, 1 unclear. There was no second candidate anywhere (every new memory with an
  update candidate had exactly one), so the "REST" stratum of 1.5 is empty and the round holds 29 pairs and 10
  controls.
* **Cost and gain against E1.** The frozen rule avoids 14 of E1's 16 wrong retirements and keeps 6 of its 13 right
  ones (46%); the 7 it gives up are the updates among the 21 demoted pairs. Pooled with E2b's cross-fitted 13 of 18
  (not independent: E2b chose the rule from those links), 19 of 26 (73.1%, 53.9-86.3).
* **Strata.** All 8 of the frozen rule's retirements sit in knowledge-update Adds (6 right). E1 was right 11 of 19
  times (57.9%, 36.3-76.9) in knowledge-update Adds and 2 of 10 (20.0%, 5.7-51.0) in the distractor Adds, where the
  frozen rule retired nothing.
* **True updates (BEAM's own labels).** 64 qualifying questions; 43 are covered (a memory on each side). E1 retires
  11 of them by a supersession path, the frozen rule 7; both link 11 (the frozen rule keeps 4 of them as successions);
  6 questions are stored as one memory holding both sides.
* **Annotators.** The same label on 37 of 39 items (Cohen's kappa 0.926), the same right / wrong decision on all 29 pairs;
  the controls matched their earlier agreed labels 7 of 10 (A) and 8 of 10 (B), against 5 of 10 in E2b's round.

## 3. Recommendation: the default link policy

By the table of 1.7 (rule 4, "no verdict"), E2c does not confirm or refute the `change` rule, so the recommendation
stays E2b's (a post hoc candidate, unconfirmed), now with a second, independent reading that is consistent with it:

1. **Do not keep E1's retire-everything rule.** It was right 44.8% of the time here (35.4% of its 99 supersessions in
   E2; 48 of 128 together, 37.5%): more than half of what it retires is a different thing, a contradiction or an
   addition.
2. **`change:cue,excl=yes` is the candidate to put in E1's place as the default retire rule; it is not confirmed.** It
   retires only on change evidence, was right 6 of 8 here and 13 of 18 in E2b's cross-fit, and cut the wrong
   retirements from 16 to 2 at the price of 7 of 13 right ones. The primary bar has no verdict and the interval is wide
   (40.9-92.9), so adopting it is a decision on point estimates, not a confirmed result; if the default must change
   before more links exist, this is the rule to change it to.
3. **Demoted pairs: keep both memories current, but do not call the link a timeline.** Only 7 of the 21 demoted pairs
   (33%) are updates (E2b: 14-35%); label it "related, not replaced", or write no link.
4. **What would give a verdict.** At about 75% right, a lower bound above 50% needs 16 retired links (8 more); the
   "met" verdict of 1.7 needs 30 (22 more). The pool that gave 8 is used up: every knowledge-update Add of the 35
   conversations was extracted and the 280 context Adds gave none. At this sample's overall yield (8 retirements in 479
   Adds) 22 more retirements need about 1,300 Adds of other conversations, about 5.4 hours of Mac model time at
   this run's rate; BEAM 1M has no further update pairs, and BEAM 10M is not prepared here.

## 4. What was run

```
# D2 finished 01:14:23Z; extraction under the shared chat lock (var/mac_chat.lock), 3 threads
runs/e2c/logs/run_extract.sh                     # typed_e1.py run --users <35> --out runs/e2c/v5 --db e2c_v5 --threads 3 --adds-select runs/e2c/sample.json
runs/e2c/logs/replay.sh                          # prefix; policy e1 and the frozen setting from the cache; harness check
.venv/bin/python scripts/typed_e2c.py blind-make      # 29 pairs + 10 controls
# two annotator agents (model sonnet) -> runs/e2c/blind/labels_<A|B>.json
.venv/bin/python scripts/typed_e2c.py blind-score && .venv/bin/python scripts/typed_e2c.py report
.venv/bin/python -m pytest -q tests/test_e1.py tests/test_e2.py tests/test_e2b.py tests/test_e2c.py
```

| Piece | Result |
| --- | --- |
| Sample | 35 BEAM 1M users, 479 Adds (199 knowledge-update Adds, 280 context Adds, 64 update questions); the analysed prefix is all 35 users |
| Extraction | 479 chat calls, 2,138,398 prompt and 182,395 completion tokens, 0 errors, 0 schema rejects; E1's v5 code and prompt, `qwen3:30b-a3b-instruct-2507-q4_K_M`, 3 in flight |
| Mac time | 01:14:41Z to 03:18:49Z, **119 minutes** of model time (union of call intervals; 124 minutes of wall clock) of the 210-minute budget; 4.0 Adds per minute overall, 3.9 over the first 40 (3.85 counted from the wrapper start, 3.88 from the first call; logged in `timeline.log`); no pause by either guard (`runs/e2c/logs/guard.log`; the power guard logged none); the lock was free |
| Replays | policy `e1` and the frozen setting, 90 s each, 0 model calls, 0 uncached embeddings; the policy-`e1` store equals the extraction run's (memories, evidence, slots, links) for all 35 users, and the frozen store holds the same 1,197 memories and the same conflicts (`runs/e2c/harness_check.json`) |
| Candidates | 1,197 memories; 29 new memories with an update candidate (19 in knowledge-update Adds, 10 in context Adds), each with one candidate; E1 retires 29, the frozen rule 8 and demotes 21 to a succession |
| Blind round | 29 pairs (all of E1R, which contains FR) and 10 controls, labelled by two sonnet agents that saw only the rendered pairs and the rubric; the key was moved out of the review directory during the round (E2b left it beside the pairs) |

## 5. Sizing check: the sample was expected to give fewer links than the target, and gave fewer than expected

Section 1.3 expected 13.7 to 19.9 retired links (mid 16.8, Poisson 95% about 10-27) and said the 30-link target could
not be reached on unused data. The sample gave 8. Against the rates taken from E2b's spent BEAM 100K users:

| | expected (1.3) | observed here |
| --- | ---: | ---: |
| new memories with an update candidate per knowledge-update Add | 0.2375 | 0.095 (19 of 199) |
| frozen-rule retirements per knowledge-update Add | 0.0875 | 0.040 (8 of 199) |
| per update question | 0.175 | 0.125 (8 of 64) |
| per context Add | 0.009 (2.5 in 280) | 0 of 280 (10 candidates, none retired) |

Under a Poisson count of mean 16.8 (13.7), 8 or fewer has probability 1.4% (7.2%): BEAM 1M's update pairs produce
about 40% of the candidates per Add that BEAM 100K's did (0.095 against 0.2375), and the context Adds none. The 1.3 table's rates came from 80 Adds and 7
retirements, so this is a sizing error of the kind the 40-question basis allows, not a change of rule or sample. About
90 minutes of the Mac budget were left unused: the only dense pool was exhausted, 280 context Adds gave no
retirement, and section 1.8 forbids changing the sample after a count is seen.

## 6. Caveats

* **N = 8.** The primary result is 6 of 8 and has no verdict; the interval 40.9-92.9% contains both 50% and the
  value E2b's cross-fit found (72%). Every figure for the frozen rule is a point estimate on 8 links.
* **The sample is enriched for updates** (section 1.2): the frozen rule's 8 links are all in knowledge-update Adds. The
  precision is for links found where an update was planted; E1's precision in the context Adds (2 of 10) suggests
  that in a natural stream the rule would see mostly links it rejects, but it retired none there to measure.
* **The rule was chosen on E2b's labels** (post hoc, section 1.1); only the 8 links here are held out. The pooled 19 of
  26 is descriptive, not independent.
* **Annotators are model agents** with a reconstructed rubric; a link is right only when both say "update". They
  agreed on every pair, which also means the stricter-of-two rule did no work here. Controls matched 7 and 8 of 10.
* **True-update counts** use BEAM's source ids (`original_info`, `updated_info`) as given; 6 of 70 update questions
  were not usable (5 lack `updated_info`, 1 has ids in two batches) and BEAM's own labels carry some noise
  (docs/DATASETS.md).
* **Not in-sample:** every number in sections 2 and 4 to 5 except the pooled 19 of 26 and E2b's 13 of 18. In-sample
  and spent: the rates of 1.3 and the remark on 6 of 7 / 6 of 9 in 1.2.

## 7. Pre-registration drift and what was looked at

* Frozen 2026-11-07T00:59:30Z (`runs/e2c/prereg.json`, sha256 `e1f19420...b78b`); nothing in section 1 changed after
  it, and the sample file and the frozen code are as hashed there (the two existing files edited before the freeze are
  listed in section 8; `scripts/typed_e2c.py` gained the replay-check, prefix, blind-round and report subcommands after the
  freeze, as the freeze note says).
* Before the blind items were made I looked only at counts: users complete, candidate rows and retirements, by
  knowledge-update Add or context Add (19 / 8 and 10 / 0), E1R and FR sizes. No memory text, claim, link text or label
  was read before the labels were scored; the review files were written by script and read only by the annotators.
* The coordinator's later rule (every chat-model job holds `var/mac_chat.lock` for its whole run) was applied by
  wrapping the extraction in `flock`; it changed no code and cost no waiting.
* The reviewer found two retrieval-evaluation phases (R1, S0: `runs/r1`, `runs/s0`) that also name BEAM 1M
  conversations and were not in the exclusion scan; they extract no memory and write no link
  (`runs/e2c/exclusions_addendum.json`, written after the freeze; `exclusions.json` is as hashed). Likewise
  `exclusions.json` lists 4 `runs/forget` files under "D0 probes": they are D1's detector runs, which name the dataset and
  no conversation.
* Nothing was tuned, retried or re-run after a number was seen. No bug was found in the pipeline after the freeze.

## 8. Files and changes to existing files

| Path | What |
| --- | --- |
| `docs/E2C.md` | this report; section 1 is frozen (sha256 and time in `runs/e2c/prereg.json`, copy in `runs/e2c/prereg_E2C_section1.md`) |
| `scripts/typed_e2c.py`, `tests/test_e2c.py` | sample, yield calibration, exclusions, guard, prefix, replay check, blind round, truth and report; 8 tests |
| `runs/e2c/sample.json`, `exclusions.json`, `yield_calibration.json`, `prefix.json` | sample (ids), what earlier phases touched, the sizing rates, the analysed prefix and Mac time |
| `runs/e2c/v5/` | the model replies per Add (the cache), E1's run stores; `runs/e2c/stores/{e1,change}/` the two replays (dataset text: runs/ only) |
| `runs/e2c/blind/` | rubric, review files (dataset text), annotator prompts, key, labels, `scores.json` |
| `runs/e2c/metrics.json`, `e2c_table.md`, `harness_check.json`, `harness_check_identity_selection.json` | metrics only |
| `runs/e2c/logs/` | wrapper scripts, extraction and replay logs, guard and timeline logs |

**Existing files changed, all backward-compatible** (copies of the first two before the edit: `runs/e2c/code_before/`):
`scripts/typed_e1.py` (`ADDS_SELECT`, `select_adds` and `--adds-select`; `PAUSE_FILE` and `wait_unpaused()` before a
model call; all inert when unset, and a replay of an E1 user through the new path reproduces E1's store:
`harness_check_identity_selection.json`), `scripts/typed_e2b.py` (`--adds-select`). `tests/test_e1.py`,
`test_e2.py`, `test_e2b.py` pass unchanged (49 plus 8 new, server tests included, with the E2c server up). The E2c
TypeDB server (`var/e2c`, gRPC 37629, HTTP 44629, `--development-mode.enabled=true`) was started for this phase and
is stopped at the end.
