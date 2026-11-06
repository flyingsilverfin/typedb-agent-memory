# E2b: update link precision (2026-11-06)

E2's blind round judged 36.5% of the 104 update and contradiction links of E1's extractor right (38 of 104; two
annotators, kappa 0.86); most wrong links join different things that share a generic attribute (docs/E2.md sections
8, 11, 12). E2 suggested not retiring the older memory when the attribute is generic or identity is uncertain, and
testing that with the same blind round. E2b changes the link rules only, in code after the model, holds the result in
TypeDB, and replays E1's cached model replies (`runs/e1/v5b`): no chat-model call.

## 1. Pre-registration (written before any new number; frozen)

Frozen at the time recorded in `runs/e2b/prereg.json` (sha256 of this section; a copy is in
`runs/e2b/prereg_E2B_section1.md`). Everything after section 1 was written after it.

### 1.0 What had been looked at, and what is therefore in-sample

* Looked at before this section: docs/E1.md, docs/E2.md (including the tables of section 8 and the by-rule counts of
  section 11), docs/NIGHT_NORM.md, docs/E0_BENCHMARK.md, `runs/e2/blind/rubric.md`, the code of the link rules
  (`tam/typed/memstore.py`, `tam/typed/thing.py`, `tam/norm/relate.py`), and label-free structure statistics of E1's 27
  stores (`runs/e2/stores/slot`): 363 candidate comparisons that the N2 classifier calls update (335) or
  contradiction (28); 127 of them blocked by the same-thing guard; 104 links written (99 supersessions, 5 conflicts);
  for the 99 supersessions the number of earlier memories in the slot (52 had one, 47 had two or more), the share of
  them on the user subject (65) and the share whose two memories cite a common message (21).
* **Not looked at:** the per-link labels of `runs/e2/blind/` (`labels_A.json`, `labels_B.json`, `scores.json` items,
  `key.json` beyond what E2 published). The only label-based facts known are E2's published aggregates (docs/E2.md
  section 8 and 11: 38 of 104 right; the quantity rule 31 of 83, the three text-cue rules 0 of 9, date and clock
  rules 3 of 4, P1 3 of 4; the wrong links are mostly different things sharing a generic attribute or both-hold
  additions).
* **Consequence, stated now.** The *forms* of the four variants below were suggested by E2's published aggregates,
  which pool both folds' labels, and by N2's findings (which are independent of E2's labels). The cross-fit below
  protects the *parameters* and the *choice among forms* from the held-out fold, not the idea of each form. The only
  numbers wholly outside every design step are the fresh blind round's (1.6). Which numbers are in-sample is stated
  in every table of the write-up.

### 1.1 What a link is, and how TypeDB holds the new one

* **Supersession** (E1): the older memory leaves `current_memories`. **Conflict** (E1): both stay current, flagged.
  **Succession** (new, `schema/links.tql`; memory.tql already declares the `succession` relation with a
  `predecessor` and a `follower` and no function): the older memory (predecessor) and the newer (follower) are both
  current, so a reader sees a timeline; the relation owns `recorded_at` and `relation_rule`. Functions:
  `earlier_values($m)` (transitive predecessors), `later_values($m)` (transitive followers) and
  `timeline_heads($space, $now)` (current memories that no succession gives a follower). `current_memories` is
  unchanged and returns both ends.
* **Comparison candidates.** A later statement is compared (merged / linked) with the *comparable* memories of its
  fine slot: those that are neither superseded nor the predecessor of a succession. Under E1's rules this is exactly
  E1's set (E1 has no succession). A memory that a succession demoted stays current for Search but is history for
  typed comparison, as a superseded one is in E1; so a variant that only demotes (retire -> succession) writes the
  same memories as E1.
* E1's behaviour is the default and stays available (policy `e1`, and `MemStore` itself is unchanged in behaviour);
  `scripts/typed_e2b.py check` must reproduce E1's 27 stores exactly under policy `e1`.

### 1.2 The link rules: candidates, pick, and four variant forms

For a new memory n (not merged into an existing one) the **candidates** are E1's: comparable memories c of n's fine
slot, newest first, with compatible kinds, that the N2 classifier (v2) labels `update` (resp. `contradiction`) and
that pass E1's same-thing guard (residual Jaccard >= 0.10, or either residual empty). **E1** links the first update
candidate by a supersession and the first contradiction candidate by a conflict. In every variant:

* **conflicts are exactly E1's** (they retire nothing);
* the guard stays a necessary condition for any link (a variant is never looser than E1's guard);
* a variant has a **test** over (c, n) and an **order** of the update candidates: **R** = the first candidate in the
  order for which the test holds is retired by a supersession; if there is none and E1 would have linked a candidate
  (E1's pick), that pick gets a **succession** instead (**T**), else no link. At most one supersession or
  succession per n.

Features (all computed in code at insert; none from the model):
`cos` = cosine of the two claims' embeddings (qwen3-embedding 0.6b from the cache); `jac` = Jaccard of the residuals
(1.0 when either is empty); `cue` = the N2 `change_cue` of n's sentence, `strong` = its `strong_cue`; `names_old` =
n names c's value as the one it replaces (the N2 rule S-old, or an atom of n with role "from" equal to a value atom
of c); `shared_ev` = c and n cite a common message; `slot_n` = the number of memories ever created in n's fine slot
before n (superseded or not); `user_subj` = the subject is the user. A server test checks that the new TypeDB
functions return the chains the dumps hold.

| Form | Test (R when true) | Order | Parameters (grid) |
| --- | --- | --- | --- |
| V1 `rules` | rule(c, n) in K | newest first | K = the set of rules fitted on the design fold (1.4) |
| V2 `thing` | cos >= tc and jac >= tj | cos descending, then newest | tc in {0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95}, tj in {0.10, 0.20, 0.30, 0.50} |
| V3 `change` | base and (not shared_ev if excl) with base = cue or names_old (`cue`), strong or names_old (`strong`), names_old (`old`) | newest first | base in {cue, strong, old}, excl in {no, yes} |
| V4 `specific` | slot_n <= kmax and (user_ok or not user_subj) | newest first | kmax in {1, 2, 3, 5, 8}, user_ok in {yes, no} |

Grid order: the first-listed parameter is the outer loop, each in the order listed; `off` comes last. Every form also
has `off` (the test never holds: every E1 supersession becomes a succession). At most these four
forms are tried and every one is reported, failures too. No form, grid, feature or selection rule changes after a
score is seen; a bug found later is fixed only if the fix cannot depend on a score, and is listed.

### 1.3 Data of the fit

The candidate table comes from a replay of the 27 users under policy `e1`: one row per candidate with its features
and E1's decision. E2's 104 labels are attached to E1's picks only (`runs/e2/blind/key.json` and the two label
files: a supersession is right when both annotators say update, a conflict when both say contradiction). A variant's
R that is not E1's pick has no label and is **ignored by the fit** (counted as unlabelled) and goes to the fresh
round when it belongs to the final variant (1.6).

**Folds** (E2's, `runs/e2/selection.json`): BEAM users by conversation number, odd and even. The 7 LongMemEval-S
users have no fold in E2; they alternate in sorted order starting with odd (q368 odd, q393 even, q404 odd, q411 even,
q427 odd, q430 even, q440 odd). A link belongs to its user's fold.

### 1.4 Selection (cross-fitting by user fold; a script, not eyes)

`scripts/typed_e2b_fit.py` reads the candidate table and E2's labels and does everything below. A human reads its
output only after it has run; the forms and grids above do not change afterwards.

1. **Utility** of a parameter setting on a fold: `U = right - 1.5 * wrong` over the fold's labelled supersession
   picks that the setting retires (R equals E1's pick); the factor 1.5 = 0.6 / 0.4, so U > 0 exactly when precision
   exceeds 60%. Unlabelled R and conflicts do not enter U.
2. For each form and each fold as **design fold**: the setting of the grid with the highest U on that fold (ties:
   more right links retired, then fewer unlabelled R, then the earlier setting in the grid order above). For V1: K =
   every rule with at least 2 labelled links on the design fold and `right - 1.5 * wrong > 0` there (empty K = off).
   The form's setting is then **scored on the other fold** (held-out), and the two held-out results are pooled: the
   **cross-fitted** numbers of that form.
3. **Choice among forms** on a design fold: the form with the highest U there (ties: more right retired, then the
   order V1..V4). The **final variant** is the form (and setting) that both folds chose; if they disagree, the form
   and setting the same rule picks on all labelled links (its numbers on those links are then **in-sample**).
4. Scores on the design fold are in-sample for that fold; only held-out numbers count as cross-fitted.

### 1.5 Metrics

* **Precision**, stricter of two annotators (right only when both give the right label), Wilson 95% intervals. The
  **headline population** is E2's: supersessions retained as R plus conflicts. Also reported: R alone; all links
  including successions (a succession is right when labelled update); per rule; per dataset.
* **Links kept**: |R|, |conflicts| (5), |T|; **right links kept**: E1's 38 right links are 35 supersessions and 3
  conflicts; how many of the 35 still retire (R) and how many survive as R or T (the 3 conflicts are unchanged); how
  many of E1's 64 wrong supersessions no longer retire. Cross-fitted (each fold with the setting fitted on the
  other) and, marked in-sample, for the final variant.
* **Pair recall** by E0's scorer (`tam/bench/score.py` through `scripts/typed_e1_score.py`, unchanged), H/own r@1 and
  MRR on the 80 BEAM pairs, ties averaged over 10 seeded orders, uncovered pairs counted as misses; user-level
  cluster bootstrap (2,000 resamples, seed 0) intervals. Judged on the final variant's 20-user store; the
  cross-fitted store (odd users with the form and setting fitted on even, even users with the one fitted on odd) is
  reported beside it. The scorer does not read links, so a variant that writes E1's memories scores exactly E1's
  0.500 / 0.620; the bar is a no-regression check, not an expected gain.
* Memories per variant (equal to E1's 4,306 on 20 BEAM users unless a retired memory changed a later merge).

### 1.6 Fresh blind round (the only fully held-out numbers)

* **Items:** every link (R, conflict, T) of the final variant's replay of the 27 users whose pair (user, text of A,
  text of B) is not among E2's 104 labelled links (if more than 100, a sample of 100 stratified by tier and rule,
  seed 0), plus **10 controls** (E2's: N2 pairs on which both N2 annotators agreed; 4 update, 2 restatement, 2
  addition, 2 different). If the final variant has fewer than 10 unlabelled links, the round still runs with those
  and the controls, and the write-up says how few there were.
* **Rendering** as E2 (`scripts/typed_e2_blind.py` helpers): two sentences, "A (said first)" / "B (said later)", the
  dates, an excerpt of each cited user message; no keys, values, rules, tiers, variant or system names; shuffled
  (seed 0) and renamed; two annotator agents (model `sonnet`), blind to the variant, each seeing all items in its
  own order, labelling update / restatement / addition / contradiction / different / unclear by E2's rubric
  (`runs/e2/blind/rubric.md`, copied unchanged). The annotator prompt is saved in `runs/e2b/blind/`.
* **Scoring** as E2: supersession (R) and succession (T) right when the label is update, a conflict when it is
  contradiction; stricter of two; agreement (same label, kappa, same right / wrong decision); controls matched per
  annotator.

### 1.7 Bars and verdicts

| Bar | Measure | Verdict rule |
| --- | --- | --- |
| update precision >= 60% | the headline population (R + conflicts), stricter of two, on **links no rule was tuned on**, pooled from three parts: E2's labels of the R links of the final variant's *form* on each held-out fold under the setting fitted on the other fold; E1's 5 conflicts (no rule touches them); the fresh round's unlabelled R and conflict links of the final variant. Each part is also reported alone | met if the pooled point estimate >= 0.60 and n >= 20; "met, thin" if >= 0.60 and n < 20; else not met |
| pair H/own r@1 >= 0.475 and MRR >= 0.60 | final variant, 20 BEAM users, 80 pairs (E1: 0.500 / 0.620; the thresholds are the numbers: 0.475 is two of the 80 pairs below E1's 0.500) | point estimates, both |
| links kept | how many of E1's 38 right links survive (R; R or T) | reported, no threshold |

Also reported with no bar: the precision of successions, the share of E1's wrong supersessions that no longer retire,
and every form's cross-fitted numbers beside E1's. If no form beats break-even on a design fold, its setting is
`off`; that is reported as "no rule found", not as a pass.

## 2. Answer

**The pre-registered update-precision bar is not met, and no pre-registered rule change was found that reaches it with
confidence.** Pooled over the links no rule was tuned on, the final variant's retiring links are right 52.4% of the
time (22 of 42, Wilson 95% 37.7-66.6; bar 60%). The pair bar is met trivially: link rules do not change the memories,
so pair recall is E1's exactly (H/own r@1 0.500, MRR 0.620). The write-up's central numbers (stricter of two
annotators; 20 BEAM users for pair recall; 27 users for links):

| Bar (docs/E2B.md 1.7) | Measure | Result | Verdict |
| --- | --- | --- | --- |
| update precision >= 60% | pooled links no rule was tuned on: held-out labelled retiring links of the final form 19 of 35, E1's 5 conflicts 3 of 5, the fresh round's retiring links 0 of 2 | **22 of 42 = 52.4%** [37.7-66.6] (E1: 38 of 104 = 36.5%) | **not met** |
| pair H/own r@1 >= 0.475 and MRR >= 0.60 | final variant, 80 BEAM pairs | **0.500** [0.400-0.600] / **0.620** [0.546-0.693] (E1: the same) | **met** (no change by construction) |
| links kept | how many of E1's 35 right supersessions survive | 19 still retire cross-fitted (27 in-sample); all 35 survive as a retiring or a timeline link | reported, no threshold |

What the cross-fit shows (all four forms are in the table of section 4; each fold was scored with the setting fitted on
the other fold, on E1's candidate table):

* **`thing`** (retire only when the two claims are close in embedding and their sentences share content words), the
  form the pre-registered rule chose on all labels: 69% right **in-sample** (27 of 39 labelled retirements), but 54% on
  held-out folds (19 of 35; 88% on one fold, 44% on the other): a threshold that separates same-thing pairs in one
  half of the users does not in the other.
* **`change`** (retire only when the new sentence presents itself as a change, or names the value it replaces) is the
  best held-out form: 13 of 18 right (72%, Wilson 49-88%; user-level cluster bootstrap 47-91%), it keeps 13 of E1's 35
  right retirements and 5 of its 64 wrong ones. It was **not** the variant the pre-registered rule picked
  (the odd fold chose it, the even fold chose `thing`, and the rule on all links chose `thing`), and its links are
  all among E1's already-labelled links, so no fresh round can test it on these data. Reading it as the recommendation
  is a post-hoc reading of a pre-registered table (section 8).
* **`specific`** (retire only in slots with at most k earlier memories) 7 of 14 held out; **`rules`** (an allow-list of
  classifier rules) fitted to the empty list on both design folds (too few links per rule), so it retires nothing.
* **A succession is not a clean timeline.** Of the E1 supersessions a variant demotes to a succession, only 14-35% are
  labelled "update" (the final variant's: 8 of 58 in-sample, 16 of 63 cross-fitted; the other forms': 27-35%); the rest are different things or both-hold
  additions (section 5). Keeping both memories current removes the harm of a wrong retirement, but the "later value of
  the same thing" link it records is wrong 65-86% of the time.

## 3. What was built

```
.venv/bin/python -m pytest -q tests/test_e1.py tests/test_e2.py tests/test_e2b.py     # 49 passed (E2b: 5 unit + 2 server tests)
export TAM_VAR_DIR=$PWD/var/e2b TAM_TYPEDB_HTTP=http://127.0.0.1:43629 TAM_TYPEDB_GRPC=127.0.0.1:36629
.venv/bin/python -m server.ctl start
runs/e2b/logs/replay.sh e1 ""                                        # policy e1 (E1's rule) on 27 users: the candidate table
.venv/bin/python scripts/typed_e2b.py check --stores runs/e2b/stores/e1 --against runs/e1/v5_final_all
.venv/bin/python scripts/typed_e2b_fit.py                            # cross-fit by user fold -> runs/e2b/fit.json
runs/e2b/logs/replay_rest.sh                                         # the final variant, the other forms, the cross-fitted stores
.venv/bin/python scripts/typed_e2b_blind.py make --stores runs/e2b/stores/final --also runs/e2b/stores/cf_thing_odd,runs/e2b/stores/cf_thing_even
# two annotator agents (model sonnet) label runs/e2b/blind/pairs_<A|B>.md -> labels_<A|B>.json, then:
.venv/bin/python scripts/typed_e2b_blind.py score
.venv/bin/python scripts/typed_e2b_report.py score | parity | table   # pair recall; TypeDB functions vs dumps; metrics.json, e2b_table.md
```

| Piece | What it does |
| --- | --- |
| `schema/links.tql` | extends memory.tql's unused relation `succession` (predecessor, follower) with `recorded_at` and `relation_rule`; functions `earlier_values($m)`, `later_values($m)` (transitive) and `timeline_heads($space, $now)`. `current_memories` is unchanged: a succession retires nothing, so both ends stay current and a reader sees a timeline; `timeline_heads` gives each timeline's newest value |
| `tam/typed/links.py` | the four forms and their grids, the features (claim cosine, residual overlap, change cue, names-the-old-value, shared evidence, slot size, user subject), `choose` (which candidate is retired R, else the succession T on E1's pick), the templates, and `PolicyMemStore` (E1's store with a policy; setting `None` is E1) |
| `scripts/typed_e2b.py` | replay of E1's cached replies under a policy, one TypeDB database per run, with a cache-miss counter that stops past 500 texts (it counted 0); `check` against E1's stores |
| `scripts/typed_e2b_fit.py` | the pre-registered cross-fit by user fold (1.4) over the logged candidate table and E2's labels |
| `scripts/typed_e2b_blind.py`, `scripts/typed_e2b_report.py` | the fresh blind round (E2's helpers and rubric); pair recall through `typed_e2_score.score_one` with its output directories pointed at runs/e2b, TypeDB parity, metrics and tables |
| `tests/test_e2b.py` | settings and grids, each form's test and order, `choose`, features, templates (unit); successions, the three functions, comparison candidates, slot adoption, and `MemStore` unchanged (server) |

**Parity and harness.** Policy `e1` reproduces E1's 27 stores exactly (memories, evidence, slots, links; no succession:
`runs/e2b/harness_check_e1_policy_vs_e1.json`). On the final variant's database the TypeDB functions return what the
dumps say: `earlier_values` and `later_values` for 237 memories each (0 mismatches), `timeline_heads` and
`current_memories` for all 27 users (0 mismatches; `runs/e2b/parity_final.json`, clock before every `valid_to`). Every
variant writes E1's memories exactly (4,306 on 20 BEAM users, identical ids, texts, evidence, slots; checked for all
seven stores on all their users): a demoted memory leaves the comparison candidates as a retired one does. In
principle a form that retires an older candidate instead of E1's pick (`thing` orders candidates by cosine) could
change a later merge; on these 27 users it did not.
A replay of 27 users takes about 90 s; no chat-model call (the runner never builds an extractor), 0 uncached embeddings.

## 4. Cross-fit and selection (`runs/e2b/fit.json`, `runs/e2b/e2b_table.md`)

The candidate table is E1's: 99 supersession picks (each labelled by E2: 35 right) and 5 conflicts (3 right). Folds: E2's
odd and even BEAM users; the 7 LongMemEval-S users alternate starting with odd (pre-registered). Each cell is the
setting the script fitted on the design fold, scored on the other fold. **Cross-fitted = held-out; not tuned on those
labels.**

| Variant (form) | fitted on odd / on even | retired (held-out) | right | precision [Wilson] | with the 5 conflicts | E1's wrong still retired (of 64) | demoted (T) | T right |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| **E1** | - | 99 | 35 | 35.4% [26.6-45.2] | 38/104 = 36.5% [27.9-46.1] | 64 | 0 | - |
| V1 `rules` | off / off | 0 | 0 | - | 3/5 (conflicts only) | 0 | 99 | 35 |
| V2 `thing` | tc 0.9, tj 0.5 / tc 0.8, tj 0.2 | 35 (+1 unlabelled) | 19 | 54.3% [38.2-69.5] | 22/40 = 55.0% | 16 | 63 | 16 |
| V3 `change` | cue, excl=no / cue, excl=yes | 18 | 13 | 72.2% [49.1-87.5] | 16/23 = 69.6% | 5 | 81 | 22 |
| V4 `specific` | off / k<=2, user_ok=no | 14 | 7 | 50.0% [26.8-73.2] | 10/19 = 52.6% | 7 | 85 | 28 |

User-level cluster bootstrap of the held-out precision (descriptive; 2,000 resamples, seed 0): `thing` 35-74% (18
users), `change` 47-91% (14 users), `specific` 25-73% (7 users). On a design fold the chosen setting looks better than
it is held-out (`thing` on the even fold: 17 of 21 right, 81%, then 12 of 27 on the odd fold). The choice among forms
on a design fold (1.4): the odd fold chose `change` (utility 3.0 against `thing`'s 1.5), the even fold chose `thing`
(11.0 against 4.5 for `specific` and 3.0 for `change`); cross-fitted, that choice retires 19 right and 18 wrong. The folds disagreed, so the final variant
is the rule on all 104 labels: **`thing`, claim cosine >= 0.8 and residual overlap >= 0.3** (in-sample utility 9.0
against `change` 6.0, `specific` 2.0, `rules` 2.0).

**In-sample** (each form's setting fitted on all 104 labels and replayed; the labelled links are tuned on):

| Store | setting | retired | right / wrong / unlabelled | precision of the labelled | E1's right still retired | E1's wrong still retired | demoted (T) | pair r@1 / MRR |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| E1 | - | 99 | 35 / 64 / 0 | 35.4% | 35 | 64 | 0 | 0.500 / 0.620 |
| V2 `thing` (final) | tc 0.8, tj 0.3 | 41 | 27 / 12 / 2 | 69.2% [54-81] | 27 | 12 | 58 | 0.500 / 0.620 |
| V1 `rules` | D-date | 2 | 2 / 0 / 0 | 100% [34-100] | 2 | 0 | 97 | 0.500 / 0.620 |
| V3 `change` | cue, excl=yes | 16 | 12 / 4 / 0 | 75.0% [50-90] | 12 | 4 | 83 | 0.500 / 0.620 |
| V4 `specific` | k<=1, user_ok=no | 22 | 14 / 8 / 0 | 63.6% [43-80] | 14 | 8 | 77 | 0.500 / 0.620 |

Pair intervals (user-level cluster bootstrap, 2,000 resamples) are r@1 [0.400-0.600] and MRR [0.546-0.693] for every
row. The cross-fitted store of the final form (odd users with the setting fitted on even, even users with the one
fitted on odd) scores the same.

## 5. The fresh blind round (`runs/e2b/blind/`)

E2's rubric (`runs/e2b/blind/rubric.md`), two annotator agents (model sonnet, prompts saved as
`annotator_prompt_<A|B>.md`), blind to the variant, 12 items: **2 links with no E2 label** (the final variant's
retiring links that are not among E2's 104; one of them is also in the cross-fitted store of the even fold) and E2's 10
controls. Both links were labelled wrong by both annotators (one restatement, one both-hold addition): **0 of 2**.
Labels equal on 12 of 12 items (Cohen's kappa 1.0); the controls matched the earlier agreed labels **5 of 10** for each
annotator (E2's round: 6 of 10). The two annotators gave the same label on every control, and where they differ from
the earlier labels they differ together (an update read as an addition, another as a contradiction, a restatement as
an addition, an addition as different, a different pair as unclear), which is the same strictness as E2's round: a
link counts as right only when the annotators agree it is an update.
The round is **thin by construction**: a variant that only tightens E1's own guard, and whose candidates are E1's,
writes almost no link E2 did not label (2 of the final variant's 104 links), so the cross-fitted labels carry the
evidence, not the fresh round.
Its 2 links lower the pooled estimate from 22 of 40 (55.0%) to 22 of 42 (52.4%); had both been right the pool would
have been 24 of 42 (57.1%): the verdict does not depend on them.

What the demoted links are (the E2-labelled ones, stricter of two; section 3 of `runs/e2b/e2b_table.md`): of the 58
that the final variant demotes, 8 are updates, 26 different things, 22 both-hold additions, 2 unclear; of the 83 that
`change` demotes, 23 are updates, 27 additions, 25 different things, 5 restatements, 3 other.

## 6. Run 1 and run 2: one correction after the first replays

The pre-registration (1.1) says a variant that only demotes writes E1's memories. In the first replays (kept in
`runs/e2b/run1/`) it did not: slot adoption (E1: a claim with cosine >= 0.92 to a *current* memory of the subject in
another slot takes that slot) still saw the earlier end of a succession, which stays current, and 3 users (conv-5, 9,
13) got different memories (conv-5 two fewer, conv-9 one more, conv-13 one differing text). The code was brought in line with the frozen text (adoption skips memories
that are not comparison candidates: `m.current and m.comparable`, identical to E1's rule for E1's own policy) and
everything downstream was rerun. Nothing the fit reads changed: `fit.json` and the candidate table are byte-identical
in both runs, and the cross-fitted numbers, the final variant (`thing` 0.8 / 0.3) and its retiring-link counts (41)
are the same. What did change: run 1 had 4 unlabelled links in its fresh round (the same 2 retiring links as run 2 and 2
successions from the diverging users conv-5 and conv-13; 0 of 4 right, controls 6 and 7 of 10, kappa 0.90), run 2 has 2 (0 of 2). Run 1's pooled estimate
was the same 22 of 42. Both are in the repository; run 2 is the one reported.

## 7. What is in-sample, and other caveats

* **In-sample:** every number of the in-sample table in section 4 (settings fitted on all 104 labels; "27 of 39" and
  the like), the design-fold numbers of the cross-fit, and the *idea* of each form (suggested by E2's pooled
  aggregates; section 1.0). **Not tuned on:** the held-out cells of the cross-fit (but the folds are 14 and 13 users and
  the forms came from pooled aggregates), E1's 5 conflicts, the fresh round's 2 links, and the pair recall (unchanged).
* **The E2 labels are model annotators**, a reconstructed rubric, kappa 0.86 in E2; a link counts as right only when
  both gave the right label. The same annotators' agreement with N2's controls is 5-6 of 10, so "right" is strict.
* **Small numbers.** 104 labelled links, 99 supersessions in 27 users; the held-out cells are 14-35 links; one
  probability-course user holds 20 of the 98 BEAM links. The odd fold contains E1's calibration users (conv-5, 11, 15,
  17, 19), as in E2.
* **The demotion semantics are a choice.** A demoted memory stays current for Search but is no longer a comparison
  candidate (as a retired one is). Not tested: not linking at all, which leaves the older memory a comparison candidate
  and so changes later merges and the memory set.
* **Pair recall did not move** under the link rules tried (the scorer does not read links and the memories of every
  final store are E1's; link rules could change it only through a changed memory set, and run 1's three changed users
  still scored 0.500 / 0.620): the pair bar is a no-regression check. E2's remark that turning typed comparison off halves pair recall concerns
  merging, which these variants do not touch.
* **Errors fixed on the way (none depended on a score):** the adoption mismatch of section 6; the report script's first
  conflict count was 0 of 5 because of a text-orientation bug (fixed; the value is E2's 3 of 5) and its parity clock was
  after every `valid_to` (fixed to a clock before them). The report script was also extended at 20:31 UTC, after the fresh labels had been
  scored, with the user-level cluster bootstrap and the composition of the demoted links; both are descriptive and no
  verdict reads them. `runs/e2b/harness_check_e1_policy_vs_e1.json` was regenerated from run 2's check
  (`runs/e2b/logs/check_e1.out`; same content as run 1's).
* **One addition to the pre-registration, disclosed before any fresh label:** `typed_e2b_blind.py --also` adds the
  cross-fitted stores' unlabelled retiring links to the fresh items (it added none that the final store lacked).

## 8. Recommendations

1. **Do not keep E1's link rule as it is.** 64 of its 99 retirements are not updates (all but 3 are different things,
   both-hold additions or restatements). Whatever replaces it should retire only on evidence that the new statement is a change of the same thing.
2. **The cheapest candidate is `change`**: retire only when the new sentence reports a change (a change cue, a "from X
   to Y" that names the old value); otherwise record nothing or a relation that keeps both. Held out it was right 13 of
   18 times (about 72%) and avoided 59 of 64 wrong retirements, at the price of losing 22 of 35 right ones. **That is a
   post-hoc reading** of a pre-registered table, from 18 links, and the pre-registered rule did not select it. It needs
   a confirmatory test on new users with one setting frozen first (`cue` with `excl` fixed in advance: the two
   folds chose different values, and they retire 18 and 16 links in-sample). That needs new links, hence new
   extractions or new users: the 27 users' labelled links are used up.
3. **Do not present successions as a timeline of the same thing.** Only 14-35% of demoted links are updates. If the
   demoted relation is kept, a reader-facing label should say "related, not replaced", or the pair should not be
   linked (untested: see the caveat on demotion semantics).
4. **Treat E1's guard and E2's 104 labels as spent.** Any further rule tuned on them needs the same cross-fit, and
   the fold results above show how far a setting that looks 81% right on one half is from the other half.
5. For the pair-recall question (E2's), link rules are not the lever; E1's merging and identity are.

## 9. Files

| Path | What |
| --- | --- |
| `docs/E2B.md` | this report; section 1 is frozen (sha256 and time in `runs/e2b/prereg.json`; `runs/e2b/prereg_E2B_section1.md` is a copy that also holds the title and intro lines, so the hash is of the text from its "## 1." heading on) |
| `schema/links.tql`, `tam/typed/links.py` | the timeline relation and functions; the forms, features and `PolicyMemStore` |
| `scripts/typed_e2b.py`, `typed_e2b_fit.py`, `typed_e2b_blind.py`, `typed_e2b_report.py` | replay and check; cross-fit; fresh round; scoring, parity, tables |
| `tests/test_e2b.py` | 5 unit and 2 server tests |
| `runs/e2b/fit.json`, `metrics.json`, `e2b_table.md`, `parity_final.json`, `harness_check_e1_policy_vs_e1.json` | metrics only (no dataset text) |
| `runs/e2b/stores/<name>/` | the replays: `e1`, `final`, `all_rules`, `all_change`, `all_specific`, `cf_thing_odd`, `cf_thing_even` (stores with the candidate log, databases `e2b_<name>`) |
| `runs/e2b/scores/`, `runs/e2b/blind/` | E0's scorer outputs; the fresh round (review files hold dataset text: runs/ only) |
| `runs/e2b/run1/` | the first replays and fresh round (section 6) |

**Changes to existing files** (all backward-compatible; E1 and E2 tests pass, E1's policy reproduces E1's stores):
`tam/typed/memstore.py` only: `Mem.comparable` (default True); `MemStore.LINK_Q` (the link template per kind) in place of
the inline choice; `MemStore.msg_text` (message contents, unused by E1); `linkable()` and `choose_links()` factored out
of `add()` unchanged in behaviour; slot adoption also requires `m.comparable` (true for every memory in E1). E2's scripts
are imported (`typed_e2.check`, `typed_e2_score.score_one`, `typed_e2_blind` helpers), never modified; the report
script points `typed_e2_score`'s output directories at runs/e2b at run time.
