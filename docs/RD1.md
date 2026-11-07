# RD1: how to show updates and contradictions to the reader (2026-11-07)

**Status: complete. Section 1 was frozen before any answer was read; results are in section 2 (verdicts in 2.0, what to ship in 2.1).**

Question: for facts that change, what should the reader be shown: every version as a timeline, only the resolved current value,
or a tri-state (confident retirements as "was X, now Y", weak links as "related earlier note, not replaced")? How does the
answer depend on link precision (our extractor's links are 36 to 52% precise)? Three parts: **A** exact keys (separates the
rendering from the extraction), **B** our data (BEAM 100K, E1 and E2b stores), **C** read-time selection (diagnostic).

## 1. Pre-registration (written before any answer was read; frozen)

Frozen at the time recorded in `runs/rd1/prereg.json` (sha256 of this section, from this heading to the line before
"## 2."). Everything after section 1 was written after it.

### 1.0 What was looked at before this section

* **Read:** the structures research reports (`00_synthesis`, `02`, `03`, `05`), README, docs/STAGE3.md, P1, E2.md
  (section 12), E2B.md, TIER1.md, E0_BENCHMARK.md, and the code of the Tier 1 reader and judge.
* **Computed without any reader or judge:** (A) the parse of the two benchmark contexts, the key and link counts, the
  retrieval success of the embedder on the questions, the wrong-link sets and how often they touch a question's
  fact (section 1.2); (B) the sample, the order, how many questions have differing contexts under the three
  renderings, how many labelled pairs the stores join, and the model-free evidence-presence of every arm
  (`runs/rd1/b_static.json`); (C) the folds and the model-free baselines and ceiling (`runs/rd1/c_baselines.json`).
  These are label-based for B and C (E0's pair labels) but involve no model output.
* **Not looked at:** any reader answer or judge verdict for any part. A pilot on **invented** facts (not the
  benchmark) is run first in the Mac job, for timing and to choose the number of calls in flight; its replies are not
  results.
* **Consequence.** The designs below were fixed from the briefing and the structure counts above. Where a count made a
  bar unreachable (section 1.5) the bar is kept and the limit is stated, not moved.

### 1.1 Models, scoring, statistics (all parts)

* Reader `qwen3:30b-a3b-instruct-2507-q4_K_M` at temperature 0, thinking off, on the Mac's Ollama; judge `qwen3:14b-q8_0`,
  thinking off (as D2). Local stand-ins for AML's gpt-4o-mini and Qwen3-14B: **reader-level results are directional.**
* Every reply is cached (sqlite per part under `var/rd1/`), every finished call is appended to a rows file, and every
  chat job runs under `flock /home/user/typedb-agent-memory/var/mac_chat.lock` as a nohup job with a log. Jobs are cut
  by wall clock at fixed points of a fixed order (1.6); the analysis set is the completed prefix, and the write-up
  states which prefix.
* Paired bootstrap over questions (10,000 resamples, seed 0, percentile 95% interval) for every difference, in
  percentage points; Wilson intervals for single proportions. Part C also bootstraps over users.
* TypeDB is not started: the renderers read the stored dumps of E1 and E2b. E2b verified that its three TypeDB link
  functions return the same chains as those dumps (0 mismatches, `runs/e2b/parity_final.json`).

### 1.2 Part A: exact keys (MemoryAgentBench FactConsolidation, single-hop)

**Source and licence.** The benchmark's Hugging Face dataset card and its GitHub repository both state the MIT licence,
which permits research use. The `Conflict_Resolution` split (parquet, sha256 begins `24d5c3f09ce0ce15`) was downloaded
to `data/rd1_mab/` (git-ignored). The two smallest single-hop contexts are used: `sh_6k` (455 numbered facts) and
`sh_32k` (2,310 facts), 100 questions each.

**Parse.** 40 sentence frames (listed in `tam/rd1/fc.py`) split every fact into subject, relation, value and serial; all
2,765 facts parse. A **key** is (subject, relation). In both contexts every key has one or two versions: the second
version is a counterfactual edit placed later. The **exact supersession link** joins the two versions of one key (161
links in `sh_6k`, 837 in `sh_32k`). Of the 200 dataset questions, 198 are used: a question is mapped to the key whose
subject occurs in it and whose newest value is the gold answer; two questions in `sh_32k` whose gold answer is the older
value of their key are excluded (a quirk of the data). 137 mapped keys have two versions ("chained"), 61 have one.

**Questions.** *Current* = the 198 dataset questions. *Historical* = 100 generated questions (50 per context, seeded
draw from the chained keys whose two values differ) asking for the value before the most recent update of one fact,
written as a blanked sentence of that fact; gold = the older value.

**Retrieval (shared by all arms).** Facts embedded as documents and questions as queries with qwen3-embedding:0.6b (the
service's embedder, cached); the **top 10** by cosine, ties by lower serial. Both versions of the gold key are in the top
10 for every current and every historical question, so retrieval does not separate the arms here.

**Arms.** The prompt is AML's open-ended answer template verbatim (`tam/tier1/prompts.py`, including its "prefer the most
recent supported memory" instruction), the memory block holding one header line and the lines below. Header lines
explain what the reader needs to know: serial numbers, a larger one is newer; for (b) that versions are listed oldest
first with the newest marked; for (c) that only the newest known version is listed.

* **(a) facts:** the 10 retrieved facts with serials, in retrieval order.
* **(b) timelines:** one line per link component containing a retrieved fact; a component's versions oldest first
  (at most the 5 newest), the newest marked; nothing hidden. Components can reach facts that were not retrieved.
* **(c) resolved-only:** each retrieved fact is replaced by the head of its link chain (following the newest successor);
  a fact that a link supersedes is never shown; duplicates removed.
* Link sets: exact (precision 100%) for the main contrast; for (b) and (c) also corrupted sets at precision 90%, 72% and
  52% (right links / all links), by adding W = round(T (1/p - 1)) wrong links to the T exact links. A wrong link joins an
  older fact to a **newer fact of another key with the same relation**; its older end is a fact that no link supersedes
  (so a wrong link hides a still-true fact), each older end is used once, ends drawn at a fixed seed (20261107). The wrong
  links of a higher precision are a prefix of those of a lower one.
  Wrong links, `sh_6k` / `sh_32k`: 18 / 93 (90%), 63 / 325 (72%), 149 / 773 (52%).
* Label-free hit rates of the wrong links on the current questions (share of questions whose newest gold fact is the older
  end of a wrong link, `sh_6k` / `sh_32k`): 90%: 5% / 11%; 72%: 23% / 23%; 52%: 56% / 45%. FactConsolidation is link-dense (an exact link retires 35% of the facts in `sh_6k` and 36% in `sh_32k`; E1's 99 links on 4,306 memories retire 2.3%), so a given precision hits far more
  questions here than in our stores. The write-up therefore also splits the noisy-link results by whether the gold fact
  was hit (section 1.2, "crossing").

**Reader call.** One call per (question, arm); at most 128 output tokens (AML sends none; a local latency guard, flagged
if reached).

**Scoring** is deterministic (no judge). Answers and values are normalised as the benchmark's substring-match metric
(lower case, no punctuation, no articles), matched on whole tokens. **Strict (primary):** a gold value occurs and no other
version's value of the same key occurs (an answer that names both versions is not a clear answer); a value that contains or is
contained in a gold value is not counted as another value. **Lenient (secondary):** a gold value occurs.

**Metrics and bars (points of strict accuracy; point estimates judge the bar, intervals reported).**

* A1: on the current questions, (b) at exact links >= (a) + 10.
* A2: on the current questions, (b) at exact links >= (c) at exact links - 3.
* A3: on the historical questions, (b) at exact links >= (c) at exact links + 30.
* **Crossing.** For each precision level, b - c on the current questions (paired bootstrap). The crossing precision is the
  linear interpolation of b - c between adjacent levels where it changes sign (none if it does not). Resolved-only should
  be shipped for a link class only if that class's precision is at or above the crossing. Because the density differs
  from our stores, the report also gives accuracy of (b) and (c) separately for questions whose gold fact was and was not
  hit by a wrong link, and the hit rate at which the two arms cross, h* = (c_clean - b_clean) / ((c_clean - b_clean) +
  (b_hit - c_hit)), to be applied to the hit rate our stores would have.
* Reported besides: chained versus unchained questions, per context, lenient scoring, and the share of answers naming both
  versions.

### 1.3 Part B: our data (BEAM 100K, 20 users)

**Stores.** E1's stores (`runs/e1/v5_final_all`, 4,306 memories, 99 supersession links, 5 conflicts) and E2b's final variant
(`runs/e2b/stores/final`, the same memories; of E1's 99 links, 41 are retiring supersessions and 58 are demoted to
successions; the same 5 conflicts). The rule of E2b's final variant was chosen on all 104 labels (docs/E2B.md section 4):
the labels used to pick it are spent, which favours that variant on the labelled pairs.

**Search.** Shared by all arms: the A2 `fitw0` item list at 8,192 tokens (the Stage 2 dump, the 45 questions without evidence
rebuilt as B1 did), then the 10 memories of the user nearest the question by cosine (all memories, including ones a link
retires or demotes; a repeated sentence is dropped). Memory lines are **appended after the items** (so the three prompts share
their long prefix and the reader's KV cache serves arms 2 and 3). The items are the Stage 2 list cut at 8,192 tokens (10 to 88
items); the reader's prompt budget is 12,288 o200k tokens (items plus at most 654 tokens of lines) and the item cap is raised
to 150 so that no item is dropped (asserted). Questions without evidence take their items from B1's items step, which matches
the Stage 2 dump on all 355 shared questions.

**Renderings.**

* **N, no links:** one plain line per memory, in rank order, with its date.
* **T, all-timeline (E1's links):** memories joined by an E1 supersession path form one line, every version oldest first, the
  newest marked; nothing hidden (at most the 5 newest, with the count of older ones left out).
* **S, tri-state (E2b final):** a chain of retiring supersessions is one line "was ... then ... now ..."; a succession is
  appended to the line of a retrieved end as "Related earlier note, not replaced" or "Related later note, not replaced"
  (at most 2 per line); a succession never puts a memory into a chain.
* E1's conflicts (identical in E1 and E2b) are rendered as a "said both" line in T and S and not in N; the line replaces the
  memory's own line. When both ends of a succession are retrieved, each gets a note about the other.

**Sample.** TARGET: the 80 BEAM knowledge-update and contradiction questions that E0 labelled with message pairs (40 + 40).
CONTROL: 5 questions in each of 7 other categories (abstention, information extraction, instruction following, multi-session
reasoning, preference following, summarization, temporal reasoning; event ordering is left out because its judge costs 27
calls per question), seeded draw, 35 questions. Total 115.

**Order.** Class D = the three prompts differ in at least one pair of arms (40 of 115: knowledge update 20, contradiction 10,
control 10; of the 40, N differs from T in 40, T from S in 36 (26 of them targets), N from S in 40); class I = all three
identical (75). Class D questions run first, targets alternating knowledge update and
contradiction with a class-D control after every four targets, then the remaining class D; class I last and arm N only
(answers are identical in all arms, so they contribute a difference of exactly 0). The order is `runs/rd1/b_order.json`.

**Scoring.** Tier 1's BEAM rubric pipeline: the batched rubric judge (judge `qwen3:14b-q8_0`, thinking off), score s_i per
question; a judge-parse error scores 0, as in every Tier 1 run.

**Metrics and bars.**

* B1 (primary): S - T on TARGET, all 80 questions, class I counting 0. **Bar: >= +8 points.**
* B2: T - N and S - N on TARGET; by kind; each also on the class-D targets alone (30).
* B3 (no harm): S - T on CONTROL, all 35 (class I as 0). **Bar: not below -1.5 points.** Also S - N and T - N.
* B4 (no reader; all 80 pairs; already computed, `runs/rd1/b_static.json`): per arm, how many link assertions the lines make ("was/now", timeline joins, weak notes), how
  many of them join the two ends of a labelled pair (a lower bound on right links; the rest are unlabelled, not claimed wrong),
  and whether both ends of a pair are shown with its status.

### 1.4 Part C: read-time selection (diagnostic; needs one reader call at Search time)

E0's 80 BEAM pairs (40 knowledge update, 40 contradiction), E1's stores. For a question, the top 15 memories by cosine (all
memories, repeated sentences dropped); the reader lists the numbers of the memories that state a value for what is asked
(JSON, text only, no dates, no links); **the latest of the listed is picked in code** by the key (date of the memory,
latest message position it cites, memory number). An empty list falls back to the top-1. Metric: the returned memory cites
a message of the pair's newer side ("exactly latest"). Baselines: B1 = latest of the top 3 by the same rule; B2 = E1's slot
head of the top hit (the latest memory of the top hit's slot that no E1 supersession retires). Context: latest of all 15, the
top-1, and the ceiling (any of the top 15 cites the newer side).

**Folds (explicit, seed 20261107:rd1c).** E1's development users (conv-1, conv-3) and its calibration users (conv-5, 11, 15, 17,
19) are never in the development fold (docs/E2.md section 12). Development fold: users 2, 6, 7, 8, 12, 13, 14, 16, 18, 20 (40
pairs). Report fold: users 1, 3, 4, 5, 9, 10, 11, 15, 17, 19 (40 pairs; 7 of the 10 are E1's development or calibration users,
which favours B2 there; the 12 pairs of the 3 clean users are reported apart).

**Protocol.** Two prompt wordings (V1 plain; V2 adds "only if it gives a value for the same specific thing") are run on the
development fold; the one with the higher exactly-latest count there is chosen (tie: V1) and written to `runs/rd1/c_choice.json`
**before any report-fold call** (the script refuses otherwise); the chosen wording is run on the report fold; nothing else is
tuned. **Bar: method >= the better of B1 and B2 + 15 points on the report fold** (the better baseline is picked on the same
fold, which favours the baseline). Paired bootstrap over pairs and over users.

### 1.5 What n can resolve (stated before the results)

* **A.** 198 current questions: a Wilson interval on a 90% accuracy is about +/-4 points; a paired difference with 8% of questions
  discordant has an interval of about +/-4.5. A1 and A2 can therefore be called only when the observed gap is clearly beyond
  the bar (A1 at 15 or more, or 5 or less; A2 at 6 or more away from 0). A3 (100 questions) is resolved if (c) is near 0 and
  (b) near 70 or more. The noise levels share the questions, so their differences are tighter than independent samples.
* **B.** In 80 target questions only 30 have different contexts across the arms (26 between T and S); everything else is a tie.
  Reaching +8 points over all 80 needs a mean gain of about +25 on the 26 questions where S differs from T, with an interval of
  about +/-9 points over the 80 at best. **The bar cannot be confirmed except by a large effect; a smaller one, or a null, is not
  evidence of no effect.** The control bar (-1.5) is below the resolution of 35 questions (interval about +/-3 even if only 10
  differ).
* **C.** 40 pairs per fold: a proportion has an interval of about +/-15 points, so +15 over a baseline near 35% is resolved only
  if the method reaches about 60% or more (24 of 40); a smaller gain, or a null, is not evidence of no effect.

### 1.6 Mac schedule, order and cut rules

Total budget about 2 hours of model time (A 50 minutes of calls, B 65, C 10, pilot and model loads 5), in jobs that each hold the
lock for their duration and are short enough that other jobs get turns.

1. **Job A1** (about 35 min): pilot (24 calls at 1 in flight and 24 at 3 in flight on invented facts; 3 in flight is used if it is
   at least 20% faster per call), then Part A stages S1 (current: a, b100, c100) and S2 (historical: a, b100, c100), cut after 30
   minutes of calls. Parts B and C use the same number of calls in flight.
2. **Job A2** (about 20 min of calls): S3 (current: b72, c72), S4 (current: b52, c52), S5 (historical: b72, b52), then, only if time
   is left in the cut, S6 and S7 (the 90% level). Cut after 20 minutes of calls.
3. **Jobs B1 and B2** (cut after 35 and 30 minutes of wall clock, 65 in all): Part B in the order of 1.3, chunks of 6 questions
   (reader calls, then judge calls); B2 continues B1's order. Class D alone is about 116 reader and 116 judge calls, estimated at
   70 minutes, so a cut may leave the last class-D questions undone; the report states the prefix.
4. **Job C** (about 10 minutes, run after A1): Part C: `dev`, `choose`, `report_fold`, `report`.

Queue order: A1, C, B1, A2, B2, each step taking the lock on its own.

Question order inside every stage is a seeded permutation fixed in `var/rd1/a/plan.jsonl` (sha256 in the pre-registration file),
question-major (all arms of a question together), so any prefix is balanced. A cut leaves a stage partial; paired contrasts use
only the questions whose two arms are both complete, and every table states its n. Nothing is re-ordered, dropped or re-run after
a result is seen; a failed call is retried by resuming the same job.

### 1.7 Changes to existing code

None. New files only: `tam/rd1/` (fc.py, render_links.py, b_*.py, select.py), `scripts/rd1_a.py`, `scripts/rd1_b.py`,
`scripts/rd1_c.py`, `tests/test_rd1_a.py`, `tests/test_rd1_b.py`, `tests/test_rd1_c.py`, this document, `runs/rd1/`.
## 2. Results (written after the runs; section 1 above is unchanged)

### 2.0 Verdicts

| Part | Bar (pre-registered) | Result | Verdict |
|---|---|---|---|
| A1, current, exact links | (b) timelines >= (a) facts + 10 | b - a = **+54.5** [+47.5, +61.6] (99.5 vs 44.9) | **met**; far beyond the bar |
| A2, current, exact links | (b) >= (c) resolved-only - 3 | b - c = **+8.6** [+4.5, +12.6] (99.5 vs 90.9) | **met**; (b) is above (c), not just level with it |
| A3, historical, exact links | (b) >= (c) + 30 | b - c = **+99.0** [+97.0, +100.0] (100.0 vs 1.0) | **met** |
| A crossing | where resolved-only passes timelines | **none**: b - c is +8.6, +11.1, +18.7, +31.8 at link precision 100, 90, 72, 52% | resolved-only never wins in range |
| B1, 80 targets | tri-state >= all-timeline + 8 | S - T = **-0.6** [-3.8, +1.3] (ties counted) | **not met**; a null |
| B3, 35 controls | S - T not below -1.5 | S - T = **-2.1** [-6.4, 0.0] (one summarization question) | **not met**, below the resolution of the sample |
| C, report fold | method >= better baseline + 15 | 13/40 vs 15/40: **-5.0** [-27.5, +17.5] | **not met**; a null with a wide interval |

Reader-level results use local stand-ins and are directional. Every number below is in `runs/rd1/` (metrics only).

### 2.1 What to ship

* **Show the links as a timeline: all versions, newest marked, nothing hidden. Do not ship resolved-only.** On exact keys the timeline
  matched or beat resolved-only on current questions (99.5 vs 90.9) and answered the "what was it before" questions that
  resolved-only cannot (100 vs 1). As link precision fell, the timeline lost 1.5, 4.0 and 15.7 points (at 90, 72 and 52%) while
  resolved-only lost 4.0, 14.1 and 38.9. Our retiring links are 36 to 52% precise (E1 36.5%; E2b's final rule 52.4% on links
  nobody tuned on), which is the 52% row.
* **The tri-state is not distinguishable from the all-timeline on our data (-0.6 points, [-3.8, +1.3]).** Only 26 of the 80 target
  questions have different prompts under the two, and the links join the labelled older and newer memories in only 8 of 80 pairs. The
  data show no measurable gain and no measurable cost (the one control signal is a single summarization question going the wrong way,
  S - T -2.1 [-6.4, 0.0], which misses the -1.5 bar). The tri-state wording is the more cautious reading of a weak link, so it is a
  reasonable default for demoted links, but this experiment cannot show that it helps.
* **Resolved-only is worth considering only for a link class that is almost never wrong.** If the share of questions whose newest
  fact is wrongly retired is above roughly 1 to 2% (well under 2%; the threshold is 0.4% on the point estimate and spans 0 to 2.2% over
  the interval of the clean-question accuracy), timelines win even when the reader follows a lone resolved fact perfectly (2.2). E1's
  links retire 93 of the 4,306 BEAM memories (2.2%), and 64 of the 99 labelled retirements over 27 users were wrong (about 1.1% of the
  27 users' 6,030 memories), before counting that update questions sit in the slots where links are written.
* **Read-time selection is not worth a model call at Search time** (2.4).

### 2.2 Part A: exact keys

198 current questions (137 whose key has two versions, 61 with one) and 100 historical questions over the two smallest single-hop
contexts; 2,382 reader calls (894 in stages S1 and S2, 1,488 in S3 to S7, all completed, including the 90% level); no answer reached the
128-token guard (longest 29). Strict accuracy, %, with Wilson 95% intervals:

| Arm | Current | Historical |
|---|---|---|
| (a) facts with serials | 44.9 [38.2, 51.9] | 49.0 [39.4, 58.7] |
| (b) timelines, exact links | 99.5 [97.2, 99.9] | 100.0 [96.3, 100.0] |
| (c) resolved-only, exact links | 90.9 [86.1, 94.2] | 1.0 [0.2, 5.4] |

Lenient scoring changes none of the contrasts by more than 1.1 points (`runs/rd1/a_metrics.json`). The 61 current questions
whose key has one version are answered correctly by (a) in 100% and by (b) in 98.4% (one miss); the 137 chained ones are the test: (a) 20.4%, (b) 100%, (c) 86.9%.

**Noisy links** (current questions; the wrong links of a higher precision are a subset of those of a lower one):

| Link precision | (b) timelines | (c) resolved-only | b - c [95% CI] | (b) historical |
|---|---|---|---|---|
| 100% | 99.5 | 90.9 | +8.6 [+4.5, +12.6] | 100.0 |
| 90% | 98.0 | 86.9 | +11.1 [+6.6, +15.7] | 98.0 |
| 72% | 95.5 | 76.8 | +18.7 [+13.6, +24.2] | 90.0 |
| 52% | 83.8 | 52.0 | +31.8 [+25.3, +38.4] | 71.0 |

Wrong links hit the newest gold fact (the older end of a wrong link) for 5% / 11% of questions at 90% precision (6k / 32k contexts),
23% / 23% at 72% and 56% / 45% at 52%, so FactConsolidation is far denser in links than our stores (a given precision hits many more
questions). Splitting by whether the gold fact was hit, pooled over the three noisy levels (162 hit, 432 clean):

| | (b) timelines | (c) resolved-only |
|---|---|---|
| gold fact not hit (432) | 99.8 | 93.1 |
| gold fact hit by a wrong link (162) | 72.8 | 15.4 |

A hit costs timelines 27 points and resolved-only 78 (the fact is gone). **Part of the timeline cost is the cap, not the label:** a
joined component shows only its 5 newest versions, and at noisy levels the cap left the newest gold fact out of the (b) prompt for 33
of the 162 hit questions (4 of 46 at 72%, 29 of 100 at 52%, none at 90% and 100%; `runs/rd1/a_diagnosis.json`); (b) was right on 7 of
those 33, against 111 of the 129 hit questions where the fact was shown (86%). So "nothing hidden" holds only up to the cap, and
timelines without the cap would probably lose less (not run). Because timelines are already ahead of resolved-only on clean
questions, the hit rate at which resolved-only wins does not exist for the observed reader (`h*` = none). **Sensitivity (post hoc): if
the reader followed a lone resolved fact perfectly (100% on clean questions), resolved-only would win only below a hit rate of about
0.4% (0 to 2.2% across the interval of the clean-question accuracy of (b), which rests on one miss in 432).**

**Why the gap at exact keys is probably larger than it would be on natural memories (post hoc diagnosis, counts of answers).** The
benchmark's newest facts are counterfactual edits, so the older value is the one the reader already believes. In (a) the reader gave
the older value alone in 107 of 198 current answers and the newest alone in 89 (two named both); it did not use the serial numbers
or the "prefer the most recent" instruction. In (c), with only the newest fact shown, 15 answers gave the older value. In 12 of the 15 the older value's string was in the prompt
as the value of another retrieved fact with the same relation, so a copy from a neighbour cannot be separated from the reader's own
knowledge; in 3 it was in no line, which only own knowledge explains. In (b) the old value is shown and marked
superseded, and the reader accepted the newest in 197 of 198. On historical questions (c) gave the current value in 93 of 100
answers. So the +8.6 of A2 may be partly a property of counterfactual facts and same-relation distractors; the noise result (resolved-only
collapsing when a wrong link hides a true fact) does not depend on it. Counts of named values are within one answer of a literal token
match (89 / 2 versus 88 / 3 for (a), 93 versus 94 for historical (c)).

### 2.3 Part B: our data (BEAM 100K)

115 sampled questions (80 targets, 35 controls); class D (prompts differ) 40, all run in the pre-registered order by job B1 (37.7 minutes,
66 of 115 questions attempted: the 40 class-D questions with three arms and 26 class-I questions with arm N only). The 49 class-I
questions not run, and all class-I questions, differ in no arm, so every contrast counts them as exactly 0. Judge parse errors 0.

Paired differences, points of s_i x 100 [95% CI over questions], class I counted as 0:

| Set | S - T | T - N | S - N |
|---|---|---|---|
| 80 targets | -0.6 [-3.8, +1.3] | +1.3 [0.0, +3.8] | +0.6 [-3.1, +4.4] |
| knowledge update (40) | -2.5 [-7.5, 0.0] | +2.5 [0.0, +7.5] | 0.0 [-7.5, +7.5] |
| contradiction (40) | +1.3 [0.0, +3.1] | 0.0 | +1.3 [0.0, +3.1] |
| 35 controls | -2.1 [-6.4, 0.0] | +1.7 [0.0, +5.0] | -0.5 [-1.4, 0.0] |
| the 30 class-D targets | -1.7 [-10.0, +3.3] | +3.3 [0.0, +10.0] | +1.7 [-8.3, +11.7] |

Answers differ between arms for 11 (N vs T), 8 (T vs S) and 14 (N vs S) of the 40 class-D questions, but a score changes for only 4
targets and 1 control (S - T: two contradiction questions better and one knowledge-update question worse; the control, a
summarization question, worse). On the class-D questions the arm means are N 37.1, T 41.0, S 37.9.

**Why the arms barely differ (no reader).** The stores' links join the labelled older and newer memory in 8 of the 80 pairs for
the all-timeline (7 timelines, 1 contradiction line) and 7 for the tri-state (4 chains, 2 weak notes, 1 contradiction line); both
memories are already in the reader's top-10 lines in 54 pairs and in the items plus lines in 72, so the evidence reaches the reader in
every arm and the arms differ only in labelling. Link assertions shown over the 80 target questions: all-timeline 39, of which 9 join
a labelled pair (the rest are unlabelled, not shown wrong); tri-state 20 retiring ("was / now"), 7 labelled-right, and 28 weak notes,
4 labelled-right. At the question level the displayed links are rare (T: 0.49 per question), which is why no rendering can move the
score much here; Part A shows what the rendering does when links are dense.

### 2.4 Part C: read-time selection (diagnostic)

Folds as pre-registered. Development fold (chosen on, optimistic): V1 11/40, V2 17/40, so V2 was chosen before any report-fold call.
Report fold, "returned memory cites a newer-side message", n = 40 pairs from 10 users:

| | Report fold | Dev fold |
|---|---|---|
| model lists, latest in code (V2) | 13/40 (32.5%) | 17/40 (42.5%) |
| B1: latest of the top 3 | 15/40 (37.5%) | 11/40 (27.5%) |
| B2: E1's slot head of the top hit | 15/40 (37.5%) | 11/40 (27.5%) |
| latest of all 15 | 2/40 | 0/40 |
| ceiling: a top-15 memory cites the newer side | 34/40 | 35/40 |

Method minus the better baseline on the report fold: -5.0 points (paired bootstrap over pairs [-27.5, +17.5], over users [-30.0,
+20.0]); the bar (+15) is not met, and the interval is too wide to say the method is no better than a baseline. The three users
E1 was not developed on (12 pairs) show the method at 3/12 against B1 8/12 and B2 6/12; the seven E1 development or calibration
users (28 pairs) show 10/28 against 7/28 and 9/28 (they favour B2, as noted). The listed set contains a newer-side memory in only
16 of 40 report pairs (mean 2.0 memories listed, 4 empty replies fell back to the top hit), against a ceiling of 34, so most misses
are the model not listing the right memory, not the code's pick. The contradiction questions are mostly yes/no, which the "state a
value" wording fits poorly. One model call per query is needed at Search time. Not worth shipping on this evidence.

### 2.5 Mac time and queueing

Chat-model time under the lock: job A1 9.3 minutes (pilot 24 calls at 1 in flight 0.92 s per call, 24 at 3 in flight 0.51 s, so 3 in
flight was used; 894 reader calls), job C 1.3 minutes (120 calls), job B1 37.7 minutes (142 reader and 142 judge calls, 116 of them for class D, 3 in flight), job A2
11.6 minutes (1,488 calls): **about 60 minutes in all**, against the 2-hour budget. Waiting for the lock took most of the wall clock
(A1 waited 5 h 20 min behind other jobs). Job B2 (the remaining class-I questions, arm N only, absolute levels) was replaced by a
no-op to save Mac time; it cannot change any contrast.

### 2.6 Deviations after the freeze, and what was looked at

* The report script first scored bar A2 as an absolute difference within 3 (under which it would read "not met", since (b) is 8.6
  above (c)); the frozen text says (b) >= (c) - 3. The script was corrected to the frozen text after the first stage was read, and the
  frozen reading ("met") is the one reported.
* Added after the first results (post hoc, labelled as such above): the `h*` sensitivity with (c) idealised (in `report`) and the counts
  of which value an answer named, whether the older value was in the (c) prompt, and whether the newest fact was shown in (b) (the
  `diagnose` subcommand, `runs/rd1/a_diagnosis.json`; the counts were first made with inline code and `diagnose` reproduces them).
  Neither changes a bar. The only post-freeze edits to `scripts/rd1_a.py` are the A2 bar line, the `h*` block and `diagnose`; no
  frozen copy of the file was kept, so this list is from memory of the edits, and the hash of the file in `runs/rd1/prereg.json` no
  longer matches it. Every other RD1 file matches its hash in `runs/rd1/prereg.json`.
* `var/rd1/a/rows.jsonl` is in completion order with 3 calls in flight, so 646 of 2,382 rows sit off their plan position (by at most 43);
  submission followed `plan.jsonl`, and nothing was re-ordered.
* Job B2 skipped (2.5). The pilot used invented facts; its replies are not results.
* The queue-wait script had a counting bug that delayed wake-ups; it affected no result.
* Existing files changed: none. New files: `tam/rd1/` (`__init__.py`, `fc.py`, `render_links.py`, `b_design.py`, `b_run.py`, `b_static.py`,
  `select.py`), `scripts/rd1_a.py`, `scripts/rd1_b.py`, `scripts/rd1_c.py`, `tests/test_rd1_a.py`, `tests/test_rd1_b.py`,
  `tests/test_rd1_c.py`, the job scripts `runs/rd1/logs/*.sh` and the helper `var/rd1/wait_queue.sh`.
* **Erratum to section 1.3 and 1.2 (frozen text left as written).** The link counts there (99 E1 supersessions, 5 conflicts; E2b final 41
  retiring and 58 demoted; "99 links on 4,306 memories") are totals over the 27 users of the E1 and E2b runs (20 BEAM and 7 LongMemEval-S),
  while the 4,306 memories are the 20 BEAM users'. On the 20 BEAM users E1 has 93 supersessions (2.2% of memories) and E2b's final rule 36
  retiring links and 57 successions (34 of E1's links kept as retirements, 57 demoted, 2 absent; 2 E2b retirements point at a different
  earlier memory than E1's). The renderings used the BEAM stores, so only the quoted counts are affected, not any result.
* The byte count of section 1 in `docs/RD1.md` is now identical to `runs/rd1/prereg_section1.md` (a blank line before section 2 that
  made the first assembled copy differ by one byte was removed).

### 2.7 Limits

* **Local stand-in reader.** Qwen3-30B-A3B ignored serial numbers and the "prefer the most recent" instruction in the facts arm; AML's
  gpt-4o-mini may behave differently, so the (a) number and the (b) - (c) gap at exact keys are directional.
* **Counterfactual benchmark and distractors.** See 2.2: the (c) shortfall at exact keys is the reader's own knowledge or a neighbouring
  fact's value winning over a lone newest fact; the two are not separated.
* **Wrong-link model.** The wrong links are random same-relation pairs with a still-true older end; real extractor errors are chosen by
  similarity and by the extractor's cues and may fall on different facts. The 5-newest cap on a merged component hid the gold fact at
  noisy levels (2.2), which makes the timeline numbers at those levels pessimistic.
* **Link density.** FactConsolidation has a link on 35% of facts; E1's stores on 2.3%. Precision alone does not transfer; the hit-rate
  split in 2.2 is the portable quantity.
* **Part B resolution.** 26 of 80 targets can differ between S and T, so the +8 bar could only be met by a very large effect; a null
  here is not evidence of no effect. The E2b final rule was chosen on all 104 labels, which favours it on the labelled pairs; it did not
  win.
* **Part C resolution.** n = 40 per fold; the report fold holds 7 of E1's development or calibration users.

### 2.8 Files

| Path | What |
|---|---|
| `docs/RD1.md` | this document; section 1 frozen (`runs/rd1/prereg.json`, copy `runs/rd1/prereg_section1.md`) |
| `runs/rd1/a_metrics.json`, `a_report.md`, `a_build.json`, `a_pilot.json`, `a_questions.json` | Part A: metrics, build counts, pilot timing, question ids |
| `runs/rd1/b_metrics.json`, `b_report.md`, `b_static.json`, `b_sample.json`, `b_order.json` | Part B |
| `runs/rd1/c_metrics.json`, `c_choice.json`, `c_folds.json`, `c_baselines.json` | Part C |
| `runs/rd1/logs/` | job scripts and logs, queue log |
| `var/rd1/a`, `var/rd1/b`, `var/rd1/c` | prompts, rows and reply caches with dataset text (git-ignored; not for docs) |
