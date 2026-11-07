# SH1: the tail pack and resolved dates in the served Search

docs/R2.md found that the shipped assembly leaves a median 5.5k of the 32k reader budget unused on BEAM 1M and that
filling it with the next-ranked candidates (the tail pack, "P-pack") raises evidence recall at 32k by +3.31 [+2.53, +4.16]
there, offline only. docs/DT1.md found that writing the resolved date after a relative time expression ("yesterday",
"two weeks ago") puts the gold date in front of the reader in 91% of LoCoMo temporal lists against 46%, with rules and no
model, and recommended shipping it behind a flag with the annotation tokens counted when the assembler picks its rung.
SH1 puts both in the service's Search behind default-off flags (`TAM_TAIL_PACK`, `TAM_DATES`) and checks the served lists
against the offline arms, exactly as docs/S0.md did for the user-turn prior (same 837 questions, same two reader budgets,
same method). No chat model was called; embeddings came from the cache.

**Verdict.**

* **Parity.** 1,674 served Searches per configuration (837 questions at 8,192 and 32,768 reader tokens, four datasets).
  Tail pack on: 1,613 identical to the offline arm, 14 differ only in the order of equal-cosine candidates, 47 differ only
  because the offline arm folds the parts of a long turn into one message (S0's "split turns"), **0 different otherwise**.
  Dates on: 1,625 / 10 / 39 / **0**. Both on: 1,613 / 14 / 47 / **0**. Flags off: **1,674 of 1,674 replies are
  byte-identical to the pre-SH1 service** (ids, contents, scores, `created_at`, at both budgets), and to S0's own captures of
  the same code. In every packed list (1,189 with the pack, 1,181 with both) the packed item holds exactly the messages the
  offline arm's item holds; its id differs by design (`pack_...`, see "What it does").
* **Recall** (evidence recall inside the reader's prefix, Tier 0 v2, served lists; the offline arms read the same to two
  decimals in every cell). On the 837-question sample, all datasets pooled:

  | reader budget | off | tail pack | dates | both |
  |---:|---:|---:|---:|---:|
  | 8,192 | 87.20 | 87.92 (+0.73 [+0.37, +1.17]) | 87.20 (+0.00) | 87.70 (+0.51 [+0.23, +0.84]) |
  | 32,768 | 91.26 | 92.82 (+1.56 [+1.11, +2.05]) | 91.26 (+0.00) | 92.84 (+1.57 [+1.12, +2.07]) |

  BEAM 1M at 32k (8 of the 35 users, 142 questions): 72.69 to 76.10, **+3.41 [+1.91, +5.12]** (R2, all 609 questions at
  pool 200: +3.10 [+2.35, +3.90]; its cross-fitted +3.31 chose pools 300 and 500 for some folds, which this flag does not
  serve). BEAM 100K at 32k +2.05 [+1.24, +2.92], R2's point estimate (same 355 questions). Dates never move recall by
  themselves (the annotation changes what the reader reads, not what is retrieved), but they cost tokens, and where the
  pack fills the budget to the last token those tokens displace messages: **both** is below the tail pack alone at 8k
  (LoCoMo-Refined 96.93 against 97.69, all datasets 87.70 against 87.92) and equal at 32k.
* **Latency** (in-process, warm, as S0 measured it; 419 questions, p50 / p99 in ms, annotation paid in full on every
  dates Search): 32k off 123 / 325, tail pack 140 / 353, dates 157 / 369, both 177 / 395; 8k off 129 / 325, tail pack
  130 / 323, dates 147 / 348, both 151 / 349. The pack costs about 14 to 18 ms at 32k and nothing measurable at 8k; the
  annotation costs 20 to 35 ms when every item is annotated afresh and 2 to 4 ms when the items were annotated before (see "Latency"). Over HTTP,
  one at a time, p99 stays within 1.08 times the flags-off p99 in every cell.
* **Tests.** 47 new tests (28 without a server, 19 against TypeDB); the full suite: **892 passed, 2 skipped, 1 failed**,
  the failure being the known flaky `tests/test_replay.py::test_steady_state_with_fresh_writes_through_restarts`, which
  passes when run alone (below).
* **Not shown.** Tier 0 counts evidence inside the reader's prefix. Whether the reader answers better with a prefix that
  holds 20% more tokens (pack), or with dates written into its context (annotation, whose DT1 gain was measured with a
  local reader on a tuned rule set), and what both do to abstention questions, is a Tier 1 / Stage 4 question. Both flags
  stay off by default until it is answered.

## What it does

**Tail pack** (`TAM_TAIL_PACK`; `tam/service/prior.py` `pack_tail`, called from `MemoryService._search_fit_userturn`). After
the S0 pipeline has produced its list, if the list holds `top_k` items and its whole token count (with 4 framing tokens per
item) is within the reader's budget, the last item is extended with the next-ranked candidates of the capped fused list
(`PriorResult.ranked`, the list the fit assembler ran on) that no item holds yet, each as `[date] content` on its own line,
greedily in that order, a candidate that does not fit being skipped, until the budget is used. The item count stays
`top_k`, the earlier items are unchanged (837 of 837 Searches at both budgets: the first 99 ids are the flags-off ids), the
list stays within the budget (the last item's tokens are counted exactly, not by a sum of parts), and hidden messages cannot
get in: the candidates come from the same templates, so D1's visibility checks and FV2's cuts already applied. This is the
offline arm `tam.r2.arms.pack_tail` at pool 200 (`TAM_RECALL_N` is unchanged); `tam/r2/service.py`, the measurement wrapper
R2 used outside `tam/service/`, is left as it was.

The packed item's `id` is **`pack_<base>+<message_id>+<message_id>...`**: the id of the item it extends (`<message_id>` for
a message, `<first>_<last>` for a window) followed by every message appended, in order. Like a window id it names the
messages the item holds, so `/admin/owner` (the replay's isolation check), the isolation guard and the hidden-message guard
see every one of them (`assemble.item_message_ids`, `parse_pack`, `MemoryService._item_members`). The id is long: 33
characters per appended message, 1,212 on average and 3,304 at most over the packed items at 32k (711 and 2,248 at 8k). Its `score` and
`created_at` are those of the item it extends. R2's measurement wrapper kept the old id and key, which it said was enough to
measure and not to ship.

**Resolved dates** (`TAM_DATES`; `tam/service/dates.py`). After assembly, every relative time expression in the returned
items gets the resolved date right after the phrase (`"... hiking yesterday [= 19 May 2023] ..."`): DT1's resolver
(`tam/dt1/resolver.py`, unchanged), relative rules only (the 21 kinds of the DT1 answer run; the completion rule that dates a
bare "May 3" stays off). The anchor of a line is the date of the `[YYYY-MM-DD HH:MM]` prefix in force, which is the UTC date
of the stored timestamp, which is the datasets' own wall-clock date for LoCoMo and LongMemEval. For date-only sources the
service applies DT1's `date_only_shifted`: when **all** of a user's timestamps are exactly 16:00:00 UTC (midnight read at
UTC+8) the anchor is the next day. The test is per user over all the user's timestamps (a per-message rule would fire on
genuine 16:00 messages): `AnchorTracker` learns it from one grouped TypeDB query (`user_said_at`, 5 to 80 ms) the first time
a Search needs it, and from the Adds this process commits (a user created by this process is known from its first Add and
never scanned; a clock time turns the flag off for good). No dataset in the sample is shifted (BEAM's anchors are midnight
UTC), so the shifted path is exercised by the tests, not by the sample.

**The assembler counts the annotation (DT1 recommendation 1).** While the flag is on the assembler's token counter is
`AnnotatedCounter`: it counts each item as annotated (cached by item key and anchor). The ladder rung, the baseline prefix
and the prior's cap bound, and the tail pack's fill all use it, so the list still fits `TAM_ANSWER_BUDGET` as the reader will
see it. Ids, scores and times never change. Both flags on: the pack first, counting annotated tokens as it grows the last
item, then the whole list is annotated; the result is within budget (tested on random lists). The annotation of a line is
local to the line, which is what lets the pack count a growing item incrementally and the service match DT1's
`annotate_item` on whole items.

**Speed of the annotator.** DT1's `annotate_item` runs a large regex over every line (17 times slower than the service's annotator on
LongMemEval). The service finds the lines that hold a trigger word (`yesterday`, `tomorrow`, `last`, `next`, `this past`,
`this weekend`, `ago`, a necessary condition of every relative phrase) with substring searches on the case-folded text and
runs the resolver only there. It gives the same text as `annotate_item` on all 333,587 messages of the four datasets (not
only the sample) as the service renders them, and on 55,596 six-message windows (`runs/sh1/triggercheck.json`): 0 differ;
6.5 s against 114.6 s on LongMemEval.

### The flags

| setting | default | meaning |
|---|---|---|
| `TAM_TAIL_PACK` | off | `1`, `on`, `true` or `yes` turns the pack on. It needs the prior's path (`TAM_USERTURN` on, `fit`, keyword weight 0); otherwise the startup report says `active: false` and nothing changes |
| `TAM_DATES` | off | `1`, `on`, `true` or `yes` turns the annotation on. `fit` assembly (with or without the prior); ignored under `msg` |

A bad value raises at startup. Off is the S0 Search: the code path is the old one (the token counter is the plain
`TokenCounter`, no pack, no annotator, no TypeDB query), 1,674 of 1,674 replies byte-identical. The startup report
(`/admin/metrics`, `startup.tail_pack`, `startup.dates`) gives `enabled` and `active`; the request log of a Search gains
`pack.added`, `dates.shifted` and, for a user's first scan, `anchor_scan_ms`; `/admin/metrics` counts `search_tail_pack`,
`search_dates` and `search_anchor_scans`. The query library gains one read template, `user_said_at`.

**Forgetting (D1/FV2) is unchanged.** Packed messages are candidates the live templates returned, with FV2's cuts applied,
and the hidden-message guard runs over every message of a packed item. `tests/test_service_sh1.py` runs the salary-forget
scenario with both flags on: the same messages hidden as with the flags off, the notice present, packed items present,
nothing hidden in any item, every item the user's own.

## Method

**Sample and database.** S0's: `runs/s0/sample.json` (seed 20261107), 837 questions with evidence labels, 76,755 messages,
138 users, 11,202 Adds (LoCoMo-Refined 10 users and 240 questions, LongMemEval-S 100 users and 100, BEAM 100K 20 and 355,
BEAM 1M 8 of 35 users and 142). The database is a copy of S0's (`var/s0/typedb/data` to `var/sh1/typedb/data`, TypeDB 3.14.1
with `--development-mode.enabled=true` through `server/ctl.py`, gRPC 52629, HTTP 53629). `sh1_eval.py verify` re-checked
every user's stored message count and content digest against the sample's Adds: 138 users, 76,755 messages, 0 mismatches
(`runs/sh1/verify.json`). The cache check of S0 was repeated: every message and query text of the sample is in the embedding
cache (`runs/sh1/cachecheck.json`), and the cache-only embedder (`scripts/s0_service.py`) logged no miss.

**Served.** The service on port 8311 from `scripts/s0_service.py`, restarted for each configuration, one Search (`top_k` 100)
per question after 5 warm-up Searches, one at a time. Five configurations at each budget (`TAM_ANSWER_BUDGET` 8,192 and
32,768): the **pre-SH1 code** (a snapshot of `tam/` and `schema/` taken before the first edit, `var/sh1/orig/`), flags off,
`TAM_TAIL_PACK=1`, `TAM_DATES=1`, both. 10 captures of 837 replies, 0 failures.

**Offline arms** (`tam/sh1/arms.py`, `Sh1Expander`, new files): `off` is `T0` = `fitw0 + userturn` (`tam.r2.arms.R2Expander`
with its defaults, S0's parity target); `tail` adds R2's `pack_tail` unchanged at pool 200; `dates` makes every token count
of `T0` (rung, baseline prefix, cap, pack) that of the text annotated by DT1's own `annotate_item`, and annotates the items;
`both` is the pack counting annotated tokens, then the annotation. These share the resolver with the service but not the
annotator, the counter or the pack (the service's are incremental and line-based; their equality with the whole-text ones is
tested and was run on all datasets). Anchors are the UTC dates: `Sh1Expander.unshifted` confirms no user of any dataset is a
date-only source read at UTC+8.

**Classes** (as S0). *identical*: the same ids in the same order with the same contents and scores, the packed item's id read
as the id of the item it extends. *tie-order only* (`ties` and `input-ties`): equal fused scores in another order, or
candidates whose cosines are equal to float precision in another order (TypeDB and numpy round differently); settled by
running the offline arm on the service's own candidate order (`_vector` of the admin debug reply), after which the lists are
identical. *split turn* (different by design): see S0; settled by running the arm with every stored message its own unit. The
pack adds a second place where it matters (it asks "is this message already in an item" by evidence id; the service asks per
stored message). *different*: none of these.

**Recall.** Tier 0 v2 `score_items` on the **served** lists (items mapped to messages by id; a packed id names its
messages), budgets 8,192 and 32,768, paired differences with 95% bootstrap intervals over questions (10,000 resamples);
the offline arms' numbers are identical to two decimals in every cell (`runs/sh1/analysis_*.json`). Retrieval only: no
reader, no judge.

## Parity

Served against the offline arm of the same configuration, Searches per class (8,192 and 32,768 tokens, 837 questions each):

| arm | Searches | identical | tie-order only | split turn (by design) | different otherwise | lists with a packed item |
|---|---:|---:|---:|---:|---:|---:|
| flags off | 1,674 | 1,625 | 10 | 39 | **0** | 0 |
| `TAM_TAIL_PACK` | 1,674 | 1,613 | 14 | 47 | **0** | 1,189 |
| `TAM_DATES` | 1,674 | 1,625 | 10 | 39 | **0** | 0 |
| both | 1,674 | 1,613 | 14 | 47 | **0** | 1,181 |

Flags off against the pre-SH1 code and against S0's captures of the same service: 837 of 837 byte-identical at 8,192 and 837
of 837 at 32,768, each. Flags off equals S0's "prior on" row exactly (1,625 / 10 / 39 / 0), as it must.

Per dataset and budget (tail pack; the dates rows equal the flags-off rows, and both has the same counts as the tail pack in
every row, see `runs/sh1/analysis_*.json`):

| dataset | budget | Searches | identical | tie-order only | split turn | different |
|---|---:|---:|---:|---:|---:|---:|
| LoCoMo-Refined | 8,192 | 240 | 236 | 4 | 0 | 0 |
| LoCoMo-Refined | 32,768 | 240 | 238 | 2 | 0 | 0 |
| LongMemEval-S | 8,192 | 100 | 100 | 0 | 0 | 0 |
| LongMemEval-S | 32,768 | 100 | 98 | 0 | 2 | 0 |
| BEAM 100K | 8,192 | 355 | 319 | 0 | 36 | 0 |
| BEAM 100K | 32,768 | 355 | 345 | 2 | 8 | 0 |
| BEAM 1M | 8,192 | 142 | 140 | 2 | 0 | 0 |
| BEAM 1M | 32,768 | 142 | 137 | 4 | 1 | 0 |
| **all** | | **1,674** | **1,613** | **14** | **47** | **0** |

The pack's extra split-turn cases (8 more than flags off, all at 32k) are the same mechanism as S0's 39: the lines the arm treats as
"already shown" because a sibling part of the same turn is. In all of them running the arm with every stored message its
own unit reproduces the served list exactly. In every one of the 1,189 packed lists the served item holds exactly the
messages of the offline item (`pack_members_mismatch` 0) and the 99 earlier items equal the flags-off items. The annotation
is never in the differing cases: with dates on, the annotated text equals the offline text wherever the lists agree, which
is everywhere but the S0 classes.

Annotation volume (`runs/sh1/triggercheck.json`, all messages): LoCoMo-Refined 438 of 5,882 messages carry an annotation
(444 annotations), LongMemEval-S 8,249 of 246,957 (9,238), BEAM 100K 104 of 5,800 (162), BEAM 1M 1,564 of 74,948 (2,410).
In the served lists a mean of 8.9 annotations at 32k (5.7 at 8k) and, with the pack, 10.1 (6.3), because the pack adds
messages. Mean list tokens at 32k: off 22,956, dates 23,049 (+92); median off 25,759, tail pack 32,703, both 32,707. At 8k,
the annotation changes the id list of 81 of 837 Searches (9 of 837 at 32k): the rung or the reading prefix moved because the
annotated text is longer.

## Recall

Tier 0 v2 evidence recall inside the reader's prefix, served lists, all 837 sampled questions; paired differences with a
95% bootstrap interval over questions.

| dataset (questions) | budget | off | tail pack | dates | both | tail pack - off | both - off |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo-Refined (240) | 8,192 | 96.24 | 97.69 | 96.24 | 96.93 | +1.46 [+0.42, +2.78] | +0.69 [+0.10, +1.53] |
| LoCoMo-Refined (240) | 32,768 | 98.35 | 98.75 | 98.35 | 98.75 | +0.40 [+0.00, +0.96] | +0.40 [+0.00, +0.96] |
| LongMemEval-S (100) | 8,192 | 99.17 | 99.50 | 99.17 | 99.50 | +0.33 [+0.00, +1.00] | +0.33 [+0.00, +1.00] |
| LongMemEval-S (100) | 32,768 | 99.75 | 99.75 | 99.75 | 99.75 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| BEAM 100K (355) | 8,192 | 84.41 | 84.81 | 84.41 | 84.81 | +0.40 [+0.07, +0.84] | +0.40 [+0.07, +0.84] |
| BEAM 100K (355) | 32,768 | 91.51 | 93.56 | 91.51 | 93.60 | +2.05 [+1.24, +2.92] | +2.09 [+1.27, +2.97] |
| BEAM 1M (142) | 8,192 | 70.46 | 71.05 | 70.46 | 71.05 | +0.59 [+0.02, +1.45] | +0.59 [+0.02, +1.45] |
| BEAM 1M (142) | 32,768 | 72.69 | 76.10 | 72.69 | 76.08 | **+3.41 [+1.91, +5.12]** | +3.38 [+1.88, +5.10] |
| **all (837)** | 8,192 | 87.20 | 87.92 | 87.20 | 87.70 | +0.73 [+0.37, +1.17] | +0.51 [+0.23, +0.84] |
| **all (837)** | 32,768 | 91.26 | 92.82 | 91.26 | 92.84 | +1.56 [+1.11, +2.05] | +1.57 [+1.12, +2.07] |

`dates` equals `off` in every cell (+0.00): the annotation is not a retrieval change, and the 90 Searches whose id list it
changes (81 at 8k, 9 at 32k) keep their evidence. No dataset is down at either budget with the pack. The off column is S0's "prior on" table
(87.20 / 91.26 overall; BEAM 100K 84.41 / 91.51; BEAM 1M 70.46 / 72.69), reproduced. The pack's gain is the R2 result on a
subsample: BEAM 100K identical to R2's pool-200 row (+2.05), BEAM 1M +3.41 on 8 users against +3.10 on 35, LoCoMo
+0.40 on 240 questions against +0.71 on all 1,380.

The cost of reading more is in the lists: the pack fills 92% of the 32k lists (35.6 messages appended on average) and 50% of
the 8k lists (20.4), taking the median list from 25,759 to 32,703 tokens at 32k. At 8k, both flags together are 0.22 below
the pack alone: the annotation's tokens come out of the prefix the pack fills to the last token (LoCoMo-Refined 96.93
against 97.69, the only cell where it is more than a point).

## Latency

Machine shared (load average 11 to 15 on 10 cores throughout), TypeDB and the service on the same host, embeddings from the
cache. Three views.

**1. Over HTTP, one Search at a time** (`capture`, 5 warm-up Searches; client time in ms). 837 questions, `top_k` 100; each
configuration met a service that had just started (so the first Search of every user in a dates configuration also scanned
the user's timestamps: 138 scans).

| reader budget | configuration | p50 | p95 | p99 |
|---:|---|---:|---:|---:|
| 32,768 | pre-SH1 code | 159 | 319 | 371 |
| 32,768 | flags off | 160 | 308 | 356 |
| 32,768 | tail pack | 177 | 334 | 376 |
| 32,768 | dates | 165 | 298 | 347 |
| 32,768 | both | 177 | 341 | 384 |
| 8,192 | pre-SH1 code | 171 | 324 | 367 |
| 8,192 | flags off | 177 | 319 | 361 |
| 8,192 | tail pack | 177 | 329 | 372 |
| 8,192 | dates | 182 | 328 | 372 |
| 8,192 | both | 186 | 332 | 377 |

The service-side phases (request log, p50): the candidate fetch (`meta_ms` 55 to 60) and the window fetch (`windows_ms` 37
to 42) are the same in every configuration; `assemble_ms` at 32k is 14 off, 29 tail pack, 19 dates, 39 both (8k: 10, 11, 13,
16). The differences between configurations in the p95 and p99 columns are inside the noise of this machine (flags off against
the pre-SH1 code, which run the same code path, differ by 6 to 15 ms at p99).

**2. In-process, paired** (`sh1_eval.py latency`): one `MemoryService` on the same database searches each of 419 questions
(every second sampled question) under all four configurations, the order rotating over questions (a Latin square) so load
drift hits each alike; `search()` only, no HTTP. Three modes. *warm*: an untimed Search first (the question's pages are
cached for all), the user's anchor learnt outside the timing, and the annotated-token store emptied before each timed dates
Search, so the annotation of the question's items is paid in full (the upper bound; the S0 "warm" protocol). *warm-store*:
each timed Search is preceded by an identical untimed one, so the annotated token counts are cached too (the lower bound: items
the service has annotated before). *cold*: no warm-up at all.

Mode *warm* (p50 / p95 / p99 in ms; paired difference to flags off, mean / median / p90):

| reader budget | configuration | p50 | p95 | p99 | paired minus off |
|---:|---|---:|---:|---:|---:|
| 32,768 | off | 123.4 | 276.4 | 325.4 | |
| 32,768 | tail pack | 139.7 | 323.3 | 353.0 | +17.7 / +14.0 / +41.8 |
| 32,768 | dates | 157.4 | 313.1 | 368.7 | +35.3 / +34.1 / +57.9 |
| 32,768 | both | 177.2 | 351.8 | 394.9 | +54.6 / +59.6 / +90.4 |
| 8,192 | off | 128.7 | 283.8 | 324.9 | |
| 8,192 | tail pack | 130.3 | 289.4 | 322.7 | +2.1 / +0.9 / +10.1 |
| 8,192 | dates | 146.6 | 300.2 | 347.8 | +20.0 / +18.7 / +33.6 |
| 8,192 | both | 151.0 | 303.0 | 348.8 | +23.8 / +22.7 / +36.9 |

Mode *warm-store* (annotation counts cached) and *cold*:

| mode | reader budget | off p50 / p99 | tail pack p50 / p99 | dates p50 / p99 | both p50 / p99 |
|---|---:|---:|---:|---:|---:|
| warm-store | 32,768 | 126.0 / 305.9 | 141.5 / 335.1 | 130.5 / 313.3 | 149.4 / 346.2 |
| warm-store | 8,192 | 128.2 / 310.4 | 129.7 / 311.5 | 129.9 / 312.3 | 136.1 / 317.0 |
| cold | 32,768 | 131.8 / 341.2 | 139.2 / 356.8 | 142.2 / 364.3 | 149.4 / 374.4 |
| cold | 8,192 | 133.6 / 330.7 | 132.1 / 330.9 | 138.4 / 345.7 | 138.5 / 335.5 |

Reading. The pack's cost is its token counting of the growing last item (R2 measured 28 ms offline; here about 14 to 18 ms
at the median at 32k, 1 to 2 ms at 8k, where the list rarely has room); the p99 ratios against flags off are 1.08 (32k) and
0.99 (8k) in the warm mode. The annotation costs the resolver on the lines that hold a trigger word plus the encoding of the
annotated text (the plain counts cannot be reused): 34 ms at the median at 32k when every item is annotated afresh, 4 ms
when the items were annotated before. In the steady state of a user whose windows recur the store makes it the second;
the first Search of each user also pays one anchor scan (5 to 80 ms, once). Both together are the sum, not more (+55 ms
warm at 32k, 25 ms with cached counts). Search stays far inside AML's 30-minute limit; vector recall and the TypeDB reads
(about 90 to 100 ms) dominate, as in S0.

## Tests

`tests/test_service_sh1.py` (47 tests: 28 without a server, 19 against the pinned TypeDB):

* the flags (default off, `1`/`on`/`true`/`yes`, `0`/`off`/`false`/`no`, a bad value raises), when each is active, and that the
  21 relative kinds are the DT1 answer-run set with every kind firing and the completion rule off;
* the packed id (`pack_id`, `parse_pack`, `item_message_ids`, round trips, bad bases);
* the annotator equal to DT1's `annotate_item` on 600 random multi-line texts and on the first Adds of two real datasets
  (alone and as windows), the text and anchor on examples, the shifted anchor equal to DT1 on shifted prefixes, the line-local
  property the pack relies on, idempotence, impossible dates, notice items left alone;
* the token counter (annotated counts, cache by shift, bound) and the assembler picking a lower rung when only the annotated
  list overflows the budget (DT1 recommendation 1);
* the anchor tracker equal to `date_only_shifted` on 300 random sets of timestamps (learnt from a scan and incrementally from
  Adds), refusing a scan that an Add overtook;
* the pack equal to the offline `tam.r2.arms.pack_tail` on 300 random inputs, and with annotation counting equal to the
  offline pack on whole annotated texts, always inside the budget;
* **the whole pipeline against the offline arms** (`Sh1Expander`) on 10 random datasets with both roles, relative phrases
  and interleaved sessions, 4 configurations x 10 queries x 2 users each, random `top_k`, budget, `w` and `cap`: ids, contents
  and scores equal the offline lists, the packed item's messages equal, the list within the budget, and flags off assembles
  exactly what the S0 pipeline assembles;
* against the server (hash embedder, in-process): startup report and the new template, served = offline for the four
  configurations at three budgets and `top_k` 100, 3 and 2 (ids, contents, scores; packed items appear where the list is full),
  flags off equals the S0 reply and moves no new counter, packed items are the user's own (owner check, no message twice),
  the pack is inactive without the prior, with a keyword weight or under `msg`, the date anchor (UTC for clock-time sources,
  next day for a date-only source learnt at Add, the same after a scan from TypeDB, flipping off when a clock time arrives),
  dates off and `msg` leave the text alone, the budget counts the annotation, and D1 forgetting with both flags on.

`tests/test_r2_service.py` (the R2 measurement wrapper) runs unchanged. No existing test file was edited.

**Whole suite** (`.venv/bin/python -m pytest -q`, against the pinned TypeDB on the SH1 ports, model server made unreachable
with `TAM_MODEL_URL`): **892 passed, 2 skipped, 1 failed** (265 s). The failure is
`tests/test_replay.py::test_steady_state_with_fresh_writes_through_restarts`, the known flaky timing test of the replay
harness (S0 documented it; it does not import `tam.service`); the suite ran while the analysis scripts of this job used the
machine. Run alone afterwards it passes (1 passed, 49 s).

## What to know before relying on it

* **Both flags are off.** Nothing here shows that either helps answers. The pack reads about 20% more tokens (median 25.8k to
  32.7k at 32k); R2 asked for a Tier 1 check on the discordant questions, the abstention questions (prefixes are fuller) and a
  token-matched control. The annotation's measured gain (DT1: +37.7 on a LoCoMo temporal sample with a local reader) is a best
  case for rules tuned on LoCoMo's own gold, and AML's judge forbids converting a relative gold into an absolute one (the
  annotation keeps the relative anchor next to the date for that reason).
* **Long ids.** A packed item's id is 33 characters per appended message (1.1k on average at 32k, 3.3k at most). Nothing in
  this repo limits an id; whether AML does is untested. The id could be shortened to a digest if AML needs it, at the cost
  of the owner check seeing only the base item's messages.
* **A packed item is long** (5 to 6k tokens at 32k; on LoCoMo it doubles the median list from 10.5k to 21.8k tokens, R2). It is
  one item, so an AML check of how it handles a 5,700-token item (R2 caveat) applies.
* **Both together at a small budget.** The annotation's tokens come out of the same budget the pack fills: at 8k, both is
  0.22 below the pack alone (LoCoMo 0.76).
* **The anchor.** UTC dates are the datasets' wall-clock dates (DT1 2.1); a platform that shifts them by other than 8 hours is
  not handled, and a user whose every message happens to be stamped 16:00:00 UTC (for example a single session at 4 pm) is
  read as a date-only source and anchored a day late. The scan runs once per user per process unless the user was created
  by this process.
* **Split turns and ties** behave as in S0 (47 and 14 Searches here, 39 and 10 for the S0 pipeline).
* **Rule limits** (DT1 section 8, unchanged): compound number words ("thirty five years ago") resolve on the last word, "the
  last week" in the trailing-duration sense resolves as the previous calendar week (0.9% of hits), "last month's" is
  annotated but "last week's" is not.

## Changes made

| file | change |
|---|---|
| `tam/service/assemble.py` | `pack_id`, `parse_pack`, `PACK_PREFIX`; `item_message_ids` reads `pack_` ids |
| `tam/service/prior.py` | `PriorResult.ranked` (the capped fused list), `pack_tail` |
| `tam/service/dates.py` (new) | `RELATIVE_KINDS`, `Annotator`, `annotate_items`, `AnnotatedCounter`, `AnchorTracker`, the `user_said_at` template |
| `tam/service/core.py` | `tail_pack`, `dates` (+ `*_active`, startup report), the wiring in `_search_fit` and `_search_fit_userturn`, anchor learning in `_add_tx`, `_item_members` for packed items |
| `docs/SERVICE.md` | settings rows, the two feature paragraphs, packed ids in the owner endpoint |
| `tam/sh1/` (new) | `Sh1Expander`: the offline arms |
| `scripts/sh1_eval.py` (new) | verify, cachecheck, analyze, latency, triggercheck, summary (reuses S0's harness: `s0_eval.py capture`, `s0_service.py`) |
| `tests/test_service_sh1.py` (new) | 47 tests |
| `runs/sh1/` | metrics only: `verify.json`, `cachecheck.json`, `triggercheck.json`, `analysis_8192.json`, `analysis_32768.json`, `latency_inprocess_{warm,warm-store,cold}.json`, `summary.json`, `tests.json` |

Not touched: `tam/dt1/`, `tam/r2/` (the measurement wrapper `tam/r2/service.py` still works and is not needed), the forget
modules, `tam/graph/`, `tam/arms/`. The first captures of the dates configurations were made with an annotator that tested
every line with a regex; it was replaced by the substring test described above (same output, 2 to 3 times faster in the
service); the dates and both captures, the analysis, the full suite and the latency runs are of the final code. The
analysis before and after the change is identical in parity, recall and list statistics.

## Reproduce

```
export TAM_VAR_DIR=$PWD/var/sh1 TAM_TYPEDB_GRPC=127.0.0.1:52629 TAM_TYPEDB_HTTP=http://127.0.0.1:53629 TAM_CACHE_DIR=$PWD/var/cache
# the database: S0's, copied while its TypeDB is stopped
mkdir -p var/sh1/typedb var/sh1/sidecar && cp -a var/s0/typedb/data var/sh1/typedb/data && cp -a var/s0/sidecar/s0.sqlite var/sh1/sidecar/
# the pre-SH1 code, before the first edit: cp -a tam schema var/sh1/orig/; cp scripts/run_service.py scripts/s0_service.py var/sh1/orig/scripts/
.venv/bin/python -m server.ctl start
.venv/bin/python scripts/s0_service.py --port 8311 --admin --db s0 &
.venv/bin/python scripts/sh1_eval.py verify --url http://127.0.0.1:8311 && .venv/bin/python scripts/sh1_eval.py cachecheck
var/sh1/run_all.sh                 # 10 captures: off, pre, tail, dates, both at 32,768 then 8,192 (TAM_TAIL_PACK=1, TAM_DATES=1)
PYTHONHASHSEED=0 .venv/bin/python scripts/sh1_eval.py analyze --budgets 32768,8192      # runs/sh1/analysis_<B>.json
.venv/bin/python scripts/sh1_eval.py triggercheck
for m in warm warm-store cold; do .venv/bin/python scripts/sh1_eval.py latency --budgets 32768,8192 --every 2 --mode $m; done
.venv/bin/python scripts/sh1_eval.py summary
TAM_MODEL_URL=http://127.0.0.1:9/v1 .venv/bin/python -m pytest -q
```

The captures (replies with message text) stay in `var/sh1/captures/` and are not part of `runs/`; per-question score rows
are `var/sh1/rows_<B>.json`.
