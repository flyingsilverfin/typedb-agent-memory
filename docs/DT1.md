# DT1: resolved event dates for temporal questions

Status: sections 1 to 3 were pre-registered before any model answer was read. The hash and time of their snapshot are
in `runs/dt1/prereg.json` (snapshot: `runs/dt1/DT1_preregistration_snapshot.md`). Sections 4 onward (TypeDB design,
results, review) are written after the runs; nothing in sections 1 to 3 changes after the hash.

Question: when a returned message holds a relative time expression ("yesterday", "two weeks ago", "last Saturday"),
does appending the resolved absolute date lift temporal-question accuracy without touching other categories?

AML sends no clock. The only anchor is the message's own session timestamp, so the resolver uses that and nothing else.
Origin: structures report 01 (X2) and 06 (X2); AML's dates-and-relative-time leaf (C1) is one of the largest
open-source gaps (best open-source 36 against 58 for a system that rewrites windows into dated items).

Files (all new; no existing code changed):

| File | What it is |
| --- | --- |
| `tam/dt1/resolver.py` | rule-based resolver, `annotate_item` for rendered Search items, anchor helpers |
| `tam/dt1/dates.py` | date extractor for text, gold-answer parser, gold-date presence test |
| `scripts/dt1_check.py` | zero-model checks (gold format, timezone, resolver against gold, presence) |
| `scripts/dt1_answers.py` | sample, plan, reader, judge and report for the answer run |
| `tests/test_dt1.py` | 33 tests, no model and no server |
| `runs/dt1/` | metrics only: `zero_model.json`, `event_time_check.*`, `sample.json`, `plan.json`, `prereg.json` |

## 1. The resolver

Rules only, no model, no clock. Precision is kept. The inserted text is `" [= <resolved>]"` right after the phrase, so
the original wording stays.

| Phrase family | Resolves to | Precision |
| --- | --- | --- |
| yesterday, last night, the day before yesterday, tomorrow, the day after tomorrow, N days ago | one day | day |
| last (or this past) Monday ... Sunday | the latest such weekday strictly before the anchor | day |
| last week, N weeks ago, next week | the Monday to Sunday week that holds anchor -/+ 7N; written as "the week before D, A to B" | week |
| last weekend, this weekend | a Saturday and Sunday pair; "this weekend" is the one that holds or follows the anchor | week |
| last month, N months ago, next month | calendar month | month |
| last year, N years ago, next year | calendar year | year |
| last (month name), last summer / spring / fall | latest past occurrence | month / season |
| a few, a couple of, several (days to years) ago | "a few days before D" (stays vague) | approx |

Not annotated on purpose: today, tonight, this morning (the session date already says it), bare weekdays, "next
Friday" and "in two days" (usage is ambiguous: conflicting conventions in the datasets' own gold, and "in N days" is
often a duration), "recently", "the other day". A separate "completion" rule (a bare month and day gets the year nearest
the anchor) exists but is **off** in the tested arm: it is not a relative expression, it fires 7,031 times on BEAM's
temporal lists and 1,131 times on LongMemEval's, and zero-model it only moves BEAM's presence from 94.7 to 100.

Week ranges are written with both ends in full ("31 July 2023 to 6 August 2023" style) so neither a reader nor an
extractor has to infer a year. The week and weekend forms also carry the relative anchor ("the week before D") because
AML's answer template says "keep week-based expressions relative" and its judge forbids converting between relative
and absolute forms.

## 2. Zero-model checks (run before the answer-run design; seen before the sample sizes were set)

Retrieved text: the service's default Search at its 32,768-token budget, in its offline twin (fit assembly, vectors
only), dumped by `scripts/compare_arms.py --dump-items`. STAGE2.md ("Served parity") shows the twin returns the
service's item ids and content. Files: `runs/arms/t1items/items/A2_fitw0@32768_{locomo_refined,beam_100k}.jsonl` and
`runs/arms/longmemeval_s_full/items/A2_fitw0@32768_longmemeval_s.jsonl`. Only questions with evidence labels are in the
dumps (LongMemEval-S temporal: 132 of 133). Output: `runs/dt1/zero_model.json` (metrics only).

### 2.1 Timezone

What the datasets define. LoCoMo gives a clock time and a day, month and year written in words, LongMemEval a weekday label and a clock time,
BEAM a bare date. None names a zone. The loaders store these as Unix ms read as UTC, and the service
renders UTC, so the UTC calendar date of a stored timestamp is the dataset's own date. The resolver anchors on exactly
that date and never converts a zone. DATASETS.md warns that if the platform reads the same strings at UTC+8, every
timestamp arrives 8 hours earlier and a "12:xx am" session moves to the day before.

Does the gold follow the wall-clock date? Yes, tested on LoCoMo (230 temporal questions with an absolute gold date):

| Reading of the timestamp | Evidence resolves exactly to a gold alternative | Resolves, but conflicts | Evidence in a session before 08:00 (11 questions) |
| --- | ---: | ---: | --- |
| as sent (UTC = wall clock) | 163 | 6 | 9 exact, 0 conflict, 2 no resolution |
| platform read UTC+8 (timestamps 8 h earlier) | 158 | 11 | 4 exact, 5 conflict, 2 no resolution |

So the gold is the source's wall-clock date, and a UTC+8 reading would cost 5 of 163 exact hits (about 2 points of the
230).

Exposure if the platform did shift by 8 hours (share of sessions whose date would change, from the timestamps):
LoCoMo 14 of 272 (5.2%, all the "12:xx am" sessions), LongMemEval-S 8,161 of 23,867 (34.2%, clock times are uniform
over the day), BEAM 90 of 90 (100%, every anchor is midnight). Presence gain pooled under that reading: +42.8 against
+45.0 as sent (section 2.3). Mitigation built and tested for date-only sources: when every timestamp of a user sits at
exactly 16:00:00 UTC (midnight read at UTC+8), `date_only_shifted` says so and `anchor_date(..., shifted=True)` adds the
8 hours back. LoCoMo and LongMemEval carry no such signature, so their exposure stays; it is a per-user rule on purpose
(a per-message rule would fire on genuine 16:00 sessions).

### 2.2 Gold format per dataset, and the relative/absolute judge rule

AML's LoCoMo/LongMemEval judge says "Do NOT convert relative to absolute. If the gold uses a relative time expression,
the generated answer must also use a relative form". It receives a list gold joined by newlines.

| Dataset | Temporal questions | Gold shape | With an absolute-date alternative | With a relative-anchored alternative | Relative form only |
| --- | ---: | --- | ---: | ---: | ---: |
| LoCoMo-Refined (category 2) | 299 | list of alternatives (101 have 2 or more) | 230 (77%) | 93 (31%) | 14 (4.7%) |
| LongMemEval-S (temporal-reasoning) | 133 | one string | 1 | 0 | 12 (answers of the form "N days ago") |
| BEAM 100K (temporal reasoning + event ordering) | 80 | one string, dates inside a sentence | 38 (36 of 40 temporal reasoning, 2 of 40 event ordering) | 0 | none (the "before/after" hits are ordinary sentences) |

LoCoMo alternatives mix an absolute day, "the week before D", an explicit "from A to B" range, a month or a year. Gold kinds
among the 299: day only 74, day plus relative 27, range plus relative 44, range only 4, month 39, month plus relative
12, year 29, year plus relative 1, relative only 9, other (durations, names, yes/no) 60. Reading: an absolute date in
context is safe for 285 of 299 (95%) because an absolute or an explicitly equivalent alternative is accepted; it can
hurt only on the 14 whose gold is written relative-only (12 of them have an annotated evidence message), and the
annotation carries the relative anchor to give those a correct relative route. Outside the temporal category only 7 of
1,083 LoCoMo golds hold an absolute date alternative. LongMemEval's temporal golds are durations, counts and event
names, and AML sends no question date, so an absolute date there helps only through intervals between two events.
BEAM's dates are already written in the messages (see 2.3). The answer run reports LoCoMo by gold kind to see whether
the relative-only questions lose.

### 2.3 Gold-date presence in the retrieved text, before and after annotation

Definition (fixed in `tam/dt1/dates.py` and `scripts/dt1_check.py` before the run): a temporal question has a "date
gold" if at least one gold alternative is an absolute date (a day, an explicit range, a day without a year, a month, a
year). It counts as present when some such alternative has all of its dates readable in the 32k text: a day or
range endpoint as a full date, a month as a month-and-year or any full date in that month, a year as any year. Relative
alternatives are excluded (their anchor is the session date, which every item already shows). Text readable as dates
includes the service's `[YYYY-MM-DD HH:MM]` prefixes. Two views: any item of the list, and only items that contain a
labelled evidence message. Interval: 95%, resampling users. Kill rule fixed in advance: stop if the pooled gain is
under +10 points.

| Dataset | Date-gold questions | Any item: before | after | gain (95%) | Evidence items: before | after | gain |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| LoCoMo-Refined | 230 | 38.3 | 90.9 | +52.6 (40.6, 64.0) | 23.5 | 89.1 | +65.7 |
| LongMemEval-S | 1 | 100 | 100 | 0 | 100 | 100 | 0 |
| BEAM 100K | 38 | 94.7 | 94.7 | 0 | 94.7 | 94.7 | 0 |
| **Pooled** | **269** | **46.5** | **91.5** | **+45.0 (30.8, 55.3)** | **33.8** | **90.0** | **+56.1 (41.3, 66.3)** |

The kill rule does not fire (+45.0 against +10). By LoCoMo gold precision (any item): day 17.8 to 92.1 (101 questions),
range 2.1 to 89.6 (48), year 23.3 to 76.7 (30), month 90.5 to 96.0 (74; coincidence-prone, any session in that month
satisfies it). The pooled number is LoCoMo: LongMemEval has almost no date golds and BEAM's golds are already present.
Presence is a ceiling, not an answer rate: it counts a date appearing anywhere in the item and the reader still has to
find and use it, and AML's own template already tells the reader to convert "yesterday" using the header date.

Resolver against gold on the labelled evidence messages (LoCoMo, 230 date-gold questions): 77.4% have at least one
resolution in their evidence messages; of those 91.6% equal a gold alternative exactly (96.6% exactly or contained in a
wider gold span) and 6 conflict. The 52 questions with none have evidence without a relative phrase (the date comes from
other messages or from a phrase this rule set skips).

Volume and cost: LoCoMo 7,768 annotations over 299 lists (about 26 per list), +357 o200k tokens per list on average
(3.4% of 10.4k); LongMemEval +191 (0.7%); BEAM +28. After annotation 0 LoCoMo lists exceed 32,768 tokens, 4 LongMemEval
lists do (none before), and BEAM's 30 over-budget lists were over before (the assembler returns a single-message list
that does not fit).

### 2.4 Event-time channel kill check (06 X2), not built

On E1's stored memories (`runs/e1/v5_final_all`, BEAM 100K, 20 users), the share of labelled evidence messages that
source a memory with a genuine event time (the extractor took a resolved start from a time phrase; the fallback to the
message time has granularity "instant"): **24.1%** of all labelled evidence (218 of 905 messages) and **43.6%** of the
evidence of temporal and event-ordering questions (130 of 298; temporal reasoning 60.8%, event ordering 38.3%); 77.5%
of those 80 questions have at least one such message. "Valid_from present" is 64.9% but vacuous (always written).
Details: `runs/dt1/event_time_check.md`. The temporal share clears 06's 40% line narrowly and the all-evidence share does
not; BEAM 100K recall at 32k is already high, and the answer run consumes the time budget, so the channel is not built.

## 3. Pre-registration of the answer run

### 3.1 Arms

Both arms use the same retrieved list (the service's 32k Search output, section 2). Reader context: the rank-order
prefix of the list that fits **8,192 o200k tokens** of whole prompt, counted after annotation (Tier 1's default budget;
the local reader cannot afford 32k prompts in the time budget).

- `off`: the list as served.
- `on`: every item run through `annotate_item` with the relative rules only (completion off).

AML's answer templates and judges through the Tier 1 code (`tam.tier1.run.read_question` and `judge_question`):
LoCoMo and LongMemEval use AML's open-ended template and binary judge, BEAM its template and batched rubric judge
(event ordering by the alignment `final_score`). Reader `qwen3:30b-a3b-instruct-2507-q4_K_M`, judge `qwen3:14b-q8_0`,
temperature 0, thinking off. These are local stand-ins for AML's gpt-4o-mini and Qwen3-14B, so the result is
directional. Replies are cached (`var/dt1/llm_calls.sqlite`).

### 3.2 Sample

Seed 20261107; a seeded permutation per stratum (`runs/dt1/sample.json`, ids only). Temporal means the dataset's own
temporal tag (LoCoMo category 2, LongMemEval temporal-reasoning, BEAM temporal reasoning and event ordering); controls are
non-temporal questions that are not abstention items; all need an evidence label (they are the questions in the dumps).

| Stratum | Target | Kept after the time trim |
| --- | ---: | ---: |
| temporal LoCoMo-Refined | 70 | 53 |
| temporal LongMemEval-S | 45 | 34 |
| temporal BEAM 100K | 35 | 26 |
| control LoCoMo-Refined | 20 | 15 |
| control LongMemEval-S | 15 | 11 |
| control BEAM 100K | 15 | 11 |
| total | 150 + 50 | 113 + 37 |

Trim: the planner (`scripts/dt1_answers.py plan --hours 2.0`) estimates Mac seconds per question from prompt tokens (the
D2 prefill model; the `on` reader call reuses the shared prefix; identical prompts cost one call; judge 3 s binary, 20 s
BEAM rubric plus 14 s for event ordering) and keeps the longest prefix of the strata-interleaved run order that fits 2.0
hours less four model loads: 150 questions, estimated 6,954 s. `sample.json` records the run order. During the run the
reader stops when its recorded seconds reach 1.5 hours; the analysis uses the questions finished in both arms in that
order. The target sample of 150 + 50 does not fit the model-time budget; the kept sample is 113 + 37.

### 3.3 Metric and statistics

Score s_i is AML's: 1 or 0 for the binary judge, the rubric mean for BEAM (event ordering: `final_score`). Accuracy is
100 x mean s_i. The effect is the paired difference on minus off, in points. The 95% interval is a percentile bootstrap
that resamples users (LoCoMo has 10, BEAM 20, LongMemEval one per question), 10,000 resamples, seed 20261107.
Reported besides: the exact sign test on questions that changed score, the difference on questions whose prompt
differs between arms (identical prompts give an identical reply, difference 0 by construction), per dataset, LoCoMo by
gold kind (the relative-only gold kind is the judge-rule risk), and BEAM by ability. Reader or judge-parse errors
score 0, as Tier 1 does, and are counted.

### 3.4 Bars (sharpened from the brief)

- **Support**: pooled temporal difference at least +5.0 points and the lower end of its interval above 0, and the control
  difference at least -1.0 (point estimate), and no dataset's temporal stratum below -3.0.
- **Extend, do not conclude**: pooled temporal difference above 0 but short of the support rule (it includes 0 or is under
  +5).
- **Reject**: pooled temporal difference at or below 0 with the interval's upper end under +5, or any harm with the
  point estimate at or below -2.0 on temporal.
- The mechanism stratum is LoCoMo (77% of its temporal golds are dates); LongMemEval and BEAM carry no bar and are
  reported as they are.

### 3.5 Power, said plainly

Assuming 15 to 20% of pairs change score, 113 temporal questions give a paired standard error of about 4 points, so the
run resolves roughly +10 (80% power, two-sided 5%); the 150-question target would have resolved about +8. The intervals are clustered by user, which widens them further on LoCoMo (10
users). The 37 controls cannot exclude a loss under about 6 points; the control bar is a point estimate, backed by the
sign test and by the count of controls whose prompt changed. A small positive effect therefore means extend.

### 3.6 Not tested

The event-time channel (2.4), completion of bare month-days, the real reader (gpt-4o-mini), AML's 117,760-token
budget, BEAM 1M, any model-based resolver, and the effect of the service counting annotation tokens when it chooses the
assembly rung (here the 32k list is annotated after assembly; section 2.3 gives the token cost).

## 4. How the annotation would live in TypeDB

The annotation is derived data about a message, so it belongs in a typed record and not in edited text: the message keeps
its verbatim `content`, and a `time_mention` relation holds each resolved phrase. Validated on the pinned build
(TypeDB CE 3.14.1, vector snapshot, development mode, a scratch database, `runs/dt1/typedb_check/`):

```typeql
define
attribute mention_precision, value string @values("day", "week", "month", "season", "year", "approx");
attribute resolver_rule, value string;
attribute span_start, value integer;
attribute span_end, value integer;

relation time_mention,
    relates source @card(1),
    owns time_expression @card(1),                      # the phrase; already defined in memory.tql
    owns span_start @card(1), owns span_end @card(1),   # offsets in the verbatim message content
    owns occurred_from @card(1), owns occurred_to @card(1),   # the existing datetime attributes of event_memory
    owns mention_precision @card(1), owns resolver_rule @card(1);
chat_source plays time_mention:source;
```

- **Why a relation, not attributes on the message.** A message holds several mentions, and each needs its phrase, span,
  interval and precision kept together; attributes owned by the message are unordered sets and cannot be paired. A
  relation per mention also gives the closed value set for precision (`@values`) and rejects a mention without a
  source or a precision at commit (both checked).
- **Same vocabulary as the event-time layer.** `occurred_from` and `occurred_to` are the attributes E1's event memories
  already own, so a rule-derived interval and an extracted one can be compared in one query. A day is
  `from == to` at midnight, a week is Monday to Sunday, `approx` stores the anchor day.
- **Write path.** The resolver is deterministic and takes microseconds, so it can run in the Add transaction itself
  (no model, no extra call), anchored on the message's `said_at` UTC date; `date_only_shifted` is applied per user for
  date-only sources. Loading 5,000 messages with 20,000 mentions took 20.6 s (about 970 mentions per second).
- **Read path.** Search fetches the mentions of the messages it returns in one query and renders the verbatim content
  with `" [= ...]"` after each `span_end`; the stored content is never edited. Offsets refer to each stored message, so a
  message split at 8,000 characters has its own offsets per part.
- **Queries proven on the build** (`queries.tql`): the mentions of a message in text order (7.1 ms on toy data, 11.9 ms with
  20,000 mentions); the messages whose mention interval overlaps a window, `from <= w2 and to >= w1`, as a stored
  function `mentions_in_window` and a distinct-message form `messages_in_window` (157 to 188 ms with 20,000 mentions: it
  scans, no index serves it); a lint `day_mentions_with_span` (a day mention must have `from == to`; clean data returns
  nothing, a planted offender returns one row); and a consistency function `memories_outside_mentions` that lists event
  memories whose event time lies outside every mention interval of their source messages (a `_tod` variant adds
  `P1D` for event times with a clock time).
- **What TypeDB adds.** The rendering needs nothing special. The pieces that are natural here are the closed precision
  vocabulary, the commit-time cardinalities, and the window-overlap and event-time consistency queries, which are the
  seed of 06's event-time channel (kill check in 2.4) and a way to audit E1's extracted event times against a rule.
- **Build quirks met.** A schema file that contains functions cannot be defined twice on one database (known), one
  answer set over HTTP is capped at 10,000 rows, and `1day` does not parse as a duration but `P1D` does.

## 5. Results

Run: the answer job held the Mac lock from 05:24:09 to 07:04:13 UTC on 2026-11-07, which is 6,004 s (1 h 40 min):
reader phase 4,424 s wall (300 calls, 44 served from cache because the two arms had identical prompts), judge phase
1,578 s. The plan had estimated 6,954 s; the 1.5 h reader cap was not reached, so all 113 temporal and 37 control
questions finished in both arms. Metrics: `runs/dt1/metrics.json`, `runs/dt1/report.md`; post-hoc contrasts (not
pre-registered): `runs/dt1/metrics_posthoc.json`. One BEAM question got a judge-parse error in both arms (score 0 in
both); no reader errors.

Verdict against the pre-registered bars: **support**, qualified three ways below: the effect is on LoCoMo only, the resolver
conventions were set with LoCoMo gold in view (no held-out set), and the models are local stand-ins.

| Group | n | off | on | difference (95%, users resampled) | on better / off better | prompt changed |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| **Temporal, pooled** | 113 | 27.0 | 43.8 | **+16.8 (+5.3, +25.8)** | 23 / 4 (sign test p = 0.0003) | 85 |
| **Controls, pooled** | 37 | 53.4 | 53.4 | **0.0** | 0 / 0 | 21 |
| temporal LoCoMo-Refined | 53 | 32.1 | 69.8 | +37.7 (+22.2, +49.0) | 22 / 2 | 53 |
| temporal LongMemEval-S | 34 | 35.3 | 32.4 | -2.9 (-8.8, 0.0) | 0 / 1 | 22 |
| temporal BEAM 100K | 26 | 6.0 | 5.9 | -0.1 (-0.9, +0.7) | 1 / 1 | 10 |
| controls LoCoMo / LongMemEval-S / BEAM | 15 / 11 / 11 | 73.3 / 54.5 / 25.0 | same | 0.0 each | 0 / 0 | 15 / 4 / 2 |

Bars: pooled temporal difference +16.8 is at least +5.0 and its interval's lower end (+5.3) is above 0; the control
difference is 0.0 (at least -1.0); no dataset's temporal stratum is below -3.0 (LongMemEval-S is at -2.94, one
question, and passes by 0.06). All three conditions hold.

How to read it:

- **The effect is a LoCoMo effect.** Pooled temporal minus LoCoMo (LongMemEval-S and BEAM, 60 questions): -1.7
  (-5.4, +0.2), post hoc. This matches the zero-model result, where only LoCoMo had date golds to gain. LoCoMo's 10
  users carry the cluster interval, so the pooled lower end of +5.3 rests on one dataset.
- **Mechanism check.** The gold date readable in the prefix the reader actually saw (8,192 tokens), for date-gold
  temporal questions: LoCoMo 31.0 to 88.1 (n = 42), BEAM 92.3 to 92.3 (13), pooled 45.5 to 89.1 (55). Evidence in the
  prompt did not change (temporal 88.7 against 88.5; items kept 29.6 against 28.0), so the annotation did not crowd
  evidence out. Post hoc, LoCoMo temporal questions with a date gold: 26.2 to 71.4 (+45.2, n = 42); without one: 54.5 to
  63.6 (+9.1, n = 11).
- **LoCoMo by gold kind** (small n, indicative): day 50 to 90 (n = 10), month 0 to 83 (6), year 11 to 78 (9), range with
  a relative alternative 0 to 43 (7), day with a relative alternative 62.5 to 75 (8), relative-form-only 0 to 50 (2), other
  (durations, names) 67 to 67 (9). A cost from the judge's relative/absolute rule was not observed, but only 2 sampled
  questions have a relative-only gold, so this is close to untestable here (the one possible instance is in the
  off-better list below).
- **Controls did not move.** 21 of 37 control prompts changed (all 15 LoCoMo ones), 6 answers differed, none changed
  score. With 37 controls this cannot exclude a loss under about 6 points; the prompt-changed count (21) is the better
  measure of exposure.
- **The four questions where off beat on**: one LoCoMo date question where both arms gave the right day and the judge
  accepted one phrasing and not the other; one LoCoMo non-date answer changed by different context; one LongMemEval
  event-order question answered the other way round; one BEAM event-ordering list with a lower rubric score (0.14 to
  0.05). None points at a wrong resolved date.
- **LongMemEval-S and BEAM carry no gain.** LongMemEval's temporal questions ask for durations from a question date AML does
  not send, and the zero-model check found 1 date gold in 133. BEAM's temporal-reasoning questions score exactly 0 in
  both arms (13 questions): the local reader gives a bare number where the rubric wants a day count plus a date range,
  so its 6% is a floor set by the reader's arithmetic, not by the context.

Limits: local stand-ins. On the 50 temporal questions of P1's 200-question LoCoMo sample the earlier gpt-4o-mini reader scored 46%
at the same 8,192 budget (P1, `runs/tier1/p1_tables.md`) against 32.1% here, so the real reader has less
headroom and the gain there should be smaller than +37.7. The result is at an 8,192-token prefix, not the 32k list and
not AML's 117,760; the trimmed 113 + 37 sample resolves about +10 pooled, and a strict reading of the clusters leaves LoCoMo
at 10 users. The timezone assumption was not exercised in the run (all sessions as sent); section 2.1 bounds the loss at
about 2 points of LoCoMo's date-gold questions if the platform reads UTC+8.

Indicative size on AML (arithmetic, not a measurement). AML's aggregation is not published, so two bounds. If Overall is
a mean over about 5,000 questions, the 299 LoCoMo-Refined temporal questions at +37.7 give about +2.3 overall. If Overall
is a simple mean of the dataset columns (the only snapshot we have used eight), LoCoMo gains 37.7 x 299 / 1,382 = +8.2 and
Overall about +1.0. Either figure is at full transfer; with the real reader's smaller headroom, take about half. For scale,
the top academic entries sit within 1.1 points of each other. Both assume AML's hidden LoCoMo set matches the public one.

## 6. Recommendation

1. **Ship the annotation in the service behind a flag, relative rules only**, at Search time on the assembled items
   (about 26 annotations and +357 tokens, 3.4%, per LoCoMo list). It is deterministic, costs no model call and moved no
   control (37 controls, 21 with a changed prompt; the sample cannot exclude a loss under about 6 points). Count the annotation tokens when the assembler picks its rung.
2. **Confirm with the real reader (Stage 4, paid) on the LoCoMo temporal subset before relying on the size**, since the
   local reader's baseline is low.
3. **Anchor handling**: use `date_only_shifted` for date-only sources; for LoCoMo and LongMemEval keep the UTC date and
   accept the bounded timezone exposure (2.1).
4. Do not expect LongMemEval or BEAM temporal questions to move from this; they need a question date or event-time
   structure, which AML does not provide.
5. The event-time channel (2.4) stays unbuilt: its premise (the retrieval misses event-time evidence) is not what limited
   LoCoMo here, and the all-evidence share is 24.1%.
6. Store the annotation as `time_mention` relations (section 4) when the typed layer ships, so the same record serves the
   rendering, the window query and the audit of extracted event times.

## 7. Changes made

All new files, no existing file edited: `tam/dt1/{__init__,resolver,dates}.py`, `scripts/dt1_check.py`,
`scripts/dt1_answers.py`, `tests/test_dt1.py` (33 tests), `docs/DT1.md`, and under `runs/dt1/` the metrics, plan,
sample, pre-registration (`prereg.json`, with two report-only amendments made before any answer existed, listed there)
and `typedb_check/` (schema, queries, results). `var/dt1/` holds the answer rows and the reply cache (gitignored).
Non-server test suite: 640 passed, 153 deselected (server and Ollama marks).

## 8. Review notes and errata

An independent review (one reviewer, with access to the files, recomputing from the raw rows) reproduced every number in
sections 2 to 5, found sections 1 to 3 identical to the snapshot and all hashes in `prereg.json` matching, and judged
the verdict "support" to follow from the pre-registered bars. Its findings, and what was done:

- **Fixed in this document**: the AML-size arithmetic now gives both aggregation bounds (section 5); reader wall time
  4,426 s corrected to 4,424 s; the judge-rule sentence now says "not observed" with the sample limit; the controls power
  caveat is repeated in the recommendation; the BEAM floor is explained.
- **In-sample rule development (stated, not fixable here).** The resolver's conventions came from linguistic usage, but
  the label shapes (week before D, weekday plus date, weekend ranges) and the choice to skip "next Friday" were set after
  reading about 40 LoCoMo gold answers drawn from the same 299 temporal questions the answer-run sample comes from. There
  is no held-out LoCoMo set, and LongMemEval and BEAM (where the rules were not tuned) show no gain. Treat the +37.7 as a
  best case for a rule set tuned on its own benchmark's gold; a transfer test needs a set whose gold was not read (for
  example LoCoMo's other splits or a new dataset with date golds).
- **Gold-parser errors (code frozen by the pre-registration, not changed).** `tam/dt1/dates.py` misreads a few golds: in
  LoCoMo, five questions (a weekend-of-month date, a day gold with a typo in the month, a "since <year>" gold, a vague
  "before <year>" gold, and a "between A and B" span read as a single day) and in BEAM one question (two month-days with a
  "before" ahead of one are read as other). The date-gold counts 230 and 38 are therefore low by about 4 and 1. The
  statement in 2.2 that an absolute date is safe for 285 of 299 also counts about 55 non-date golds (names, durations) among
  the safe ones; the figure that matters is that 14 golds are relative-form-only. The headline presence and accuracy numbers
  do not move. The fixes (year rule accepts "since", "late", "early" and "autumn"; the day-without-year rule should not
  return "other" when a relative word is present) belong in a follow-up with a new hash.
- **Resolver edge cases (also frozen).** Compound number words resolve on the last word ("thirty five years ago" gives 5
  years); "half a year ago" resolves to the previous calendar year; "the last week / month / year" in the trailing-duration
  sense ("over the last week") resolves as the previous calendar unit (16 of 1,816 such hits in 16,896 distinct LoCoMo
  items, 0.9%); "last Friday the 13th" ignores the day; "last month's" is annotated while "last week's" is not. The
  timezone helpers `date_only_shifted` and `anchor_date` were verified: 16:00:00 UTC is the right signature, with a round
  trip on all 90 BEAM sessions, and neither LoCoMo nor LongMemEval carries one.
- **Smaller points.** One of the 132 LongMemEval temporal pool questions is an abstention item (the control pool excludes
  them, the temporal pool does not): a dilution, no bias. Section 2.1 says LoCoMo writes the date in words; it writes the
  day and year as numbers and only the month as a word.
