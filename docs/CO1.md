# CO1: order and format of the returned context

**Status.** Pre-registered 2026-11-07 (hash and time in `runs/co1/prereg.json`). Results are in section 4 (analysis run once on
2026-11-07 at 09:23 UTC). Verdict: no arm won; no change to the service.

**The question.** MemMachine, which returns its episodes in time order, holds the best open-source scores on temporal
ordering (C2 41.4) and date questions (C1 36 against InvMem's 18) and leads InvMem by about 7 on explicit fact recall
(A1), although both print a date on every line. Our service returns its fitted items in fused-rank order. Does
re-ordering or re-formatting the same retrieved set change what the reader answers? Retrieval is identical across the
arms, so recall cannot change; only the reader's use of the text can.

## 1. How the three systems order and format the returned context

This section is documentation: it was written from code, with no model.

| | InvMem (rank 1, 45.06) | MemMachine (rank 16, 42.18) | Our service today |
| --- | --- | --- | --- |
| Source read | adapter code in `a2-repo/adapters/vanilla-rag-memory/src/vanilla_rag/memory_store.py` (commit 31ab7bf as recorded in the earlier research notes; defaults of `api.py` `get_store`, the scored configuration) | public repo checkout (`b-landscape/repos/MemMachine`, `declarative_memory.py`, `episode_model.py`, `event_memory.py`, `formatting.py`); the AML adapter is not public | `tam/service/assemble.py` (Stage 2 `fit`), `docs/SERVICE.md` |
| What an item is | one stored row: a message, or a 320-token chunk of a long message | one episode (message), one per line | a window of consecutive same-session messages (a seed plus its previous and next message, overlaps merged), or one message |
| Order of the returned list | **rank order, seed-led, not time order.** The top 20 fused seeds in seed order, each followed by its previous and then its next row in the same session (seed, previous, next); then the remaining rows by fused rank, up to `top_k` (100 rows) | **time order.** Episodes sorted by (timestamp, id); in the newer event-memory path overlapping contexts are merged into components, components are ordered by time and separated by a blank line. Rank decides only which contexts make the cut | **rank order.** Windows in the order of their best seed (earlier seed keeps a merged span's rank), then single-message fill in fused order; items are never sorted by time |
| Order inside a window | seed, previous, next (not chronological) | chronological | chronological (session order) |
| Grouping by session | none: neighbours are limited to the same session, but nothing in the text marks a session | none printed (episodes carry a session key; the line format does not show it) | none: a window is inside one session, but there is no session header and windows of one session are not kept together |
| Per-line date and speaker | `[role \| YYYY-MM-DDTHH:MM:SSZ] content`, on every item. `role` is the API role (AML's scored LoCoMo traffic sends every message as `user`; the speaker label stays inside the content). The "Message date ... at HH:MM UTC" form with resolved relative dates exists but is off by default | `[Weekday, Month DD, YYYY at HH:MM AM/PM] speaker: "text"` on **every** line (`%A, %B %d, %Y` and `%I:%M %p`), the text JSON-encoded, so quotes and line breaks are escaped. Declarative path: `string_from_episode_context` and `episodes_to_string`. Event-memory path: the same shape from `FormatOptions` (full date, short or long time) | `[YYYY-MM-DD HH:MM] ` (UTC) on the first line of an item and again whenever the day changes inside it; one message per line; the speaker label is part of the content (`Name: text`) |
| Headers or extras | none | a short-term LLM summary and profile-memory rows are returned alongside (format unknown) | none (the service may add forget notices; none occurred in this capture) |
| Items given to AML | about 100 rows, each its own list entry | default 20 contextualised episodes plus summary; how the AML adapter packs them (one string or one item per episode) and its `top_k` are unknown | at most 100 items, fitted to 32,768 tokens by the assembler |

Consequences worth knowing before reading the results.

1. In all three datasets used here every message of a session carries the same timestamp (the session's date and
   time), so "chronological" means session order, then position inside the session. A per-line date is therefore the
   same on every line of a session, and a MemMachine-style line repeats the session date on each of them.
2. InvMem and our service both show the reader a date on each item but neither puts the items in time order, and
   neither says which session an item belongs to. MemMachine is the only one of the three that sorts by time.
3. MemMachine's exact AML packing is unknown, so its format is reproduced as the code prints it (arm `mm` below).

## 2. Design (frozen before any answer was read)

### 2.1 One retrieved set

The retrieved set is the live service's Search reply: `fit` assembly, vectors only (keyword weight 0), the default
answer budget of 32,768 tokens, `top_k` 100. It was captured **once** (`scripts/co1_capture.py`, 150 questions, 69
users) from a service started at 01:17:58 UTC on its own TypeDB (`var/co1`, ports 56629 and 57629, development mode,
service port 8303). Flag state: the user-turn prior (`TAM_USERTURN`) did not exist in the code that process loaded and
the variable was not set, so the prior was off. Another agent edited `tam/service` after the process had started;
the process never loaded those edits. Source hashes at launch and at the end of the capture are in
`runs/co1/capture_meta.json`. For LoCoMo and BEAM 100K the captured lists are identical, in order, to the offline `A2 fitw0@32768`
item files on all 106 sampled questions that file holds (50 and 56; `scripts/co1_offline_parity.py`,
`runs/co1/offline_parity.json`), which is a check that the capture is the service's usual output.

The local reader has a 32,768-token context and costs about 150 s a call at 30k tokens, which is far over the
1.5 to 2 hours of model time allowed. So the reader reads the **first 8,192 o200k tokens of that 32k list**, by AML's
rule (the whole prompt counted in o200k tokens, items dropped whole from the end of the returned order,
`tam.tier1.reader.build_prompt`). That cut is made once, on the list in rank order, before any arm is rendered. It
keeps 53 items on average on LoCoMo (216 messages, 25 sessions), 5 items on LongMemEval-S (31 messages, 4.5 sessions)
and 14 items on BEAM 100K (20 messages, 3.4 sessions). Every arm below is a rendering of **exactly these messages**;
`scripts/co1_build_items.py` asserts that each arm holds the same message set and that the re-rendered service text
equals the captured text for every item. No arm is cut again (the reader keeps all of its items; the local context has
room: the longest prompt is 11.9k o200k tokens).

### 2.2 Arms (`tam/co1/render.py`)

Items are joined by one line break, as AML joins its memory list. The examples use invented text.

* **today** (control). The service's items, verbatim, in Search order.
  ```
  [2023-03-02 10:00] Speaker A: later session, a high-ranked window
  Speaker B: next message
  [2023-02-10 09:30] Speaker B: an earlier session, a lower-ranked item
  ```
* **chrono**. The same item strings, sorted by earliest message time, then by the platform's Add order. Only the
  order of the items changes.
  ```
  [2023-02-10 09:30] Speaker B: an earlier session, a lower-ranked item
  [2023-03-02 10:00] Speaker A: later session, a high-ranked window
  Speaker B: next message
  ```
* **session**. Chronological and grouped by session: sessions ordered by their earliest retained message, items of a
  session in session order, items that touch are joined, a gap inside a session is a blank line. The per-item date
  moves into a header; a line keeps its own prefix only if its time differs from the header's.
  ```
  === Session: 2023-02-10 09:30 ===
  Speaker B: an earlier session, a lower-ranked item

  === Session: 2023-03-02 10:00 ===
  Speaker A: later session, a high-ranked window
  Speaker B: next message
  ```
* **mm** (exploratory). MemMachine's line as its code prints it: one line per message, chronological, no grouping,
  the date and time on every line, the text JSON-encoded. The speaker label is the content's own `Name:` prefix (or the
  role when there is none).
  ```
  [Friday, February 10, 2023 at 09:30 AM] Speaker B: "an earlier session, a lower-ranked item"
  [Thursday, March 02, 2023 at 10:00 AM] Speaker A: "later session, a high-ranked window"
  [Thursday, March 02, 2023 at 10:00 AM] Speaker B: "next message"
  ```

What each contrast isolates: chrono minus today is the **order** effect; session minus chrono is the effect of grouping
and of one header instead of repeated prefixes; mm minus chrono is the **line format** effect at the same order.
Token cost, mean items-in-prompt tokens (o200k): today 7,406, chrono 7,406, session 7,298, mm 8,947 (LoCoMo 10,989).
`chrono` is byte-identical to `today` on 6 of the 150 questions (a single item, or already in time order); those
questions are kept, as ties.

### 2.3 Sample

150 questions, stratified over 20 dataset-category strata with fixed quotas, a seeded draw within each stratum
(`scripts/co1_sample.py`, seed 20261107, `runs/co1/sample.json`). The questions are put in a **nested order** so that
every prefix is close to proportional to the quotas, and they are run in chunks of 6.

| Dataset | Quotas |
| --- | --- |
| LoCoMo-Refined (50) | single-hop 16, temporal 14, multi-hop 12, open-domain 8 |
| LongMemEval-S (40) | temporal-reasoning 12, single-session-user 8, multi-session 8, knowledge-update 5, single-session-assistant 4, single-session-preference 3 |
| BEAM 100K (60) | event_ordering 16, information_extraction 8, temporal_reasoning 8, and 4 each of abstention, contradiction_resolution, instruction_following, knowledge_update, multi_session_reasoning, preference_following, summarization |

Temporal and ordering questions are over-sampled (50 of 150, a third, against 22% of the pool), as is explicit recall
(36 of 150). Pre-registered groups for the bars: **T (temporal)** = LoCoMo temporal, LongMemEval temporal-reasoning,
BEAM event_ordering, BEAM temporal_reasoning; **O (ordering)** = BEAM event_ordering; **R (explicit recall)** = LoCoMo
single-hop, LongMemEval single-session-user and -assistant, BEAM information_extraction. All 20 categories appear
within the first 30 questions.

### 2.4 Reader, judge, prompts

Reader `qwen3:30b-a3b-instruct-2507-q4_K_M`, judge `qwen3:14b-q8_0`, both through Ollama with thinking off and
temperature 0: local stand-ins for gpt-4o-mini and AML's Qwen3-14B judge, so the results are directional. Prompts and
judges are Tier 1's, which port each dataset's AML templates (`docs/TIER1.md`): the binary CORRECT/WRONG judge for
LoCoMo-Refined and LongMemEval-S, the batched rubric judge and the event-ordering alignment for BEAM 100K
(event ordering scored by `final_score`). Every reply is cached (`var/co1/work/llm_calls.sqlite`), so a pause resumes.
Chat jobs run as a nohup job under `flock var/mac_chat.lock`, and hold it for the job's duration.

### 2.5 Metric and statistics

Judged accuracy: the Tier 1 score s_i (binary, or the BEAM rubric mean) times 100, averaged over questions. Arms are
compared **paired by question**, arm minus `today`. The interval is a **user-clustered bootstrap**: users (a LoCoMo
conversation, a LongMemEval haystack, a BEAM conversation) are resampled with replacement 10,000 times, seed 20261107,
and each replicate is the mean difference over the drawn users' questions (`scripts/co1_analyse.py`). The same
function gives the interval overall, by dataset, by group (T, O, R) and by dataset-category, plus an exact sign test on
the questions whose scores differ. A reader or judge error scores 0 (a judge-parse failure too, flagged), errors are
retried twice before that, and a sensitivity run drops every question with an error.

### 2.6 Bars (sharpened from the brief)

Applied to `chrono` and to `session`, each against `today`, on the analysis set of section 2.8:

1. **Overall bar**: mean difference at least +3 and the 95% interval's lower end above 0.
2. **Temporal bar**: mean difference on group T at least +8 and its lower end above 0.
3. **Harm check**: no gated stratum is down by more than 2. Gated strata are the three datasets, groups T and R, and
   every dataset-category with at least 8 analysed questions (group O is not gated; it is a subset of T and BEAM). The
   point estimate is used; a stratum whose whole interval lies below 0 is reported as credible harm.

Verdict labels, fixed in advance: **WIN** (bar 1 or 2, and bar 3); **BAR MET BUT HARM CHECK FAILS**; **DIRECTIONAL**
(the point estimate reaches +3 overall or +8 on T but the interval includes 0); **HARM** (overall interval below 0);
**NO EFFECT RESOLVED**. Only a WIN leads to a recommended rendering change. `mm` has no verdict: it is read as a
paired difference against `chrono` and `today` on LoCoMo and LongMemEval questions only.

### 2.7 What n can resolve

For a paired comparison the standard error of the mean difference is about sqrt(d / n) in score units, where d is the
share of questions on which the two arms score differently. Reader answers move when the context order changes, so
d between 0.2 and 0.3 is a sensible plan. With about 60 to 75 analysed questions:

* overall, SE about 5 to 7 points, 95% interval about plus or minus 10 to 14 (user clustering widens it a little), so
  a true effect has to be around +14 to +20 to be called with 80% power. **The +3 bar cannot be met with the interval above 0 at this n** unless the
  true effect is several times larger; a +3 result will be read as DIRECTIONAL.
* group T (about 22 to 25 questions): plus or minus 18 to 22; only an effect of about +25 to +30 is resolvable.
* a category with 4 to 8 questions says almost nothing; categories are listed for completeness and for the harm check
  where n is at least 8.
* to confirm a true +3 at 95% interval and 80% power one needs about 8 d / 0.03^2, roughly 1,800 to 2,600 questions;
  for +8, 250 to 370. This planning formula assumes binary scoring (every difference is plus or minus 1); BEAM's fractional
  rubric scores make the true figure smaller (4.3.5 scales from the observed SE).

So this run can find a large effect and can say a small one is not visible; it cannot show that a small one is absent.
The analysis reports the observed SE, the minimum effect detectable at this n, and the n a confirmation would need.

### 2.8 Schedule and cut rule

Model time is the sum of the server-side durations of uncached calls (pauses by the power guard do not count). The
driver (`scripts/co1_run.py`) runs whole chunks of the nested order, each with the arms `today`, `chrono`, `session`
(reader calls first, then judge calls), until **5,700 s** of model time has passed (the check is before each chunk, so
the last chunk may overshoot by one chunk). The **analysis set is the whole chunks finished**. It then runs `mm` on the
LoCoMo and LongMemEval questions of those chunks, in order, until **6,900 s** in all (about 1.9 hours). Planning
estimate from earlier Tier 1 runs: LoCoMo and LongMemEval about 20 s per question and arm, BEAM about 40 s; 3 arms is
roughly 85 to 95 s per question, so 60 to 70 questions.

### 2.8a Amendment 1 (2026-11-07 04:08 UTC, before any answer was read): model-time accounting

The cap in 2.8 was defined as the sum of Ollama's server-side `total_duration` over uncached calls. With two requests in
flight the second request's total includes the time it waits behind the first, so the sum counted about 1.9 times the
time the model was busy: for the first five chunks the driver counted 4,432 s while the model computed (load, prompt
evaluation, generation) for 2,360 s and the chunks took 410 to 510 s of wall time each. Left alone, the rule would stop
after about 7 chunks (42 questions) and about 55 minutes of real model time, half of the 1.5 to 2 hours allowed. No
answer or score had been read when this was found: only the timing fields of the answer rows and the driver's log (which
prints no score) were looked at.

Change, timing only, no outcome involved:

* The cap is stated in **compute seconds** (load + prompt evaluation + generation of uncached calls), `scripts/co1_run.py
  --account compute`: primary **5,400 s**, total (primary plus the `mm` arm) **6,900 s**, counted over every row written so
  far, including the 5 to 7 chunks written by the first driver process.
* The first driver process (paused by the power guard at 04:00 UTC and not touched) keeps the old rule and stops after
  its own cap; a second job under the same lock then continues the nested order from where the state file stands, with
  the new accounting. The analysis set is still the whole chunks finished, and the analysis is still run once.
* If the second job has not got the Mac lock by 12:00 UTC on 2026-11-07, the analysis uses the chunks finished by then.

The sample, arms, prompts, models, metric, bars and analysis script are unchanged (hashes in `runs/co1/prereg.json`,
which lists this amendment).

*Disclosures added after the analysis (the text above is as written at 04:08 UTC, except the wall-time range, corrected from
"450 to 510").* (a) The check that found the flaw was an inline snippet that read only the timing keys of the answer rows
(`meta.total_s`, `load_s`, `prompt_eval_s`, `eval_s`, call seconds). (b) "Counted over every row written so far" included
the 671 s the first process had spent on `mm` rows, so the `mm` time counted against the primary cap too; on primary time
alone the cap would have allowed one or two more chunks (about 72 to 78 questions). This follows from the wording, not from
any answer. (c) The command lines: first job `scripts/co1_run.py --primary-seconds 5700 --total-seconds 6900` (server
accounting); continuation `scripts/co1_run.py --account compute --primary-seconds 5400 --total-seconds 6900`. The script's
built-in defaults differ from both and are not what ran.

### 2.9 Deviations from the brief, limits, and what was looked at

* **Read at 8k, not 32k.** See 2.1. The longer the context, the larger a position effect is likely to be, so an 8k
  result is probably the more conservative reading of what a 32k reader would do. This is a limit, not a test of 32k.
* **A small n** (2.7). Treat results as directional.
* In these datasets a session has one timestamp, so chronological order is session order. A system with message-level
  timestamps would differ more.
* LongMemEval-S and BEAM 100K contexts hold only a handful of sessions at 8k (4.5 and 3.4), so the order has little
  to reorder there; most of the contrast comes from LoCoMo (25 sessions).
* The speaker label in `mm` is taken from the content prefix; MemMachine's own producer id may differ.
* Before the freeze I looked at the sample's structure (counts, timestamps per session, token sizes, rendered prompts
  of one BEAM question) and at no answer, score or judge reply. After the freeze the driver prints no score. The
  analysis is run once, with the script frozen here; anything else is labelled exploratory.

## 3. Reproduce

```
. var/co1/env.sh                               # TAM_VAR_DIR, ports 56629 / 57629, TAM_DB=co1
.venv/bin/python scripts/co1_sample.py         # runs/co1/sample.json
.venv/bin/python -m server.ctl start && nohup .venv/bin/python scripts/run_service.py --port 8303 --admin --db co1 &
.venv/bin/python scripts/co1_capture.py        # var/co1/work/search.jsonl, runs/co1/capture_meta.json
.venv/bin/python scripts/co1_build_items.py    # var/co1/work/items/<arm>.jsonl, runs/co1/items_meta.json
nohup flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/co1_run.py --primary-seconds 5700 --total-seconds 6900 > var/co1/run.log 2>&1 &
# continuation (Amendment 1), same lock:
nohup flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/co1_run.py --account compute --primary-seconds 5400 --total-seconds 6900 > var/co1/run2.log 2>&1 &
.venv/bin/python scripts/co1_analyse.py        # runs/co1/metrics.json (run once)
.venv/bin/python scripts/co1_report.py         # runs/co1/report.md
.venv/bin/python scripts/co1_offline_parity.py # runs/co1/offline_parity.json
.venv/bin/python -m pytest tests/test_co1.py
```

## 4. Results

The analysis script was run **once**, after both driver jobs had exited (`runs/co1/metrics.json`, tables in
`runs/co1/report.md`). Nothing else was computed from the answers.

### 4.1 What ran

* Analysis set: chunks 0 to 10 of the nested order, **66 questions** from 40 users: LoCoMo-Refined 21, LongMemEval-S 16,
  BEAM 100K 29; group T (temporal) 22, event ordering 7, explicit recall R 16. All 20 categories appear, with 1 to 7
  questions each, so no single category is informative.
* Arms `today`, `chrono`, `session` on all 66; `mm` on the 37 LoCoMo and LongMemEval questions among them.
* No reader or judge error, no judge-parse failure, no context fallback; every arm's prompt held the same messages
  (asserted in `scripts/co1_build_items.py`). `chrono` differs from `today` in the text of 61 of 66 prompts and `session`
  in all 66, so the arms were real changes of what the reader saw.
* **Mac time: 5,981 s of model compute (1.66 hours).** The first driver job ran 03:18 to 05:24 UTC (the power guard
  paused it 04:00 to 05:04); it stopped after 7 chunks because of the accounting flaw in Amendment 1 (2.8a). The
  continuation under the corrected accounting ran 08:47 to 09:22 UTC and added chunks 7 to 10 and the remaining `mm`
  questions. The continuation waited about 4.5 hours for the lock behind other jobs. The primary cap counted the `mm` rows' time (2.8a, disclosure b).

### 4.2 Verdicts (against `today`, pre-registered bars)

| Arm | Overall | Temporal group T | Gated strata below -2 | Verdict |
| --- | --- | --- | --- | --- |
| `chrono` (order only) | **+2.3** [-3.0, +7.1], 6 better / 4 worse | **-4.2** [-14.6, +2.1], 2 / 4 | T (-4.2), none credibly below 0 | NO EFFECT RESOLVED (below +3, interval includes 0) |
| `session` (order + session header) | **-2.7** [-7.9, +1.2], 5 / 7 | -1.7 [-13.2, +7.1], 4 / 3 | LoCoMo -4.8, LongMemEval -6.3, none credibly below 0 | NO EFFECT RESOLVED |
| `mm` (exploratory, n=37) | vs `chrono` **-10.8** [-20.9, 0.0], 1 / 5; vs `today` -8.1 [-20.0, +3.0], 2 / 5 | not analysed | | no verdict by design |

Judged accuracy x100 on the 66 questions: `today` 48.7, `chrono` 51.0, `session` 46.0. On the 37 LoCoMo and LongMemEval
questions: `today` 62.2, `chrono` 64.9, `mm` 54.0. By dataset (`chrono` minus `today`): LoCoMo +4.8 [-12.5, +16.7],
LongMemEval 0.0 (identical scores on all 16), BEAM +1.8 [-0.8, +4.4]. Event ordering (7 questions): `chrono` +1.0 [-6.1, +8.1],
`session` +1.7 [-0.8, +4.3]. Explicit recall R: `chrono` +6.3 [0.0, +17.7], which is one question that changed; `session` 0.0.
The `session` minus `chrono` contrast, which was not a verdict contrast and is not corrected for looking at several, is
-5.0 [-10.1, -0.3] overall, 3 better and 8 worse.

### 4.3 How to read it

1. **Order alone did not show the effect the reviewer saw.** The reader's answer text changed on 43 of the 66 prompts
   (45 for `session`), so it is sensitive to order; the judged score changed on 10 (15%), 6 up and 4 down, for a net +2.3
   points: under the +3 bar and indistinguishable from 0. On the group MemMachine is strongest on, the
   temporal questions, the point estimate is negative (-4.2, 2 better and 4 worse), and on the seven event-ordering
   questions it is flat. The one positive stratum, explicit recall, rests on a single changed question.
2. **A session header with grouping did not help** (-2.7 against `today`; numerically the lowest of the three arms, -5.0 against
   `chrono`, though only 11 questions scored differently between those two, the sign test gives p = 0.23, and a percentile
   bootstrap is optimistic with so few differences, so that gap is a hint, not a finding).
   The text it removes (repeated per-item date prefixes) and the text it adds (a header per session) are both small, so
   this is a statement about presentation and not about information: the reader had the same dates either way.
3. **MemMachine's line format looks harmful for this reader**: the same messages with a long weekday date on every line and
   JSON-quoted text scored 10.8 points below the same order in our format on 37 LoCoMo and LongMemEval questions (5 worse,
   1 better; the interval just reaches 0). On those 37 questions the `mm` prompts are 28% longer (9,921 against 7,768 o200k tokens;
   LoCoMo 10,989 against 7,833 over the 50 sampled) and carry escaped line breaks. It does not support copying that format. It is exploratory, one reader, and an interval touching 0.
4. **Where the evidence sits (descriptive, computed before any answer was read and not tested; over the 127 of the 150
   sampled questions whose evidence is at least partly in the 8k prefix, not only the 66 analysed):** in rank order the first
   evidence item is in the first quarter of the context for 87% of the questions that have it in context and the mean
   evidence position is 0.23 of the context; in time order those figures are 50% and 0.43. A rank-ordered list puts the
   best-matching text first, where a reader attends best; a time-ordered list gives that up in exchange for the
   sequence. The net of the two is what the table shows: a wash at 8k tokens.
5. **What this n can say.** The observed standard error of the `chrono` difference was 2.6 points (15% of questions
   scored differently), better than the 5 to 7 planned for in 2.7, so the 95% interval is about plus or minus 5 and the
   smallest effect seen with 80% power is 7 points. That is not enough for the +3 bar. Questions needed to resolve a true +3 or
   +8 (95% interval above 0, 80% power): scaled from this run's observed SE, about 370 and 55 of the same mix (and about 58
   temporal questions for +8); for a binary-scored follow-up on LoCoMo alone, about 1,300 and 190. Both projections are in
   the report. Per-category figures (1 to 7 questions each) are in the report for completeness
   only. The T-group harm flag (-4.2 for `chrono`) is a point estimate with an interval from -14.6 to +2.1, which is
   not credible harm.
6. **What this does not say.** The reader was a local stand-in, read at 8k tokens and not 32k. Contexts at 8k hold few
   sessions on LongMemEval (4.5) and BEAM (3.4), so reordering has little to do there (LongMemEval scored identically in
   all 16 questions); the LoCoMo contexts, with 25 sessions, are the informative ones, and there are 21 of them. MemMachine's edge in AML may
   come from other parts of its pipeline: how it picks neighbours by time adjacency (about a third before and two thirds
   after the matched episode), the reranker, the short-term summary and profile entries it returns, or its reader. This
   experiment shows only that time order and its line format, taken alone, do not reproduce it here.

### 4.4 Recommendation

**Keep the service's rendering as it is.** No arm met a bar, so no change to `tam/service/assemble.py` is proposed and no
flag is specified. Do not adopt the `session` header form or MemMachine's line format. If time order is to be settled, the
cheapest decisive test is `chrono` against `today` on the 32k reader that production uses, on LoCoMo-Refined and the
temporal and ordering strata (about 60 temporal questions would resolve a true +8 and about 370 of this mix a true +3,
   or 190 and 1,300 on binary-scored questions only). The renderers are in
`tam/co1/render.py`; the change that run would test is a stable sort of the fitted items by (earliest message time, Add
order) after the fit step, which leaves the item strings, the ids and the fitted set untouched.

### 4.5 Peeking and process

* Frozen 01:27:08 UTC (`runs/co1/prereg.json`), before any answer existed. The first answer row was written at about 03:26
  UTC. The driver prints no score; between the freeze and the analysis I read only timing fields of the answer rows and the
  driver logs.
* One amendment (2.8a, 04:08 UTC), made after chunks 0 to 4 were written and before any answer was read, concerned model-time
  accounting only. It is listed in `prereg.json` with the hashes of the amended driver.
* The analysis ran once (09:23 UTC). The report tables are generated from `metrics.json` by `scripts/co1_report.py`, which
  was written after the analysis (formatting only; its sample-size projection scales the observed SE, which the frozen
  analysis script does not, so `metrics.json` carries only the binary-score projection).
* `scripts/co1_diag.py` and `runs/co1/context_diagnostics.json` were produced 25 s after the freeze, before any answer existed,
  and are not in the hash list of `prereg.json` (see its `post_freeze_artifacts`).
* One independent read-only review (Fable) recomputed every number in section 4 from the raw rows and found them correct;
  it raised the points now fixed in 2.1, 2.7, 4.1, 4.3 and the disclosures in 2.8a (the power arithmetic, the "answers moved"
  wording, the cap counting `mm` rows, the unrecorded command lines, the `mm` length figure, the basis of the position
  figures).

## 5. Files

| File | What |
| --- | --- |
| `docs/CO1.md` | this document |
| `runs/co1/prereg.json`, `runs/co1/prereg_doc.md` | the freeze: time, sha256 of the pre-registration, hashes of the sample, capture, items, scripts; the copy of the text at the freeze; the amendment record |
| `runs/co1/sample.json` | the 150 questions, strata, nested order, chunks |
| `runs/co1/capture_meta.json` | the Search capture: configuration, flag state, source hashes, latency |
| `runs/co1/items_meta.json`, `runs/co1/context_diagnostics.json` | item counts and token sizes per arm; where the evidence sits |
| `runs/co1/metrics.json`, `runs/co1/report.md` | the results (metrics only) |
| `runs/co1/offline_parity.json` | the live capture against the offline `A2 fitw0@32768` items |
| `scripts/co1_sample.py`, `co1_capture.py`, `co1_build_items.py`, `co1_run.py`, `co1_analyse.py`, `co1_report.py`, `co1_diag.py`, `co1_offline_parity.py` | the pipeline |
| `tam/co1/render.py`, `tests/test_co1.py` | the four renderings and their tests |
| `var/co1/work/` (not in `runs/`: it holds dataset text) | the captured Search replies, item files, answer rows, the call cache |
