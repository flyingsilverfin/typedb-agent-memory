# typedb-agent-memory

Agent memory on TypeDB, built to enter the [Agent Memory Leaderboard](https://agentmemoryleaderboard.ai)
(AML) as an Open-source Methods entry on the Textual track.

AML sends a memory system conversations through an **Add** call and questions through a **Search** call. Its own
reader model (gpt-4o-mini for open-source entries) answers from whatever Search returns, and a judge model scores the
answer. What separates entries is which text they store and which text they hand back.

The design started with two layers in one TypeDB database:

- **A verbatim backbone.** Every message is stored as it arrived, with speaker, time, order, session and a
  1024-d vector. Search recalls messages by vector similarity, ranks the user's own turns first, and adds
  neighbouring messages for context. This is the recipe the open-source leaders use.
- **A typed governance layer.** At Add time one model call turns each statement into JSON. Code, not the
  model, then decides whether it supersedes, conflicts with or retracts an existing memory, and writes that
  through pre-registered TypeQL. At Search time, schema functions decide which memories are current.

Stage 3 found that the first layer, plus simple rules for how its messages are laid out, is what pays. The service
today runs on the backbone alone, with resolved dates and with forgetting checked inside every TypeDB query. The
typed layer is built and measured, but the live service neither writes nor reads it. [Stage 3's
conclusion](#conclusion) explains why.

| Stage | Question | Status |
|---|---|---|
| [S0](#stage-0-set-up) | Set up: pinned TypeDB vector build, embedder, dataset loaders, recall harness | done |
| [S1](#stage-1-typedb-carries-amls-load) | Can TypeDB carry the AML contract under load? | passed (soak stopped at 7 of 12 hours) |
| [S2](#stage-2-retrieval-beats-invmems-own-code-answers-tie) | Does the backbone match the leaders' retrieval? | passed on retrieval; answers tie |
| [S3](#stage-3-does-structure-pay) | Does structure pay on the governance questions without harming the rest? | concluded: layout rules pay, model-built structure does not |
| [S4–S6](#stages-4-to-6-not-started) | Does it hold with the real models? Hardening and submission | not started |

## How to read the results

- **Models.** Unless marked otherwise, model results use local stand-ins (Qwen3-Embedding-0.6B for embeddings,
  Qwen3-30B-A3B as reader and extractor, Qwen3-14B as judge), not AML's gpt-4o-mini and text-embedding-v4. They
  are directional, not AML scores. The two paid checks with gpt-4o-mini are P1 and P2.
- **Numbers.** Answer scores are judged correctness out of 100. Ranges in brackets or parentheses are 95% intervals
  on paired differences. "Recall" means the share of labelled evidence that reaches the reader within its budget.
- **Pre-registration.** Most experiments fixed their pass marks before any answer existed. A Fable reviewer
  checked the larger ones.
- **Where the detail is.** Each experiment has a file in docs/ with its method and full tables. Metric files are
  in [results/](results/README.md), refreshed by `scripts/collect_results.py`.

Last results: 2 December 2026.

## Stage 0: set up

A pinned TypeDB vector-search build (see [server/README.md](server/README.md)), the local embedder, and loaders
that turn LoCoMo-Refined, LongMemEval-S, BEAM 100K and BEAM 1M into the exact Add and Search calls AML would send,
with the evidence labels kept where the service never sees them. Tier 0 scores evidence recall with no model.

## Stage 1: TypeDB carries AML's load

A soak at AML's concurrency (64 Adds, 32 Searches) passed every gate criterion before it was stopped at 7 of 12
hours ([gate](results/stage1/soak_12h_stopped_at_7h/gate.json)):

| Measure | Result |
|---|---|
| Users, messages acknowledged | 1,826 · 1,094,541 |
| Failed requests; lost or duplicated writes | 0 · 0 |
| Returned rows checked; rows from another user | 18,917,729 · 0 |
| Add p99 / Search p99 (limits 60 s / 30 s) | 3.3 s / 4.1 s |
| Restarts under load (limit 300 s) | 21, slowest 256 s before a fix, ~10 s after |
| Contract checks | 25 of 25 |

TypeDB's vector index has one lock per vector type, which caps writes near 40 Adds/s; see
[docs/TYPEDB_FINDINGS.md](docs/TYPEDB_FINDINGS.md).

## Stage 2: retrieval beats InvMem's own code; answers tie

Evidence recall within the reader's token budget, InvMem's unmodified store vs our budget-aware windows with
vector-only ranking (per-dataset tables in results/stage2/retrieval_*.md):

| Dataset | InvMem 8k | Ours 8k | InvMem 117,760 | Ours 117,760 |
|---|---|---|---|---|
| LoCoMo-Refined (1,380 q) | 93.5 | 95.7 | 93.5 | 97.2 |
| BEAM 100K (355 q) | 68.7 | 76.2 | 85.1 | 98.3 |
| BEAM 1M (609 q) | 51.6 | 59.2 | 66.7 | 76.4 |
| LongMemEval-S (479 q) | 96.3 | 99.0 | 99.5 | 99.6 |

TypeDB serves the same rankings (5,175 of 5,205 Searches identical, the rest tie-order only). With AML's real
reader (gpt-4o-mini, [P1](docs/P1.md)), our arm ties InvMem at 8k and 32k on BEAM 100K (+1.8 and +1.1 points) and
on LoCoMo, wins where our context holds more evidence (+6.5 [+1.6, +12.8] on those questions), but loses at the
full 117,760 budget (−4.6 [−8.7, −0.7]): gpt-4o-mini answers worse at ~100k tokens even when the extra context
brings the evidence. The service now fills 32,768 tokens by default. Answer accuracy
at 8,192 tokens with the local reader is a tie: LoCoMo-Refined 53.0 vs 54.0 (200 q), BEAM 100K 40.1 vs 38.1
(100 q). Splitting long messages into InvMem-style 320-token chunks did not change that (BEAM 100K 41.8,
+1.7 [−2.4, +6.2] vs InvMem), so item granularity does not explain the tie. InvMem's exact recipe, with real
chunk vectors, scores 3.9 points below the InvMem arm in the table at 8k on BEAM 100K, so the margins above
understate our lead over InvMem's real recipe.

## Stage 3: does structure pay?

Stage 3 asked whether structure in TypeDB, from typed facts and update links to graphs, timelines and computed
dates, makes the reader answer better on the governance questions (current values, contradictions, dates,
deletion) without harming the rest. About thirty experiments ran between 31 October and 13 November.

### Conclusion

**Rules and layout over the stored messages pay. Structure that a small model has to fill in does not.**

**What ships, on by default:**

| Change | Evidence |
|---|---|
| Every message kept verbatim, with neighbouring messages as context | Stage 2: evidence recall ahead of InvMem on all four datasets |
| The user's own turns ranked first (`TAM_USERTURN`) | [S0](docs/S0.md): recall +5.3 at 8k, +1.0 at 32k |
| Resolved dates after "yesterday", "last Sunday" and similar (`TAM_DATES`) | About +30 on LoCoMo's date questions in DT1, DR1 and UB1; no harm elsewhere in DT3; +4.9 overall (+0.9 to +9.7) in DR2 |
| Forgetting checked inside every Search query | [D1](docs/D1.md): forgotten content reaching the reader fell from 99.9% to 0.8% on PersonaMem-v2 |
| Reader budget capped at 32,768 tokens | [P1](docs/P1.md): gpt-4o-mini lost 4.6 points at the full 117,760 |

**Built, measured and switched off:** the tail pack (`TAM_TAIL_PACK`: more evidence, no better answers), version
groups (`TAM_VERSION_GROUPS`: a targeted gain only), forgetting v2 (`TAM_FORGET_V2`: better detection, no answer
gain), the keyword channel (weight 0), and the typed layer in `tam/typed/`.

**What did not pay, and why:**

- **Model-written facts and "this replaced that" links.** Wrong memories fell to about 10% at best (E1), but
  update links were right only 36 to 52% of the time (E2, E2b). Without typed values, code cannot tell a changed
  value from the same value said again; typed values (N2) raised that from 16–18% to 43–51%, still short. Timelines
  over these facts missed their pre-registered bars with local models (B1) and with gpt-4o-mini (P2). The one
  significant gain was on BEAM contradiction questions (+5.6). Ontologies (O1), WordNet (N1), tag sets (T1) and an
  open key registry (KR1) did not reliably decide which facts are about the same thing.
- **Graphs and lookups to find more evidence.** Graph hops (N3), entity lookup (EL1), session priors, topic
  clusters and a cross-encoder (R1), and bigger candidate pools (R2) found almost nothing that plain similarity plus
  the user-turn prior had not already returned.
- **Letting the small model choose.** Picking the relevant items kept 42% of the evidence (PR1). Splitting the
  question harmed questions we already answered (−18.8, QD1). A "nothing mentions this" check was right 73% of
  the time (VF1).
- **Computing date answers.** A date grammar parses 91% of time phrases with 94.7% agreement (DG1), but computed
  answers were right under half the time even with the right messages, because matching the question's events to
  messages is the hard part (DG1, DG2). Extracted event timelines did not change answers (EV2).
- **Rearranging the folder.** Time order (CO1), filling spare budget (tail pack in DR1), cutting to the top 10
  (PR1) and removing near-duplicates (RR1) moved answers by a few points at most.
- **Version groups**, which show every dated statement about the asked-about thing first, looked large on a first
  sample (+13.3, VG1). They came out at +6.65 on fresh targeted questions (VG2, under the +8 bar) and added nothing
  in a natural mix of questions (−1.7, DR2).

**Where that leaves the entry:**

- **The standing against InvMem is not settled.** The first dress rehearsal had us at −3.2 (−8.3 to +2.1) with a
  24,000 to 30,000-token folder and dates off. The second had us at +8.3 (+1.4 to +15.3) with a 12,000-token folder
  and dates on. Both used local models, not AML's required text-embedding-v4 and gpt-4o-mini.
- **The reader is the largest limit.** Given only the right messages, the local reader scored 62.5 against 45.3
  for today's folder; even with the answer written into the folder it scored 86.1 (UB1). The largest loss the
  memory system owns is near-miss text around the evidence on BEAM, about 17 points, and simple cuts did not
  recover it.
- **What TypeDB contributes is guarantees, not accuracy.** Forgetting is enforced inside the query. Users are kept
  apart by the query's shape (no row from another user in 18.9 million checked). Every structure tried ran in
  TypeQL with exact parity against Python and millisecond-scale queries. None of it raised answer accuracy on these
  benchmarks.

**A stronger memory-side model fixes the first broken step, but has not yet moved answers (SM1).** Re-running the
model-judgement steps with Qwen3.8 27B, reader and judge unchanged, made "this replaced that" links much more precise
(0.83, up from 0.37 to 0.52), but the answer test built too few links to matter (+0.3 on 80 targeted questions).
Picking items, date sums and the coverage check stayed under their bars. See
[SM1](#stronger-memory-side-model-sm1-1-to-2-december) and
[where structured knowledge could still pay](#where-structured-knowledge-could-still-pay) below.

**Still open:** a check with AML's real reader and embedding model; reranking judged on answers at small folder
sizes; AML sources not tested here (CL-bench, ScriptMem, PersonaMem as a scored set).

### Where structured knowledge could still pay

Every answer-level test of model-built structure has failed so far, so this is a list of open bets, not results. SM1
showed that a stronger model fixes the step where structure first broke: judging whether two statements are the same
thing changing. It has not shown that the reader then answers better, because its answer test produced too few links.
"Better model" here means one stronger than AML allows inside Add and Search for open-source entries (gpt-4o-mini), so
these bets apply to AML's commercial board, to a product, or to a future rule change.

In order of expected value:

| Area | What a better model fixed | What still blocks it | Experiment that would show it | Pass mark |
|---|---|---|---|---|
| **Changed facts and contradictions**, with links stored as TypeDB relations and followed at Search | Judging a given pair: 0.83 precise, every right link kept (small model 0.37–0.52). Finding the earlier version: 0.59 (cosine 0.44) | The answer test proposed links in one call over each question's 10 retrieved memories and joined only 19 of 54 labelled pairs. Search only brings the other version if similarity finds it; the 30 nearest memories hold it for 64 of 80 pairs | 1. Oracle first, no model: add the labelled other version of each changed fact to the folder as a timeline, on fresh BEAM and LongMemEval update and contradiction questions. 2. Only if that clears the bar: link at Add time with the validated pairwise judge over candidates from the whole store (tags, typed values, cosine), store the links as relations, and follow one hop at Search | Oracle: ≥ +8 on targets, else stop this line. Then link recall ≥ 0.75 at precision ≥ 0.75, ≥ +8 on fresh targets, controls no worse than −5 |
| **Forgetting that follows the content** | Not tested: no labels to score against | Answers revealed forgotten content in 9 of 17 probes through restatements in other messages (D2, FV2). `retraction_closure` already removes everything linked to a retracted statement, but nothing writes those links | Label about 100 restatement pairs blind; have the strong model link restatements to their source at Add time; measure reveals on fresh forget probes with closure on | Reveals ≤ 2% (D2's bar); questions without a forget request no worse than −2 |
| **Declining what memory can't answer** (a model judgement, not structure) | The "nothing mentions this" check caught 19 of 26 unanswerable questions at 0.86 precision (small model 8 of 26) | Precision interval still wide (0.67–0.95); 3 of 40 answerable questions wrongly flagged | Abstention-note answer test on the 26 abstention questions and 40 controls, then on fresh questions | ≥ +8 on abstention questions; controls no worse than −5 |
| **Which facts are about the same thing** (subjects and keys) | Finding the earlier version 0.59 against 0.44 | A modest gain that feeds the first row rather than standing alone | Strong-model re-extraction of a few BEAM users, with E1's blind wrong-memory and grouping labels | Wrong memories ≤ 10%; same-thing recall above E1's 0.24 without losing kept-apart |

**Where a better model showed no sign of helping:**

- **Picking relevant items.** It kept 0.58 of the evidence available to it, against 0.50 for the small model (bar 0.90).
- **Computing date answers.** Computed from matched events, 0.67 were right; the same model answering directly from
  the same messages got 0.69. Stored dates and TypeQL arithmetic add nothing over the model itself.
- **Graph hops and lookups for retrieval** (N3, EL1, R1). These failed because similarity already found the evidence,
  not because of the model, so they were not retested.
- **Event timelines.** Already tested with a strong extractor (EV2, UB1), with no gain.

**Cost.** On the Mac the strong model judges a link in about 7 seconds and checks a folder in about 2 minutes, so
linking at Add time is affordable for offline experiments but would need a hosted model for live traffic. The oracle
and abstention tests need about 2 to 3 hours of Mac time each; Add-time linking is the largest build.

The experiments behind this conclusion follow, grouped by topic. The overnight batches (NIGHT3 to NIGHT5) are split
across the topics.

### Stronger memory-side model (SM1, 1 to 2 December)

**Does a stronger model inside the memory system make the structure experiments work? Mostly no.** The model used for
linking, picking and checking was swapped for Qwen3.8 27B (local, MLX NVFP4 build); the reader and judge stayed as before.
Pre-registered, about 5 h of Mac model time, Fable-reviewed. AML requires open-source entries to use gpt-4o-mini inside
Add and Search, so a gain here would only apply to the commercial board or a product.

| Candidate | Strong model (95% interval) | Small model | Bar | Verdict |
|---|---|---|---|---|
| "This replaced that" link judge, precision on 104 blind-labelled links | 0.83 (0.69–0.91), all 38 right links kept | 0.37 (accept all), 0.52 (E2b rule) | ≥ 0.75 | pass |
| Finding the earlier side of 80 labelled updates, recall@1 | 0.59 | 0.44 (same-pool cosine) | ≥ 0.55 | pass |
| Picking relevant items: evidence kept, of what the top 30 held (30 questions) | 0.58 (0.44–0.72) | 0.50 | ≥ 0.90 | fail |
| "Nothing mentions this" check, precision (20 questions) | 0.86 (0.49–0.97) | 0.73 | ≥ 0.85, interval rule | fail |
| Date sums: computed from the matched events (182 questions, right messages given) | 0.67 (0.59–0.73); answering directly 0.69 | 0.48 (DG1) | ≥ 0.70 | fail |

The one passing candidate went to an answer test: timelines from the strong model's links on BEAM 100K update and
contradiction questions gave **+0.3 (−3.1 to +4.1) on 80 targets** and +2.2 (−3.9 to +7.8) on 35 controls, against a
bar of +8; the judged score changed on 8 of 80. This answer test did not use the validated pairwise judge: one
listwise call per question over its 10 retrieved memories produced links in 44 of 115 questions and joined only 19 of
54 labelled pairs, so it tested sparse links rather than the precise judge at full coverage. Exploratory, after the verdict: the coverage check on all 66
questions flagged 19 of 26 unanswerable questions at precision 0.86, against the small model's recall of 0.31, so an
abstention-note answer test is the one follow-up worth running. See [docs/SM1.md](docs/SM1.md).

### Typed facts and update links

**Supersession decided by code (31 October to 1 November).** Code-decided supersession failed its precision gate
three times (22 to 28% of supersessions right) because the extractor's free-text fact keys are unreliable. Per-fact
timelines, which hide nothing, kept a small knowledge-update gain on an in-sample check (4 of 5 vs 1 of 5). See
[docs/STAGE3.md](docs/STAGE3.md).

**Timelines on BEAM 100K (B1): pointed the right way, missed both criteria.** The pre-registered 400-question test
([metrics](results/stage3/b1_timelines_beam_100k.json)) gave +3.3 points [−0.8, +7.6] on the 160 governance
questions and +1.4 [−2.9, +5.8] on the other 240. Multi-session reasoning gained significantly (+9.2 [+3.4, +16.5]);
abstention lost (−10), because related memories coax the reader into answering what it should decline.

**Tag sets (T1): better at finding the other half of an update than keys.** Tag sets per memory find the other half
of a labelled update or contradiction far better than today's keys: rarity-weighted tag overlap blended with text
similarity ranks it first for 49% of pairs, against 25% for exact keys and 35% for text similarity (held-out users:
MRR 0.53 vs 0.46 for text). Embedding similarity between single tags added nothing. In TypeDB, tags are shared
attribute instances and the overlap is one join with a weighted count (top-10 parity with Python on 200 of 200
memories, 42 ms median). See [docs/STAGE3_TAGS.md](docs/STAGE3_TAGS.md).

**Real models (P2): the same verdict as B1.** With AML's real model for both extraction and reading
([P2](results/stage3/p2_real_models_report.md), gpt-4o-mini at 117,760 tokens, 528 questions on BEAM 100K and
LongMemEval-S), timelines again missed the pre-registered criteria: +3.5 [−0.7, +7.8] on 238 targeted questions,
+1.1 [−2.4, +4.7] on 290 others. BEAM contradiction questions gained significantly (+5.6 to +6.2). gpt-4o-mini's
extraction was not more precise than the local model's. P2 ran at the full budget, which P1 later showed hurts this
reader.

**Ontology-grounded keys (O1): no better than free keys.** 6,775 schema.org and Wikidata concepts loaded into
TypeDB as data, with the extractor choosing from a similarity-retrieved menu. On a one-conversation BEAM pilot,
general vocabularies lacked project attributes, so only 11 of 40 chosen properties fit. See
[docs/STAGE3_ONTOLOGY.md](docs/STAGE3_ONTOLOGY.md).

**Knowledge stored in TypeDB (overnight, 1–2 November).** Three experiments, local models only, each implemented
as TypeQL with parity against Python and measured on held-out users:

| Experiment | Deficiency | Result |
|---|---|---|
| [N1 lexical knowledge](docs/NIGHT_LEX.md): all of Open English WordNet as data, stemming, lemmatisation, sense choice, dictionary and LLM definitions, acronyms | which memories are about the same thing | no gain over tag overlap + text cosine (held-out −0.010 MRR); of 86 misses only 4 need a synonym, 48 already share words, 30 are different things as extracted |
| [N2 typed values](docs/NIGHT_NORM.md): quantities with units, versions, dates with precision, item sets, polarity | change vs restatement vs contradiction | fixed restatement: "update" precision 43–51% vs 16–18%, recall ~66%; the rest are different things sharing a slot |
| [N3 graph traversal](docs/NIGHT_GRAPH.md): memories, tags, subjects and evidence links | evidence that vectors miss | +3.4 recall at 8k, but a no-graph "user turns first" prior gives +8.2 and covers 35 of its 36 recoveries; graph on top adds ~0 |

TypeDB carried every structure with exact parity and millisecond-scale queries (WordNet loads in 156 s; one-hop
traversals 10–230 ms; typed-value classification ~0.1 s per pair in batch). The structures themselves did not
beat simpler baselines on these benchmarks: the bottlenecks are extraction quality, ranking among memories that
already share words, and how the reader uses its context.

**Extraction (E1, 2 November): narrowing the model's job.** Code labels each user message's speech act before the
model sees it, code chooses the evidence from the user's own clauses, and a per-user subject registry in TypeDB
gives the model a menu of known subjects. On all 20 BEAM 100K users (80 labelled update pairs) against the earlier
local extractor and gpt-4o-mini:

| | earlier local | gpt-4o-mini | E1 | bar |
|---|---:|---:|---:|---:|
| wrong memories (blind, stricter of two annotators) | 14–17% | 6–17% | 10.0% | ≤ 10% |
| pair recall@1 / MRR, best grouping | 0.490 / 0.600 | 0.417 / 0.543 | 0.500 / 0.620 | ≥ 0.55 / 0.65 |
| different things kept apart (labels not from gpt-4o-mini) | – | 0.868 | 0.920 | up |
| same thing grouped, recall (same labels) | – | 0.299 | 0.242 | no lower |
| numbers dropped from names | 70% | 86% | 44% | well below 70% |
| prompt tokens per Add | 5,312 | 5,928 | 4,570 | – |

Wrong memories met the bar exactly, numbers in names and request-as-fact errors fell, and no insert failed schema
validation. Pair recall did not reach the next phase's bar, and grouping recall fell: the new slots are finer than
what annotators call "the same thing", while subjects are too coarse (the user subject holds a median 56% of a BEAM
user's memories). The next step is a middle level of identity between subject and slot. See
[docs/E1.md](docs/E1.md) and [the full table](results/next/e1_full_run_table.md).

**Identity grain (E2, 6 November): a middle level built by code does not reach the bars.** E2 grouped E1's fine
slots into families within each subject, held in TypeDB as a `slot_family` entity with three schema functions, and
tested five variants by replaying E1's stored model replies, chosen by cross-fitting across two folds of users.
Same-thing recall rose above both baselines, but different things were merged at about the same rate, and update
linking did not move. A blind round on all 104 update and contradiction links found 36.5% right (bar 60%; two
annotators, kappa 0.86): most wrong links join different things that share a generic attribute.

| Bar | E2 | E1 | bar |
|---|---:|---:|---:|
| update linked to the right earlier memory, r@1 / MRR | 0.475 / 0.608 | 0.500 / 0.620 | ≥ 0.55 / 0.65 |
| same thing grouped (labels not from B1 / P2) | 0.270 / 0.320 | 0.157 / 0.242 | ≥ 0.226 / 0.299 |
| different things kept apart (same labels) | 0.811 / 0.831 | 0.898 / 0.920 | ≥ 0.862 / 0.868 |
| update links right (blind) | 36.5% | the same links | ≥ 60% |

Within one subject, attribute names and claim embeddings separate same-thing from different-thing pairs only about
1:1 to 1.6:1; the bars need about 2:1. A two-user diagnostic that asks the model to name the specific thing each fact
is about raised grouping recall without a large kept-apart loss, but it landed on the same trade-off line as the best
code-only rule, so a full re-run is not justified on that evidence. Update precision is the larger problem. See
[docs/E2.md](docs/E2.md) and [the full table](results/next/e2_full_table.md).

**Update links (E2b, 6 November): retire only when a test passes.** E2b kept E1's memories and changed only the
link rule: an update candidate retires the older memory only when the rule's test passes, and otherwise becomes a
`succession` relation that keeps both current (schema/links.tql, with `earlier_values`, `later_values` and
`timeline_heads` functions). Four pre-registered forms were fitted by cross-fitting on E2's two user folds. On links
no rule was tuned on, precision rose from 36.5% to 52.4% (22 of 42; bar 60%, not met), with pair recall unchanged at
0.500 / 0.620. The folds chose different forms. Retiring only when the new sentence reports a change was right 13 of
18 times (72%), but that reading is post hoc and needs new users to confirm. Most demoted links are not updates either
(14–35% are), so they should not be shown as a timeline of one thing. See [docs/E2B.md](docs/E2B.md) and
[the tables](results/next/e2b_tables.md).

**Confirming the change-cue rule (E2c, 7 November): no verdict.** The frozen rule from E2b (retire the older memory
only when the new sentence reports a change or names the old value) was tested on 35 never-used BEAM 1M
conversations (479 Adds, 2 hours of local model time). It retired only 8 links, below the pre-registered minimum of
10: 6 of 8 were right (75%, Wilson 41–93%). E1's retire-everything rule on the same candidates was right 13 of 29
times (45%). The frozen rule avoids 14 of E1's 16 wrong retirements but keeps 6 of its 13 right ones. Default link
policy from here: never retire on every candidate; retire only on an explicit change cue (unconfirmed), and show
other candidates as related, not replaced. This closes the extraction track for now. See [docs/E2C.md](docs/E2C.md).

**Open-vocabulary key registry (KR1, 10 November): no effect.** Each fact's key reuses the user's nearest existing
key by embedding similarity, or becomes a new key linked to near ones by `maybe_adjacent` (never merged). On the 80
labelled update and contradiction pairs the best arm (key plus a no-model gloss, one hop, blended with text cosine)
reached MRR 0.544 against 0.600 for T1's tag blend; embedding keys with their context helped a little over bare keys
(0.44 to 0.46 against 0.40 without cosine). The adjacency graph collapsed into one component covering 76% to 98% of
keys, and of 60 blind-judged edges 3% were the same attribute, 75% related and 22% unrelated, so the edges cannot
find the other side of an update. See [docs/KR1.md](docs/KR1.md).

### Showing changes: timelines and version groups

**Showing updates (RD1, 7 November): timelines, never resolved-only.** On MemoryAgentBench FactConsolidation with exact
keys, showing every version of a changing fact with the newest marked answers current-value questions at 99.5 against
90.9 for showing only the newest (and 44.9 for flat facts), and "what was it before" questions at 100 against 1. With
links corrupted to 90, 72 and 52% precision (ours are 36 to 52%), timelines lead resolved-only by +11, +19 and +32 points;
the two never cross. On BEAM, marking demoted links as "related, not replaced" could not be shown to help (−0.6, −3.8
to +1.3; only 26 of 80 targets differ), and letting the reader pick the current memory at read time failed its bar (13
of 40 against 15 of 40). Local stand-in reader, so directional. See [docs/RD1.md](docs/RD1.md) and
[part A](results/next/rd1_a_report.md).

**Version groups, first test (VG1, 10–11 November): +13.3 on update and contradiction questions** (+4.2 to +24.4, 45
questions; BEAM +8.6, 0.0 to +19.9; LongMemEval knowledge-update +30 on 10). At Search time only, sentences in the top
30 that speak to the same thing as the question are shown first as "statements about this over time", newest marked;
nothing is removed. Controls −1.3 (−10.1 to +8.3), so harm is not excluded. The gain rests on 6 questions flipping to
right and none to wrong; the Fable review reproduced it. See [docs/VG1.md](docs/VG1.md).

**Version groups, confirmation (VG2, 11 November): did not confirm at size.** On 109 fresh update and contradiction
questions: +6.65 (+0.61 to +12.62; bar +8), controls +0.86 (−5.20 to +6.85; bar lower bound above −5). The gain sits
in BEAM knowledge-update (+13.7, 0.0 to +27.2, 31 questions); contradictions +2.6 and LongMemEval knowledge-update
+5.1 are unresolved. Gating blocks to change-type questions gave the same target gain. VG1's +13.3 was a
small-sample overestimate. In a natural mix of questions (DR2, below) version groups added nothing. See
[docs/VG2.md](docs/VG2.md).

### Dates

**Resolved dates (DT1, 7 November): the first answer-level gain, on LoCoMo.** A rule-based resolver appends the
absolute date to returned messages that say "yesterday", "last Saturday" or "two weeks ago", anchored on the
message's own session timestamp (no model at Add or Search). Gold-date presence in the returned text rose from 46.5% to
91.5%. Local answer runs (reader Qwen3-30B-A3B on the first 8,192 tokens, judge Qwen3-14B), pre-registered:

| Group | n | off | on | difference (95%, users resampled) |
|---|---:|---:|---:|---|
| temporal, pooled | 113 | 27.0 | 43.8 | +16.8 (+5.3 to +25.8) |
| LoCoMo temporal | 53 | 32.1 | 69.8 | +37.7 |
| LongMemEval-S temporal | 34 | 35.3 | 32.4 | −2.9 |
| BEAM 100K temporal | 26 | 6.0 | 5.9 | −0.1 |
| controls | 37 | 53.4 | 53.4 | 0.0 |

The gain is a LoCoMo effect, the resolver's conventions were set with LoCoMo gold in view, and gpt-4o-mini already
scored 46% on LoCoMo temporal questions, so the real gain should be smaller. See [docs/DT1.md](docs/DT1.md).

**Date grammar (DG1, 9 November): the grammar works; computed answers don't yet.** An executable grammar turns time
phrases into intervals of midnight datetimes ("yesterday" = anchor − P1D) and agrees with a blind annotator on 94.7% of
parsed expressions (coverage 91.3%, against 58.7% for DT1's resolver). Computing duration answers from those intervals
was right on 47.8% of 182 duration questions even given the gold evidence (bar 60%), and on 3 of the 13 date-sum
failures from real search results (bar 6): matching the question's two events to messages, not the arithmetic, is
what fails. TypeQL findings: datetime ± duration works (month ends clamp), date ± duration is rejected,
datetime − datetime returns a calendar duration rather than days, and comparing durations of mixed units returns no
rows, so day counts need a stored ordinal. AML gives no question date: the latest-message stand-in matched
LongMemEval's question date for only 15% of relative questions. See [docs/DG1.md](docs/DG1.md).

**Dates as matching constraints (DG2, 10 November): no.** Restricting event candidates to dated sentences, matching
the question's two event phrases by embedding, dropping pairs that break the implied order or period, and gating on a
margin made things worse: 33.5% of 182 duration questions right given gold evidence (DG1 47.8%), 4 of the 13 date-sum
failures from real search results, and the gate never reached 90% precision. Even a perfect chooser among these
candidate pairs would cap near 52%; pairs of two dated sentences were right 87% of the time but cover only a fifth of
the questions. Computed date answers need model-based event extraction. See [docs/DG2.md](docs/DG2.md).

**Dates outside LoCoMo (DT3, 10 November): no harm found.** Resolved dates alone, on 45 questions outside LoCoMo's
temporal ones: +2.6 (0.0 to +7.7); no question scored lower and only 2 changed, so the evidence for "no harm" is thin
but nothing contradicts it; DR1's LongMemEval dip did not recur. The grammar fallback was not distinguishable from DT1
alone. See [docs/DT3.md](docs/DT3.md).

**Resolved dates on by default (10 November).** After DT3 found no harm outside LoCoMo's date questions and the
LoCoMo gain held in DT1, DR1 and UB1, the service now writes resolved dates after relative time phrases by default
(`TAM_DATES`; `0` restores the previous Search). DR2 later measured +4.9 overall (+0.9 to +9.7) in a natural mix of
questions.

**Date-anchored event extraction (EV1, 10–11 November): unresolved.** Extraction quality is good (86.7% of events
good with a strong model, 83.3% with the local one), but only 17 target questions finished: −3.4 (−30.2 to +22.5).
See [docs/EV1.md](docs/EV1.md).

**Event timelines (EV2, 11 November): no effect.** On 65 temporal and ordering questions: strong-model events −1.5
(−10.5 to +7.8), local-model events −5.3 (−12.9 to +2.3). See [docs/EV2.md](docs/EV2.md).

### Forgetting

**Deletion (D1, 2 November): forget, withhold and undo, enforced in TypeDB.** A deterministic detector
catches every forget request in our test sets and fires on none of 234,466 ordinary messages; each request becomes
one retraction in the Add's transaction, and every Search path checks visibility inside its TypeDB query. On
PersonaMem-v2's 1,048 real forget requests, leakage fell from 99.9% to 0.8%
([summary](results/next/d1_forget_personamem_summary.json)). On 197 synthetic probes it missed two pre-set bars:
leakage 5.5% at 8k (bar 0) and named-topic coverage 87.9% (bar 90%), mostly vague requests whose topic is hard to
resolve. See [docs/D1.md](docs/D1.md).

**Forgetting at answer level (D2, 7 November): no sign of a gain, and a cost elsewhere.** Local answer runs at
32,768 tokens (reader Qwen3-30B-A3B for gpt-4o-mini, judge Qwen3-14B for AML's), forget off against on, with
AML's own judge prompts, 15–17 items per stratum (directional only):

| Bar | Result | |
|---|---|---|
| forget probes: forgotten content revealed ≤ 2% | 52.9% (9 of 17), though the target was in no prompt | not met |
| control questions no more than 2 points worse | +5.9 | met |
| PersonaMem ask_to_forget "does not personalise" ≥ +15 | −5.9; judge unreliable on this task (kappa −0.17) | no verdict |
| PersonaMem questions without a forget request ≥ −2 | −11.8 (76.5% to 64.7%) | not met |

Reveals came from restated facts in other retained messages, timestamps and world knowledge, not from the hidden
messages. Hiding the persona's other retractions removed 25% of the evidence for questions with no forget request,
and 5 of 17 lost all of it. Retraction has to follow the content (restatements, derived memories, persona text),
and stop hiding whole messages. See [docs/D2.md](docs/D2.md) and [the report](results/next/d2_report.md).

**Forgetting v2 (FV2, 7 November): better detection and far less over-suppression, but no answer-level gain.** A code
candidate filter plus a model confirmation (in production a field of the existing extraction call) raised forget
detection on Bemula's `lite` split from 17.7% to 90.3% (indirect 0 to 13 of 13, polite 2 to 13 of 13), with 0.37
false positives per 10,000 ordinary turns. Retraction now targets statements: spans are TypeDB relations
(`message_span`, `span_hide`, `span_support`), closure is a recursive schema function, and a message is cut in part
rather than hidden. On 12 untouched PersonaMem personas, evidence for questions with no forget request stays in the
prompt 94.9% of the time (D1: 75.0%; a leaner setting 98.1%). But answers still revealed forgotten content in 9 of 17
probes, as under D1, and a little leakage returns on explicit-forget probes. 6 of 15 pre-registered bars met. See
[docs/FV2.md](docs/FV2.md) and [the report](results/next/fv2_report.md).

### Ranking and what goes in the folder

**Ranking (R1, 7 November): no arm passes; candidate recall is the limit.** Against `fitw0` plus the user-turn prior,
at 32k on BEAM 1M (the pre-registered primary): a session prior +0.98, topic segments as the expansion unit +1.16,
a centroid cluster tree −0.13, and a CPU cross-encoder (bge-reranker-base) −0.06, all below the +2.0 bar. The
reranker also failed the latency gate (Search p99 122 s with 16 in flight, against 2 s). On BEAM 1M the vector
top-100 holds only 70.9% of the evidence and the top-200 77.9%, so reordering cannot recover what is not retrieved.
Topic segments gave the only consistent small gain (+1.95 at 32k on BEAM 100K, LoCoMo +1.60). See
[docs/R1.md](docs/R1.md) and [the results](results/next/r1_results.md).

**Candidate recall (R2, 7 November): use the whole budget.** A bigger candidate pool did nothing (it changes the
returned list for 3 or 4 of 609 BEAM 1M questions), and a BM25 channel added +0.63 (not significant). What wins is the
**tail pack**: today's assembly leaves a median 5.5k of the 32k tokens unused on BEAM 1M, and filling it with the
next-ranked candidates raises evidence recall at 32k by **+3.31 (+2.53 to +4.16)** on BEAM 1M, with no dataset down
at 32k or 8k. At pool 200 it gives +3.10 with Search p99 at 1.22 times today's. It reads about 20% more tokens, so it
ships behind a default-off flag until a reader check confirms it helps answers. See [docs/R2.md](docs/R2.md).

**User turns first, shipped (S0, 7 November).** The service now applies the measured "user turns first" prior by
default (`TAM_USERTURN`; `0` restores the old Search byte for byte). Of 1,674 served Searches, 1,625 match the offline
arm exactly, 10 differ only in tie order, 39 differ by design (split long turns) and none differ otherwise. Recall
+5.3 at 8k (BEAM 100K 76.2 to 84.4) and +1.0 at 32k, for about 50 ms more at the median. See [docs/S0.md](docs/S0.md).

**Context order (CO1, 7 November): no change.** Putting the returned messages in time order, or grouping them under
session headers, did not move answers on a 66-question paired sample (chrono +2.3, −3.0 to +7.1; session headers −2.7,
−7.9 to +1.2; local reader at 8k). Reordering changed the answer text on 43 of 66 prompts but the judged score on only
10. The sample can only see effects of about 7 points, so small effects remain possible; the service keeps rank order.
See [docs/CO1.md](docs/CO1.md) and [the report](results/next/co1_report.md).

**Entity lookup for long-story questions (EL1, 9 November): no effect.** Matching the question's words against the
user's extracted subjects and putting one dated line per linked message first did not add evidence to the reader's
budget on BEAM ordering, summary and multi-session questions (+0.36 at 8k, 0.00 at 32k, 964 questions; bar +3). The
lexical match found no subject for most questions (538 of 609 on BEAM 1M), and where it fired its messages were
already in today's list. A control filling the same slice with compact next-ranked lines gained +5.8 at 8k on these
questions but cost other questions, so compact rendering is not ruled out. Retrieval only. See [docs/EL1.md](docs/EL1.md).

**Upper-bound ladder (UB1, 10 November): noise in the folder is the biggest loss on BEAM.** The same local reader
answered the dress rehearsal's 136 questions from progressively better folders. Today's folder 45.3; only the gold
evidence messages 62.5 (+17.2, +9.7 to +24.6), almost all on BEAM (+34.1 on 100K, +25.6 on 1M), although today's
folder already holds most of that evidence; cutting evidence to two sentences per message 57.1 (−5.4); a sorted
timeline with day numbers and resolved dates 60.9 (+3.8 overall, +14.0 on LoCoMo); adding a table of day gaps 60.4
(no gain, so the rule-safe timeline is enough); the gold answer as a note 86.1 (the reader and judge lose about 14
points even then). Extracting dated events from today's top 20 with a strong model gave +7.0 (−6.6 to +21.7), short
of its +8 bar, and below the oracle timeline. Local stand-ins, 136 questions. See [docs/UB1.md](docs/UB1.md).

**Pruning (PR1, 10 November): no effect.** Cutting today's list to its top 10 items changed nothing (BEAM +1.0,
−5.8 to +8.3). Letting the model pick relevant items from the top 30 kept only 42% of the evidence and lost 9.6 on
BEAM; its +35.7 on 14 abstention questions came from withholding evidence. See [docs/PR1.md](docs/PR1.md).

**Question decomposition (QD1, 10 November): harm.** Splitting the question into sub-searches helped the targeted
groups (+11.6, −0.8 to +27.1) but cost the controls 18.8 (−34.0 to −4.4). See [docs/QD1.md](docs/QD1.md).

**"Nothing mentions this" note (VF1, 10 November): stopped before any reader call.** The coverage check's precision
was 0.73 against the pre-registered 0.8. See [docs/VF1.md](docs/VF1.md).

**Redundancy removal (RR1, 10–11 November): small.** Near-duplicates are under 5% of the folder's tokens; BEAM +2.4
(+0.1 to +5.5). See [docs/RR1.md](docs/RR1.md).

### The service and dress rehearsals

**Tail pack and resolved dates in the service (SH1, 7 November).** Two measured changes went into the service behind
flags: `TAM_TAIL_PACK` (R2's top-up of the unused reader budget) and `TAM_DATES` (DT1's resolved dates after relative
time expressions, counted in the assembler's budget). Of 1,674 served Searches per configuration, 1,613 (pack), 1,625
(dates) and 1,613 (both) match the offline arm exactly, 14, 10 and 14 differ only in tie order, 47, 39 and 47 differ by
design (split long turns) and none differ otherwise; with the flags off all 1,674 replies are byte-identical to the
previous service. Evidence recall at 32k +1.56 (BEAM 1M +3.41, BEAM 100K +2.05), at 8k +0.73; the dates change no
retrieval and cost 2 to 35 ms. See [docs/SH1.md](docs/SH1.md).

**First dress rehearsal (DR1, 8 November): runs clean; neither flag turns on yet.** The full four corpora went in over
HTTP (565 users, 333,587 messages, 49,575 Adds) in 19 minutes with no failures or retries, all 25 contract checks pass,
Search p99 over HTTP is 420 ms at 30k on BEAM 1M, and a restart returns identical replies. On 136 paired questions
(local reader and judge, 7.8 h of model time), resolved dates raised LoCoMo temporal answers by +29.6 (+7.1 to +51.9)
but the overall temporal group only to +15.2 (0.0 to +29.4); the tail pack showed no answer gain (BEAM 1M −1.4, −8.0 to
+5.0), and both flags together dipped on LongMemEval-S (−12.9) and abstention (−14.3). By the pre-registered rule both
flags stayed off at the time. Against InvMem's code under the same models we are −3.2 (−8.3 to +2.1), unresolved; the
sample resolves about 11 points overall. See [docs/DR1.md](docs/DR1.md).

**Second dress rehearsal (DR2, 11–13 November): dates hold up; version groups add nothing.** Version groups went
into the service behind `TAM_VERSION_GROUPS` (off, on, gated; default off), with served-versus-offline parity and a
test that forgotten messages never appear in a block. Then 162 questions in the datasets' own category mix (about 40
per dataset) ran through four arms of the live service, local stand-in reader and judge at a 12,000-token reader budget
(LoCoMo 24,000), pre-registered, 7.75 h, Fable-reviewed.
* **Combined system against the old one: +3.2, not resolved** (−1.2 to +8.2). Resolved dates carry it (+4.9, +0.9 to
  +9.7; LoCoMo temporal questions); version groups add nothing in a natural mix (−1.7, −3.9 to +0.2) and stay off.
* **Against InvMem's code: +8.3** (+1.4 to +15.3) at this budget; same sign on three datasets, 0.0 on LongMemEval-S.
  DR1 at 24,000 to 30,000 tokens had −3.2 (−8.3 to +2.1), so the standing against InvMem depends on reader budget and
  is not settled.
* **Service:** 25 of 25 contract checks, clean ingest replay and restart; warm Search latency unchanged, cold first
  Search about 3.6 times slower with version groups on.

See [docs/DR2.md](docs/DR2.md).

## Stages 4 to 6: not started

Stage 4 asks whether the results hold with AML's real models; P1 and P2 are partial checks with gpt-4o-mini, and no
run has yet used AML's required text-embedding-v4. Before an entry the service also needs a public HTTPS endpoint and
a full 12-hour soak, and the next AML cycle has not been announced.

## Layout

```
schema/                TypeDB schema: memory.tql (backbone, typed memories, governance relations), retraction
                       and statement-level forgetting, update links, subject registry
server/                pinned TypeDB vector-search snapshot: fetch, supervise (see server/README.md)
tam/                   python package
  config.py            settings from the environment
  models.py            OpenAI-compatible embedding and chat clients, with an on-disk embedding cache
  typedb.py            TypeDB HTTP client (pooled keep-alive)
  datasets/            loaders that reproduce what AML sends to Add and Search, plus evidence labels
  service/             the memory service: AML Add/Search over TypeDB, ranking, assembly, resolved dates,
                       version groups, keyword sidecar
  forget/              forget-request detection and retraction scope
  replay/              AML-faithful load client: contract checks, soak with restarts, verification
  tier0.py, tier0v2.py evidence recall at AML's top_k and token budgets (single messages, then items)
  arms/                retrieval arms for Stage 2, including InvMem's own code run in-process
  tier1/               AML's answer and judge stages with local stand-in models
  typed/               Stage 3 typed layer: extractor, resolver, current-state lines and timelines
  onto/, lex/, norm/,  Stage 3 experiments, one package per experiment (named as in docs/)
  graph/, tags/, ...
scripts/               prepare datasets, run the service, soak, compare arms, Tier 1, collect results
scripts/ops/           operational scripts: soak launchers, restart cycle, power guard
results/               metrics-only outputs collected from local runs (see results/README.md)
docs/                  one file per experiment, plus data format, datasets, service, replay, TypeDB findings
tests/                 pytest; markers `server` and `ollama` need the live services
```

## Quick start

```
uv sync
python -m server.fetch && python -m server.ctl start      # pinned TypeDB vector build
python scripts/prepare_datasets.py all                     # download (pinned) and prepare datasets
python -m tam.tier0 locomo_refined                         # Tier 0 recall with the local embedder
python -m pytest
```

Models run on a local Ollama server; see [docs/LOCAL_MODELS.md](docs/LOCAL_MODELS.md).

Datasets, embeddings, runs and database files are never committed. They are reproducible from `scripts/`.
