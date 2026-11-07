# Event-time kill check (E1 v5_final_all, BEAM 100K, 20 users)

Question: what share of labelled evidence messages source at least one stored E1 memory with an event time? Metrics only; no dataset text.

## Rule
- (a) valid_from present: the memory has valid_from. `memstore.add` always writes it (text-derived date if the statement has a parseable start, else the message `said_at` with granularity `instant`), so (a) equals "the message sources at least one stored memory" and is vacuous as an event-time test.
- (b) genuine event time: `time_granularity != instant`, i.e. the extractor returned a resolved start from a time phrase in the text (store.json carries a `start` object only then). Check: 978 statements with parseable start and phrase and outcome `inserted` in process/extractions = 978 memories with `start` (5671 of 5671 statements aligned).
- (b strict): (b) and the stored valid_from day is not the UTC day of any evidence message of that memory (differs from (b) by 4 messages).
- Unit: distinct (user, base message id) among evidence of the questions in the group. A message sources a memory when its base id (`id.split('#')[0]`) is in the memory's evidence.

## Mapping check
- Question evidence ids are base ids; adds.jsonl and store evidence use `#p1`/`#p2` suffixes for split long messages. With the base-id rule 905 of 905 distinct labelled ids resolve to a message in adds.jsonl (100%); exact match alone gives 903 (2 split messages miss).
- conv-1: 44 of 44 labelled ids resolve; all 81 distinct store evidence ids resolve; 33 of 44 labelled messages source a stored memory. Store evidence over all users: 0 unresolved ids (20 carry `#pN`).

## Results (distinct messages; questions with evidence)
| Group | Messages | (a) sourced, valid_from present | (b) genuine event time | (b strict) | Questions | Questions with any (b) message |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All labelled evidence | 905 | 587 (64.9%) | 218 (24.1%) | 214 | 355 | 167 (47.0%) |
| Temporal (governance) | 298 | 247 (82.9%) | 130 (43.6%) | 127 | 80 | 62 (77.5%) |
| Non-temporal questions (messages may overlap the temporal set) | 705 | 428 (60.7%) | 140 (19.9%) | 139 | 275 | 105 (38.2%) |
| temporal_reasoning | 74 | 72 (97.3%) | 45 (60.8%) | 43 | 40 | 33 (82.5%) |
| event_ordering | 230 | 181 (78.7%) | 88 (38.3%) | 87 | 40 | 29 (72.5%) |
| knowledge_update | 87 | 83 (95.4%) | 32 (36.8%) | 32 | 40 | 22 (55.0%) |
| contradiction_resolution | 88 | 83 (94.3%) | 30 (34.1%) | 29 | 40 | 27 (67.5%) |
| information_extraction | 61 | 28 (45.9%) | 9 (14.8%) | 9 | 40 | 12 (30.0%) |
| multi_session_reasoning | 165 | 109 (66.1%) | 50 (30.3%) | 49 | 40 | 26 (65.0%) |
| instruction_following | 44 | 41 (93.2%) | 1 (2.3%) | 1 | 40 | 1 (2.5%) |
| preference_following | 46 | 43 (93.5%) | 4 (8.7%) | 4 | 39 | 5 (12.8%) |
| summarization | 276 | 80 (29.0%) | 29 (10.5%) | 29 | 36 | 12 (33.3%) |

Temporal questions: 80 of 80 have at least one sourced evidence message; 62 of 80 (77.5%) have at least one message sourcing a memory with a genuine event time.
Evidence incidences (question x message): all 1094, (b) 292; temporal 304, (b) 133.
Restricted to non-superseded memories: (b) 214/905 (23.6%) overall, 130/298 (43.6%) temporal.

## Granularity among memories with a genuine event time
- All 978 such memories (22.7% of 4306; the rest are `instant` fallback): day 882, month 60, year 31, week 5.
- Those sourcing any labelled evidence message: {'year': 11, 'day': 231, 'month': 16, 'week': 2}; sourcing a temporal evidence message: {'day': 149, 'month': 7, 'year': 6, 'week': 2}.

## Caveats
- Instant-fallback valid_from is inferred from code (store.json omits it), not read back from TypeDB.
- Merging absorbs statements: 91 explicit-time statements merged or refined into older memories (kept the older valid_from), and 123 were dropped before storing, so some messages state a time but source only instant memories.
- Overall (a) is capped by evidence messages E1 never cites (assistant, question or request messages): user-role messages are 676 of 905 overall, 298 of 298 temporal. Summarization and information_extraction carry most of the non-user evidence.
- (b) shows that a time exists on a sourcing memory, not that it is the time the question needs. event_ordering and temporal_reasoning share 6 messages (temporal group = 298).
