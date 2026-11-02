# N3 (overnight 2026-11-01/02): does graph traversal over memories in TypeDB recover evidence that vectors miss?

*Written 2026-11-02 UTC; every number below is from runs/graph/ (Tier 0 v2 unless marked Tier 1).*

**Question.** At a fixed reading budget, can traversal of a knowledge graph stored in TypeDB (extracted memories,
their subjects and tags, edges between memories, and evidence links back to the messages) put labelled evidence in
front of the reader that vector retrieval leaves out? The baseline to beat is A2 `fitw0` (Stage 2: exact cosine over
the user's messages, top 200, then the budget-aware window assembler; docs/STAGE2.md).

**Verdict, bluntly.** Graph traversal does recover evidence that vectors miss, but almost all of it is evidence a
one-line role prior (rank the user's own turns up) recovers too, so on these benchmarks it adds no measurable
retrieval value over vectors plus role-aware ranking.

* Out of sample on BEAM 100K at 8,192 tokens, memory-hop and neighbour-hop over the P2 graph raise evidence recall
  from 76.2 to 79.6 and 79.4 (+3.4 [+1.7, +5.2], user-cluster [+1.6, +5.4]; +3.2 [+1.0, +5.4]), mostly event
  ordering (+12 to +16) and multi-session reasoning (+8 to +9). The conservative `nbrhop+safe` (shared-rare-tag edges, at most 5 new messages)
  keeps +3.4 [+2.0, +4.9] with no ability losing. The local extraction (B1) replicates it (+2.8 to +3.3). At 32,768
  only a memory-hop + neighbour-hop fusion gains (+1.5 [+0.6, +2.5]); at 117,760 nothing does (98.3% is the ceiling).
  The graph beats a token-matched session-window control at 8k by about 2 points.
* **A control with no graph does more.** Memories cite only user turns, and promoting the user's own turns from the
  same vector list (`userturn`) gives +8.2 [+5.8, +10.7] at 8k and +1.9 [+0.9, +2.9] at 32k on BEAM 100K, +8.8 on
  BEAM 1M. Of the 36 evidence messages `nbrhop+safe` recovers, the control recovers 35. Adding the graph on top of
  the control changes recall by +0.1 [−0.2, +0.4] (memory-hop) and +0.2 [−0.5, +1.0] (neighbour-hop) at 8k. BEAM's
  user turns are short (median 53 tokens against 817 for assistant replies), so at 8k the lever is which role fills
  the budget, not which memories are related.
* TypeDB carries the traversals: one pipeline each, parity with the Python reference on 150 questions (identical up
  to the known float tie and float near-ties), 10-20 ms for memory-hop, 30-40 ms for the subject timeline, 60-230 ms
  for one-hop neighbour traversals (shared-rare-tag edges 124 -> 79 ms once stored as relations instead of joined
  through the shared tag instance) and 0.3-0.7 s for two hops, next to a 20 ms vector stage.
* LongMemEval-S is at the ceiling for every arm (98.9-99.2%): no harm, no signal. LoCoMo has no extraction (and no
  assistant role).

**Tier 1 (indicative, 100 BEAM questions at 8k, local reader and judge).** The qualifying graph arm (`nbrhop+safe`)
scores 41.7 against A2 fitw0's 38.1 (+3.5 [−2.1, +9.6]) and the no-graph user-turn control 39.9 (+1.7 [−5.2, +8.8]);
graph vs control +1.8 [−3.4, +7.3]. All within noise: as in Stage 2, this reader does not convert a few more points of
evidence in context into answers.

```
.venv/bin/python scripts/graph_diag.py --source p2                     # where A2's misses are, graph reachability
.venv/bin/python scripts/graph_ceiling.py --source p2                  # oracle ceiling (labels used: not a method)
for f in memhop nbrhop subject fuse window window2 userturn ut_memhop ut_nbrhop; do
  .venv/bin/python scripts/graph_eval.py grid --dataset beam_100k --source p2 --family $f; done   # rows/*.json
.venv/bin/python scripts/graph_eval.py report --dataset beam_100k --source p2 --abstention       # cross-fitted tables
.venv/bin/python scripts/graph_compare.py --tag beam_100k_p2 --pairs ut_memhop:userturn,memhop:base   # family vs family
.venv/bin/python scripts/graph_tables.py --tag beam_100k_p2 --abilities                          # the tables below
.venv/bin/python scripts/graph_examples.py --family memhop --budget 8192                         # recovered evidence
# the same with --source b1 (local extraction), --dataset longmemeval_s, and --source none (controls only) for
# beam_1m, locomo_refined and longmemeval_s
export TAM_VAR_DIR=$PWD/var/graph TAM_TYPEDB_HTTP=http://127.0.0.1:39529 TAM_TYPEDB_GRPC=127.0.0.1:32529
.venv/bin/python -m server.ctl start
.venv/bin/python scripts/graph_typedb.py load --dataset beam_100k --source p2         # database graph_beam_100k_p2
.venv/bin/python scripts/graph_typedb.py parity --dataset beam_100k --source p2 \
    --configs runs/graph/typedb/parity_configs.json --limit 150                        # TypeQL vs Python, latency
.venv/bin/python -m server.ctl stop
.venv/bin/python scripts/graph_items.py --family nbrhop+safe --budgets 8192            # Tier 1 items, cross-fitted
.venv/bin/python -m pytest tests/test_graph.py -q
```

| Piece | What it does |
| --- | --- |
| `tam/graph/store.py` | One user's graph from a Stage 3 store dump: memories, sourcing, canonical subjects with aliases, tags (pseudo / real), per-user IDF, H = 0.5 E + 0.5 T neighbour scores, co-occurrence |
| `tam/graph/expand.py` | The strategies (Python reference), the RRF merge with a displacement cap, assembly with A2's own `fit` assembler |
| `tam/graph/graph.tql`, `tam/graph/db.py` | The TypeDB schema, loader, traversal functions and pipelines; `TypeDBExpander` turns the rows into the same expansion lists |
| `tam/graph/runner.py` | Dataset restricted to users with a store, the A2 index and baseline arm, cached vectors (guarded) |
| `scripts/graph_diag.py`, `graph_ceiling.py` | Where the misses are and what the graph could reach; the oracle ceiling |
| `scripts/graph_eval.py`, `graph_compare.py`, `graph_tables.py` | Grid, two-fold cross-fitting, paired tables (question and user-cluster bootstrap) |
| `scripts/graph_typedb.py`, `graph_items.py`, `graph_examples.py` | TypeDB load, parity, latency; Tier 1 item files; examples |
| `runs/graph/` | `diag_*.json`, `ceiling_*.json`, `eval/` (`rows/` per-question grid rows, `crossfit_<ds>_<src>.md/.json`, `oos_*.json`, `pairs_*.json`, logs), `typedb/` (load counts, parity, latency), `items/` (Tier 1 inputs), `tier1/`, `examples_*.md` |

## Method

**Data.** Extractions exist only for some users, so every number here is on those users' questions, with the
users' full message histories as the vector index (as Stage 2). No new extraction, no chat-model call before Tier 1.

| Set | Users | Questions with evidence | Extraction |
| --- | ---: | ---: | --- |
| BEAM 100K | all 20 | 355 (+40 abstention without evidence, watched separately) | `p2`: gpt-4o-mini, prompt v4 with real tags (2,959 live memories); `b1`: local Qwen3-30B, prompt v3 (4,106) |
| LongMemEval-S | 128 (78 knowledge-update + 50 no-harm users of P2) | 118 | `p2` (20,857 memories) |

**The graph** (`tam/graph/store.py`, loaded into TypeDB by `tam/graph/db.py`): per user, messages (verbatim, with
session, position, time and the cached message vector); memories (text, kind, key, dates said, current flag, the
cached text vector); `sourcing` from a memory to every message it cites (P2: 1.2 messages per memory). Memories cite only user turns, by design (the extractor's code drops assistant-only evidence and re-attaches a
statement to the user message; `tam/typed/extract.py`): of BEAM 100K's 905 distinct evidence messages (676 user, 229 assistant), P2 memories cite 603 user ones and no assistant one (B1: 616), so a third of the evidence, including every assistant reply that is evidence, has no memory pointing at it. `subject` entities (the
extractor's subject names, lower-cased, articles dropped, last word singular, the user's own name removed; every
surface form kept as an alias; 1,091 on BEAM P2) linked by `about`; tags as shared attribute instances with per-user
IDF (`tag_use`); precomputed `neighbour` edges = each memory's top 3 by H = 0.5 E (IDF-weighted tag Dice, T1's
pseudo-tags: key words + text nouns, which beat the model's own tags in P2) + 0.5 T (text cosine) at H >= 0.55
(the P2 v4t floor); `co_subject` and `tag_pair` co-occurrence counts. O1 concept edges were not added (O1 covered
one pilot conversation and its grounding did not fit project attributes; see docs/STAGE3_ONTOLOGY.md).

**Strategies** (`tam/graph/expand.py`). Each produces an *expansion list* of messages, merged into A2's vector
ranking; then A2's own `fit` assembler (windows when the whole list fits, else single messages; dates; 100 items)
builds the items, so every strategy is budget-aware exactly as the baseline is:

| Family | Expansion list |
| --- | --- |
| (a) `A2fitw0` | none: the baseline |
| (b) `memhop` | question -> top k memories by cosine (memory text vectors, k 5-40) -> their evidence messages in memory order (optionally + the next message of the session, the reply) |
| (c) `nbrhop` | seed memories (those citing the top n vector messages, n 10/20, or the top k memories) -> 1 or 2 hops along H-neighbour edges (h), shared rare subjects (s: subject on 2-8 memories), shared rare tags (t: per-user IDF >= 3), or all three -> the reached memories' evidence, by hop then path score |
| (d) `subject` | subjects of the seed memories, voted by seed rank -> the top 1-2 subjects -> all their memories' evidence, ranked by the memory's cosine; `subject_block` emits it instead as ONE chronological item in front of the list (10-50% of the budget) |
| (e) `fuse` | memhop and nbrhop lists together with the vector list (three-list RRF) |
| control `window` | no graph: the session neighbours (next, or +-1) of the top n vector messages, merged the same way (also a token-matched grid with `cap_frac` 5-25% of the budget). If the graph only matches this, the extraction adds nothing that windows do not |
| control `userturn` | no graph: the same vector list restricted to the user's own turns (what memories cite), merged the same way (added after the first report) |
| `ut_memhop`, `ut_nbrhop` | the user-turn list and a graph list together (three-list RRF, weights w and w2): does the graph add anything once the role prior is in? |

**Merge with a cap on new messages.** Weighted reciprocal-rank fusion of [vector list, expansion list] (k = 60,
weight w of the expansion 0.5 / 1 / 2, vector list first on ties). Then at most `cap` (3, 5, 10, 20, 100) messages
that are not in the baseline's own budget prefix may stay where RRF put them; the others move behind the baseline
prefix, and the baseline's first item that did not fit stays right after it (so the merged list cannot use the
baseline's leftover budget for free extra messages; with cap 0 the prefix is the baseline's, tested in
`tests/test_graph.py`). At 8k, where every list is single messages, at most `cap` new messages enter the reader's
prefix (verified on all 355 questions). The cap bounds entries, not tokens: a long new message pushes out several
short baseline ones, or a short one pushes out a long one (at 8k, memhop at cap 20 brought in 14.6 new messages
on average and displaced 4.8 baseline-prefix messages, at most 25; `nbrhop+safe` at cap 5 brought in 5.0 and
displaced 2.0, at most 24; the window control at cap 3 brought in 1.9 and displaced 5.8, at most 47, because its new
messages are long assistant replies). At 32k the merged list may take another
window rung than the baseline, so the cap is loose (cap-3 configurations exceed it in 40-108 of 355 questions), and
at 117,760 the whole baseline list fits, there is no blocking item, and the cap does not bind: the 32k and 117,760
rows measure RRF re-ranking plus filling the leftover budget, and the only way to lose there is AML's 100-item cap.
An optional `cap_frac` bounds the new messages' tokens (used by the subject block and the token-matched window
control).

**Selection and statistics.** Every configuration of the grid (1,131 on BEAM P2, families above) is scored with Tier 0 v2 (`tam/tier0v2`:
evidence recall inside the reader's prefix at 8,192 / 32,768 / 117,760 o200k tokens). Parameters are chosen
**per budget and per family on the odd users and reported on the even users, and vice versa** (two-fold
cross-fitting), so every reported number for a strategy is out of sample: a question's row comes from the
configuration chosen on the other half of the users. `any` chooses across all graph families (not the window
control). Paired differences against A2 fitw0 on the same questions: mean of per-question differences in points,
95% percentile interval from 10,000 paired bootstrap resamples over questions (seed 0; `tam.tier0v2.paired_diff`),
exact McNemar on the all-evidence indicator. BEAM has 20 users and questions of one user correlate, so the headline
differences also get a **user-cluster bootstrap** (resample the 20 users; `scripts/graph_compare.py`), which widens
the intervals by up to half and leaves every conclusion below standing. In-sample numbers (the grid's best) are
reported separately and marked.

**What is post hoc.** The first five graph families and the window control were fixed before any result. The
user-turn control, the `ut_*` families and the `+safe` rule were added after the first cross-fitted report, and a
token-matched window grid after the code review; cross-fitting covers parameter choice within a family, not the choice
of which families to add. The direction of that bias is towards finding a graph effect on top of the prior (more
families were tried), so the null result for `ut_*` is if anything conservative; the user-turn effect replicates on
BEAM 1M, whose questions played no part in designing the control.

## Where the misses are, and what a perfect traversal could reach (`graph_diag.py`, `graph_ceiling.py`)

A2 fitw0 leaves 446 of the 1,094 (question, evidence) pairs outside the 8k prefix and 232 outside 32k. Half of the
8k misses (225) are messages some P2 memory cites; the rest are assistant replies (summarization evidence, mostly)
and user turns no memory cites. For a missed evidence message that a memory cites, that memory's rank among the
user's memories by cosine to the question has median 43 (27 of 225 in the top 10): a question rarely names the
memory that points at its missing evidence. One hop along the H edges from the memories of the top 10 messages
reaches 58 of the 446; the top subject reaches 25.

**Oracle ceiling** (the question's own labelled evidence used as the expansion list, merged exactly like the
strategies, RRF weight 2): if the traversal found exactly the evidence that memories cite, 8k recall would go from
76.2 to **88.6** with at most 3 new messages entering the prefix (89.7 with 10); with all evidence (cited or not), 94.6 / 99.3.
So coverage is not the bottleneck at 8k: what limits a graph strategy is finding the right memories, and paying
for them in displaced baseline messages.

## Results: BEAM 100K, P2 extraction (out of sample)

Recall within the reader's budget (%), and the paired difference against A2 fitw0 in points [95% CI]. Each row is
cross-fitted: a user's questions are scored under the configuration chosen on the other half of the users, per
budget. `+safe` = chosen only among configurations whose every ability loses at most 2 points on the selection half.
`window` and `userturn` are **controls without the graph**; `ut_*` = the user-turn list plus a graph list.

| strategy (out of sample) | 8,192 tokens | 32,768 tokens | 117,760 tokens | all-evidence 8k, McNemar +/- |
|---|---:|---:|---:|---:|
| A2 fitw0 (baseline) | 76.2 | 89.6 | 98.3 | |
| `memhop` | 79.6, +3.4 [+1.7, +5.2] | 89.8, +0.2 [-0.3, +0.6] | 98.4, +0.1 [-0.5, +0.9] | +3.9 [+1.1, +7.0], 21/7 (p 0.013) |
| `nbrhop` | 79.4, +3.2 [+1.0, +5.4] | 89.7, +0.1 [-1.5, +1.5] | 98.1, -0.2 [-0.6, +0.2] | +3.7 [+0.3, +7.0], 25/12 (p 0.047) |
| `subject` | 77.2, +1.0 [+0.1, +2.0] | 89.7, +0.1 [-0.1, +0.4] | 98.3, +0.0 [+0.0, +0.1] | +0.6 [-0.9, +2.3], 5/3 (p 0.73) |
| `subject_block` | 77.7, +1.5 [+0.7, +2.4] | 89.9, +0.3 [+0.0, +0.6] | 98.3, +0.0 [+0.0, +0.0] | +1.4 [+0.3, +2.8], 5/0 (p 0.062) |
| `fuse` | 78.4, +2.2 [-0.2, +4.4] | 91.1, +1.5 [+0.6, +2.5] | 97.8, -0.5 [-1.0, +0.1] | +2.0 [-1.7, +5.4], 24/17 (p 0.35) |
| `any` | 77.9, +1.7 [-0.5, +3.8] | 89.7, +0.1 [-1.5, +1.5] | 98.0, -0.2 [-0.6, +0.1] | +1.4 [-2.0, +4.8], 21/16 (p 0.51) |
| `nbrhop+safe` | 79.6, +3.4 [+2.0, +4.9] | 89.7, +0.1 [-1.5, +1.5] | 98.0, -0.2 [-0.7, +0.2] | +4.2 [+2.3, +6.5], 16/1 (p 0.00027) |
| `memhop+safe` | 77.6, +1.4 [+0.3, +2.5] | 89.8, +0.2 [-0.3, +0.6] | 98.4, +0.1 [-0.5, +0.9] | +2.5 [+0.9, +4.5], 10/1 (p 0.012) |
| `window` | 77.5, +1.3 [+0.2, +2.4] | 90.1, +0.5 [-0.4, +1.3] | 98.4, +0.1 [-0.4, +0.8] | +1.7 [+0.3, +3.4], 7/1 (p 0.07) |
| `userturn` | 84.4, +8.2 [+5.8, +10.7] | 91.5, +1.9 [+0.9, +2.9] | 98.3, +0.0 [-0.3, +0.3] | +9.6 [+5.9, +13.5], 42/8 (p 1.2e-06) |
| `userturn+safe` | 80.4, +4.2 [+2.4, +6.0] | 90.9, +1.3 [+0.3, +2.3] | 98.3, +0.0 [-0.3, +0.3] | +5.1 [+2.3, +7.9], 22/4 (p 0.00053) |
| `ut_memhop` | 84.5, +8.3 [+5.9, +10.8] | 91.7, +2.1 [+1.2, +3.2] | 97.7, -0.5 [-1.1, -0.0] | +9.6 [+5.9, +13.5], 42/8 (p 1.2e-06) |
| `ut_nbrhop` | 84.6, +8.4 [+6.0, +11.1] | 90.8, +1.2 [-0.0, +2.3] | 97.5, -0.7 [-1.6, +0.2] | +9.0 [+5.4, +13.0], 41/9 (p 5.6e-06) |

**By ability at 8,192** (difference vs A2 fitw0 [95% CI]; ~40 questions each, so wide):

| | A2 fitw0 | `memhop` | `nbrhop` | `nbrhop+safe` | `subject_block` | `fuse` | `window` | `userturn` | `ut_nbrhop` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| contradiction_resolution | 93.3 | +2.0 [-2.8, +7.3] | -1.3 [-8.8, +5.0] | +2.5 [+0.0, +6.3] | +2.5 [+0.0, +6.3] | -1.6 [-8.3, +5.1] | +0.0 [+0.0, +0.0] | +3.8 [+0.0, +8.8] | +5.0 [+1.3, +10.0] |
| event_ordering | 49.1 | +11.8 [+7.8, +15.9] | +15.5 [+7.8, +23.5] | +4.0 [+0.9, +7.3] | +5.9 [+1.6, +10.8] | +16.3 [+8.4, +24.1] | +2.4 [-0.1, +4.8] | +27.9 [+21.3, +34.9] | +31.1 [+23.1, +39.7] |
| information_extraction | 79.2 | -5.0 [-10.4, -0.8] | -5.0 [-10.4, -0.8] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -6.3 [-11.7, -1.7] | +0.4 [+0.0, +1.3] | -4.6 [-12.5, +3.3] | -6.7 [-15.4, +1.7] |
| instruction_following | 86.7 | +4.0 [-0.6, +10.6] | +4.0 [-5.0, +13.1] | +6.3 [+0.0, +13.8] | +0.0 [+0.0, +0.0] | -4.8 [-15.6, +5.6] | -0.6 [-6.9, +4.4] | +12.1 [+3.8, +21.7] | +10.8 [+2.9, +20.4] |
| knowledge_update | 91.9 | +3.1 [+0.4, +6.7] | +4.2 [+0.8, +8.3] | +3.3 [+0.0, +7.5] | +0.0 [+0.0, +0.0] | +5.2 [+1.5, +9.6] | +2.3 [+0.0, +5.4] | +6.0 [+1.7, +11.3] | +6.0 [+1.7, +11.3] |
| multi_session_reasoning | 70.2 | +9.3 [+2.8, +16.1] | +7.8 [+1.9, +14.3] | +6.3 [+2.0, +11.1] | +1.1 [+0.0, +2.9] | +7.5 [+2.4, +12.9] | +2.2 [-1.0, +5.9] | +11.5 [+4.3, +19.5] | +12.5 [+5.0, +20.7] |
| preference_following | 88.9 | +5.1 [+0.0, +12.8] | +5.1 [+0.0, +12.8] | +5.1 [+0.0, +12.8] | +2.6 [+0.0, +7.7] | +2.6 [-5.1, +12.8] | +2.6 [+0.0, +7.7] | +11.1 [+2.6, +21.4] | +11.1 [+2.6, +21.4] |
| summarization | 24.3 | +0.3 [-2.7, +3.4] | -0.9 [-5.2, +3.4] | +1.3 [-0.1, +3.2] | +1.0 [+0.2, +2.0] | +0.3 [-3.6, +4.3] | +1.5 [+0.4, +3.1] | +3.1 [-1.6, +7.9] | +3.0 [-2.3, +8.3] |
| temporal_reasoning | 97.5 | +0.0 [-3.8, +3.8] | -1.3 [-5.0, +2.5] | +1.3 [+0.0, +3.8] | +0.0 [+0.0, +0.0] | +0.0 [-3.8, +3.8] | +1.3 [+0.0, +3.8] | +2.5 [+0.0, +6.3] | +2.5 [+0.0, +6.3] |
| contradiction (gov) | 93.3 | +2.0 [-2.8, +7.3] | -1.3 [-8.8, +5.0] | +2.5 [+0.0, +6.3] | +2.5 [+0.0, +6.3] | -1.6 [-8.3, +5.1] | +0.0 [+0.0, +0.0] | +3.8 [+0.0, +8.8] | +5.0 [+1.3, +10.0] |
| knowledge_update (gov) | 91.9 | +3.1 [+0.4, +6.7] | +4.2 [+0.8, +8.3] | +3.3 [+0.0, +7.5] | +0.0 [+0.0, +0.0] | +5.2 [+1.5, +9.6] | +2.3 [+0.0, +5.4] | +6.0 [+1.7, +11.3] | +6.0 [+1.7, +11.3] |
| temporal (gov) | 73.3 | +5.9 [+3.0, +8.9] | +7.1 [+2.4, +12.0] | +2.6 [+0.8, +4.8] | +2.9 [+0.7, +5.6] | +8.1 [+3.6, +12.8] | +1.8 [+0.2, +3.6] | +15.2 [+10.7, +20.0] | +16.8 [+11.6, +22.4] |

**The control that matters.** `userturn` promotes the user's own turns from the same vector list (no extraction, no
graph): +8.2 [+5.8, +10.7] at 8k and +1.9 [+0.9, +2.9] at 32k, against +3.4 for the best graph family. Memories
cite only user turns, and BEAM's evidence is three quarters user turns, which are short next to the assistant's
code-laden replies, so at 8k every promoted user turn is cheap and often evidence. The graph strategies are
largely this effect seen through memories:

| paired, out of sample | 8,192 | 32,768 | 117,760 |
|---|---:|---:|---:|
| `memhop` vs `userturn` | −4.8 [−6.7, −2.9] | −1.7 [−2.8, −0.8] | +0.1 [−0.6, +0.9] |
| `nbrhop` vs `userturn` | −5.0 [−7.0, −3.1] | −1.8 [−3.3, −0.4] | −0.2 [−0.6, +0.3] |
| `nbrhop+safe` vs `userturn+safe` | −0.8 [−2.7, +1.1] | −1.2 [−2.8, +0.3] | −0.2 [−0.7, +0.2] |
| **`ut_memhop` vs `userturn`** (does the graph add to the prior?) | **+0.1 [−0.2, +0.4]** | **+0.2 [−0.1, +0.6]** | −0.5 [−1.1, −0.1] |
| **`ut_nbrhop` vs `userturn`** | **+0.2 [−0.5, +1.0]** | −0.7 [−1.8, +0.2] | −0.7 [−1.7, +0.2] |
| `ut_memhop+safe` vs `userturn+safe` | +0.6 [+0.2, +1.2] | +0.9 [+0.3, +1.5] | −0.5 [−1.1, −0.1] |
| `ut_nbrhop+safe` vs `userturn+safe` | +1.7 [+0.6, +2.9] | −0.1 [−1.0, +0.7] | −0.8 [−1.6, +0.1] |

With the user-cluster bootstrap (20 users resampled) at 8k / 32k: memhop vs A2 fitw0 +3.4 [+1.6, +5.4] / +0.2
[−0.3, +0.7]; nbrhop +3.2 [+0.1, +6.3] / +0.1 [−1.6, +1.9]; `nbrhop+safe` +3.4 [+1.9, +5.4] / +0.1 [−1.6, +1.9];
fuse +2.1 [−1.2, +5.2] / +1.5 [+0.5, +2.7]; `userturn` +8.2 [+5.5, +11.2] / +1.9 [+0.9, +3.0]; `ut_memhop` vs
`userturn` +0.1 [−0.2, +0.3] / +0.2 [−0.1, +0.6]; `ut_nbrhop` vs `userturn` +0.2 [−0.4, +0.8] / −0.7 [−1.9, +0.5];
memhop vs `userturn` −4.8 [−6.4, −3.1] / −1.7 [−3.0, −0.4] (`runs/graph/eval/pairs_beam_100k_p2.json`).

A plainer form of the same prior, with no RRF and no cap (all user turns of the top 200 in vector order, then the
assistant turns, then A2's assembler), gives 84.0 / 90.4 / 97.8: the control is not an artifact of the merge.
Once the user-turn prior is in, the graph adds nothing measurable when parameters are chosen for recall (+0.1 and
+0.2 at 8k), and at most 1-2 points under the conservative `+safe` rule, which itself leaves 2-4 points of the
unconstrained prior on the table. The session-window control, given the same chance to bound its tokens
(the token-matched grid added after review; without a token bound it lost 3.0 points, because a window spends the
budget on long assistant replies), gains +1.3 [+0.2, +2.4] at 8k, and the graph beats it there: memhop +2.1 [+0.2,
+4.1], `nbrhop+safe` +2.0 [+0.5, +3.7] (user-cluster [+0.2, +4.2] and [+0.3, +4.3]); at 32k they tie. So the
graph does carry information that session adjacency does not; it is the user-turn prior that it cannot beat.

## The graph in TypeDB: traversals as TypeQL, parity with Python, latency

Database `graph_beam_100k_p2` on this experiment's own instance (`var/graph`, ports 39529 / 32529), schema
`tam/graph/graph.tql`, loaded by `scripts/graph_typedb.py load` in 104 s: 20 user spaces, 5,800 messages (with
vectors and times), 2,959 memories (with vectors), 17,437 memory-tag ownerships, 3,121 dates, 3,506 `sourcing`
links, 1,091 subjects with 1,097 aliases, 2,044 `about` links, 5,710 `neighbour` edges, 4,071 per-user tag
statistics, 7,586 tag pairs, 684 subject pairs (plus 17,774 stored `tag_link` edges, below). The database stays in
`var/graph` (123 MB); the instance is stopped (`server.ctl start` with the three variables above brings it back).

```
user space ──ownership──▶ message (message_id, base_id, session_key, seq, spos, said_at, speaker, content, msg_embedding HNSW)
     │                       ▲ evidence
     │                    sourcing (cite_pos)
     │                       │ sourced
     ├──ownership──▶ memory (mem_id, mem_text, kind, fact_key, stated_on*, tag*, mem_embedding HNSW) ──neighbour(weight)──▶ memory
     │                       │ memory
     │                    about
     │                       ▼ topic
     ├──ownership──▶ subject (subject_key, name, subj_alias*, subj_df, subj_weight) ──co_subject(co_count)── subject
     └──tag_use (tag, tag_idf, tag_df, tag_weight)        tag_pair (tag x2, co_count)     (tags: shared attribute instances)
```

Schema functions (no vector parameter, per server/README.md): `h_edges($a)`, `subject_edges($a, $maxdf)`,
`tag_edges($a, $minidf)`, `hst_edges($a, $maxdf, $minidf)` (all three kinds as one three-branch disjunction of plain
patterns) and `evidence_of($m)`. Every traversal is one pipeline from the user and the question vector, bound per
user before the search (the planner caveat: joins bypass HNSW, so the user's own items bind the embedding and the
search is an exact cosine over them). Two of them in full:

```
# memhop: top k memories by cosine -> the messages they cite
given $u: string, $q: vector(1024, "float32");
match $sp isa memory_space, has user_key == $u;
      $o isa ownership, links (owner: $sp, owned: $a);
      $a isa memory, has mem_embedding $e;
      let $e, $sc in cosine_similarity_search(mem_embedding, $q, -1.0);
sort $sc desc; limit 40;
match $a has mem_id $aid, has mem_seq $as;
      let $x, $p in evidence_of($a);
      $x has message_id $xid;
select $aid, $as, $sc, $p, $xid;

# nbrhop, one hop from the memories citing the top 20 messages, along all three edge kinds
given $u: string, $q: vector(1024, "float32");
match $sp isa memory_space, has user_key == $u;
      $o isa ownership, links (owner: $sp, owned: $x);
      $x isa message, has msg_embedding $e;
      let $e, $sc in cosine_similarity_search(msg_embedding, $q, -1.0);
sort $sc desc; limit 20;
match $x has message_id $xid, has seq $xs;
      $so isa sourcing, links (sourced: $a, evidence: $x);
      $a has mem_id $aid, has mem_seq $as;
      let $b, $w in hst_edges($a, 8, 3.0);
      $b has mem_id $bid, has mem_seq $bs;
      try { let $y, $p in evidence_of($b); $y has message_id $yid; };
select $xid, $xs, $sc, $aid, $as, $bid, $bs, $w, $p, $yid;
```

The second hop is a second pipeline from the newly reached memories (one given row each). The subject timeline is
two pipelines (seed memories' subjects; then every memory `about` the chosen subjects with its exact cosine and its
evidence). The vote by seed rank and the ordering arithmetic run in Python on the returned rows; a variant done
entirely in TypeQL (votes = `reduce $votes = sum($sc) groupby $s`, the top subject, its evidence in history order) runs
in 26 ms median but weighs votes by cosine, not rank, so it is timed, not parity-checked.

**Parity** (`scripts/graph_typedb.py parity`, 150 seeded BEAM questions, the 22 distinct traversals among the
configurations the cross-fitting chose): the expansion list TypeDB's rows give equals the Python reference's for
every question, except (a) one question (`conv-20:event_ordering:0`) in every vector-seeded traversal: its top-200
vector list itself differs, the Stage 2 known float tie (two cosines within 2.4e-7), and (b) 24 of 150 questions for
memory-seeded two-hop traversal, where the list is the same set and every swapped pair has path scores within 1e-6
(TypeDB's float32 cosine against numpy's float64 times two edge weights; checked pair by pair). The final items after
the same merge and assembly at all three budgets are identical wherever the lists are. Not covered: the `win`
option (an evidence message's reply added to the list), which `TypeDBExpander` does not implement; the cross-fitting
chose it only at 117,760 for memhop (`memhop_k40_win1_w0.5_c3`, `memhop_k20_win1_w0.5_c3`), where no strategy gains.

| traversal (configuration) | expansion identical | same set, near-tie order | items identical | traversal median / p90 / p99 ms |
|---|---:|---:|---:|---:|
| `memhop_k40_w0.5_c20` | 150 / 150 | 0 | 150 | 17.4 / 20.3 / 24.3 |
| `memhop_k5_w1_c3` | 150 / 150 | 0 | 150 | 8.7 / 10.5 / 12.5 |
| `nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_w0.5_c100` | 149 / 150 | 1 | 149 | 469.5 / 802.6 / 1047.2 |
| `nbrhop_msg20_h1t_ti3_w0.5_c100` | 149 / 150 | 1 | 149 | 124.8 / 197.3 / 259.4 |
| `nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_w2_c100` | 149 / 150 | 1 | 149 | 167.1 / 248.6 / 421.1 |
| `nbrhop_mem10_h2hst_n3f0.55_sd8_ti3_w0.5_c100` | 126 / 150 | 24 | 134 | 276.8 / 513.6 / 748.8 |
| `subject_msg20_ns1_w1_c5` | 150 / 150 | 0 | 150 | 36.0 / 42.5 / 49.7 |
| `subject_msg10_ns2_w2_c3` | 150 / 150 | 0 | 150 | 32.8 / 39.4 / 43.5 |
| `subject_mem20_ns1_w1_c20` | 150 / 150 | 0 | 150 | 19.9 / 25.5 / 31.3 |
| `subject_msg20_ns1_block_w1_c10_cf0.25` | 150 / 150 | 0 | 150 | 35.5 / 41.2 / 47.1 |
| `subject_msg10_ns2_block_w1_c20_cf0.1` | 150 / 150 | 0 | 150 | 32.5 / 38.4 / 45.3 |
| `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c100` | 149 / 150 | 1 | 149 | 177.3 / 260.3 / 433.1 |
| `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100` | 150 / 150 | 0 | 150 | 108.6 / 153.8 / 269.9 |
| `userturn_w1_c100` | 149 / 150 | 1 | 149 | 22.2 / 26.1 / 28.0 |
| `ut_memhop_k20_g0.25_w1_c100` | 149 / 150 | 1 | 149 | 34.8 / 41.8 / 47.0 |
| `ut_memhop_k10_g0.5_w0.5_c100` | 149 / 150 | 1 | 150 | 32.5 / 38.3 / 41.6 |
| `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c100` | 149 / 150 | 1 | 149 | 145.3 / 216.6 / 280.8 |
| `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w1_c100` | 149 / 150 | 1 | 149 | 482.8 / 785.1 / 1053.6 |
| `ut_nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_g1_w0.5_c100` | 149 / 150 | 1 | 149 | 186.7 / 263.5 / 427.1 |
| `memhop_k10_w1_c10` | 150 / 150 | 0 | 150 | 10.5 / 12.7 / 15.3 |
| `memhop_k20_w1_c5` | 150 / 150 | 0 | 150 | 12.6 / 14.7 / 16.9 |
| `subject_msg10_ns1_w1_c5` | 150 / 150 | 0 | 150 | 31.4 / 37.4 / 43.9 |

Latency is the wall time of the HTTP request (one read transaction per query) from the Python client on the same
machine. The table above (`runs/graph/typedb/parity_chosen_graph_beam_100k_p2.json`) was measured at load average
5-8 on the shared 10-core machine; a first pass under heavier load (15-18) gave the same parity and up to twice the
latency. A second set on the main traversals (load average 6-12; 150 questions;
`runs/graph/typedb/latency_quiet_graph_beam_100k_p2.json`, parity identical again):

| traversal | queries (median ms each) | whole traversal median / p90 / p99 ms |
|---|---|---:|
| vector top 200 (the baseline's own stage, for scale) | 1 | 21.9 / 27.6 / 34.7 |
| `memhop_k10_w1_c10` | memhop 10.1 | 10.1 / 12.1 / 17.5 |
| `memhop_k40_w0.5_c20` | memhop 18.4 | 18.6 / 28.9 / 55.6 |
| `nbrhop_msg20_h1t_ti3_w0.5_c5` | nbrhop_h1 169.1; nbrhop_seeds 27.6 | 198.2 / 387.6 / 535.5 |
| `nbrhop_msg20_h1h_n3f0.55_w0.5_c5` | nbrhop_h1 56.1; nbrhop_seeds 24.9 | 88.3 / 169.4 / 259.2 |
| `nbrhop_msg20_h1s_sd8_w0.5_c5` | nbrhop_h1 32.7; nbrhop_seeds 22.5 | 58.2 / 145.5 / 228.7 |
| `nbrhop_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c5` | nbrhop_h1 201.0; nbrhop_seeds 23.3 | 227.6 / 469.3 / 671.6 |
| `nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_w0.5_c5` | nbrhop_h1 213.2; nbrhop_seeds 30.1; nbrhop_h2 422.9 | 682.3 / 1227.2 / 1750.1 |
| `subject_msg20_ns1_w1_c5` | subject_seeds 17.3; subject_seed_list 19.9; subject_members 4.0 | 41.9 / 58.9 / 112.8 |
| `userturn_w1_c100` | userturn 26.7 | 26.8 / 45.1 / 73.1 |
| one-pipeline subject timeline (TypeQL `reduce` votes) | 1 | 13.7 / 16.7 / 19.9 |

Memory-hop costs about as much as the vector stage it sits next to (10-19 ms), the subject timeline ~40 ms, H or
subject edges 60-90 ms, and anything that follows shared rare tags 200 ms or more (a shared tag fans out to every
memory of the user carrying it, joined through `tag_use`); two hops cost ~0.7 s.

**Stored tag edges.** The tag join was then materialised: `tag_link` relations (origin, target, weight = the best
shared rare tag's IDF / the user's largest IDF; 17,774 edges for the 20 users, loaded in 1.9 s,
`scripts/graph_typedb.py taglinks`) read by `fun t_links($a)`. Back to back on the same 150 questions, the lists are
identical to the join's, and the shared-rare-tag traversal drops from 124 to 79 ms median for one hop from the top 20
messages (p99 281 to 162 ms; the edge stage itself 108 to 61 ms) and from 191 to 99 ms for two hops from the top 10
memories (`runs/graph/typedb/taglinks_{join,stored}_graph_beam_100k_p2.json`). The likely cause (not profiled) is that a
tag instance is shared by every user's memories, so the join can fan out across users before the ownership filter
cuts it back; either way, per-user derived edges are the shape that keeps graph steps in the tens of milliseconds. All of it fits AML's 30 s Search limit with room;
none of it is free next to a 22 ms vector stage.

## Robustness and no-harm

**The local extraction (B1, Qwen3-30B, 4,106 memories, no real tags) gives the same picture** on the same 355 BEAM
questions (the graph is rebuilt from B1's stores; pseudo-tags as before):

| strategy (out of sample) | 8,192 tokens | 32,768 tokens | 117,760 tokens | all-evidence 8k, McNemar +/- |
|---|---:|---:|---:|---:|
| A2 fitw0 (baseline) | 76.2 | 89.6 | 98.3 | |
| `memhop` | 79.2, +3.0 [+1.3, +4.8] | 89.4, -0.2 [-0.7, +0.2] | 98.3, +0.1 [-0.6, +0.9] | +3.4 [+0.9, +6.2], 18/6 (p 0.023) |
| `nbrhop` | 79.0, +2.8 [+1.0, +4.7] | 90.2, +0.6 [-0.8, +1.9] | 97.4, -0.8 [-1.4, -0.3] | +2.3 [-0.6, +5.4], 18/10 (p 0.18) |
| `fuse` | 79.5, +3.3 [+0.8, +5.7] | 90.1, +0.5 [-0.7, +1.7] | 97.8, -0.5 [-1.0, +0.0] | +4.2 [+0.6, +8.2], 32/17 (p 0.044) |
| `nbrhop+safe` | 79.1, +2.9 [+1.1, +4.7] | 90.2, +0.6 [-0.8, +1.9] | 97.4, -0.8 [-1.4, -0.3] | +3.4 [+0.6, +6.2], 19/7 (p 0.029) |
| `userturn` | 84.4, +8.2 [+5.8, +10.7] | 91.5, +1.9 [+0.9, +2.9] | 98.3, +0.0 [-0.3, +0.3] | +9.6 [+5.9, +13.5], 42/8 (p 1.2e-06) |
| `ut_memhop` | 84.5, +8.3 [+5.9, +10.8] | 91.4, +1.8 [+0.8, +2.8] | 97.8, -0.4 [-1.0, +0.1] | +9.6 [+5.9, +13.5], 42/8 (p 1.2e-06) |
| `ut_nbrhop` | 84.8, +8.6 [+6.0, +11.3] | 92.0, +2.4 [+1.3, +3.6] | 97.5, -0.7 [-1.4, -0.1] | +9.6 [+5.6, +13.5], 44/10 (p 3.4e-06) |

Graph families gain ~3 points at 8k, the user-turn control 8.2, and the graph adds +0.1 / +0.4 [−0.6, +1.4] on top
of it (`ut_memhop` / `ut_nbrhop` vs `userturn`); under `+safe`, `ut_nbrhop+safe` vs `userturn+safe` is +1.1
[+0.2, +1.9] at 8k and +1.2 [+0.4, +2.1] at 32k.

**LongMemEval-S (P2 stores of the 78 knowledge-update + 50 no-harm users; 118 questions with evidence)** sits at the
ceiling for every arm: A2 fitw0 already holds 98.9% of the evidence at 8k. No strategy loses anything; graph
families gain +0.3 (one question). It is a no-harm check only.

| strategy (out of sample) | 8,192 tokens | 32,768 tokens | 117,760 tokens | all-evidence 8k, McNemar +/- |
|---|---:|---:|---:|---:|
| A2 fitw0 (baseline) | 98.9 | 99.2 | 99.2 | |
| `memhop` | 99.2, +0.3 [+0.0, +0.9] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | +0.9 [+0.0, +2.5], 1/0 (p 1) |
| `nbrhop` | 99.2, +0.3 [+0.0, +0.9] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | +0.9 [+0.0, +2.5], 1/0 (p 1) |
| `subject_block` | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0], 0/0 (p 1) |
| `fuse` | 99.2, +0.3 [+0.0, +0.9] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | +0.9 [+0.0, +2.5], 1/0 (p 1) |
| `nbrhop+safe` | 99.2, +0.3 [+0.0, +0.9] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | +0.9 [+0.0, +2.5], 1/0 (p 1) |
| `userturn` | 98.9, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | 99.2, +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0], 0/0 (p 1) |

**The user-turn control on the datasets without extractions** (`--source none`; LoCoMo has no assistant role, all
its turns are `user`, so the control is the baseline there; the window rows are the grid without a token bound):

| dataset (n with evidence) | A2 fitw0 8k / 32k / 117,760 | `userturn`, out of sample | `window`, out of sample |
|---|---|---|---|
| BEAM 1M (609) | 59.2 / 71.0 / 76.4 | 8k **68.0, +8.8 [+7.2, +10.5]**; 32k +0.5 [−0.2, +1.3]; 117,760 −0.1 [−0.4, +0.3] | 8k −0.9 [−1.7, −0.2]; 32k +1.2 [+0.7, +1.9]; 117,760 **+2.1 [+1.4, +2.9]** |
| LoCoMo-Refined (1,380) | 95.8 / 97.2 / 97.2 | +0.0 (no assistant turns) | +0.0 [−0.4, +0.4] at every budget |
| LongMemEval-S, all 500 users (479) | 99.0 / 99.6 / 99.6 | +0.1 [+0.0, +0.2] / +0.0 / +0.0; with BEAM's chosen setting (w 1, cap 100): 99.0 at 8k, single-session-assistant −1.8 (one of 56 questions) | not run |

On BEAM 1M the prior gains in every ability at 8k (temporal reasoning +13.3, event ordering +11.6, preference
following +18.9, knowledge update +6.5; `runs/graph/eval/crossfit_beam_1m_none.md`).

**Abstention.** BEAM's 40 abstention questions have no evidence, so Tier 0 cannot score them; what can be measured is
how much of the reader's 8k prefix a strategy fills with messages the baseline did not show (`abstention_load`):

| strategy | 8k: configurations (odd users; even users) | new msgs | new tokens | share |
|---|---|---:|---:|---:|
| `memhop` | `memhop_k40_w0.5_c100`; `memhop_k40_w0.5_c20` | 14.1 | 1430 | 18.2% |
| `nbrhop` | `nbrhop_msg20_h1t_ti3_w0.5_c100`; `nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_w0.5_c100` | 20.7 | 1946 | 24.9% |
| `nbrhop+safe` | `nbrhop_msg20_h1t_ti3_w0.5_c5`; `nbrhop_msg20_h1t_ti3_w0.5_c5` | 5.0 | 526 | 6.8% |
| `subject_block` | `subject_msg20_ns1_block_w1_c40_cf0.25`; `subject_msg20_ns1_block_w1_c10_cf0.25` | 1.2 | 130 | 1.6% |
| `fuse` | `fuse_k20_msg10_h1hst_n3f0.55_sd8_ti3_w1_c100`; `fuse_k10_msg20_h1hst_n3f0.55_sd8_ti3_w0.5_c100` | 23.1 | 2211 | 28.1% |
| `window` | `window_n20_win2_w1_c20_cf0.05`; `window_n20_win2_w1_c20_cf0.05` | 3.0 | 270 | 3.5% |
| `userturn` | `userturn_w1_c100`; `userturn_w1_c100` | 42.0 | 3223 | 40.8% |
| `ut_nbrhop` | `ut_nbrhop_msg20_h2hst_n3f0.55_sd8_ti3_g0.25_w1_c100`; `ut_nbrhop_msg20_h1t_ti3_g0.25_w1_c100` | 47.0 | 3708 | 46.5% |

The recall-chosen graph configurations replace a fifth to a quarter of the abstention prefix, `+safe` (cap 5) and the
subject block a few percent; the user-turn control replaces 41%. That is the same as on answerable questions (memhop
20.5%, `nbrhop+safe` 7.3%, `userturn` 43.0% of the 8k prefix): nothing in the expansion reacts to a question having no
answer. The user-turn control packs ~73 short user turns where the baseline
had ~32 user turns and ~6 long assistant replies. Whether that coaxes the reader into answering is a reader
question that this night does not answer: the Tier 1 check below reuses the Stage 2 sample, drawn from questions with
evidence, so it holds no abstention question (B1's typed lines cost 10 points on abstention, docs/STAGE3.md). Graph expansion does not know when to stay quiet: the top memory's cosine to an abstention question
is no lower than to an answerable one (median 0.67 vs 0.63), so a similarity floor cannot gate it.

## Examples of recovered evidence (BEAM 100K, 8k, out of sample)

Full lists: `runs/graph/examples_beam_100k_p2_{memhop,nbrhop+safe}_8192.md` (`scripts/graph_examples.py`).

* **conv-2, multi-session** "Between my fetch call latency and my autocomplete API response time, which one is
  currently faster?" The fetch-latency message ("currently averages 250ms on a local network with Chrome
  v112...") is 34th by message cosine, just past the 8k cut, because it is a long code question. Its memory
  ("Christina Baker is trying to optimize the fetch call latency in her prototype, which currently averages 250ms")
  is 2nd by memory cosine (0.707): the extracted statement matches the question where the raw turn does not.
* **conv-1, multi-session** "How many different user roles and security features am I trying to implement?" The
  password-hashing turn (message rank 28) comes back through memories ranked 5th and 14th ("has defined his user model
  with a password_hash field"; subjects `password hashing`, `werkzeug.security`).
* **conv-1, event ordering** "...the order in which I brought up different aspects of developing my personal budget
  tracker". The second-session turn on transaction CRUD (message rank 29) returns through a memory ranked 8th
  ("wants to implement error handling and validation for user input in his budget tracker").
* **conv-3, event ordering**: the Sprint 2 / contact-form turn (message rank 44) is reached through the shared rare
  tag of a top message's memory (the `nbrhop` t-edge), not through its own similarity.

What is lost is mostly assistant replies and long turns pushed past the cut: memhop (k 40, cap 20/100) gains 82
evidence messages and loses 39 (summarization 13 / 13, information extraction 1 / 7); `nbrhop+safe` (cap 5) gains 36
and loses 7.

**The same evidence comes back without the graph.** Every evidence message the graph recovers is a user turn (memories
cite nothing else), typically at message rank 25-50. Of the 36 that `nbrhop+safe` recovers at 8k, the user-turn
control recovers 35; of memhop's 82, 74. The control recovers 153 and loses 38. The memory text is a better match
than its long source turn in some of these cases, but promoting short user turns as a class finds the same messages
and more.

**In-sample, for scale** (the grid's best configuration per family over all 355 BEAM questions, P2; selection on the
same questions, so optimistic): 8k memhop 79.9, nbrhop 79.8, fuse 79.5, subject 77.5, subject block 77.9, window
77.5, userturn 84.4, ut_nbrhop 84.8 (A2 fitw0 76.2); 32k fuse 91.4, nbrhop 91.3, userturn 91.5, ut_memhop 91.7 (89.6).
Even picked in-sample, the best graph family stays 4.5 points under the user-turn control at 8k.

## Tier 1 (indicative only)

`nbrhop+safe` was the graph strategy that qualified (better than A2 fitw0 at 8k out of sample, +3.4 [+2.0, +4.9],
no ability losing, no loss on LongMemEval-S, replicated on B1), so after 03:45 UTC it ran through the local Tier 1 on
the Stage 2 sample (BEAM 100K, `--limit 100 --seed 1` over the 355 questions with evidence, so the A2 fitw0 answers of
`runs/tier1/stage2_beam_100k_A2fitw0/` pair with it question by question), at 8,192 tokens, reader
qwen3:30b-a3b-instruct-2507 and judge qwen3:14b on the Mac's Ollama, two calls in flight, items cross-fitted
(`scripts/graph_items.py`; both halves chose `nbrhop_msg20_h1t_ti3_w0.5_c5`). The no-graph user-turn control ran next
on the same 100 questions (`userturn_w1_c100`, also chosen by both halves). `runs/graph/tier1/` (`driver.sh`, per-arm
rows and summaries, `compare_*.json`); 100 fresh reader calls per arm (26-34 min at two in flight), then the judge (12-20 min).

| arm (BEAM 100K, 100 questions, 8,192) | score | vs A2 fitw0 [95% CI] | evidence in context | items kept | judge parse failures |
|---|---:|---:|---:|---:|---:|
| A2 fitw0 (Stage 2 run) | 38.1 | ref | 76.1 | 38.5 | 2 |
| **graph: `nbrhop+safe`** | **41.7** | +3.5 [−2.1, +9.6] | 79.4 | 41.3 | 2 |
| control: `userturn` | 39.9 | +1.7 [−5.2, +8.8] | 82.7 | 75.8 | 1 |
| graph vs control | | +1.8 [−3.4, +7.3] | | | |
| *for reference: A1 (InvMem) / A2 `fitw0c320` (docs/STAGE2.md)* | *40.1 / 41.8* | *+2.0 / +3.6* | *69.1 / 76.4* | | |

By ability (11-12 questions each) the graph arm's largest moves are knowledge update +27.3 [0.0, +54.5], preference
following +13.6 [0.0, +31.8], information extraction +12.1 [−12.1, +39.4], instruction following −13.6 [−36.4, 0.0]
and summarization −8.2 [−21.8, +6.1]; event ordering and contradiction resolution, where every arm scores near 10,
do not move. **Indicative only**: 100 questions, a local reader, and every difference inside its interval. It repeats
Stage 2's finding that this reader does not turn a few more points of evidence in context into answers at 8k (the
control puts 6.6 more points of evidence in front of it and scores 1.8 lower), so Tier 1 neither rescues nor sinks the
Tier 0 verdict.

## What this means for the project

* **Do not put graph traversal into Search for retrieval.** On BEAM 100K at 8k it recovers about 3 points of
  evidence recall, every point of which a role-aware ranking also recovers (35 of 36 messages), and once that prior is
  in, it adds +0.1 to +0.4 points (not significant). At 32k it adds at most 1-2 points in one configuration; at AML's
  117,760 nothing (the baseline already holds 98.3% of the evidence). It costs 10-230 ms per Search and a store that
  must be kept in sync with extraction.
* **The lever this experiment found is not the graph: it is which role fills a small budget.** Promoting user turns
  (+8.2 on BEAM 100K and +8.8 on BEAM 1M at 8k, no harm on LongMemEval-S, a no-op on LoCoMo) is a one-line change to the
  service's ranking (the speaker is already stored). It is BEAM-shaped (evidence is three quarters user turns,
  assistant replies are 15 times longer), it does nothing at AML's 117,760, and it fills the abstention prefix with
  user turns, so it needs a reader check and the paid Stage 4 run before it goes in; a budget-gated version (on only
  when the reader's budget is small) is the natural form.
* **Where the graph could still pay** is in what the reader sees rather than which messages are retrieved: ordering
  (subject timelines for event-ordering questions), grouping, and the governance lines of Stage 3 (P2's v4t). Tier 0
  cannot see that; those are reader-side tests.
* **For TypeDB:** the graph loads in under two minutes for 20 users and every traversal is one pipeline, exact against
  Python; the costs to design around are join fan-out through shared attribute instances (store per-user derived
  edges, as `neighbour` and `tag_link` here) and multi-hop round trips (one pipeline per hop). The CEX7 rejection of
  `let ... in f()` inside disjunction branches is worth adding to server/README.md's list (use one function with a
  disjunction of plain patterns, each branch ending in its own `let $v = ...`).

## Caveats

* Tier 0 measures whether evidence is inside the reader's prefix, not whether the reader uses it.
* Questions, not users, are resampled in the main intervals; the user-cluster bootstrap (20 BEAM users) widens them by
  up to half and changes no conclusion. Folds are by user (odd / even conversation number), 179 / 176 questions.
* The user-turn control, `ut_*` and `+safe` were added after the first cross-fitted report (see "What is post hoc").
* Memories cite only user turns by the extractor's design; a third of BEAM's evidence (assistant replies) is out of
  the graph's reach by construction. An extractor that cited assistant turns could change the graph's ceiling, not
  the role confound.
* LongMemEval-S is at the ceiling, so it shows only that nothing breaks; LoCoMo and BEAM 1M have no extraction.
* TypeDB parity covers 150 seeded BEAM questions and 22 traversals; the `win` option is not implemented in TypeQL.
* Latency was measured on a shared machine (load average 5-12 for the reported tables).
