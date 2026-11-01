# Stage 2: does the TypeDB backbone retrieve evidence as well as InvMem?

Stage 2 compares retrievers on one question: given AML's Search call (a question, a user, `top_k` 100), does the
labelled evidence reach the reader? The reference is InvMem (AML Cycle 1 #1, Overall 45.06), run from its own code.

**Gate:** our arm A2 is within 2 points of InvMem's code (A1) at matched reading budgets (8,192, 32,768 and
117,760 tokens), with 95% confidence: the lower end of the paired 95% interval of A2 − A1 is above −2.

```
.venv/bin/python scripts/compare_arms.py locomo_refined beam_100k                   # all arms, default variants
.venv/bin/python scripts/compare_arms.py longmemeval_s --limit-users 20 --arms A1,A2 --variants fit,fitw0
.venv/bin/python scripts/compare_arms.py locomo_refined --arms A1,A2 --variants fitw0 --dump-items  # for Tier 1
.venv/bin/python -m pytest tests/test_arms.py                                       # < 1 s, no model server
```

`--dump-items` also writes every question's items in the format Tier 1 reads (`tam/tier1/items.py`):
`items/<arm>_<dataset>.jsonl` is the list Search returns at AML's budget, and budget-aware arms (`fit`, A3) add
`items/<arm>@<B>_<dataset>.jsonl` for each smaller reader budget B.

Outputs: `runs/arms/<timestamp>/<dataset>_<arm>.json` (configuration, summary by dataset, category and governance
tag, and one row per question), `compare_<dataset>.json` and `.md` (the tables below). Code: `tam/tier0v2.py`
(metrics and statistics), `tam/arms/` (the arms), `scripts/compare_arms.py` (the runner).

## Method

**Item-level Tier 0** (`tam/tier0v2.py`). Tier 0 (`tam/tier0.py`) scored single messages. Stage 2 arms return
items of different sizes (a message, a 320-token chunk, a window of neighbours, a whole session), so every arm is
scored on its items. An item is `{content, message_ids, score}`: `content` is exactly what Search returns, and
`message_ids` are the base ids of the messages whose text it holds (split parts `#pN` count as their source).

| Metric | Definition |
| --- | --- |
| `budget{B}` | share of a question's evidence messages inside the reader's prefix of B tokens: items are taken in rank order while the running total of o200k_base tokens of `content`, plus 4 framing tokens per item (as Tier 0), stays within B. The first item that does not fit ends the prefix (AML: "Answer keeps a token-counted prefix of Search candidates in returned rank order"). |
| `budget{B}_all` | 1 when every evidence message is inside that prefix (the all-evidence rate) |
| `cut{B}` | as `budget{B}`, but the item that crosses B is cut at B, and its messages that end before the cut count. AML may cut content ("returned memory content may be truncated"); this matters only for large items. Reported, not gated. |
| `recall@k` | share of the evidence in the first k items, k = 10, 25, 50, 100 |
| `read{B}`, `nitems{B}` | tokens and items inside the prefix of B (what the reader reads) |
| first evidence | its item rank, and the items and tokens before it |

Questions without evidence labels are not scored (LoCoMo 2, BEAM 100K 45). About 5% of labels are questionable
in the sources (`docs/DATASETS.md`), so no arm reaches 100% on a fair ranking except by returning everything.

**Statistics.** Arms are paired by question. The difference against A1 is the mean of per-question differences,
in points, with a 95% percentile interval from 10,000 paired bootstrap resamples over questions (seed 0). The
all-evidence indicator also gets an exact McNemar test (two-sided sign test on the discordant questions; the
tables show "arm only / A1 only, p"). The bootstrap resamples questions, not users; questions of one user are
correlated, so the intervals are somewhat narrow, most of all on BEAM 100K (20 users).

**Embeddings.** All arms use the same Qwen3-Embedding-0.6B vectors from the shared cache (`tam.models.Embedder`):
documents without instruction, queries with our query instruction. A run refuses to embed more than 50 uncached
texts (`--max-uncached`), so it never starts an embedding job on the shared Mac.

**Reproducibility.** The runner pins `PYTHONHASHSEED=0` (InvMem's BM25 adds float32 term scores in `set` order,
so near-tied rows could swap between processes) and single-threaded BLAS. Two runs give identical rows.

## The arms

All arms are built offline from the prepared Adds in platform order, one isolation scope per `user_id`, and share
one interface: `search(user_id, query, options, top_k=100) -> list[Item]` (A3 and `fit` also take the reader's
budget). `tam.tier0v2.evaluate` asserts on every result list that no item holds another user's message.

### A0: BM25 only

The service's keyword sidecar class (`tam.service.keywords.KeywordIndex`: SQLite FTS5, unicode61, stopwords
dropped from the query, terms ORed, IDF global across the loaded users) in a temp file under `runs/arms/tmp`,
top 100 as single messages rendered as the service renders them.

### A1: InvMem's own code

`tam/arms/invmem.py` imports `vanilla_rag.memory_store` from the InvMem checkout (commit 31ab7bf,
`~/research/aml-typedb-memory/a2-repo/adapters/vanilla-rag-memory`) and calls `SQLiteMemoryStore.add` and
`.search` exactly as its FastAPI handlers do (`api.py:171-188`). No logic is copied and nothing is stubbed:
`memory_store` imports only numpy and its own modules. The constructor gets the defaults of `api.py:get_store`
(the scored configuration): chunks of 320 tokens with 40 overlap, dense + BM25 (k1 1.5, b 0.75, per user),
weighted RRF k = 60 (dense 1.0, BM25 0.5), top-20 fused seeds each expanded by ±1 adjacent row of the same
session (seed, previous, next), filled to `top_k` from fused rank, content `[role | ISO time] text`. Query text is
the question plus `"\nOptions:\n"` and the options (all four datasets have none). Its store is a temp SQLite file.

The one swap is the embedder: an adapter implements InvMem's `Embedder` protocol with our cached vectors. Each
returned row maps back to our message id exactly (rows are read back in insertion order after each Add and zipped
with InvMem's own `split_memory_text` output), so every chunk of a message counts as that message.

**Deviation (BEAM only): chunk vectors.** InvMem embeds 320-token chunks of long messages. Those chunk texts are not
in the embedding cache (BEAM 100K: 10,054 of 12,906 chunks; LoCoMo: none, every message is one chunk), and this
run must not start a large embedding job. With `--a1-missing parent` (the default) a missing chunk gets its source
message's cached vector, and the count is reported. Chunking, BM25 over chunks, fusion, expansion, rendering and
item sizes stay InvMem's own; only the dense score of chunks of long messages changes (it becomes the whole
message's similarity). `--a1-missing embed` runs the exact recipe once the Mac is free (about 10,000 short texts
for BEAM 100K).

### A2: the TypeDB backbone as the live service ranks, plus the Stage 2 assembler

`tam/arms/backbone.py`. The ranking reproduces `MemoryService._search`: exact cosine over the user's messages, top
200 (the per-user bound shape; Stage 0 showed TypeDB's order equals numpy's up to ties), FTS5 BM25 top 200 from
the same sidecar class as A0, reciprocal-rank fusion with the service's own `rrf` (k = 60, ties by first appearance,
vector list first), content `"[YYYY-MM-DD HH:MM] <verbatim content>"` built with the service's `render_time`.

The assembler then builds the items. Variants are named `<granularity>[<seeds>][w<BM25 weight>]`:

| Variant | Items |
| --- | --- |
| `msg0` | single messages in fused order: **the service today** |
| `msg20` | single messages; each of the top-20 fused seeds brings its ±1 same-session neighbours, in session order (previous, seed, next); duplicates skipped; then filled from fused rank (InvMem's window, our order) |
| `win20`, `win100` | the same windows, but each window is one item; windows that overlap or touch in a session merge into one span (which keeps its earlier rank); then filled with single messages from fused rank |
| `sess` | whole sessions as items, ranked by their best fused message |
| `fit` | the token-budget step of the plan's assembler: the widest `win` expansion (seeds 100, 50, 20, 10, 5, 0) whose whole list fits the reader's budget; at AML's 117,760 it is the deployed setting, at 8k and 32k it shows what the assembler would return for a smaller reader budget |
| `w0.5`, `w0` | BM25 weight in the fusion: InvMem's 0.5, or 0 (vectors only); the service uses 1.0 |

Multi-message items put one message per line, with the date and time on the first line and again whenever the
day changes, so every item is dated and a session costs one date, not one per line. Neighbours never leave their session, so they
never leave their user.

### A3: A2 + router + chronological windows

A rule-only router (`tam/arms/router.py`, a regex for "when", "what date", "how long", "before", "after",
"first", "last", months, years and similar) marks date and time questions. Against the datasets' own `temporal`
labels it finds 298 of 299 on LoCoMo, 80 of 80 on BEAM 100K and 131 of 132 on LongMemEval-S, and also routes about
as many unlabelled questions that name dates or order ("What did Nate do in October 2023?").

A3 is budget-aware. When the user's whole history, as chronological session items, fits the reader's budget, A3
returns it (for every question). Otherwise it returns its A2 base's items, and for a routed question the prefix
that fits the budget is re-ordered by time. Re-ordering inside the budget does not change which evidence is inside
it, so A3's Tier 0 gain over its base comes only from the whole history; the time order is for the reader (Tier 1).

## Parity with the live service

`tam/arms/parity.py` `check_parity(cases, replies, arm)` checks that an A2 arm reproduces captured Search replies of
the live service: item ids (A2 computes the service's ids from user, request and index: `msg_<hash>` for a message,
`win_<first hash>_<last hash>` for a window), content, and order up to ties (runs of equal service score may be in
any order; for `msg0` the last run may be cut by `top_k`). The arm is A2 `msg0` for the service's `msg` assembly
(Stage 1) and A2 `fit<w>` for its `fit` assembly (Stage 2, the default: `fitw0`), and must match the service's
Search configuration (keyword weight, candidate caps, answer budget, framing), which the capture records. A list
that differs is re-assembled with tied input candidates (equal cosine or BM25) in the service's order before it is
called different ("input-ties"). When BM25 is in the fusion, its IDF is global over every row in the sidecar, so
build the A2 index over exactly the users the service holds (a fresh database with one replayed dataset).

```
# replay a dataset into a fresh database, then one Search per labelled question (JSONL + FILE.meta.json)
.venv/bin/python scripts/capture_search.py locomo_refined --url http://127.0.0.1:8190 --labelled-only \
    --out runs/parity/locomo_fit_117760.jsonl
.venv/bin/python scripts/compare_arms.py locomo_refined --arms A2 --variants fitw0 \
    --parity runs/parity/locomo_fit_117760.jsonl          # parity, plus Tier 0 v2 on the service's own replies
```

It is unit-tested on synthetic replies (identical, tied swap, untied swap, edited content, missing item), the
service's assembler is cross-checked against A2's own `_fit` on random datasets (interleaved sessions included,
`tests/test_assemble.py`), and `tests/test_service_fit.py` runs the parity check against a live in-process service
at every rung of the ladder.

### Served parity (branch `stage2-service`, 2026-10-31)

The service as deployed (`TAM_ASSEMBLY=fit`, keyword weight 0, candidate caps 200 / 200, `--embedder ollama` from
the cache) ran against a fresh database per dataset on a second TypeDB instance. Every Add of the dataset was
replayed in platform order (one Add in flight per user; each user's stored message count and content digest
checked), then one Search (`top_k` 100) per question with evidence labels was captured. The service was then
restarted on the same database with `TAM_ANSWER_BUDGET` 32,768 and 8,192 and the Searches captured again, so every
offline budget has a served list made for it. Each capture was checked with
`compare_arms.py <ds> --arms A2 --variants fitw0 --parity <capture>`. The six captures below are from the final
code (commit 42fd235); an earlier plumbing (one TypeDB walk per window) gave the same lists.

| dataset | answer budget | Searches | identical | input-ties | different | content mismatches | served recall | offline A2 `fitw0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo-Refined | 8,192 | 1,380 | 1,369 | 11 | 0 | 0 | 95.7 | 95.7 |
| LoCoMo-Refined | 32,768 | 1,380 | 1,372 | 8 | 0 | 0 | 97.2 | 97.2 |
| LoCoMo-Refined | 117,760 | 1,380 | 1,372 | 8 | 0 | 0 | 97.2 | 97.2 |
| BEAM 100K | 8,192 | 355 | 354 | 1 | 0 | 0 | 76.2 | 76.2 |
| BEAM 100K | 32,768 | 355 | 354 | 1 | 0 | 0 | 89.6 | 89.6 |
| BEAM 100K | 117,760 | 355 | 354 | 1 | 0 | 0 | 98.3 | 98.3 |
| **all** | | **5,205** | **5,175** | **30** | **0** | **0** | | |

**Item lists match for 100% of Searches up to ties (5,175 of 5,205, 99.4%, byte-identical); there is no mismatch
to explain.** The input-ties are 15 distinct questions (14 LoCoMo questions, each at one to three budgets, and one
BEAM 100K question at all three) where two different messages have float32 cosines within 2.4 × 10⁻⁷ of each other
(four of them exactly equal) among the top 200: TypeDB's cosine and numpy's dot product round differently, so the
pair swaps, which changes the seeds' order and so the windows. Re-assembled with the tied pair in the service's
order, every one of them is identical. Contents (dates, day changes, one message per line) and window ids match in
every item.

**Served recall equals the offline numbers in all six cells**, compared like with like: the "served recall" column
is Tier 0 v2 at budget B computed from the service's own replies made for budget B (items mapped to messages through
their ids), and it equals A2 `fitw0` at B (the table above: LoCoMo 95.7 / 97.2 / 97.2, BEAM 100K 76.2 / 89.6 / 98.3).
The deployed list (made for 117,760) read at a smaller budget is a different list: LoCoMo 95.5 / 97.2 at 8k / 32k
(its widest rung already fits 32k), BEAM 100K 29.9 / 73.9, because its windows spend a small reader's budget on
few seeds. A reader with a smaller budget needs the service configured for it (`TAM_ANSWER_BUDGET`).

Not covered: the questions without evidence labels (LoCoMo 2, BEAM 100K 44) were not sent, because their query
embeddings are not in the cache and the Mac's Ollama was busy; they are not scored by Tier 0 either.
`scripts/capture_search.py` without `--labelled-only` sends them.

**What differs from the offline arm.**
* Order inside a session: the arm uses the platform's Add order, the service `seq`, the order it committed the
  messages. They agree when a user's Adds arrive one at a time and in order, as in this replay; with concurrent or
  out-of-order Adds for one user the service's windows follow commit order.
* Equal-cosine candidates may come back in another order (the input-ties above); the arm's numpy order is one valid
  order among several.
* The service adds `created_at` (the window's earliest time); the arm has no such field. Neither the reader nor
  Tier 0 sees it.

## Results

Run `runs/arms/stage2_final` (2026-10-31): LoCoMo-Refined (10 users, 1,380 questions with evidence) and BEAM 100K
(20 users, 355), all embeddings from the cache. **LongMemEval-S was not run**: none of its 189,675 message texts or
479 query texts was in the embedding cache yet (checked read-only), and the run must not embed them. BEAM 1M was
not requested (its queries are not cached either). Each dataset takes about a minute for all 19 arm configurations.

### The gate

Paired difference against A1 in points of evidence recall within the budget, [95% interval]. ✓ = within 2 points
(lower end above −2), ▲ = better than A1 (lower end above 0), ✗ = fails.

| A2 configuration | LoCoMo 8k | LoCoMo 32k | LoCoMo 117,760 | BEAM 8k | BEAM 32k | BEAM 117,760 |
|---|---:|---:|---:|---:|---:|---:|
| `msg0`: the service today | −4.7 [−5.8, −3.6] ✗ | −4.7 ✗ | −4.7 ✗ | −9.3 [−12.2, −6.4] ✗ | −5.5 [−7.5, −3.5] ✗ | +1.9 [+0.3, +3.6] ▲ |
| `fit`: service fusion + assembler | +1.2 [+0.5, +1.9] ▲ | +3.0 [+2.1, +3.9] ▲ | +3.0 ▲ | −9.3 [−12.2, −6.4] ✗ | −5.5 [−7.5, −3.5] ✗ | +12.4 [+9.9, +15.0] ▲ |
| `fitw0.5`: + InvMem's BM25 weight | +2.0 [+1.3, +2.9] ▲ | +3.7 [+2.9, +4.6] ▲ | +3.7 ▲ | −0.8 [−3.4, +2.0] ✗ | −0.0 [−1.2, +1.2] ✓ | +13.5 [+10.9, +16.2] ▲ |
| **`fitw0`: vectors only + assembler** | +2.2 [+1.3, +3.2] ▲ | +3.7 [+2.8, +4.7] ▲ | +3.7 ▲ | +7.5 [+4.7, +10.4] ▲ | +4.5 [+2.8, +6.4] ▲ | +13.1 [+10.6, +15.8] ▲ |
| A3 on `fitw0` (+ whole history) | +2.2 ▲ | +6.5 [+5.4, +7.7] ▲ | +6.5 ▲ | +7.5 ▲ | +4.5 ▲ | +13.5 [+10.9, +16.2] ▲ |

**Verdict on these two datasets.** The service as it ranks today does not pass. With the Stage 2 assembler it passes
at AML's real budget (117,760) on both datasets and at every budget on LoCoMo, but not at 8k or 32k on BEAM. It
passes everywhere once the BM25 list is dropped from the fusion (`fitw0`, better than A1 in all six cells); with
InvMem's weight 0.5 it passes five cells and misses BEAM 8k on the interval (point estimate −0.8). LongMemEval-S,
where exact names and numbers should favour lexical matching most, must confirm the fusion choice before the
service changes.

### What the comparison shows

1. **At AML's budget the 100-item cap binds, and what an item holds is the lever.** InvMem's 100 items use about
   5,600 tokens (LoCoMo) and 20,000 (BEAM) of the 117,760 the reader may read. Merged neighbour windows (`win100`,
   `fit`) put three or more messages in each item: LoCoMo goes from 88.8 (`msg0`) to 96.5, BEAM from 87.0 to
   97.5 (`fit`). Whole sessions reach 100% on LoCoMo at 32k (a LoCoMo user's whole history is about 21,600
   tokens), but cost too much at small budgets: a BEAM session is about 25,700 tokens (median), so at 8k nothing fits.
2. **The budget decides the granularity.** At 8k on BEAM, windows lose (`win100` 28.9 against `msg0` 59.4)
   because each window costs three long messages. `fit` (the widest expansion whose whole list fits the reader's
   budget) is the only granularity that is never the wrong choice; it degrades to single messages at 8k on BEAM.
3. **Fusing BM25 at full weight costs recall, most of all at small budgets on long messages.** Vectors alone
   (`msg0w0`, which reproduces Tier 0's cosine numbers exactly) beat the service's fusion on both datasets: LoCoMo
   89.8 against 88.8; BEAM 8k 76.2 against 59.4. On BEAM, BM25's top-10 hits are long assistant replies (median 772
   tokens, against 73 for the vector top 10 and 74 for evidence messages) and hold fewer evidence messages (309 hits
   against 460), so each lexical hit spends about ten times the budget. FTS5's OR over every query term rewards long
   documents that mention many terms. BEAM instruction-following and preference questions are hit hardest (8k: 33.8
   and 55.6 with the service's fusion, 86.7 and 88.9 with vectors only).
4. **The service's 200-candidate caps cost 1 to 2 points on LoCoMo.** A LoCoMo user has about 590 messages; raising
   both caps to 2,000 lifts `msg0w0.5` from 89.6 to 91.4 and `msg20w0.5` from 91.7 to 92.5 (A1: 93.5). On BEAM the
   effect is within ±0.5. The remaining point is InvMem's own BM25 (per-user IDF, k1 1.5, query stopwords kept).
   `--recall-n` and `--bm25-n` set the caps.
5. **Where InvMem's recipe wins.** Against the service today: on LoCoMo single-hop (96.4 against 92.8) and
   multi-hop (84.4 against 76.3), from its ±1 neighbours and its gentler BM25 weight; and on BEAM at 8k and 32k,
   because its 320-token chunks are token-efficient (38 items fit 8k against 15 whole messages). Against the best A2
   configurations: only BEAM summarization at 8k (A1 30.4, `fitw0` 24.3), whose evidence is many messages, so many
   small chunks cover more of it, and BEAM contradiction resolution at 32k (97.0 against 95.7).
6. **A3.** The whole history fits 32k for every LoCoMo user (12,300 to 23,600 tokens), so A3 returns all of it and
   reaches 100% from 32k up. On BEAM 100K it fits 117,760 for 9 of 20 users (median history 120,900 tokens), where
   `fit` already reaches about 98%, so the gain is small (98.6 against 98.3). Its re-ordering of routed questions
   changes nothing in Tier 0 by construction.

**Pick: A2 `fit` with vectors only (`fitw0`) as the gate arm, provisionally.** It is the only configuration better
than A1 in every cell, and it is what the deployed service would return at AML's 117,760 (at 8k and 32k it shows
the assembler's behaviour for a smaller reader budget, which matters if Stage 4 finds the reader does better with
less). Keep `fitw0.5` as the alternative until LongMemEval-S decides whether a lexical channel earns its place; a
length-aware lexical channel (BM25 over short spans, or a stronger length penalty) is the cheap next iteration if
it does. A3 on top of it is the strongest arm overall; whether returning the whole history helps or hurts the reader
is a Tier 1 and Stage 4 question, not a Tier 0 one.

### Caveats

* **A1 on BEAM uses whole-message vectors for chunks of long messages** (10,054 of 12,906 rows; LoCoMo is exact).
  Run `--a1-missing embed` when the Mac is free to remove the deviation.
* Intervals resample questions, not users; BEAM 100K has 20 users and 355 questions, so its intervals are optimistic.
* Tier 0 measures whether evidence reaches the reader, not whether the reader uses it. Returning 100,000 tokens is
  not free for gpt-4o-mini; Stage 4's paid check on context length decides how much to return.
* About 5% of labels are questionable in the sources; 100% means every labelled message, not every needed one.

### Service changes these results suggest (now in the service)

* `tam/service/core.py` `_search`: a BM25 weight in the fusion (`TAM_KEYWORD_WEIGHT`, default 0 = vectors only; 0.5
  remains to be settled on LongMemEval-S), and the assembler step (`TAM_ASSEMBLY=fit`, the default, at
  `TAM_ANSWER_BUDGET` 117,760: ±1 same-session windows merged into items, dated, filled to `top_k`). It reproduces
  A2 `fitw0` exactly; see "Served parity" above. `TAM_ASSEMBLY=msg` keeps the Stage 1 Search.
* `recall_n` / `bm25_n`: configurable candidate pools (`TAM_RECALL_N` up to 2,000, `TAM_KEYWORD_N`); the defaults
  stay at the arm's 200 / 200, the configuration measured here. Under `fit` the vector pool also bounds the fill
  step (a BEAM 100K list at 117,760 holds a median 83 items because the 200 candidates run out), so a larger pool
  changes `fitw0`'s lists too; measure it offline (`--recall-n`) before raising it.

### Full tables

**locomo_refined** (n = 1380 questions with evidence). Evidence recall within the budget, and the paired difference against A1 in points [95% interval]; ✓ = passes the gate (lower end > −2), ▲ = better than A1 (lower end > 0); **bold** = best at that budget.

| arm | 8,192 recall | vs A1 | 32,768 recall | vs A1 | 117,760 recall | vs A1 | all-ev 8k / 32k / 117k |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 74.7 | -18.8 [-20.8, -16.9] | 74.7 | -18.8 [-20.8, -16.9] | 74.7 | -18.8 [-20.8, -16.9] | 68.5 / 68.5 / 68.5 |
| A1 | 93.5 | ref | 93.5 | ref | 93.5 | ref | 89.7 / 89.7 / 89.7 |
| A2:msg0 | 88.8 | -4.7 [-5.8, -3.6] | 88.8 | -4.7 [-5.8, -3.6] | 88.8 | -4.7 [-5.8, -3.6] | 83.5 / 83.5 / 83.5 |
| A2:msg20 | 89.6 | -3.9 [-4.9, -3.0] | 89.6 | -3.9 [-4.9, -3.0] | 89.6 | -3.9 [-4.9, -3.0] | 84.6 / 84.6 / 84.6 |
| A2:win20 | 92.3 | -1.2 [-1.9, -0.4] ✓ | 92.3 | -1.2 [-1.9, -0.4] ✓ | 92.3 | -1.2 [-1.9, -0.4] ✓ | 88.0 / 88.0 / 88.0 |
| A2:win100 | 95.7 | +2.2 [+1.4, +3.0] ▲ | 96.5 | +3.0 [+2.1, +3.9] ▲ | 96.5 | +3.0 [+2.1, +3.9] ▲ | 92.2 / 93.6 / 93.6 |
| A2:sess | 92.5 | -1.0 [-2.3, +0.3] | **100.0** | +6.5 [+5.4, +7.7] ▲ | **100.0** | +6.5 [+5.4, +7.7] ▲ | 88.8 / 100.0 / 100.0 |
| A2:fit | 94.7 | +1.2 [+0.5, +1.9] ▲ | 96.5 | +3.0 [+2.1, +3.9] ▲ | 96.5 | +3.0 [+2.1, +3.9] ▲ | 90.9 / 93.6 / 93.6 |
| A2:msg0w0.5 | 89.6 | -3.9 [-5.0, -2.8] | 89.6 | -3.9 [-5.0, -2.8] | 89.6 | -3.9 [-5.0, -2.8] | 84.9 / 84.9 / 84.9 |
| A2:msg20w0.5 | 91.7 | -1.8 [-2.5, -1.1] | 91.7 | -1.8 [-2.5, -1.1] | 91.7 | -1.8 [-2.5, -1.1] | 87.3 / 87.3 / 87.3 |
| A2:win20w0.5 | 93.7 | +0.2 [-0.5, +0.9] ✓ | 93.7 | +0.2 [-0.5, +0.9] ✓ | 93.7 | +0.2 [-0.5, +0.9] ✓ | 90.2 / 90.2 / 90.2 |
| A2:win100w0.5 | **96.2** | +2.6 [+1.8, +3.5] ▲ | 97.2 | +3.7 [+2.9, +4.6] ▲ | 97.2 | +3.7 [+2.9, +4.6] ▲ | 93.3 / 95.2 / 95.2 |
| A2:sessw0.5 | 92.0 | -1.5 [-2.8, -0.1] | 100.0 | +6.5 [+5.4, +7.7] ▲ | 100.0 | +6.5 [+5.4, +7.7] ▲ | 88.3 / 100.0 / 100.0 |
| A2:fitw0.5 | 95.6 | +2.0 [+1.3, +2.9] ▲ | 97.2 | +3.7 [+2.9, +4.6] ▲ | 97.2 | +3.7 [+2.9, +4.6] ▲ | 92.7 / 95.2 / 95.2 |
| A2:msg0w0 | 89.8 | -3.8 [-5.0, -2.5] | 89.8 | -3.8 [-5.0, -2.5] | 89.8 | -3.8 [-5.0, -2.5] | 84.9 / 84.9 / 84.9 |
| A2:fitw0 | 95.7 | +2.2 [+1.3, +3.2] ▲ | 97.2 | +3.7 [+2.8, +4.7] ▲ | 97.2 | +3.7 [+2.8, +4.7] ▲ | 93.4 / 95.4 / 95.4 |
| A3:fit | 94.7 | +1.2 [+0.5, +1.9] ▲ | 100.0 | +6.5 [+5.4, +7.7] ▲ | 100.0 | +6.5 [+5.4, +7.7] ▲ | 90.9 / 100.0 / 100.0 |
| A3:fitw0.5 | 95.6 | +2.0 [+1.3, +2.9] ▲ | 100.0 | +6.5 [+5.4, +7.7] ▲ | 100.0 | +6.5 [+5.4, +7.7] ▲ | 92.7 / 100.0 / 100.0 |
| A3:fitw0 | 95.7 | +2.2 [+1.3, +3.2] ▲ | 100.0 | +6.5 [+5.4, +7.7] ▲ | 100.0 | +6.5 [+5.4, +7.7] ▲ | 93.4 / 100.0 / 100.0 |

Tokens the reader reads (median) at 8k / 32k / 117k, and rank metrics:

| arm | tokens read | items read | recall@10 | @100 | no evidence returned | tokens before 1st evidence |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 3,883 / 3,883 / 3,883 | 100 / 100 / 100 | 59.4 | 74.7 | 19.1 | 50 |
| A1 | 5,561 / 5,561 / 5,561 | 100 / 100 / 100 | 65.7 | 93.5 | 3.6 | 134 |
| A2:msg0 | 4,262 / 4,262 / 4,262 | 100 / 100 / 100 | 64.3 | 88.8 | 6.6 | 63 |
| A2:msg20 | 4,434 / 4,434 / 4,434 | 100 / 100 / 100 | 62.8 | 89.6 | 6.2 | 127 |
| A2:win20 | 5,397 / 5,397 / 5,397 | 100 / 100 / 100 | 78.0 | 92.3 | 4.3 | 0 |
| A2:win100 | 8,166 / 9,753 / 9,753 | 64 / 100 / 100 | 85.8 | 96.5 | 1.6 | 0 |
| A2:sess | 7,831 / 21,551 / 21,551 | 10 / 29 / 29 | 92.1 | 100.0 | 0.0 | 0 |
| A2:fit (list at 117,760) | 7,014 / 9,753 / 9,753 | 100 / 100 / 100 | 85.8 | 96.5 | 1.6 | 0 |
| A2:msg0w0.5 | 4,542 / 4,542 / 4,542 | 100 / 100 / 100 | 65.1 | 89.6 | 6.4 | 64 |
| A2:msg20w0.5 | 4,667 / 4,667 / 4,667 | 100 / 100 / 100 | 62.8 | 91.7 | 5.0 | 137 |
| A2:win20w0.5 | 5,659 / 5,659 / 5,659 | 100 / 100 / 100 | 79.8 | 93.7 | 3.6 | 0 |
| A2:win100w0.5 | 8,163 / 10,071 / 10,071 | 60 / 100 / 100 | 86.1 | 97.2 | 1.3 | 0 |
| A2:sessw0.5 | 7,818 / 21,551 / 21,551 | 10 / 29 / 29 | 91.5 | 100.0 | 0.0 | 0 |
| A2:fitw0.5 (list at 117,760) | 7,128 / 10,071 / 10,071 | 100 / 100 / 100 | 86.1 | 97.2 | 1.3 | 0 |
| A2:msg0w0 | 4,988 / 4,988 / 4,988 | 100 / 100 / 100 | 66.4 | 89.8 | 6.3 | 77 |
| A2:fitw0 (list at 117,760) | 7,197 / 10,524 / 10,524 | 100 / 100 / 100 | 84.5 | 97.2 | 1.5 | 0 |
| A3:fit (list at 117,760) | 7,014 / 21,649 / 21,649 | 100 / 29 / 29 | 37.3 | 100.0 | 0.0 | 8611 |
| A3:fitw0.5 (list at 117,760) | 7,128 / 21,649 / 21,649 | 100 / 29 / 29 | 37.3 | 100.0 | 0.0 | 8611 |
| A3:fitw0 (list at 117,760) | 7,197 / 21,649 / 21,649 | 100 / 29 / 29 | 37.3 | 100.0 | 0.0 | 8611 |

**beam_100k** (n = 355 questions with evidence). Evidence recall within the budget, and the paired difference against A1 in points [95% interval]; ✓ = passes the gate (lower end > −2), ▲ = better than A1 (lower end > 0); **bold** = best at that budget.

| arm | 8,192 recall | vs A1 | 32,768 recall | vs A1 | 117,760 recall | vs A1 | all-ev 8k / 32k / 117k |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 41.4 | -27.3 [-31.1, -23.5] | 60.1 | -25.0 [-28.9, -21.2] | 71.3 | -13.8 [-17.3, -10.5] | 29.3 / 47.0 / 55.5 |
| A1 | 68.7 | ref | 85.1 | ref | 85.1 | ref | 54.9 / 71.5 / 71.5 |
| A2:msg0 | 59.4 | -9.3 [-12.2, -6.4] | 79.7 | -5.5 [-7.5, -3.5] | 87.0 | +1.9 [+0.3, +3.6] ▲ | 47.0 / 66.2 / 74.1 |
| A2:msg20 | 60.2 | -8.5 [-11.4, -5.8] | 81.2 | -3.9 [-6.1, -1.8] | 87.1 | +2.0 [+0.2, +3.8] ▲ | 45.4 / 68.2 / 73.8 |
| A2:win20 | 51.6 | -17.1 [-20.6, -13.8] | 81.3 | -3.8 [-6.0, -1.6] | 91.1 | +6.0 [+4.2, +7.8] ▲ | 36.6 / 68.7 / 78.0 |
| A2:win100 | 28.9 | -39.8 [-44.1, -35.6] | 74.9 | -10.2 [-13.4, -7.0] | 98.2 | +13.1 [+10.5, +15.7] ▲ | 16.9 / 61.1 / 94.4 |
| A2:sess | 0.0 | -68.7 [-72.8, -64.7] | 35.1 | -50.0 [-54.7, -45.4] | 94.8 | +9.7 [+6.7, +12.6] ▲ | 0.0 / 27.6 / 86.8 |
| A2:fit | 59.4 | -9.3 [-12.2, -6.4] | 79.7 | -5.5 [-7.5, -3.5] | 97.5 | +12.4 [+9.9, +15.0] ▲ | 47.0 / 66.2 / 92.7 |
| A2:msg0w0.5 | 68.0 | -0.8 [-3.4, +2.0] | 85.1 | -0.0 [-1.2, +1.2] ✓ | 88.5 | +3.4 [+2.0, +5.0] ▲ | 54.6 / 71.5 / 75.2 |
| A2:msg20w0.5 | 60.4 | -8.3 [-11.1, -5.5] | 83.2 | -1.9 [-3.6, -0.4] | 88.5 | +3.4 [+2.0, +4.9] ▲ | 47.0 / 69.6 / 75.8 |
| A2:win20w0.5 | 53.6 | -15.1 [-18.4, -12.0] | 83.3 | -1.8 [-3.5, -0.3] | 92.3 | +7.2 [+5.5, +9.0] ▲ | 39.7 / 69.6 / 80.0 |
| A2:win100w0.5 | 28.1 | -40.6 [-45.0, -36.3] | 74.1 | -11.0 [-14.3, -7.8] | **99.0** | +13.9 [+11.2, +16.6] ▲ | 16.9 / 62.3 / 95.5 |
| A2:sessw0.5 | 0.0 | -68.7 [-72.8, -64.7] | 34.4 | -50.7 [-55.3, -46.1] | 95.9 | +10.8 [+8.1, +13.5] ▲ | 0.0 / 27.3 / 87.9 |
| A2:fitw0.5 | 68.0 | -0.8 [-3.4, +2.0] | 85.1 | -0.0 [-1.2, +1.2] ✓ | 98.6 | +13.5 [+10.9, +16.2] ▲ | 54.6 / 71.5 / 93.8 |
| A2:msg0w0 | **76.2** | +7.5 [+4.7, +10.4] ▲ | 88.8 | +3.6 [+1.9, +5.4] ▲ | 89.9 | +4.7 [+2.9, +6.6] ▲ | 62.3 / 76.6 / 78.0 |
| A2:fitw0 | 76.2 | +7.5 [+4.7, +10.4] ▲ | **89.6** | +4.5 [+2.8, +6.4] ▲ | 98.3 | +13.1 [+10.6, +15.8] ▲ | 62.3 / 77.5 / 94.4 |
| A3:fit | 59.4 | -9.3 [-12.2, -6.4] | 79.7 | -5.5 [-7.5, -3.5] | 98.0 | +12.9 [+10.3, +15.6] ▲ | 47.0 / 66.2 / 94.1 |
| A3:fitw0.5 | 68.0 | -0.8 [-3.4, +2.0] | 85.1 | -0.0 [-1.2, +1.2] ✓ | 98.9 | +13.8 [+11.1, +16.5] ▲ | 54.6 / 71.5 / 95.5 |
| A3:fitw0 | 76.2 | +7.5 [+4.7, +10.4] ▲ | 89.6 | +4.5 [+2.8, +6.4] ▲ | 98.6 | +13.5 [+10.9, +16.2] ▲ | 62.3 / 77.5 / 95.8 |

Tokens the reader reads (median) at 8k / 32k / 117k, and rank metrics:

| arm | tokens read | items read | recall@10 | @100 | no evidence returned | tokens before 1st evidence |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 7,765 / 32,343 / 68,279 | 11 / 45 / 100 | 40.2 | 71.3 | 13.8 | 1962 |
| A1 | 8,072 / 19,942 / 19,942 | 38 / 100 / 100 | 46.6 | 85.1 | 4.2 | 329 |
| A2:msg0 | 7,801 / 32,333 / 49,992 | 15 / 63 / 100 | 54.9 | 87.0 | 3.9 | 656 |
| A2:msg20 | 7,830 / 32,382 / 49,068 | 17 / 67 / 100 | 49.6 | 87.1 | 3.4 | 1124 |
| A2:win20 | 7,035 / 32,420 / 63,750 | 3 / 33 / 100 | 72.9 | 91.1 | 2.0 | 0 |
| A2:win100 | 5,125 / 30,408 / 111,421 | 1 / 6 / 89 | 86.5 | 98.4 | 0.6 | 0 |
| A2:sess | 0 / 20,379 / 104,012 | 0 / 1 / 3 | 100.0 | 100.0 | 0.0 | 0 |
| A2:fit (list at 117,760) | 7,801 / 32,333 / 102,271 | 15 / 63 / 100 | 84.6 | 97.5 | 0.6 | 0 |
| A2:msg0w0.5 | 7,781 / 32,284 / 42,198 | 21 / 79 / 100 | 57.9 | 88.5 | 2.3 | 214 |
| A2:msg20w0.5 | 7,822 / 32,366 / 43,773 | 16 / 72 / 100 | 52.8 | 88.5 | 2.5 | 1135 |
| A2:win20w0.5 | 7,155 / 32,346 / 57,621 | 3 / 39 / 100 | 73.9 | 92.3 | 1.4 | 0 |
| A2:win100w0.5 | 4,787 / 30,585 / 106,899 | 1 / 6 / 94 | 84.6 | 99.1 | 0.0 | 0 |
| A2:sessw0.5 | 0 / 20,379 / 105,693 | 0 / 1 / 3 | 100.0 | 100.0 | 0.0 | 0 |
| A2:fitw0.5 (list at 117,760) | 7,781 / 32,294 / 102,083 | 21 / 79 / 100 | 83.3 | 98.6 | 0.0 | 0 |
| A2:msg0w0 | 7,912 / 27,417 / 27,417 | 34 / 100 / 100 | 60.0 | 89.9 | 1.4 | 70 |
| A2:fitw0 (list at 117,760) | 7,912 / 31,288 / 99,447 | 34 / 100 / 79 | 83.9 | 98.3 | 0.3 | 0 |
| A3:fit (list at 117,760) | 7,801 / 32,333 / 106,579 | 15 / 63 / 86 | 74.0 | 98.0 | 0.3 | 1192 |
| A3:fitw0.5 (list at 117,760) | 7,781 / 32,294 / 106,572 | 21 / 79 / 89 | 74.6 | 98.9 | 0.0 | 1570 |
| A3:fitw0 (list at 117,760) | 7,912 / 31,288 / 106,572 | 34 / 100 / 68 | 74.6 | 98.6 | 0.3 | 3347 |

Per-category and per-governance summaries are in each `runs/arms/stage2_final/<dataset>_<arm>.json`, and the same
tables per budget, with McNemar counts, in `compare_<dataset>.md`.


## Granularity: do InvMem-sized chunks help the reader? (2026-11-01)

**Question.** A2 `fitw0` beats A1 on evidence recall at 8,192 tokens on BEAM 100K (76.2 against 68.7), yet the
local reader scores them the same (Tier 1, 100 stratified questions, `--limit 100 --seed 1`: A1 40.1, `fitw0` 38.1,
difference −2.0 [−8.9, +5.0]). Hypothesis: item granularity. InvMem cuts long messages into 320-token chunks with 40
overlap, so a tight budget holds many short snippets; `fitw0` returns whole messages (at 8k on BEAM the fit ladder
falls back to single messages, so no windows), some of them thousands of tokens long.

**Variant `fitw0c320`** (`tam/arms/chunked.py`, `--chunk-variants`). Everything of `fitw0` except the unit:

* every message longer than 320 InvMem tokens is split exactly as InvMem's `split_memory_text` does
  (`memory_store.py:157-176`). InvMem's tokens are `chunking.TOKEN_PATTERN` matches (ASCII words, single CJK
  characters, single punctuation marks), not o200k tokens; a chunk is the original text from its first token to its
  last, windows of 320 tokens moved by 280. The unit test checks the chunker against InvMem's own function (and the
  token windows of `chunking.chunk_document`) on synthetic text, and it matches InvMem on every message of both
  datasets (0 mismatches in 11,682);
* each chunk is embedded as its own text (document, no instruction, as InvMem embeds it) through the shared cache:
  BEAM 100K splits 2,905 of 5,800 messages into 10,011 chunks (9,901 distinct texts, embedded in 533 s at 20/s);
  LoCoMo-Refined has no message over 320 tokens, so nothing was embedded and its units are its messages;
* ranking: vectors only, exact cosine over the user's units (whole short messages and chunks), top 200;
* items: A2's assembler unchanged (`fit` ladder, ±1 same-session neighbours, now neighbouring chunks). Consecutive
  chunks of one message in a window print once, as the text they span. Each line keeps its date prefix, and a chunk
  that starts inside a message gets its speaker prefix back ("Assistant: ...");
* evidence: a chunk counts as its message, as A1's chunks do.

`msg0w0c320` (single chunks in vector order, no windows) is reported for Tier 0 only. A second A1,
`A1:missing=embed` (`--a1-also embed`), runs InvMem's exact recipe now that the chunk vectors are cached (43 more
texts embedded); the Stage 2 A1 gave chunks their whole message's vector.

```
.venv/bin/python runs/arms/granularity/embed_chunks.py beam_100k        # 9,901 chunk texts into the cache, once
.venv/bin/python scripts/compare_arms.py beam_100k locomo_refined --arms A1,A2 --variants fitw0 \
    --chunk-variants fitw0c320,msg0w0c320 --a1-also embed --max-uncached 300 --dump-items --out runs/arms/granularity
.venv/bin/python runs/arms/granularity/analyse_tier0.py                 # chunk vs fitw0, categories
.venv/bin/python scripts/tier1.py --dataset beam_100k --budgets 8192 --limit 100 --seed 1 --arm A2fitw0c320 \
    --items 'runs/arms/granularity/items/A2_fitw0c320@{budget}_beam_100k.jsonl' \
    --out runs/tier1/granularity_beam_100k_A2fitw0c320
```

The run reproduces Stage 2: A1's and `fitw0`'s item files are byte-identical to `runs/arms/t1items/items/`.

**Tier 0 v2, BEAM 100K** (n = 355 questions with evidence; recall within the budget, and the paired difference in
points [95% interval]; all-evidence rate; median items and tokens the reader reads at 8k):

| arm | 8,192 | 32,768 | 117,760 | all-ev 8k / 32k / 117k | items / tokens at 8k |
|---|---:|---:|---:|---:|---:|
| A1 (Stage 2: whole-message vectors for chunks) | 68.7 | 85.1 | 85.1 | 54.9 / 71.5 / 71.5 | 38 / 8,072 |
| A1 exact (`A1:missing=embed`), vs A1 | 64.8, −3.9 [−5.9, −1.9] | 84.1, −1.0 [−2.3, +0.2] | 84.1, −1.0 | 51.0 / 71.0 / 71.0 | 37 / 8,075 |
| A2 `fitw0`, vs A1 | 76.2, +7.5 [+4.7, +10.4] | 89.6, +4.5 [+2.8, +6.4] | 98.3, +13.1 [+10.6, +15.8] | 62.3 / 77.5 / 94.4 | 34 / 7,912 |
| **A2 `fitw0c320`**, vs A1 | 73.6, +4.9 [+1.9, +7.9] | 88.2, +3.1 [+1.7, +4.5] | 94.5, +9.4 [+7.3, +11.6] | 60.0 / 75.5 / 84.5 | 45 / 8,081 |
| `fitw0c320` vs `fitw0` | −2.6 [−4.8, −0.6] | −1.4 [−2.8, −0.1] | −3.8 [−5.1, −2.4] | −2.2 / −2.0 / −9.9 | |
| A2 `msg0w0c320`, vs A1 | 73.6, +4.9 [+1.9, +7.9] | 84.9, −0.2 [−1.7, +1.3] | 84.9, −0.2 | 60.0 / 72.7 / 72.7 | 45 / 8,081 |

What the 8k prefix holds (BEAM 100K, mean over the 355 questions; `prefix_stats.py`): A1 37.6 items from 29.6
distinct messages (median item 233 tokens, largest 396); `fitw0` 38.3 items, all single messages (at 8k the fit
ladder never fits a window), median 69 tokens but p90 769 and largest 4,009; `fitw0c320` 47.3 items from 38.7
messages, median 96, largest 459. So chunking does what the hypothesis says to the shape of the context (a quarter
more items, no item over 459 tokens), and at 8k `fitw0c320` is also single units (identical to `msg0w0c320`). By
category at 8k, chunks help summarization (24.3 → 29.9; A1 30.4) and information extraction (79.2 → 82.9) and hurt
preference following (88.9 → 75.2), instruction following (86.7 → 79.2) and event ordering (49.1 → 39.4). At 117,760
chunk-sized windows fill the 100-item cap with half the text (51,851 tokens against 99,447) and lose 9.9 points of
all-evidence.

**LoCoMo-Refined** has no message over 320 InvMem tokens, so `fitw0c320` is `fitw0` there: its item files are
byte-identical at every budget (95.7 / 97.2 / 97.2, +2.2 [+1.3, +3.2] over A1 at 8k), and its 200 Tier 1 answers
are `fitw0`'s, from the call cache (54.0 against A1 53.0, +1.0 [−5.0, +7.0]; McNemar 21/19, p = 0.87). Single
units without windows (`msg0w0c320` = `msg0w0`) lose 3.8 points to A1 there: on LoCoMo the windows are the lever.

**Tier 1, BEAM 100K at 8,192** (the same 100 questions, `--limit 100 --seed 1`; local reader qwen3:30b-a3b, judge
qwen3:14b; score 0-100; paired bootstrap over questions, 10,000 resamples; `runs/tier1/granularity_beam_100k_A2fitw0c320/`):

| arm | score | evidence in context | items kept | vs A1 [95% CI] | vs `fitw0` [95% CI] |
|---|---:|---:|---:|---:|---:|
| A1 | 40.1 | 69.1 | 37.6 | ref | |
| A2 `fitw0` | 38.1 | 76.1 | 38.5 | −2.0 [−8.9, +5.0] | ref |
| **A2 `fitw0c320`** | **41.8** | 76.4 | 48.0 | +1.7 [−2.4, +6.2] | +3.6 [−2.7, +10.3] |

Against `fitw0`, the chunk variant scores higher on 15 questions, lower on 17 and the same on 68 (no prompt is
identical). By category (11 or 12 questions each) the largest moves are information extraction +18.0
[−10.6, +48.5], knowledge update +18.2 [−18.2, +54.5], summarization −8.6 [−22.7, +5.0], instruction following −9.1
[−27.3, 0.0] and event ordering −4.5 [−9.7, −0.1].
The gain is not where the hypothesis puts it (`analyse_tier1.py`): on the 71 questions whose `fitw0` prefix holds a
message over 1,000 tokens, chunking moves the score by +1.0 [−5.4, +8.0]; on the 29 without one, +10.0 [−4.3, +24.9].
Judge parse failures (scored 0) are 2, 2 and 1 for the chunk variant, `fitw0` and A1.

**Verdict.** Granularity does not explain the tie. InvMem-sized chunks give the reader what the hypothesis asks
for (47 short snippets instead of 38 messages, none over 459 tokens) at the cost of 2.6 points of evidence recall at
8k against `fitw0` (still 4.9 above A1), and the local reader's score moves by +3.6 [−2.7, +10.3] against `fitw0`
and +1.7 [−2.4, +6.2] against A1: within noise both ways, with 15 questions up and 17 down, and no concentration on
the questions where `fitw0` spends its budget on long messages. On LoCoMo the variant is `fitw0` exactly. The
evidence gap Tier 0 measures (76 against 69 in the reader's context) is not turning into answers for this reader at
8k whatever the item size, so the next lever is the reader side (the paid reader in Stage 4, and the categories where
every arm scores near 10: contradiction resolution and event ordering), not chunking. Keep `fitw0` as the gate arm:
at AML's 117,760 chunking costs 3.8 points of recall and 9.9 of all-evidence. A side result: InvMem's exact recipe
(true chunk vectors, `A1:missing=embed`) is 3.9 points *below* the A1 Stage 2 used at 8k on BEAM, so the Stage 2
deviation favoured A1 and A2's margins over InvMem's real recipe are larger than the tables above show.

Files: `runs/arms/granularity/` (`compare_<dataset>.json/.md`, per-arm rows, `items/`, `tier0_extra.json`,
`prefix_stats_8192.json`, `tier1_breakdown.json`, logs), `runs/tier1/granularity_beam_100k_A2fitw0c320/` and
`runs/tier1/granularity_locomo_refined_A2fitw0c320/` (with `compare_vs_A1.json`, `compare_vs_A2fitw0.json`). Wall
clock: embedding 9 min, Tier 0 both datasets 2.6 min, Tier 1 BEAM 46 min, Tier 1 LoCoMo 3 s (all cached).
