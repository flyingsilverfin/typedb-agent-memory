# Stage 3: does the typed governance layer improve answers?

Stage 3 asks whether typed memories with validity, supersession, conflict and retraction, resolved by code,
improve answers on the questions they target (knowledge updates, contradictions, dates) without harming the rest.
**Phase A** (this document) is the smallest offline check before any service change: the design, a prototype of
the extractor, resolver and renderer, an extraction run over a small sample, a 50-memory precision check, and a
plumbing smoke at answer level. Nothing in `tam/service`, `schema/` or the arms changed; schema changes are
proposed below.

```
.venv/bin/python -m pytest tests/test_typed_resolve.py tests/test_typed_render.py -q        # no model, < 1 s
.venv/bin/python scripts/typed_sample.py --users beam_100k:conv-3,beam_100k:conv-1,longmemeval_s:q368
.venv/bin/python scripts/typed_review.py > runs/typed/sample/review.md                     # precision sample
.venv/bin/python scripts/typed_smoke.py build && .venv/bin/python scripts/typed_smoke.py run \
    && .venv/bin/python scripts/typed_smoke.py report
```

| Piece | What it does |
| --- | --- |
| `tam/typed/extract.py` | Prompt, JSON schema, validation and the echo guard. One Add + the user's current keys in, statements out |
| `tam/typed/resolve.py` | The resolver: pure code over an in-memory store (dataclasses) that mirrors `schema/memory.tql` |
| `tam/typed/render.py` | Current-state lines for a question, and `prepend` onto an arm's item list within the budget |
| `scripts/typed_sample.py` | Extract and resolve every Add of a few users; replies cached per Add, so reruns re-resolve for free |
| `scripts/typed_review.py` | The stratified precision sample with each memory's source messages; all supersessions and conflicts |
| `scripts/typed_smoke.py` | Tier 1 at 8,192 tokens: A2 `fitw0` items with and without current-state lines |
| `scripts/typed_calibrate.py` | B0: cosine of every judged link, and the "same thing?" threshold curve |
| `scripts/typed_review_blind.py` | B0: a blind review set (new sample + Phase A controls, shuffled, renamed) and its key |
| `scripts/typed_pairs.py` | B0: were the statement pairs behind the BEAM contradiction questions linked? |
| `scripts/typed_b1.py` | B1: extraction over all BEAM 100K users, items, timeline lines, Tier 1 for both arms, paired report; resumable |
| `scripts/typed_p2.py` | P2: gpt-4o-mini extraction (prompt v4), A2 fitw0 items at 117,760, v3c and v4t lines, the reader through the OpenAI Batch API into the Tier 1 cache, the local judge, the paired report; resumable |
| `scripts/typed_p2_pairs.py`, `scripts/typed_p2_blind.py` | P2: pair recall with the real tags and the v4t floor; the blind 40-memory review (30 P2 + 10 local controls) |
| `tam/typed/tagged.py` | P2: real-tag sets and the E / T / H neighbour matrices (tam/tags scoring, read-only) |
| `runs/typed/` | `sample/` (Phase A, config v1), `b0/sample/` (v2), `b02/v3a/`, `b02/v3b/`, `b02/v3c/` (B0.2 and v3c, one shared model pass), each round's `review_blind.md`, `labels_blind.json`, `blind/key.json`; smokes in `smoke/`, `b0/smoke_dedup/`, `b02/smoke_v3a/`, `b02/smoke_v3b/`, `b02/smoke_v3c/` |

## P2: the real model (gpt-4o-mini) for extraction and reading, at AML's budget (pre-registered success not met)

**Pre-registered success not met.** Stage 3 re-run with AML's real model (gpt-4o-mini-2024-07-18) as extractor
and reader at AML's budget (117,760 tokens), on all 400 BEAM 100K questions and 128 LongMemEval-S questions (78
knowledge-update, 50 no-harm), judge local; $18.94 of the $20 budget.

* **Neither typed arm passes.** v4t (tag-group lines, primary): target +3.5 points [−0.7, +7.8] on 238 questions,
  no harm +1.1 [−2.4, +4.7] on 290. v3c (B1's slot timelines): target +2.6 [−2.0, +7.1], no harm +0.1 [−3.5,
  +3.6]. All four point estimates are positive; the target gain is the size B1 saw with local models (+3.3).
* **Contradictions are the one clear gain** (BEAM +5.6 [+1.9, +9.4] v4t, +6.2 [+2.5, +10.0] v3c): with both sides
  in one line, gpt-4o-mini states the user's own claim and earns partial credit, though it never says "you said
  both". Knowledge updates +4 to +8 (n.s.); temporal and event ordering flat; preferences −5 to −7 on BEAM.
  **Abstention is no longer hurt** (BEAM +5 / +10, against −10 with B1's local reader).
* **v4t's no-harm miss comes from AML's 100-item cap on LongMemEval-S**: ten line items push ten items, and with
  them labelled evidence, out of full lists (evidence in context 0.992 → 0.928). Exploratory, after the results:
  the same lines as one item keep the evidence; then LongMemEval-S no harm is +2.0 and, pooled with BEAM, target
  +4.4 [+0.1, +8.6], no harm +2.1 [−1.1, +5.5]. Post hoc, to be confirmed on fresh questions.
* **gpt-4o-mini is not a better extractor here**: 30% fewer, shorter memories at $0.00091 per Add, about as precise
  as the local model on a blind 30-memory check (43–50% correct, 13–17% wrong; local 38% / 14%). Its `tags` are
  weak (generic words, numbers dropped): with them H reaches r@1 0.388 / MRR 0.518, short of T1's bar (0.55 / 0.65)
  and no better than tags derived in code, so v4t's pre-registered selection grouped by derived tags.

### Pre-registration (written 2026-11-01 18:44 UTC, before any P2 Tier 1 answer was read; only a 2-question plumbing batch was in flight)

* **Arms**, all at AML's reader budget of 117,760 o200k tokens: **A2 fitw0** (the baseline: the Stage 2 arm's
  items, the 355 dumped BEAM questions plus 45 rebuilt, and the LongMemEval-S questions likewise); **+ v3c** (B1's
  top-10 slot timelines); **+ v4t** (top-10 tag-group lines: each of the memories nearest the question with its top
  3 neighbours by H at or above a floor, in the order said, labelled by shared tags). Lines take their budget from
  the end of the A2 list (`render.prepend`). The v4t tag variant and floor are fixed on the odd BEAM users by the
  rule in `scripts/typed_p2_pairs.py` (largest floor keeping 90% of the pairs joined with no floor) before any
  answer is read.
* **Models**: extraction and reading by gpt-4o-mini-2024-07-18 at temperature 0 (extraction: prompt v4 = v3 +
  `tags`, strict JSON schema, one call per Add; reading: AML's templates and max_tokens, through the OpenAI Batch
  API with the request bodies the synchronous reader sends, answers put in the Tier 1 call cache); judge qwen3:14b
  on the Mac (local stand-in for AML's Qwen3-14B), thinking off; embeddings qwen3-embedding:0.6b, local and cached
  (AML's text-embedding-v4 is not available to us).
* **Questions**: BEAM 100K, all 400. LongMemEval-S: the 78 knowledge-update questions and a no-harm sample of
  **50** other questions (a seeded shuffle of the 422 others, seed 0, its first 50; their 50 users are extracted
  like the 78). The brief asked for 100; the extra 50 users' extraction (about $2.5) does not fit the $20 budget
  next to three arms on BEAM at 117,760 (about $9 at the Batch price), so the sample is 50.
* **Sets**: **target** = BEAM knowledge_update 40 + contradiction 40 + temporal 80 (temporal_reasoning and
  event_ordering) + LongMemEval-S knowledge-update 78 = 238 questions. **No harm** = the other 240 BEAM questions +
  the 50 LongMemEval-S sample = 290.
* **Success, per typed arm against A2 fitw0** (paired bootstrap over questions, 10,000 resamples, seed 0, scores as
  points of mean s_i): the target gain's 95% interval lies above 0, **and** the no-harm interval's lower end is not
  below −2 points. v4t is the primary arm; v3c is the B1 replication with the real models; no correction for the
  two comparisons. v3c is dropped on LongMemEval-S first if the budget runs short (the brief's order); its sets are
  then BEAM-only (160 target, 240 no harm), and a LongMemEval-S run of v3c, if budget remains, is reported as a
  secondary pooled analysis.
* **Reported besides** (not part of the criterion): each dataset alone, every BEAM ability and LongMemEval-S
  category, abstention (BEAM's 40 and the LongMemEval-S `_abs` questions in the sets), evidence in context.

### Run and cost

```
TAM_OPENAI_API_KEY="$(cat var/secrets/openai_api_key)" .venv/bin/python scripts/typed_p2.py pilot      # 2 BEAM users
TAM_OPENAI_API_KEY=... .venv/bin/python scripts/typed_p2.py extract --noharm 50 --limit 19   # 148 users, resumable
.venv/bin/python scripts/typed_p2.py items && .venv/bin/python scripts/typed_p2_pairs.py     # items at 117,760; pairs, v4t floor
.venv/bin/python scripts/typed_p2.py lines                                                     # v3c and v4t lines, prepended
TAM_OPENAI_API_KEY=... .venv/bin/python scripts/typed_p2.py read                               # reader via the Batch API -> Tier 1 cache
.venv/bin/python scripts/typed_p2.py judge --wait && .venv/bin/python scripts/typed_p2.py report   # local judge, paired report
.venv/bin/python scripts/typed_p2_blind.py make|score; .venv/bin/python scripts/typed_p2.py xcompare|moved
.venv/bin/python scripts/typed_p2.py lines1     # exploratory: v4t's lines as one item (LongMemEval-S)
```

Outputs in `runs/typed/p2/`: `stores/<user>/` (replies, store dumps), `items/` (the arms' item lists),
`lines_<ds>.jsonl`, `pairs/`, `blind/`, `batches.jsonl` and `batch_keys/` (every reader batch and its call-cache
keys), `t1_<ds>/` (Tier 1 rows), `report.json` / `report.md` (pre-registered), `report_explore_lme.*` (the
one-item arm), `moved_<arm>.md`, `extract_compare.json`, `STAGE3_prereg_snapshot.md` (this file as pre-registered).

| Step | Calls | Tokens (prompt / of which cached / completion) | USD (tag) |
| --- | ---: | --- | ---: |
| Extraction, BEAM 100K, 20 users (incl. the 2-user pilot) | 1,031 | 6,210 / ≈ 3,000 / 348 per call | 0.94 |
| Extraction, LongMemEval-S, 78 knowledge-update users | 4,796 | 6,339 / ≈ 3,000 / 319 per call | 4.37 |
| Extraction, LongMemEval-S, 50 no-harm users | 3,093 | 6,347 / ≈ 3,000 / 316 per call | 2.81 |
| Extraction, all (+1 schema check) | 8,921 | 56.4M / 27.6M / 2.87M | **8.12** (p2-extract) |
| Reader, BEAM 100K, 3 arms × 400 | 1,200 | 118.7M / 0 / 70K (99K per prompt) | 8.92 |
| Reader, LongMemEval-S, 3 arms × 128 (incl. 8 calls redone, see caveats) | 393 | 18.8M / 0 / 5.2K (49K per prompt) | 1.42 |
| Reader, LongMemEval-S, exploratory one-item v4t, 128 | 128 | 6.4M / 0 | 0.48 |
| Reader, all (Batch API, half price) | 1,721 | 143.9M / 0 / 80K | **10.82** (p2-read) |
| **P2 total** | | | **18.94** of the $20 budget |

Extraction ran synchronously through `tam.models._post` (tam.spend logged and capped every call), 8 users in
flight, 2.9–3.3 s per call (median), no model errors, 0 invalid JSON, 0 replies at the 3,000-token cap; 49 + 472 + 277
Adds without a user message got no call, as in B1 (135 calls of 5 no-harm users were first refused by the
script's own step limit, which counts input at the uncached price, and were made on a rerun before any lines were
read; see caveats). About half of every prompt was a cache hit (the 3,900-token system
prompt and examples), which put the extractor at **$0.00091 per Add** on both datasets.
Wall clock: 2.7 min pilot, 49 min for BEAM + 78 users, 24 + 4 min for the 50 no-harm users. The reader ran through
the **OpenAI Batch API** (half the price; the synchronous reader would have cost $21.6 for the same calls, more
than the budget): the request bodies are exactly the ones `tam/tier1` sends (`OpenAICompat`), each answer was put
in the Tier 1 call cache under the key the synchronous reader would use, and the judge phase then ran Tier 1 with a
reader that can only read that cache. The Batch path does not go through `_post`, so `scripts/typed_p2.py` does
what the guard does: it checks the shared cap and P2's own budget (with every in-flight batch's upper-bound
estimate) before each submission and appends one row per answer to `var/spend/usage.jsonl` (tag p2-read, the
batch price, the batch id); a reconciliation against the API's batch list (before the exploratory batch) found 19
completed batches, 1,593 answers, all ingested and logged, and no batch missing from the ledger. 19 further
submissions were refused by the organisation's 20M enqueued-token limit (two 9M-token batches in flight) and
resubmitted; refused batches cost nothing. A batch of 82–188 calls took 2–4 minutes, so all reading took 37 min
for BEAM and 8 min for LongMemEval-S. Judging was the slow part: the local judge (2 calls in flight, the Mac shared
with P1) took 19:06 to 02:05 UTC for BEAM's three arms, including a 68-minute power-guard pause (battery 9%), and
6 minutes for LongMemEval-S (mostly cached verdicts).

### Extraction with gpt-4o-mini (prompt v4) against the local extractor

Prompt v4 is prompt v3 plus a `tags` field (3–6 lowercase tags naming the specific thing and the attribute,
numbers inside names, reuse of the tags now shown on every KNOWN KEYS line) and OpenAI's strict schema (every
object closed, the examples serialised in the schema's property order). Same resolver and "same thing?" check as
v3c. On the same 20 BEAM 100K users (`scripts/typed_p2.py xcompare`, `runs/typed/p2/extract_compare.json`):

| BEAM 100K, 20 users | gpt-4o-mini, v4 (P2) | qwen3-30b, v3 (B1) |
| --- | ---: | ---: |
| calls; prompt / completion tokens per call | 1,031; 6,210 / 348 | 1,033; 5,554 / 605 |
| statements per call (before the code-side filters) | 3.6 | 5.3 |
| memories (current) | 2,963 (2,540) | 4,106 (3,425) |
| memories per user; distinct slots per user | 148; 109 | 205; 129 |
| preferences / events / never-claims / past statements | 115 / 94 / 79 / 60 | 897 / 264 / 55 / 228 |
| explicit times kept | 313 | 817 |
| restatements merged; "same thing?" variants opened | 501; 424 | 791; 501 |
| supersession / conflict links (not used by v3c or v4t) | 355 / 95 | 370 / 103 |
| dropped by code: echoes / requests / assistant-only; re-attached | 137 / 78 / 37; 24 | 432 / 164 / 2; 16 |

gpt-4o-mini writes 30% fewer, shorter statements: far fewer preferences (115 against 897; the local model stored
many "wants to ..." intents as preferences) and events, more never-claims, and it echoes the key list a third as
often. It cites an assistant message more often (37 statements dropped for assistant-only evidence, against 2).
On LongMemEval-S it stored 163 memories per user (12,863 for the 78 KU users, 7,994 for the 50 others).

**Blind precision check** (`scripts/typed_p2_blind.py`, `runs/typed/p2/blind/`): 30 P2 memories (3 from each of 5
BEAM and 5 LongMemEval-S users, seeded, stratified by kind) mixed with 10 memories of the local extractor already
labelled in B0.2 (prompt v3), shuffled and renamed, no tags or versions shown; two annotator agents, B0.2's rubric.
They agree on 36 of 40 labels and on 8 and 9 of the 10 controls' B0.2 labels.

| | Correct | Partly | Wrong | Trivial |
| --- | ---: | ---: | ---: | ---: |
| P2 gpt-4o-mini, 30, annotator A / B | 15 / 13 (50% / 43%) | 10 / 13 | 5 / 4 (17% / 13%) | 6 |
| P2, stricter label of the two | 13 (43%) | 12 | **5 (17%)** | 6 |
| local controls (B0.2 v3), 10, A / B | 4 / 3 | 4 / 5 | 2 / 2 | 2 |
| B0.2 local extractor, fresh 50 (for reference) | 38% | 48% | 14% | 6 |

The real model is **not more precise** than the local stand-in: about 45% fully correct and 13–17% wrong on 30
memories, against 38% / 14% for the local extractor in B0.2 (intervals of ±15 points at this n). The wrong ones:
two questions written up as facts ("do I need to inform the beneficiaries?" stored as a preference), a pasted
interview transcript taken as the user's own life, a cited message that does not say the fact (a formatting
instruction cited for "12 of 15 sections drafted"), and a fact under an unrelated key (`movie_memory` for a lunch).
Error tags: key too generic 6–7, wrong time 3–4, compound value 3, request as fact 2. Six of the 30 are trivial
help-request intents ("would love to try on hats").

**Tags.** 3.2 tags per memory (2,028 of 2,963 BEAM memories have exactly 3). On the 30 sampled memories one annotator
agent judged the tag sets 7 good, 15 partly, 8 poor: 17 use generic words that would match unrelated memories
("event", "memory", "sessions", "reading"), 10 name no attribute, 4 do not name the specific thing. gpt-4o-mini also
drops the numbers it was told to keep: sprint 1 and sprint 2 are both tagged `sprint`.

### Key quality with the real tags (BEAM 100K's 80 labelled pairs)

`scripts/typed_p2_pairs.py` (`runs/typed/p2/pairs/`), T1's method on the P2 stores: rank of the other side of a
knowledge-update or contradiction pair in a memory's neighbour list, any side, 10 tie-break seeds, denominator all 80
pairs (77 covered: a memory on each side). H = 0.5 E + 0.5 T as T1; "real" = the model's tags (each as a phrase plus
its words), "pseudo" = T1's derived tags (key words + text nouns) on this extraction.

| Score | r@1 | r@5 | r@10 | MRR | KU r@1 / MRR | CR r@1 / MRR |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| K: same slot (exact keys; shares a slot at all: 31/80) | 0.287 | 0.384 | 0.388 | 0.332 | 0.38 / 0.45 | 0.19 / 0.22 |
| K+T: slot, then cosine | 0.367 | 0.662 | 0.713 | 0.495 | 0.50 / 0.61 | 0.23 / 0.38 |
| T: text cosine | 0.350 | 0.637 | 0.688 | 0.482 | 0.55 / 0.64 | 0.15 / 0.32 |
| E real tags | 0.385 | 0.688 | 0.750 | 0.518 | 0.44 / 0.56 | 0.33 / 0.48 |
| **H real tags (pre-registered primary)** | **0.388** | 0.662 | 0.762 | **0.518** | 0.47 / 0.59 | 0.30 / 0.44 |
| H real tags + key words | 0.388 | 0.675 | 0.738 | 0.524 | 0.47 / 0.59 | 0.30 / 0.46 |
| H real tags + key words + text nouns | 0.438 | 0.713 | 0.750 | 0.554 | 0.55 / 0.64 | 0.33 / 0.47 |
| H pseudo tags (T1's recipe on this extraction) | 0.417 | 0.700 | 0.762 | 0.543 | 0.55 / 0.62 | 0.28 / 0.46 |
| *T1, B1's local extraction: T / H pseudo* | *0.350 / 0.490* | | | *0.506 / 0.600* | | |

**The real tags miss T1's bar** (H r@1 ≥ 0.55 and MRR ≥ 0.65): 0.388 / 0.518, and they do not beat the free
pseudo-tags on the same extraction (H real − H pseudo: MRR −0.025 [−0.087, +0.040], r@1 −0.030 [−0.130, +0.075]),
nor clearly text cosine (H real − T: MRR +0.037 [−0.018, +0.095]). Adding key words and text nouns to the real tags
gets back to the pseudo level (+0.011 [−0.032, +0.056] MRR). Tags still find contradictions better than keys or
cosine (CR r@1 0.30–0.33 against 0.15–0.23), as in T1. The whole table sits lower than T1's because this
extraction's memories are fewer and its pairs harder to link under every score (pseudo-tag H 0.543 here against
0.600 on B1's stores). So the `tags` field, as gpt-4o-mini fills it, adds nothing over tags derived in code.

**v4t settings** (fixed on the odd users before any answer was read): the tag variant with the best odd-user MRR is
**pseudo** (0.580; real+text 0.570, real+key 0.557, real 0.507), so v4t groups by T1's derived tags, not by the
model's; the floor is **H ≥ 0.55** (the share of odd-user pairs joined among a memory's top-3 neighbours is 0.675
with no floor, 0.625 at 0.55, 0.600 at 0.60, below 90% of 0.675 from 0.60 on), k = 3. At that floor a memory has
1.9 neighbours on average (530 of 2,959 BEAM memories none, 1,418 three). The lines: v3c 342 tokens per BEAM
question (277 on LongMemEval-S), v4t 1,077 (583); prepended, they leave 86.3 items of A2's 79.2 on BEAM (lists below
the budget gain the lines without losing items) and 99.8 of 100 on LongMemEval-S (the 100-item cap: 10 lines push
out the last 10 items).

### Tier 1 results (paired, 10,000 bootstrap resamples over questions, seed 0)

Reader gpt-4o-mini-2024-07-18 at 117,760 tokens, judge qwen3:14b (local). The budget allowed all three arms on
both datasets, so v3c's sets are the pooled ones too. Judge-parse errors: 9 (A2), 8 (v4t), 10 (v3c), all on BEAM,
scored 0 as in Tier 1; no reader errors. Rows: `runs/typed/p2/t1_<ds>/`; tables:
`runs/typed/p2/report.md`.

**Pre-registered sets (both datasets pooled)**

| Arm | Set | n | A2 fitw0 | + lines | Difference [95% CI], points | better / worse / same |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **v4t** (primary) | **target** | 238 | 31.0 | 34.5 | **+3.5 [−0.7, +7.8]** | 42 / 26 / 170 |
| | **no harm** | 290 | 44.7 | 45.8 | **+1.1 [−2.4, +4.7]** | 33 / 26 / 231 |
| | all | 528 | 38.5 | 40.7 | +2.2 [−0.5, +5.0] | 75 / 52 / 401 |
| | abstention | 51 | 27.4 | 29.4 | +2.0 [−9.8, +15.7] | 6 / 5 / 40 |
| **v3c** | **target** | 238 | 31.0 | 33.6 | **+2.6 [−2.0, +7.1]** | 39 / 24 / 175 |
| | **no harm** | 290 | 44.7 | 44.8 | **+0.1 [−3.5, +3.6]** | 28 / 27 / 235 |
| | all | 528 | 38.5 | 39.8 | +1.2 [−1.6, +4.0] | 67 / 51 / 410 |
| | abstention | 51 | 27.4 | 33.3 | +5.9 [−5.9, +17.6] | 7 / 4 / 40 |

**Verdict: neither arm meets the pre-registered success.** For v4t the target interval includes 0 and the no-harm
interval reaches −2.4; for v3c both fail. Without the questions that have a judge-parse error in either arm the
numbers barely move (v4t target +3.7 [−0.8, +8.2], no harm +1.1 [−2.3, +4.7]).

**By dataset and ability** (difference [95% CI], points; A2 fitw0's score in brackets after the name)

| Set | n | v4t | v3c |
| --- | ---: | ---: | ---: |
| BEAM 100K all (A2 32.4) | 400 | +2.1 [−0.2, +4.5] | +1.1 [−1.3, +3.6] |
| BEAM target (15.5) | 160 | +2.1 [−0.9, +5.2] | +0.2 [−2.9, +3.2] |
| BEAM no harm (43.6) | 240 | +2.2 [−1.0, +5.5] | +1.8 [−1.8, +5.4] |
| knowledge_update (30.0) | 40 | +4.4 [−5.0, +13.8] | −2.5 [−12.5, +5.0] |
| **contradiction_resolution (10.6)** | 40 | **+5.6 [+1.9, +9.4]** | **+6.2 [+2.5, +10.0]** |
| temporal: temporal_reasoning (13.8) | 40 | −1.2 [−7.5, +5.0] | −3.8 [−11.2, +2.5] |
| temporal: event_ordering (7.5) | 40 | −0.3 [−3.2, +3.1] | +0.8 [−1.7, +3.2] |
| abstention (27.5) | 40 | +5.0 [−7.5, +20.0] | +10.0 [−2.5, +22.5] |
| information_extraction (63.1) | 40 | +4.3 [−1.9, +12.4] | +2.7 [−6.7, +12.5] |
| instruction_following (39.4) | 40 | +5.0 [−0.6, +13.1] | +5.0 [+0.0, +12.5] |
| multi_session_reasoning (40.2) | 40 | +3.7 [−0.1, +9.0] | −0.5 [−6.6, +5.9] |
| preference_following (71.2) | 40 | −5.0 [−11.2, +0.0] | −6.9 [−15.0, +0.0] |
| summarization (20.1) | 40 | +0.1 [−6.0, +5.8] | +0.5 [−5.2, +5.9] |
| LongMemEval-S all (A2 57.8) | 128 | +2.3 [−6.2, +10.9] | +1.6 [−7.0, +10.2] |
| LongMemEval-S knowledge-update, target (62.8) | 78 | +6.4 [−5.1, +17.9] | +7.7 [−3.9, +20.5] |
| LongMemEval-S no-harm sample (50.0) | 50 | −4.0 [−16.0, +8.0] | −8.0 [−20.0, +2.0] |
| of which temporal-reasoning (46.7) | 15 | −20.0 [−40.0, 0.0] | −20.0 [−40.0, 0.0] |
| of which multi-session (27.8) | 18 | +11.1 [−11.1, +33.3] | 0.0 |
| LongMemEval-S abstention (27.3) | 11 | −9.1 [−36.4, +18.2] | −9.1 [−36.4, +18.2] |

Context: on BEAM the lines add items (79.2 → 86.3; most lists end below both the budget and the 100-item cap) and
evidence in context stays 0.983 / 0.982; prompts are 99K tokens in every arm. On LongMemEval-S every A2 list holds
exactly 100 items (49K tokens), so the ten line items push the last ten items out: **evidence in context 0.992 →
0.928**, on 12 of 128 questions; 5 of those got worse under v4t (4 under v3c), none better.

### What moved

* **Contradictions** (+5.6 / +6.2, the only intervals above 0): v4t and v3c both put the never-claim next to the
  statement that contradicts it ("Crystal Wilson started reading 'Elbow Room' by Daniel Dennett ... → has never read
  any books by Daniel Dennett (latest)"; "obtained her OpenWeather API key on 2024-03-10 → has never obtained an API
  key"). gpt-4o-mini still answers one side and never says the user said both, but it now states the user's own
  claim ("No, you have never read any books by Daniel Dennett" instead of "No."; "Yes, you have downloaded Zotero"
  instead of "No"), which BEAM's rubric scores 0.25 instead of 0: all 10 of v4t's gains (11 of v3c's) are 0 → 0.25,
  and one question went 0.25 → 0 in each arm (cover letter: "Yes, you submitted ..." → "No ...").
* **Knowledge update**: v4t 3 better, 1 worse on BEAM (Zotero 52 sources, the 4:30 PM Zoom call, 15 classification
  problems at 80%; lost the $450 gift budget to an older $400); v3c 1 / 2. On LongMemEval-S both arms gain about 7
  points (13 / 8 and 15 / 9 questions better / worse), not significant on 78 questions.
* **Abstention no longer hurts.** B1's local reader lost 10 points on abstention with v3c; gpt-4o-mini gains on BEAM
  (+5.0 v4t, +10.0 v3c; 5 and 6 questions it had answered with an invention are now declined, e.g. "the terms of the
  $10,000 trust have not been specified"), with losses where a related line invites an invented answer ("Shelly
  argued for the utilitarian perspective ..." for a debate never recorded).
* **Preferences** lose 5–7 points on BEAM (0 / 3 and 1 / 4): lines about the topic crowd the answer away from the
  stated preference (Microsoft Word, the library's second floor).
* **LongMemEval-S no harm** (v4t 4 better, 6 worse on 50): three losses lost evidence to the item cap (a chess move
  and a jumpsuit designation, evidence 1.0 → 0; one of a date question's two messages), two are temporal-reasoning
  answers that changed with nothing lost (4 days → 10 days), one is an invented answer to an abstention question
  ("you visited two museums").

### Exploratory, after the results: the lines as one item (not pre-registered)

On LongMemEval-S the loss mechanism is AML's 100-item cap, not the token budget. `scripts/typed_p2.py lines1`
joins v4t's lines into a single item (`A2fitw0v4t1`: one slot instead of ten; the reader sees the same text, since
AML joins items with newlines), read and judged like the other arms (128 calls, $0.48):

| LongMemEval-S, v4t lines as one item | n | A2 fitw0 | + lines (1 item) | Difference [95% CI] | v4t (10 items) |
| --- | ---: | ---: | ---: | ---: | ---: |
| knowledge-update (target) | 78 | 62.8 | 71.8 | +9.0 [−2.6, +20.5] | +6.4 |
| no-harm sample | 50 | 50.0 | 52.0 | +2.0 [−8.0, +12.0] | −4.0 |
| evidence in context | 128 | 0.992 | 0.992 | | 0.928 |

Pooled with BEAM's v4t as run (94 of 400 BEAM lists are at the cap too, but BEAM's evidence in context moved only
0.983 → 0.982), this
gives target **+4.4 [+0.1, +8.6]** and no harm **+2.1 [−1.1, +5.5]**, which would meet both criteria. It is post hoc
(the change was chosen after seeing the LongMemEval-S losses) and must be confirmed on fresh questions before it
counts.

### Reading

* **The typed layer still does not pay at the pre-registered level with AML's models.** The target gain is about
  what B1 measured with local models (+3.5 here, +3.3 in B1; here on 238 questions, n.s.), the no-harm side is
  neutral to slightly positive on BEAM and negative on LongMemEval-S only through item-cap displacement.
* **Where it helps is consistent across the two renderings: contradictions** (+6 points, the only ability whose
  interval clears 0; B1's local reader gained +1.9, n.s.) and, less certainly, knowledge updates and multi-session
  questions. Event ordering and temporal reasoning are not helped by any line format.
* **The real reader is a better partner than the stand-in for one thing: it does not let related lines talk it
  out of abstaining** (abstention +5 to +10 on BEAM, against −10 in B1).
* **gpt-4o-mini is not a better extractor for this layer**: cheaper and briefer, equally precise, and its tags do
  not beat tags derived in code; v4t's gains come from grouping, not from model tags.
* **At AML's budget the gpt-4o-mini baseline is weak on BEAM** (32.4 with 99K-token prompts; B1's local reader
  scored 38.1 on the same arm at 8,192 tokens, same judge). Reader and budget changed together, so this does not
  say which costs the points; how much gpt-4o-mini loses to long context is the question the planned budget check
  should answer, and it may matter more than the typed lines.

**Next step, if Stage 3 continues:** pre-register v4t with the lines as one item on fresh questions (BEAM 1M's
governance questions, or another LongMemEval-S draw), with the same criterion; extraction there costs about
$0.001 per Add, reading about $0.0075 per 100K-token prompt at the Batch price.

### Deviations and caveats

* **Reader through the Batch API.** The brief's route was the synchronous reader (`--reader-api openai`); at
  117,760 tokens BEAM's A2 fitw0 prompts average 99K tokens, so three arms on BEAM alone would have cost about $18
  synchronously. The Batch API halves the price with the same model, request bodies and temperature; the answers
  enter the same Tier 1 call cache, and the guard is reproduced in `scripts/typed_p2.py` (cap and budget checked
  before each submission with an upper-bound estimate, one usage row per answer, a reconciliation against the
  API's batch list at the end). It is the one place where paid calls did not pass through `tam.models._post`.
* **LongMemEval-S no-harm sample 50, not 100**: each LongMemEval-S question is its own user, so a no-harm question
  needs its user extracted (about $0.056 per user); 100 did not fit beside three arms on BEAM, whose A2 fitw0
  prompts at 117,760 average 99K tokens (windows, not the single messages behind Stage 2's 50K estimate).
* **v4t groups by derived tags.** The pre-registered selection on the odd users chose T1's pseudo-tags over the
  model's tags (MRR 0.580 vs 0.570 for real + text, 0.507 for real alone), so the `tags` field reaches the answers
  only through the extractor's KNOWN KEYS lines and the label of a one-memory line.
* **Five no-harm users were first extracted only in part.** The extraction step's own limit (which prices input as
  uncached, so it over-counts) refused 135 calls of 5 users; their stores were complete after a rerun, and their
  lines and the 8 affected reader calls ($0.03) were redone before any of those questions was judged (found by
  the review below).
* **Judge and embeddings are local stand-ins**: qwen3:14b Q4_K_M on Ollama (AML: Qwen/Qwen3-14B unquantised,
  thinking off), shared with P1 on the same Mac; qwen3-embedding:0.6b for the arm's retrieval, the memories and the
  questions (AML's text-embedding-v4 is not available to us). A judge-parse error scores 0 as in Tier 1; the
  report also shows the sets without questions that have an error in either arm.
* **Bootstrap over questions**, not users: BEAM's 400 questions come from 20 users, so the true intervals are
  somewhat wider.
* **Prompt v4's examples** are serialised in the schema's property order (OpenAI emits properties in schema order;
  v3's examples are alphabetical because Ollama's grammar emits them so). The KNOWN KEYS tags add about 650 tokens
  per call (6,210 against 5,554 for v3 on BEAM, partly the tokenizer).
* **Review**: a separate reviewer agent read the P2 code (batch-reader cache-key equivalence with `tam/tier1`, the
  spend path, the renderer, the report's sets, the pair metrics, v3 replay invariance) and found the partial
  no-harm stores above, the error-scoring sensitivity and two latent ledger risks (a retried batch POST could
  create an unlogged twin; mitigated by the reconciliation, which found none); no bug that changes a reported
  number remained.

## Phase A in one paragraph

On 3 users (BEAM 100K conv-3 and conv-1, LongMemEval-S q368; 133 Adds, one extractor call each) the extractor's
memories are mostly true but loosely keyed: of 50 sampled memories 19 are fully correct, 22 true but with a wrong
field, 9 wrong (**38% strict precision, 82% true claims, 18% wrong**). The resolver applied the rule as written,
but because keys are generic it linked unrelated facts: **9 of 41 supersessions are right (22%), and both
conflicts are wrong**; the statement pairs behind the four BEAM contradiction questions were never linked as conflicts. On the 17
governance questions of these users, prepending current-state lines moved knowledge-update answers from 1 of 5
to 4 of 5 correct (two through real supersession chains, one by ranking), left contradictions unchanged (0.06 of
1 on average both ways) and hurt event ordering (BEAM temporal 7.2 to 1.5 points), with evidence-in-context
unchanged (0.85 both). n = 17 is a plumbing check, not a result. (B0 and B0.2 below.) The lever for Phase B is key quality, not scale:
fix the keys (prompt and a code-side "same thing?" check) and gate on supersession precision before spending
70+ Mac-hours.

## B1: v3c timelines on all of BEAM 100K (pre-registered success not met)

B1 ran the typed layer, in its v3c form (prompt v3 extraction, "same thing?" variants, per-slot timelines, no
supersession or conflict decisions at Search), on all 20 BEAM 100K users and all 400 questions, paired against the
same A2 `fitw0` items at 8,192 tokens (`scripts/typed_b1.py`, outputs in `runs/typed/b1/`). Pre-registered success:
a governance gain whose 95% interval is above 0, and a no-harm interval whose lower end is not below −2 points.
**Neither held**: the governance subset gained +3.3 points [−0.8, +7.6] and the other 240 questions +1.4 [−2.9,
+5.8]. All point estimates but abstention, event ordering, summarization and preference following are positive;
only multi-session reasoning (+9.2 [+3.4, +16.5]) clears zero.

### Run

* **Extraction**: 20 users, 1,080 Adds: 71 replies reused from B0.2 (conv-1, conv-3), 47 Adds without a user
  message skipped (no call), **962 new calls**, 0 failed, 6 replies at the 3,000-token cap (salvaged). 5,526 prompt
  + 583 completion tokens per call on average. 15:59 to 21:16 UTC (5.3 h, 19.8 s per call with two in flight; calls
  slowed from about 25 s to 60–130 s for two hours while another job shared the Mac). Store: 4,106 memories, 3,425
  current, 417 new variants opened by the "same thing?" check.
* **Items**: the 355 questions with evidence come from the Stage 2 dump; the 45 without (40 abstention, 4
  summarization, 1 preference) were built with the same arm code, which rebuilt 9 of 9 sampled dumped questions
  identically. Timeline lines: top 10 slot variants by cosine, date order for the 40 event-ordering questions,
  prepended with the budget taken from the end of the list (46.0 items kept on average against 38.3; evidence in
  context 0.755 against 0.762).
* **Tier 1** (phased; reader qwen3-30b, judge qwen3-14b): A2 fitw0 21:16 to 00:27 (100 answers from the Stage 2
  cache), A2 fitw0 + v3c 00:27 to 03:12. Judge parse errors: 9 and 8 (scored 0, as in Tier 1).
* **Power guard**: one pause, 22:20:44 to 23:19:51 UTC (59 min, battery 9% → 80%) during the baseline reader
  phase; both processes resumed and finished without a restart. **Wall clock 11.2 h** (5.3 extraction, 3.2 + 2.75
  Tier 1, including the pause).

### Results (paired, 10,000 bootstrap resamples over questions, seed 0)

| Set | n | A2 fitw0 | + v3c timelines | Difference [95% CI], points | better / worse / same |
| --- | ---: | ---: | ---: | ---: | --- |
| **all** | 400 | 38.1 | 40.2 | +2.2 [-0.9, +5.3] | 72 / 60 / 268 |
| **governance (target)** | 160 | 17.8 | 21.1 | +3.3 [-0.8, +7.6] | 32 / 22 / 106 |
| **other 240 (no harm)** | 240 | 51.6 | 53.0 | +1.4 [-2.9, +5.8] | 40 / 38 / 162 |
| governance: knowledge_update | 40 | 46.9 | 57.5 | +10.6 [-4.4, +25.6] | 8 / 3 / 29 |
| governance: contradiction | 40 | 6.9 | 8.8 | +1.9 [-1.9, +5.6] | 6 / 3 / 31 |
| governance: temporal | 80 | 8.6 | 9.0 | +0.4 [-2.4, +3.4] | 18 / 16 / 46 |

| Ability | n | A2 fitw0 | + v3c | Difference [95% CI] | better / worse / same |
| --- | ---: | ---: | ---: | ---: | --- |
| abstention | 40 | 42.5 | 32.5 | -10.0 [-22.5, +0.0] | 1 / 5 / 34 |
| contradiction_resolution | 40 | 6.9 | 8.8 | +1.9 [-1.9, +5.6] | 6 / 3 / 31 |
| event_ordering | 40 | 8.5 | 5.6 | -3.0 [-6.9, +0.7] | 15 / 16 / 9 |
| information_extraction | 40 | 70.2 | 75.8 | +5.6 [-6.9, +18.8] | 8 / 5 / 27 |
| instruction_following | 40 | 47.5 | 56.2 | +8.8 [-2.5, +20.0] | 7 / 2 / 31 |
| knowledge_update | 40 | 46.9 | 57.5 | +10.6 [-4.4, +25.6] | 8 / 3 / 29 |
| multi_session_reasoning | 40 | 43.2 | 52.4 | +9.2 [+3.4, +16.5] | 11 / 2 / 27 |
| preference_following | 40 | 71.2 | 70.6 | -0.6 [-11.2, +10.0] | 5 / 7 / 28 |
| summarization | 40 | 35.1 | 30.4 | -4.6 [-13.7, +4.5] | 8 / 17 / 15 |
| temporal_reasoning | 40 | 8.8 | 12.5 | +3.8 [+0.0, +8.8] | 3 / 0 / 37 |

### What moved

* **Knowledge update** (+10.6, 8 better, 3 worse): the timelines supply the latest count or amount (165 commits,
  10 cards, 12 books, 12 problems, $8,000, $4,000). The 3 losses picked an older value from a timeline or a second
  slot ($6,200 → $5,000; 5 → 3 interviews; 7 → 5 women).
* **Multi-session reasoning** (+9.2, the only interval above 0) and instruction following (+8.8): facts gathered
  across sessions in one line.
* **Abstention** (−10.0 [−22.5, 0.0], 1 better, 5 worse): related memories make the reader answer a question it
  should decline (e.g. "the format of the virtual therapy sessions": "online via Zoom, as preferred by the user").
  This is the main no-harm risk.
* **Contradiction** (+1.9) and **event ordering** (−3.0): as in the smoke, lines that show both sides of a
  contradiction do not make the reader say so, and date-ordered lines do not help ordering.
* The governance subset is 160 questions from 20 users; its interval is about ±4.2 points, so a gain of the size
  seen (+3.3) would clear zero with about 1.6 times as many questions at the same spread (some 260, e.g. BEAM 100K
  plus part of BEAM 1M). The bootstrap resamples questions, not users, so the true intervals are somewhat wider.

## v3c: per-slot timelines instead of current-state lines (replay only)

v3c reuses the B0.2 extraction (no new model calls) and v3a's store, so the same "same thing?" grouping (variants
`slot#n` at cosine ≥ 0.80), but Search ignores every supersession and conflict decision. For the 10 slot variants
most similar to the question (best cosine of any of their memories), one line lists every value the user gave in
the order they last said it, with dates and explicit starts, and marks the latest; never-claims, yes/no values and
negations appear as their sentence; a many-valued slot lists its items without an order; retracted memories are
left out; event-ordering questions get the lines in the order first said (`render.timeline_lines`,
`scripts/typed_smoke.py --render timeline`, config `v3c`).

```
[Memory timeline] dashboard api: response time ms: 300 (said 2024-04-05) → 250 (said 2024-04-05, latest)
[Memory timeline] user: friend location: Chicago (said 2023-05-24) → suburbs (said 2023-05-27, latest)
[Memory, several values] budget tracker project: flask login integration: Flask-Login (said 2024-04-05); Craig Baker has never actually integrated Flask-Login into the budget tracker project (said 2024-04-05)
```

**Smoke (17 questions, in-sample):** no lines 10.7, v3a 26.7, v3b 26.7, **v3c 26.0**. Knowledge update 4/5 in all
three; contradiction 0.06 in all (and with no lines); temporal 0.07 / 0.04 / 0.04 / 0.02.

| Question | No lines | v3a / v3b | v3c | Why |
| --- | --- | --- | --- | --- |
| KU dashboard API time | 250ms ✓ | 250ms ✓ | 250 ms ✓ | the raw messages already suffice |
| KU commits merged | 150 ✗ | 165 ✓ | 165 ✓ | 165 and 150 sit under two keys (`commit count`, `commits count`); the 165 line ranks first in every rendering |
| KU first-sprint deadline | April 1 ✗ | 2024-04-01 ✗ | 2024-04-01 ✗ | v3c shows `sprint 1: deadline: 2024-04-01 → 2024-04-05 (latest)`, but a second line `portfolio site: sprint 1 deadline: 2024-04-01` (another key) and the raw messages repeat April 1; the reader takes April 1 |
| KU gallery cards | 6 ✗ | 10 ✓ | 10 ✓ | a "10 cards" line in every rendering |
| KU Rachel's move | Chicago ✗ | suburbs ✓ | suburbs ✓ | v3a/v3b: supersession via the echo-guard fix; v3c: the timeline `Chicago → suburbs (latest)` |
| CR Flask routes | Yes ✗ | Yes ✗ | Yes ✗ | the never-claim was not extracted, so no line can show it |
| CR Flask-Login | Yes ✗ | No ✗ | No ✗ | the never-claim is in the lines (a conflict line in v3a/v3b, a two-value line in v3c); the reader switches to "No" instead of saying the user said both |
| CR Bootstrap | No (0.25) | No (0.25) | No (0.25) | both sides are shown in every rendering; the reader answers with one side |
| CR contact-form API | No ✗ | No ✗ | No ✗ | the gold contradiction pairs two statements the extractor never linked or kept together |

So timelines match current-state lines on knowledge updates without any link decision, do no better on
contradictions (the reader picks one side whatever the format), and are slightly worse on event ordering (conv-3
eo:0 0.17 → 0.02, conv-3 eo:1 0.09 → 0.15, conv-1 eo:1 0.03 → 0.00).

**How much harm do v3a's wrong supersessions do?** In current-state lines a superseded memory is no longer a
current line; it appears only as "Earlier: … (replaced …)" inside its successor's line, marked outdated. Of v3a's
13 wrong supersessions:

* **6 mark a value that is still true as replaced**: 4 different things under one key (the 150KB CSS+JS budget
  "replaced" by a 100KB CSS-only budget; the 200KB per-image cap by one profile image's 45KB; the April 2 peer
  review by a separate April 15 one; the 85% function-coverage goal by a 90% module-coverage goal), one where the
  current line understates (Marshmallow 3.19.0 in use → "wants to use Marshmallow"), and one where a true 250 ms
  latency is "replaced" by a test result without it.
* **7 are harmless to the reader**: the current memory says the same thing (1.4 s / 1400 ms; 180KB twice; three
  Python 3.11 ↔ 3.11.2 flips, with another current memory saying 3.11 and Flask 2.3.1) or the links cycle among
  restatements of one Formspree test.

None of the 6 harmful links touched a smoke question. Timelines (v3c) have no such failure mode: every value stays
visible with its date, and the cost moves to the reader, who must pick the latest (which it did on Rachel and the
counts, and did not on the sprint deadline).

## B0.2: ordered never-claims, "the user said both", and the extractor's change flag (gate failed)

B0.2 implemented the three B0 proposals and the echo-guard fix, in two switchable configurations that read **one
shared model pass** (prompt v3, 133 calls, run live as v3b and replayed as v3a):

* **v3a** = v2 + never-claims ordered + "the user said both" conflict lines + the echo-guard fix. Supersession is
  pure code, as in v2; the extractor's `updates` field is ignored.
* **v3b** = v3a + a forward supersession (a later different value, a negation, a positive statement after a
  never-claim, a changed text) only when the extractor's `updates` flag names the statement's own slot **and** the
  keys, the same-thing check and the dates agree. Without the flag the two values coexist, unlinked. The model
  still never compares memories or decides a link; history placement (past statements, late-arriving older values)
  stays pure code.

**Gate (same as B0): failed for both.** Wrong memories 14% on a fresh blind sample (the two configurations share
every memory). Supersession precision: v3a 5/18 (28%), v3b 3/3 (100%, but n = 3, and v3b keeps 3 of v3a's 5 right
updates). Conflicts 2/4 in both. One of the four BEAM contradiction pairs is linked and judged right.

### What changed

| Change | Code |
| --- | --- |
| `updates` field (prompt v3): the known key whose value the user says changed (now, moved, updated, instead, no longer, switched to, started), else null; examples flag a move, a new employer, a dropped hobby, a count and a latency change | `extract.SCHEMA`, `SYSTEM`, examples; `Memory.flagged` = flag names the statement's slot |
| Ordered never-claims: a never-claim conflicts only with a positive memory said before it; a positive statement said after a never-claim supersedes it (v3b: only with the flag; otherwise they coexist) | `TypedStore(ordered_never=True)`, `_never_conflicts`, `_said_order` |
| Change flag gate | `TypedStore(require_update_flag=True)`, `_may_supersede` |
| Conflict line: `[Memory, CONTRADICTION: the user said both of these, and they cannot both be true] The user said: "..." (stated ...). The user also said: "..." (stated ...).`, sides in the order said | `render_memory(conflict_style="said-both")` |
| Echo guard: a statement whose key and value repeat a current memory, but whose own text is in the cited message and reports a change (a change word or the flag), is kept, marked `change_text`, and supersedes the old memory instead of restating it ("Rachel moved back to the suburbs" written with the known value "Chicago") | `drop_echoes(keep_changes=True)`, `_resolve` |

The model set `updates` on 10 of about 970 statements (9 BEAM, 1 LongMemEval).

### Results: what is in-sample and what is fresh

**In-sample** (the labels or questions that motivated the design, so these numbers flatter it): the 0.80
threshold (Phase A's 43 links); the ordered-never rule and the change-word proxy (B0's labels: "5 of 10
conflicts right", "64% precision"); the echo-guard fix and the date-ordered lines (motivated by the Rachel and the
event-ordering questions of the same 17-question smoke). **Fresh** (blind, on this round's new extraction, labels
`runs/typed/b02/labels_blind.json`, key `b02/blind/key.json`): everything in the next two tables. The 17-question
smoke is the same set every round, so its gains are in-sample for B0.2.

**Memories** (fresh blind sample of 50 from the shared pass, so the same for v3a and v3b; 15 B0 memories mixed in
as controls):

| | Correct | Partly | Wrong | Trivial |
| --- | ---: | ---: | ---: | ---: |
| Phase A (v1), 50 | 38% | 44% | 18% | 8 |
| B0 (v2), 50 | 40% | 56% | 4% | 6 |
| **B0.2 (prompt v3, v3a = v3b), fresh 50** | **38%** | **48%** | **14%** | 6 |
| B0 controls re-judged this round, 15 | 47% | 40% | 13% | 0 |

The controls show this round's annotators were stricter: the same 15 B0 memories were 53% correct and 0% wrong
when B0 judged them, and are 47% / 13% now (12 of 15 labels agree). Part of the rise from 4% to 14% is that;
the rest is LongMemEval, where 5 of 16 sampled memories are wrong (a writing request and an instruction stored as
facts, a dish and a city taken from the assistant's lists, "October 30th" said in May resolved to the coming
October). Top tags: wrong value 7, other 7 (key names the wrong attribute), key too generic 6, compound value 5,
wrong kind 5, request as fact 5.

**Links** (all links of both configurations, identical ones judged once; 15 B0 links mixed in as controls, 14
of 15 verdicts agree with B0's):

| Links, right / n | Phase A (v1) | B0 (v2) | **v3a** | **v3b** |
| --- | ---: | ---: | ---: | ---: |
| supersessions | 9/41 (22%) | 5/19 (26%) | **5/18 (28%)** | **3/3** |
| conflicts | 0/2 | 5/15 (33%) | **2/4** | **2/4** |
| extensions | n/a | 4/5 | 1/1 | 1/1 |

v3a's wrong supersessions: different things 4, same fact 4 (Python 3.11 ↔ 3.11.2 four times, 180KB restated),
bad extraction 3 (an HTTP status stored as a latency), not a change 2. v3a's right ones: Rachel Chicago → suburbs,
first-sprint deadline April 1 → 5, dashboard API 300 → 250 ms, Werkzeug → bcrypt hashing, and "never implemented
Bootstrap" → "using Bootstrap 5.3.0" (the new after-never rule). v3b keeps the first three; the other two had no
flag and coexist. v3b's 3/3 has a 95% lower bound of 29% (n = 3): it says the flag is precise, not that it passes.
Wrong conflicts in both: a never-claim against a merely related statement (Formspree integration vs "never tested
with any API integration") and two statements from one message that are both true (relative and absolute favicon
path tried).

**The four BEAM contradiction pairs** (`scripts/typed_pairs.py`; v3a and v3b are identical here):

| Question | Phase A | B0 | B0.2 (v3a, v3b) |
| --- | --- | --- | --- |
| conv-1 cr:0 Flask routes | no | no | no (the never-claim was not extracted) |
| conv-1 cr:1 Flask-Login | no | linked, judged wrong | no (no Flask-Login never-claim conflict this pass) |
| conv-3 cr:0 Bootstrap | no | linked, right | **linked, judged right** |
| conv-3 cr:1 contact-form API | no | related conflict, wrong | related conflict (Formspree vs "never tested with API"), judged wrong |

### Answer smoke (17 questions, 8,192 tokens; in-sample)

| | No lines | Phase A | B0 | **v3a** | **v3b** |
| --- | ---: | ---: | ---: | ---: | ---: |
| knowledge update (5) | 1/5 | 4/5 | 3/5 | **4/5** | **4/5** |
| contradiction (4), mean s_i | 0.06 | 0.06 | 0.00 | 0.06 | 0.06 |
| temporal (8), mean s_i | 0.07 | 0.02 | 0.01 | 0.04 | 0.04 |
| mean s_i × 100 (17) | 10.7 | 25.7 | 17.9 | **26.7** | **26.7** |

v3a and v3b give the same answers (12 of 17 questions get identical lines; the 5 that differ in conv-3 did not
change an answer). Rachel is answered "moved back to the suburbs" again (the echo-guard fix); commits 165, gallery
10, dashboard 250 ms. The first-sprint deadline is still answered "2024-04-01": the update exists, but a stale
April 1 memory under another key ranks above it. The "said both" lines did not make the reader point out a
contradiction (0, 0, 0.25, 0; no lines: the same). Event ordering is back to the no-lines level on two questions
and still lower on one (conv-1 eo:1 0.38 → 0.03).

### Cost

One call per Add, 133 calls: 5,833 prompt + 726 completion tokens on average, 2 replies at the 3,000-token cap.
48 minutes on the Mac with two Adds in flight (21.7 s per Add). The same pass serves both configurations; the
v3a replay is free. Embeddings as in B0.

### Reading

* The change flag does what it was meant to: every flagged supersession was right. It is sparse (10 flags), so it
  trades recall for precision: v3b links 3 updates where v3a links 5 right and 13 wrong.
* The pure-code rule (v3a) stays near 25% whatever the keys, because the model's slots still merge different
  things and restatements; ordering never-claims removed the "never, then did" conflicts as estimated.
* Memory precision did not hold B0's 4%. Part of the rise is annotator strictness (the same 15 B0 memories went
  from 0% to 13% wrong), the rest is LongMemEval statements taken from requests and assistant lists, which the
  speaker filter catches only when the cited message is the assistant's.
* For the questions that matter, the knowledge-update gain (1/5 → 4/5) holds with either configuration; nothing
  so far helps contradiction answers, and event ordering is still hurt on one question.

B1 should not start on either configuration. Per the brief, B0.2 stops here; the open questions are listed above
for a decision.

## B0: specific keys and a "same thing?" check (gate failed)

B0 fixed the main error types of Phase A and reran the same 3 users (`--config v2`, 133 calls), then re-judged
blind. **Gate: wrong memories ≤ 10% passed (4%); supersession precision ≥ 70% failed (26%).** Conflicts were
33% right, extensions 80%. Two of the four BEAM contradiction pairs are now linked (none were before). The
answer smoke kept the knowledge-update gain only partly (3 of 5 against 4 of 5 with the Phase A lines) and did not
help contradictions or event ordering. B1 should not start on this version.

### What changed (config v2)

| Fix | Where | What it does |
| --- | --- | --- |
| 1. Specific keys | prompt v2 | `thing\|attribute`, the thing being what the value belongs to (`dashboard_api\|response_time_ms`, `sprint_1\|deadline`), "user" only for the person; wrong/right key examples; a value changes only when the user says it did |
| 1. Described known keys | `key_list(describe=True)` | each known key shows its current value and the latest memory's text (≤ 90 characters), one line per variant; up to 60 lines (40 by word overlap with the chunk, 20 most recent) |
| 2. "Same thing?" check | `TypedStore(same_thing=0.80)` | before any supersession or conflict, the new memory joins the variant of its slot whose memories it is most similar to (cosine of the texts, cached embedder) if ≥ 0.80, else a new variant `slot#n` (a different thing, no link). A restatement of the same value needs no check |
| 3. User-only facts | `extract.attribute` | evidence in assistant messages is dropped; a statement left with none is re-attached to the user message sharing at least half its words, else dropped; "The user asks / wants to know / needs help / is unsure ..." is dropped. 24 requests and 7 assistant-only statements were dropped, 10 re-attached |
| 4. Never-claims | `_never_conflicts` | a never-claim conflicts with every current positive memory or event of its slot at cosine ≥ 0.80 and with the single most similar one of another slot, compared in **positive form** ("has never integrated Flask-Login" → "has integrated Flask-Login"): negation lowers cosine (0.77–0.83 for true pairs) but the positive form separates them (0.88–0.95 against ≤ 0.75 for unrelated pairs on the 3 never-claims of conv-3) |
| 5. Event-ordering lines | `current_state_lines(order="date")` | for "order / sequence / chronological / timeline" questions the top 10 lines are put in the order they were first stated (a conflict line by its earliest side) |
| found in B0 | resolver, render | `v5.3.0` = `5.3.0`; a value with less detail than the current one is a restatement ("Bootstrap 5.3.0" then "5.3.0"), one with more detail an `extension` (both kept); "never" as a past-tense value is a whole-past claim; "never" with `neg` is not double-negated; identical sentences are one line |

**Threshold calibration** (`scripts/typed_calibrate.py` on the 43 judged Phase A links; "same thing" = not judged
`different-things` or `bad-extraction`):

| Threshold | Links kept | Same-thing precision | Same-thing recall | Right links kept (of 9) | Precision of kept links |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.70 | 27 | 0.63 | 0.81 | 9 | 0.33 |
| 0.75 | 23 | 0.65 | 0.71 | 8 | 0.35 |
| **0.80** | **15** | **0.87** | **0.62** | **8** | **0.53** |
| 0.85 | 10 | 0.90 | 0.43 | 5 | 0.50 |

0.80 is the knee: it removes most different-thing pairs and keeps 8 of 9 right links. Even on its own calibration
set it lifts link precision only to 53%, because cosine cannot tell an update from a restatement of the same thing
("not a change"), which was the warning sign for the gate.

### Precision before and after (blind)

The review set mixed a fresh stratified sample of 50 v2 memories with 20 already-labelled Phase A memories as
controls, and all 39 v2 links with 15 Phase A links, shuffled and renamed (`runs/typed/b0/review_blind.md`,
labels `labels_blind.json`, key `blind/key.json`). Four annotator agents, the same rubric as Phase A, no version
information. The controls reproduce Phase A: 15 of 15 link verdicts and 14 of 20 memory labels agree, and the 20
Phase A memories score 30% correct / 15% wrong blind (Phase A: 38% / 18%).

| Memories | Correct | Partly | Wrong | Trivial |
| --- | ---: | ---: | ---: | ---: |
| Phase A (v1), 50 | 19 (38%) | 22 | 9 (18%) | 8 |
| **B0 (v2), fresh 50** | **20 (40%)** | **28** | **2 (4%)** | **6** |
| Phase A controls re-judged blind, 20 | 6 (30%) | 11 | 3 (15%) | 1 |

B0's error tags: key too generic 14 (`user|estimated_task_time`, `portfolio_site|image_size_px`,
`portfolio_site|security_concern`), mis-cited evidence 5 (the neighbouring turn), wrong value 5, compound value 4,
key names the value 3, request as fact 2, assistant-attributed 1. The user-only filter removed most of the
assistant and request errors; keys are more specific in form (`budget_tracker_project|...`) but often still not
specific enough to the thing.

| Links | Phase A: right / n | B0: right / n | B0 wrong by type |
| --- | ---: | ---: | --- |
| supersessions | 9 / 41 (22%) | **5 / 19 (26%)** | not a change 7, different things 6, same fact 1 |
| conflicts | 0 / 2 | 5 / 15 (33%) | not a contradiction 6, different things 2, same fact 1, bad extraction 1 |
| extensions | n/a | 4 / 5 (80%) | same fact 1 |

Phase A's wrong supersessions were mostly different things under one key (20 of 32); B0's are mostly "not a
change" (7 of 14): Python 3.11 then 3.11.2, a vaguer restatement of a goal, the same library named twice. The
same-thing check removed most different-thing links; nothing in B0 detects restatement in other words.

Most wrong conflicts are a never-claim **followed** by doing it ("never implemented Bootstrap components" on
March 15, "implementing the gallery with Bootstrap" on April 10): the annotators read that as a change, not a
contradiction. The right ones all have the positive statement first and the never-claim after (approved code review
on May 3, "never completed any code reviews" later; Render.com and Gunicorn, then "never deployed").

**The four BEAM contradiction pairs** (`scripts/typed_pairs.py`):

| Question | Phase A | B0 |
| --- | --- | --- |
| conv-1 cr:0 Flask routes | not linked | not linked: the never-claim in b1:m58 was not extracted |
| conv-1 cr:1 Flask-Login | not linked | **linked**: "using Flask-Login 0.6.2 for session management" ↔ "never actually integrated Flask-Login" (the positive side cites b2:m108/m114, not the dataset's b2:m66; the annotator judged this conflict wrong because both sides come from one sentence of m114) |
| conv-3 cr:0 Bootstrap | not linked | **linked**: "building his portfolio website using Bootstrap v5.3.0" ↔ "never implemented any Bootstrap components" (judged right) |
| conv-3 cr:1 contact form API | not linked | not the gold pair: "never tested the contact form with API integration" conflicts with "using the fetch API to submit" (judged wrong) |

### Answer smoke before and after (17 questions, 8,192 tokens)

Same questions and baseline items; the baseline answers came from the Tier 1 cache. B0 lines are the v2 stores'
top 10, date-ordered for the 4 event-ordering questions (`runs/typed/b0/smoke_dedup`, final code; a run before the
duplicate-line fix scored 18.1).

| | A2 fitw0 | + Phase A lines | + B0 lines |
| --- | ---: | ---: | ---: |
| knowledge update (5) | 1/5 | 4/5 | 3/5 |
| contradiction (4), mean s_i | 0.06 | 0.06 | 0.00 |
| temporal (8), mean s_i | 0.07 | 0.02 | 0.01 |
| mean s_i × 100 (17) | 10.7 | 25.7 | 17.9 |

Per question with B0 lines: dashboard API 250 ms right both ways; commits 165 (the 165 line ranked first); gallery
10 cards (supersession chain 6 → 8 → 10); first-sprint deadline still "April 1" (a second current memory under
another key, and the April 5 memory ranked below the top 10); Rachel still "Chicago" (the v2 extractor wrote
"Rachel moved back to the suburbs" with the known value "Chicago", the echo guard dropped it, so no update was
stored). Contradiction lines did not make the reader say "you said both": with the Bootstrap conflict line first,
the answer turned from "No" to "Yes" (0.25 → 0). Date-ordered lines did not fix event ordering (conv-1 eo:1 0.38
→ 0.05).

### Cost of v2

133 calls, one per Add: 5,593 prompt + 685 completion tokens on average (+24% prompt for the described keys), 3
replies at the 3,000-token cap (salvaged). 44.7 minutes on an idle Mac with two Adds in flight: **20.2 s per Add**
(Phase A: 33 s on a shared Mac). Embeddings: one batch per Add for the statement texts plus the positive forms of
never-claims, all cached.

### What B0 says, and the next step (not started)

Memory precision is now good enough (4% wrong). Linking is not: code cannot tell "the same thing changed" from
"the same thing restated" or "a different thing under a similar key" from text similarity alone, and that was
also the ceiling on the calibration set (53%). Two measured signals point to a B0.2 that could pass, both still one
model call per Add:

1. **Let the model say that a value changed.** Add a field `updates` to each statement: the known key it changes,
   when the user says so (now, moved, updated, instead). Code supersedes only on that flag (or on explicit,
   orderable times) and otherwise keeps both values current; the rule still decides the order. A code-only proxy,
   a change word in the new memory's text, kept 11 of the 60 judged supersessions (Phase A + B0) at 64% precision
   and half the right ones, in sample.
2. **Order never-claims.** A never-claim conflicts only with a positive memory stated **before** it; a positive
   statement after a never-claim supersedes it ("now he has"). In sample this removes 5 of the 6
   not-a-contradiction conflicts and keeps all 5 right ones (5 of 10 conflicts right).
3. **Render conflicts as a contradiction to point out** ("The user said both ...; they disagree"), and test whether
   the reader then answers as BEAM's rubric wants.

These estimates are in-sample (the same labels that motivated them), so B0.2 must be judged on a fresh sample:
rerun the 3 users (about 45 minutes on an idle Mac), re-judge blind with controls, same gate.

## Phase A results

### The sample run

Users: BEAM 100K **conv-3** (34 Adds; 2 knowledge-update, 2 contradiction, 4 temporal questions) and **conv-1**
(37 Adds; same mix), LongMemEval-S **q368** (62 Adds; one knowledge-update question, "Where did Rachel move to
after her recent relocation?"). The fewest-Add users with those question types; three BEAM plus three LongMemEval
users would have been about 300 calls, so the sample was cut to 2 + 1 (133 calls, within the 150 budget). Every
Add was extracted, in platform order, two users at a time, on the shared Mac (the Stage 2 Tier 1 batch was
running on the same model).

| User | Adds | Statements kept per Add | Memories | Current | Restatements | Supersession links | Conflicts | Past statements | Echoes dropped | Cardinality fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| beam_100k:conv-1 | 37 | 7.1 | 195 | 175 | 67 | 17 | 1 | 2 (+1 "used to" closed a value) | 46 | 20 |
| beam_100k:conv-3 | 34 | 7.2 | 191 | 167 | 53 | 22 | 1 | 2 | 15 | 24 |
| longmemeval_s:q368 | 62 | 4.9 | 279 | 270 | 25 | 2 (1 late-arriving) | 0 | 7 | 8 | 11 |

The model emitted no retraction or correction in the sample; those paths are covered by the unit
tests only. The stores are `runs/typed/sample/<user>/store.json`. They are a replay of the cached model replies
through the final code: the resolver was fixed after a review (forget-after-correction, chain splicing,
corrections shown on reopened values, `key=value` targets, conflicts resolved by a later restatement, stated ends
of current facts) and gained the slot-cardinality rule after the run, so the key lists the model saw during the run
came from the earlier code; they differ only in those edge cases.

### Cost per Add

| | BEAM 100K | LongMemEval-S | All |
| --- | ---: | ---: | ---: |
| model calls per Add | 1 | 1 | 1 |
| prompt tokens (Qwen), mean | 4,571 | 4,440 | 4,510 |
| completion tokens, mean | 772 | 504 | 647 |
| wall seconds per call, median (2 in flight, shared Mac) | | | 53.5 |
| effective seconds per Add over the run | | | 33.3 (26.5 without one 15-minute stall in Ollama) |
| estimated single-stream compute (370 tok/s prefill, 20 tok/s generation, TIER1.md) | 50.9 | 37.2 | 44.5 |

The prompt is about 2,700 tokens of instructions and examples plus the chunk (assistant turns cut at 500 characters,
user turns at 2,000) and up to 80 key lines. Output dominates. One reply ran away to the 3,000-token cap (30
statements); the cut reply is salvaged by keeping its complete statements. The run took 74 minutes for 133 Adds.

### Precision of 50 memories

Sampled with `scripts/typed_review.py` (seed 0): 17 per BEAM user and 16 for the LongMemEval user, stratified by
kind (facts 36, preferences 11, events 3). Each memory was checked against its cited messages (text, key, value,
start and precision, kind, tense, cardinality) by three annotator agents with one rubric, and the lead labelled
the one top-up draw. **correct**: every field right. **partly**: the claim is true and supported, but a field
would mislead resolution or a reader. **wrong**: not supported by the user's words (assistant's suggestion,
wrong value, evidence that does not say it) or false as dated. Labels: `runs/typed/sample/labels_memories.json`.

| | Correct | Partly | Wrong | Strict precision | True claims |
| --- | ---: | ---: | ---: | ---: | ---: |
| beam_100k:conv-1 (17) | 8 | 7 | 2 | 47% | 88% |
| beam_100k:conv-3 (17) | 7 | 7 | 3 | 41% | 82% |
| longmemeval_s:q368 (16) | 4 | 8 | 4 | 25% | 75% |
| facts (36) | 16 | 14 | 6 | 44% | 83% |
| preferences (11) | 2 | 6 | 3 | 18% | 73% |
| events (3) | 1 | 2 | 0 | 33% | 100% |
| **all (50)** | **19** | **22** | **9** | **38%** | **82%** |

8 of the 50 are trivial (a help request or meta-chat kept as a memory). Error tags (a memory can have several):

| Error | n | Example |
| --- | ---: | --- |
| key too generic | 8 | `user\|response_time` holds a homepage time, a DB query time and the dashboard API time; `user\|debugging_method` holds getComputedStyle, an image script and a CORS fix |
| request or question stored as a fact | 6 | "wants to limit the dropdown height ..." from a one-off CSS question |
| wrong value | 5 | RBAC role stored as "admin" where the user said "specifically for the 'user' role"; value "thoroughly" for "I watered my snake plant thoroughly today" |
| assistant's words attributed to the user | 5 | cafe names from the assistant's list; "outdated" from the assistant's verdict, stored as a negation |
| unsupported or mis-cited evidence | 5 | the cited message is the assistant turn before the user's statement |
| compound value | 4 | "login, logout, session validation, Gravatar, LDAP, CAS, OAuth ..." as one value |
| wrong cardinality | 4 | `code_review_status` as many-valued, so "approved" and "never" never meet |
| wrong kind | 3 | a current setup task stored as a preference |
| key names the value | 2 | `css_cdn_usage=cdn` |
| wrong time | 1 | "attend on March 1st" said on 2023-04-30 stored as 2023-03-01 |

### Resolver outcomes, judged

Every supersession and conflict the resolver created (43 links) was judged against the sources:
`runs/typed/sample/labels_links.json`.

| | Links | Right | Wrong |
| --- | ---: | ---: | ---: |
| supersessions (incl. history placement) | 41 | 9 (22%) | 32 |
| conflicts | 2 | 0 | 2 |

Wrong links by cause: **different things under one generic key 20** (two response times, two sprints, two trips),
**not a change 9** (a refinement or a compatible statement in other words: "semantic HTML5" then "WCAG 2.1 AA"),
same fact written differently 2 ("Python 3.11.2" vs "3.11"; "3.19.0" vs "Marshmallow"), a side that is itself a
bad extraction 2, other 1 (a restated "I've been using Bootstrap 5.3.0" undid the 5.3.1 upgrade). The right ones
are the real updates: first-sprint deadline April 1 to April 5, gallery 6 to 8 to 10 cards, dashboard API 300 ms to
250 ms, coverage goal 85% to 90%, Bootstrap 5.3.0 to 5.3.1, GitHub Pages to Netlify, peer review April 2 to
April 15, Rachel Chicago to the suburbs. The rule itself did what it says on every link; the errors come from the
keys it was given.

**Contradictions were missed by key drift.** None of the statement pairs behind the four contradiction questions became a conflict.
The never-claim and the positive statement got different keys (`user|deployment_platform = never` against
`user|render_com_deployment = Render.com`), or one was an event and events are many-valued, so the never-claim
`user|code_review_status = never` never met the event "approved on May 3". Knowledge updates were missed the same
way: the April 5 sprint deadline superseded `user|project_deadline` while `user|first_sprint_deadline = April 1`
stayed current, and the 150 and 165 commit counts sit under two keys.

### Answer-level smoke (17 questions, 8,192 tokens)

`scripts/typed_smoke.py`: A2 `fitw0` @8192 items from the Stage 2 dumps, with and without the top 10 current-state
lines, through Tier 1 (reader qwen3-30b, judge qwen3-14b). The lines took 600 to 1,000 tokens from the end of the
list; **evidence in context was 0.85 in both arms** (no labelled evidence message was pushed out).
Per-question rows: `runs/typed/smoke/report.md`.

| Question | Gold | A2 fitw0 | + lines | Answer without // with |
| --- | --- | ---: | ---: | --- |
| conv-1 knowledge_update:0 dashboard API time | 250 ms | 1 | 1 | 250ms // 250ms |
| conv-1 knowledge_update:1 commits merged | 165 | 0 | **1** | 150 // 165 (ranking: 150 and 165 sit under two keys) |
| conv-3 knowledge_update:0 first-sprint deadline | April 5 | 0 | 0 | April 1 // April 1 (the stale `first_sprint_deadline` line ranked first) |
| conv-3 knowledge_update:1 gallery cards | 10 | 0 | **1** | 6 // 10 (supersession chain 6 → 8 → 10) |
| q368 knowledge-update, Rachel's move | the suburbs | 0 | **1** | Chicago // the suburbs (supersession) |
| 4 contradiction questions | "you said both ..." | 0, 0, 0.25, 0 | same | "Yes"/"No" both ways; no conflict line existed |
| 4 temporal_reasoning (day counts) | | 0 ×4 | 0 ×4 | wrong both ways |
| 4 event_ordering | | 0.00, 0.38, 0.17, 0.03 | 0.00, **0.03**, **0.00**, 0.09 | the lines (topical, not dated in order) reshuffled the reader's list |

Mean s_i: 10.7 without lines, 25.7 with (n = 17). By tag: knowledge update 1/5 → 4/5, contradiction 0.06 → 0.06,
temporal 0.07 → 0.02. Read as: the line format works when the store holds the right chain; knowledge updates are
where it pays; event-ordering questions need the lines in time order or not at all.


## Design

### Where the typed layer sits

The Add path gains steps 4 to 6 of the plan (report section 2): **extract** (one model call per Add, JSON only),
**resolve** (code), **write** (Phase B: TypeDB through the query library). The Search path gains step 3: the user's
current memories ranked by cosine to the question become current-state lines in front of the backbone's items.
No model runs at Search time. Phase A runs extract and resolve offline, in Add order per user, exactly as the
service would: the extractor sees the keys the resolver holds after the previous Add.

### The extractor's contract

One call per Add. Input: the Add's messages, each as `[i] (YYYY-MM-DD) <content with its speaker label>`, then
the user's current fact keys with their current values, then a one-line reminder. Output: `{"statements": [...]}`
under a strict JSON schema (Ollama's structured output), at most 10 statements per Add. Per statement:

| Field | Meaning | Code's use |
| --- | --- | --- |
| `kind` | fact, preference, event, retraction | memory subtype (user_memory, preference_memory, event_memory); retraction triggers the retraction path |
| `text` | one self-contained third-person sentence | memory `content`, the rendered line, the embedding text |
| `key` | `subject\|property`, snake_case, the slot not the value | normalised by code (`norm_slot`): case, punctuation, articles, the user's own name and I/me/my map to `user` |
| `value` | the shortest value; dates as ISO | normalised by code (`norm_value`): case, punctuation, articles, `250 ms` = `250ms`, `April 5, 2024` = `2024-04-05`, `1,200` = `1200` |
| `card` | one or many | many: the value joins the key (`user\|hobby=tennis`); events are always many |
| `neg` | a many-valued item does not or no longer hold | polarity is what a many-valued key compares |
| `tense` | current, past (has ended), ever (a claim about the whole past) | how the start is set (below) |
| `time` | null, or `{expr, start, end, prec}`: the phrase, the resolved date (YYYY, YYYY-MM, YYYY-MM-DD) and its precision | a span; a date without a phrase is dropped ("never invents a date") |
| `correction` | the user says an earlier statement was wrong, not that it changed | the correction path |
| `targets` | keys to forget (retraction), or the wrong `key=value` (many-valued correction) | which memories are retracted |
| `ev` | indices of the messages that state it | `sourcing` evidence; a missing index falls back to the user message with most shared words |
| `subjects` | names it is about | `mention` (Phase B) |

The prompt is about 540 words plus three short synthetic worked examples (a move with a past city, a changed
employer, a dropped and a new hobby; a count update, a never-claim, a preference, a scheduled date, a dated
many-valued fact; a count correction, a many-valued correction and a retraction). It is in full at the end of
this document. Two prompt facts learned on the sample:

* **The model echoed the key list.** With the keys before the chunk, and examples whose keys all reappeared in
  the chunk, the model re-emitted every known key as a new statement citing an unrelated message, using up its
  10 statements. Fixes, all kept: the chunk comes first and the keys after it under "only for choosing keys,
  they are not part of this chunk"; each example's key list includes unrelated keys that are not echoed; and a
  code-side **echo guard** drops a statement whose key and value equal a current memory's when the value is not in
  the cited messages (a small number also needs half the statement's words there).
* **Dates as values.** A deadline's date went into `time` as if the fact started on that day. The prompt now
  says a date that is the value (deadline, due date, scheduled day) stays in `value`, and events are one-off
  occurrences; a movable date is a fact.

Ollama's grammar emits the schema's properties in alphabetical order (card, correction, ev, key, kind, neg,
subjects, targets, tense, text, time, value), so the examples are serialised in the same order.

### The resolution rule

Implemented exactly as specified; the only model output code relies on is the JSON above.

| Case (same normalised key) | Outcome |
| --- | --- |
| same normalised value as a current memory | **restatement**: the message joins its evidence; no new memory. An earlier explicit start refines `valid_from` |
| different value, its start certainly after the current one's start, the current one open | **supersession**: the old memory gets `valid_to` = the new start and a supersession link; the new one is current |
| different value, its start certainly before the current one's | **late-arriving history**: inserted with `valid_to` = the current start, linked as superseded by it (spliced into an existing chain if it falls between two values) |
| different value, starts that cannot be ordered | **conflict**: both stay current, linked by a conflict |
| `kind` retraction | **retraction** of every memory whose key matches a target (`slot`, `slot=value`, or `subject\|*`), history included; their evidence messages are suppressed. The request message itself stays visible |

**Time.** A start is a span of instants, an instant being (day, seconds into the day, the message's position in
the user's stream). A statement with no time phrase starts at its first evidence message: a point. An explicit
time is a span at its precision (day, week = 7 days, month, year); a span that contains the moment it was said
ends there ("this week"). Unknown (a never/ever claim, an undated past state) spans everything. Two starts are
ordered only when one span ends before the other begins. Consequences:

* An update inside one session is ordered by message position. BEAM gives every message of a batch the batch's
  time and LongMemEval every message of a session the session's time, so without this every same-session update
  (all four BEAM knowledge-update questions in the sample) would be a conflict.
* "In 2024" against a statement made in March 2024 cannot be ordered: conflict.
* "I have never written Flask routes" against "I implemented the homepage route" is a conflict whichever comes
  first, which is what BEAM's contradiction questions ask the reader to notice.

"now" for `current` is the latest message time seen for the user; a memory whose `valid_to` is before now is not
current, and a memory whose end is only bounded ("ended no later than") is not current from that day.

### The gaps, and what was decided

1. **Restated values merge.** Same key, same normalised value is a restatement whatever the dates. A past-tense
   restatement of a history value adds evidence to that history memory. Values are normalised in code; the model
   is also asked for the shortest form and ISO dates.
2. **Many-valued properties.** The model says `card`. For many, the value joins the key, so tennis and bouldering
   are different keys that never conflict or supersede each other; what is compared is the polarity, so only a
   negation ("no longer plays tennis") supersedes `user|hobby=tennis`, and a later re-assertion supersedes the
   negation. Events are forced to many: an occurrence never makes another untrue. A slot keeps the cardinality
   of its first statement (added after the run: "Rachel moved to Chicago" came as one-valued and "moved back to
   the suburbs" as many-valued, so the two never met).
3. **Statements about the past** (`tense: past`). Inserted closed: `valid_to` = the stated end, else the moment
   it was said as an upper bound (`valid_to_kind: bound`). Linked as superseded by the current value of the key
   when there is one (its `valid_to` then becomes that value's start), or by the next value that arrives. Never
   current. "I used to work at Acme" while Acme is current closes the Acme memory instead.
4. **Corrections vs updates.** `correction: true` retracts the wrong value (one-valued: the current memories of
   the key with a different value; many-valued: the `targets`), voids the supersession links that point at it
   and reopens the memories it had replaced, then resolves the new statement normally, which usually makes it a
   restatement of the reopened value. "I never moved, I still live in Berlin" leaves Berlin current with no
   history, Munich retracted. **Decision: a correction does not suppress messages** (option
   `suppress_on_correction`). The "no harm" rule says the backbone hides a message only when it is evidence for
   something the user asked us to forget; a correction is not a forget request, the message may hold other true
   facts, and the current-state line carries "Corrected: the earlier statement ... was wrong".
5. **The existing-key list.** The extractor gets the user's current keys with their current values (many-valued
   slots as one line, `user|hobby (many) = tennis; chess`; conflicting values marked). Over 80 keys, the 60 sharing
   most words with the chunk plus the 20 most recent are shown. Code still normalises every key, and the echo
   guard removes repeats of the list.
6. **Further decisions.** Retraction targets also accept `slot=value` and `subject|*`. A late-arriving older value
   is history, not a supersession of the newer one (LongMemEval: 211 of 500 haystacks are not chronological).
   Statements in one Add resolve in the order of their first evidence message, not the model's order. A
   restatement is also a new statement: a different current value that certainly started before it is
   superseded by the restated memory, which is how a conflict is resolved later. Two values from the same
   message cannot be ordered and conflict.

### Current-state lines

`render.current_state_lines`: the user's current memories, ranked by cosine between the question (query
instruction, as Stage 2) and the memory text (document embedding, cached), top 10, one item each. A conflict is one
item: its partner is shown inside it and not repeated. Format, chosen so a reader that sees only content strings
can use it:

```
[Memory, current since week of 2026-06-01] The user lives in Munich. Stated 2026-06-09. Earlier: The user lives in Berlin (stated 2026-03-03; replaced week of 2026-06-01).
[Memory, current] Craig Baker's first-sprint deadline is 2024-04-05. Stated 2024-03-15. Earlier: Craig Baker's first-sprint deadline is 2024-04-01 (stated 2024-03-15; replaced 2024-03-15).
[Memory, CONFLICT: these statements disagree and neither is known to be newer] The user has never written Flask routes in this project (stated 2024-03-15). Versus: The user implemented a homepage route with Flask (stated 2024-03-15).
[Memory, current; a claim about the user's whole past] ...
... Corrected: the earlier statement "..." (stated ...) was wrong.
```

`render.prepend(lines, items, budget)` puts the lines first, drops arm items that hold a suppressed message (a
multi-message window is dropped whole: deliberate over-suppression, as `suppressed_messages`), keeps AML's 100
items, and drops arm items from the end until the list fits the budget (o200k tokens plus 4 per item, Stage 2's
count). The lines' `message_ids` are `mem:<id>`, so Tier 1's evidence-in-context still counts only raw messages.

### Schema changes this design needs (proposed, not made)

`schema/memory.tql` v0.2 holds most of it. Phase B needs:

1. Corrections reopen the old value: the correction marks the supersession into the wrong value `void` (an
   attribute on `supersession`) or deletes it, and `current_memories` and `superseded_chain` ignore void links:
   `not { $s isa supersession, links (superseded: $memory); not { $s has void true; }; };`. A forget does not
   reopen anything (the older value stays superseded), and `superseded_chain` passes through, but never returns,
   a retracted memory. Splicing a late value into a chain voids one link the same way.
2. `retraction` owns `reason` (`forget` | `correction`), and `suppressed_messages` follows only `forget`.
3. `memory` owns `claim_scope` (`current` | `past` | `ever`), `cardinality` (`one` | `many`), `fact_value`
   (normalised) and `polarity` (boolean), so restatement and supersession candidates are a key lookup:
   `fact_key` holds `slot` or `slot=value`.
4. `valid_to_kind` (`successor` | `stated` | `bound`) and a granularity for `valid_to` (`time_granularity` today
   describes `valid_from` only); `current_memories` treats `bound` as ended on that day.
5. `time_granularity` gains `message`: the start is the moment of the first evidence message, ordered by `said_at`
   then `seq`; `seq` must then be the position in the user's stream, not only in the session, or the function joins
   through sourcing to the message's session order.
6. `event_memory`'s `occurred_from` is what `valid_from` holds today for events; keep one of them.

## Error analysis: what to fix before Phase B

In order of effect on the questions Stage 3 targets:

1. **Keys too generic, and drifting** (20 of 32 wrong links, 8 memory errors, every missed contradiction). The
   slot must name the thing as well as the property: `dashboard_api|response_time`, `sprint_1|deadline`,
   `contact_form|api_testing`, not `user|response_time`. Fixes: (a) prompt: the subject is the thing the value
   belongs to (a project part, a person, a place), with two examples of a generic key being wrong; (b) code, still
   no second model call: before superseding or conflicting, require the two memories to be about the same thing,
   by cosine between their texts (the embedder already embeds every memory for Search) above a threshold set on
   these 43 judged links; below it, store the new value under a disambiguated key; (c) a never-claim (`tense:
   ever`, value never/no) conflicts with any current memory or event of the same slot.
2. **Not a change** (9 wrong links): a compatible restatement in other words supersedes. The same-thing check
   does not catch these; a value-overlap check does part of it ("WCAG 2.1 AA" contains the earlier goal); the rest
   needs the prompt to say a value changes only when the user says it did (now, updated, moved, no longer, instead).
3. **Questions and the assistant's words stored as user facts** (11 memory errors). Prompt: skip a question
   unless it states a fact, never take a value from an assistant turn, and an example of each; code: drop a
   statement whose only evidence is an assistant turn (the cited turn's role is known).
4. **Wrong cardinality** (4) is partly fixed by the slot rule (first statement fixes it); status, count and
   preferred-X slots should be listed as one-valued in the prompt.
5. **Event-ordering questions**: render lines in time order when the router marks a question as ordering or
   temporal (Stage 2's `tam/arms/router.py`), or leave them out; measured in Phase B.

## Phase B plan and cost

Phase B answers the Stage 3 question on enough questions to see an effect, then checks no harm. Rates are the
ones measured above (shared Mac, two Adds in flight, the other job running): about **31 s per BEAM Add, 22 s per
LongMemEval Add, 17 s per LoCoMo Add** (estimated from its shorter chunks), and Tier 1 at 8,192 about 45 s per
BEAM question and 27 s per LongMemEval question per arm (TIER1.md). Adds without a user message are skipped
(4.5% of BEAM 100K, 8.5% of LongMemEval-S). Hours are Mac wall-clock; an idle Mac with Ollama serving two to four
requests in parallel should be 1.5 to 2 times faster, to be measured in a 10-minute probe first.

| Step | What | Model calls | Mac hours |
| --- | --- | ---: | ---: |
| **B0 gate** | Fixes 1 to 4 above; rerun the same 3 users; re-judge 50 memories and all links (agents, no Mac). **Go only if** supersession precision ≥ 70%, wrong memories ≤ 10%, and at least half of the sample's KU and contradiction pairs are linked | 133 | 1.2 |
| **B1 BEAM 100K**, all 20 users | 1,031 Adds; Tier 1 on all 400 questions × 2 arms at 8,192 (100 baseline answers are already cached from Stage 2). 160 targeted questions (40 KU, 40 contradiction, 80 temporal) and 240 others as the no-harm set | 1,031 + 700 Tier 1 | 8.9 + 8.8 = **17.7** |
| **B2 LongMemEval-S**, the 78 knowledge-update users | 4,820 Adds; Tier 1 on 78 questions × 2 arms | 4,820 + 156 | 29.5 + 1.2 = **30.7** |
| **B3 BEAM 1M**, 5 of 35 conversations | about 2,000 Adds (400 per user: tests the 80-key cap and key drift at length); 40 governance + 60 other questions × 2 arms | ≈ 2,000 + 200 | 17.2 + 2.5 = **19.7** |
| **No harm, LoCoMo-Refined** | 399 Adds (needs a two-speaker prompt variant: both speakers are people); 200 stratified questions × 2 arms | 399 + 400 | 1.9 + 2.2 = **4.1** |
| **Total** | | ≈ 8,400 extraction calls | **≈ 73** |

All 35 BEAM 1M conversations would add about 104 hours of extraction (14,106 Adds); that belongs with the paid
extractor in Stage 4 (gpt-4o-mini, roughly $15 for those Adds at $0.15 / $0.60 per million input / output tokens), not on the Mac, and no dataset
text leaves the machine before then. Memory embeddings are a few thousand short texts per dataset, minutes.

Order and stopping rules: B0 first, and stop if it misses its gate (the prompt and the same-thing check need
another round, not more data). B1 alone answers the question for BEAM, overnight plus a day; read it per tag
(knowledge update, contradiction, temporal) and per no-harm category with the paired CI of `tier1.py compare`. B2
only if B1 shows a knowledge-update gain, since 78 questions cost 62 extraction calls each. B3 and LoCoMo after
that. Phase B also moves the store into TypeDB with the schema changes above, so the Search path runs
`current_memories` and `suppressed_messages` as functions instead of the in-memory store.

## Appendix: the extraction prompt

The Phase A prompt (v1, commit bf8a44c) is below. B0's v2 and B0.2's v3 (`PROMPT_VERSION` in
`tam/typed/extract.py`) add the specific-key rule, the user-only rule, described known keys and the `updates` field,
as described in their sections.

System message (v1, verbatim):

```
You read one chunk of a chat between a user and an assistant and extract what a personal memory should keep about the user. Answer with JSON only.

Make one statement for each fact, preference or event that a message in CHUNK states about the user, the people they know, or their projects and things. KNOWN KEYS lists what earlier chunks already said: it is only there so you can reuse the right key. Never output a statement because it is in KNOWN KEYS; output it only if a CHUNK message says it (again or differently). The user is the speaker who is not "Assistant". Skip the assistant's advice, explanations and code, general knowledge, and the user's questions, unless a question reveals a fact ("How do I speed up my Flask 2.3 app?" -> the user's app uses Flask 2.3). At most 10 statements: keep what the user could later ask about (names, places, dates, numbers, counts, scores, versions, deadlines, choices, plans, and changes to any of these).

Fields:
- kind: fact (a state that holds over time, including plans, deadlines and counts), preference (likes, dislikes, wants), event (a one-off thing that happened), retraction (the user asks to forget or not keep something).
- text: one self-contained sentence in the third person ("The user ..."), keeping exact names, numbers and dates.
- key: "subject|property" in snake_case. subject is "user" for the user, else a short name ("rachel", "portfolio_site"). property names the slot, never the value: "user|home_city", not "user|munich". REUSE a key from KNOWN KEYS whenever the statement is about the same slot, also when the value changed or contradicts it.
- value: the shortest value: "Munich", "250ms", "165", "2024-04-05" (dates as YYYY-MM-DD). For a one-valued yes/no slot write "yes" or "never"/"no".
- card: "one" if the slot holds one value at a time (home city, employer, a deadline, a count, a score, the version in use); "many" if it holds several at once (hobbies, allergies, pets, tools used, places visited).
- neg: true when a many-valued item does not or no longer hold ("no longer plays tennis").
- tense: current (true as of the message), past (was true and has ended: "used to", "before I moved", "previously"), ever (a claim about the whole past: "I have never ...", "I have always ...").
- time: null unless the text says when the fact became true (or the event happened) or stopped being true. A date that is itself the value (a deadline, a due date, the day something is scheduled for) goes in value, and time stays null. Otherwise expr = the exact time phrase, start/end = the resolved date (YYYY, YYYY-MM or YYYY-MM-DD) from the message date in parentheses; prec = its precision. Only for a real time phrase ("in 2019", "last week", "on March 3", "since January"); for now, currently, recently, just, today, time is null (the message date is used). Never guess a date.
- correction: true only when the user says an earlier statement was wrong, a mistake rather than a change ("sorry, I meant 40, not 30", "I never actually moved").
- targets: for a retraction, the keys to forget (from KNOWN KEYS; "subject|*" forgets everything about a subject); for a correction of a many-valued slot, the wrong "key=value"; otherwise [].
- ev: the [index] numbers of the messages that state it.
- subjects: names of the people, places, organisations or things it is about; [] if none.
```

Then three worked examples as user/assistant turns; the second (the assistant turn is the JSON, one statement per line here for reading):

~~~
USER NAME: Dana Lee
CHUNK:
[0] (2024-03-15) Dana Lee: I've added two more projects, so the gallery now shows 8 project cards. I've never written any unit tests for this site.
[1] (2024-03-15) Assistant: Great progress! Here is how you could add tests with Jest: ```js test('renders', () => {...})```
[2] (2024-03-15) Dana Lee: I prefer Vitest over Jest. My demo day is on April 2, and the site has used Tailwind since January.

KNOWN KEYS (from earlier chunks; only for choosing keys, they are not part of this chunk):
portfolio_site|layout_width = 1200px
portfolio_site|project_card_count = 6
user|css_framework (many) = Tailwind
user|meeting_timezone = CET
user|unit_tests_written = yes

Extract only what the CHUNK messages say.
~~~

```
{"statements": [
{"card": "one", "correction": false, "ev": [0], "key": "portfolio_site|project_card_count", "kind": "fact", "neg": false, "subjects": ["portfolio site"], "targets": [], "tense": "current", "text": "Dana Lee's portfolio gallery shows 8 project cards.", "time": null, "value": "8"},
{"card": "one", "correction": false, "ev": [0], "key": "user|unit_tests_written", "kind": "fact", "neg": false, "subjects": ["portfolio site"], "targets": [], "tense": "ever", "text": "Dana Lee has never written any unit tests for the portfolio site.", "time": null, "value": "never"},
{"card": "one", "correction": false, "ev": [2], "key": "user|test_framework_preference", "kind": "preference", "neg": false, "subjects": ["Vitest", "Jest"], "targets": [], "tense": "current", "text": "Dana Lee prefers Vitest over Jest for testing.", "time": null, "value": "Vitest"},
{"card": "one", "correction": false, "ev": [2], "key": "user|demo_day", "kind": "fact", "neg": false, "subjects": [], "targets": [], "tense": "current", "text": "Dana Lee's demo day is on 2024-04-02.", "time": null, "value": "2024-04-02"},
{"card": "many", "correction": false, "ev": [2], "key": "user|css_framework", "kind": "fact", "neg": false, "subjects": ["Tailwind"], "targets": [], "tense": "current", "text": "The portfolio site has used Tailwind since January 2024.", "time": {"end": null, "expr": "since January", "prec": "month", "start": "2024-01"}, "value": "Tailwind"}
]}
```

The user turn of a real call has the same layout: `USER NAME`, `CHUNK` with `[i] (date) <content>`, the `KNOWN KEYS` lines, and the reminder. The JSON schema is `extract.SCHEMA` (strict; `time` is null or an object; enums for kind, card, tense and precision).

