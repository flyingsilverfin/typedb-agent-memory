# Tier 1: AML's answer and judge stages, run locally

Tier 0 asks whether the evidence reached the reader's context. Tier 1 asks whether the reader then answers
correctly, as scored by AML's own judge. It takes the retrieved items for each question from any retrieval arm,
or from the live service's Search responses, and puts them through AML's answer templates and judges. Stand-in
models run on the Mac under Ollama. No paid API is called and no dataset content leaves the machine. Two arms can
then be compared end to end, with a paired confidence interval.

| Piece | What it does |
| --- | --- |
| `tam/tier1/prompts.py` | AML's templates, verbatim with file:line citations, and line-for-line ports of AML's renderers |
| `tam/tier1/reader.py` | Keeps the rank-order prefix of items that fits the token budget, fills the answer slot, calls the reader |
| `tam/tier1/judge.py` | Binary CORRECT/WRONG judge, BEAM batched rubric judge, event-ordering alignment and metric, s_i |
| `tam/tier1/backends.py` | Ollama native (`think: false`, `truncate: false`) and OpenAI-compatible backends, and the sqlite call cache |
| `tam/tier1/items.py` | Input adapters: arm item lists, service Search JSON, the Tier 0 numpy ranking |
| `tam/tier1/run.py` | Concurrency, resume, per-question JSONL, summaries by category, governance and abstention |
| `tam/tier1/compare.py` | Paired bootstrap 95% CI and McNemar test between two runs |
| `scripts/tier1.py` | CLI for runs and for `compare` |
| `scripts/judge_agreement.py` | Gate: does the 4-bit judge agree with the 8-bit judge on at least 97% of 300 answers? |
| `tests/test_tier1.py` | 40 fast tests that use a fake chat backend and no Ollama |

## How to run

```
# one arm, both default budgets; writes runs/tier1/<ts>/<dataset>_<arm>_<budget>.jsonl (+ .summary.json)
.venv/bin/python scripts/tier1.py --dataset locomo_refined --items runs/arms/<arm>_locomo_refined.jsonl \
    --budgets 8192,30000 [--limit N] [--arm NAME] [--concurrency 2]

# a Stage 2 arm dumped by `scripts/compare_arms.py --dump-items`; budget-aware arms (A3) write one file per reader
# budget, which `{budget}` in the path picks up (only questions present in every file are run)
.venv/bin/python scripts/tier1.py --dataset locomo_refined --budgets 8192,30000 \
    --items runs/arms/<run>/items/A3@{budget}_locomo_refined.jsonl          # arm name defaults to "A3"

# the Tier 0 single-message ranking as the arm (embeddings and queries from var/cache/embeddings.sqlite)
.venv/bin/python scripts/tier1.py --dataset beam_100k --items tier0 --budgets 8192 --limit 10

# resume an interrupted run: same command plus --out runs/tier1/<ts>
# compare two arms on the same questions and budget
.venv/bin/python scripts/tier1.py compare runs/tier1/A/locomo_refined_x_8192.jsonl runs/tier1/B/locomo_refined_y_8192.jsonl

# judge gate (needs qwen3:14b-q8_0 on the Mac: `ollama pull qwen3:14b-q8_0`; --check-only makes no calls)
.venv/bin/python scripts/judge_agreement.py --run runs/tier1/<ts> --n 300
```

Datasets: `locomo_refined`, `longmemeval_s` (and `longmemeval_refined` if it ever appears) use the binary
pipeline. `beam_100k` and `beam_1m` use the rubric pipeline. `--limit N` takes a category-stratified sample: a
seeded shuffle within each category, then round-robin across categories. `--qa-ids` picks exact questions.

Defaults: the reader is `qwen3:30b-a3b-instruct-2507-q4_K_M` (`TAM_CHAT_MODEL`), standing in for gpt-4o-mini.
The judge is `qwen3:14b` (Ollama's Q4_K_M) with thinking off, standing in for Qwen/Qwen3-14B. Both go through
Ollama's native API at `TAM_MODEL_URL`. The `--reader-api openai --reader-model ... --reader-url ...` and
`--judge-*` options point the same code at any OpenAI-compatible endpoint. That is the hook for the paid reader,
and for the 117,760 budget (see the next section).

**Caching and resume.** Every successful model call is stored in `runs/tier1/cache/llm_calls.sqlite`. The key
is sha256 of the API, model, Ollama model digest, messages and parameters. A rerun or a resumed run costs
nothing. So does a second arm that produces an identical prompt, or a second budget whose prefix is unchanged:
for a single-message arm on LoCoMo, all 100 items fit in 8,192 tokens, so the 30,000 pass replays from cache.
A new pull of a model tag changes its digest and so invalidates its entries. Neither errors nor context
overflows are cached. Rerunning into the same `--out` reuses a question's row only if it finished and was made
from the same items (each row carries `items_sha256`). A finished row includes a judge-parse error, which is a
final verdict. Any other question runs again and its new row supersedes the old one. Changing any setting
except `--concurrency` for an existing directory is refused.

**Phased execution (default).** All reader calls run first, then all judge calls. Ollama on the Mac keeps only
two models resident, and the other job's embedder holds one slot. Alternating reader and judge per question
therefore reloaded a model on 18 of the 20 reader and judge calls in each interleaved 8k smoke run, about
12 s each, which nearly doubled the per-question compute. `--interleaved` restores the per-question order.
Ollama runs one request at a time per model, so `--concurrency` above 1 mainly keeps the next request queued.

**Budgets and the 32,768-token context.** Ollama serves a 32,768-token context, so Tier 1 runs at 8,192 and
30,000, never at AML's 117,760. Budgets are counted in o200k_base tokens, like AML's. The local models use
the Qwen tokenizer, which measured **1.16 Qwen tokens per o200k token on LoCoMo** (the digits in timestamps
cost more) and **1.03–1.06 on BEAM**. A full 30,000-token LoCoMo-style prompt is therefore about 34,800 Qwen tokens
and does not fit. Requests send `truncate: false`, so Ollama refuses an over-long prompt with HTTP 400 and the
exact token count, instead of silently cutting the start of the prompt, which is where AML's instructions are.
This was checked against Ollama 0.40.13, which returned `request (52711 tokens) exceeds the available context
size (32768 tokens)` in about 11 s, before any prefill. `read_within_context` then rebuilds the rank-order prefix at the o200k budget that count implies, and records
it in the row as `context_fallback`. The reader still sees a prefix of the items in rank order with the
instructions and question intact. The summary counts these under `context.context_fallbacks`. The script
refuses a budget that cannot fit even at one Qwen token per o200k token. For 117,760, use a 128k reader:
`--reader-model gpt-oss:20b-128k --reader-ctx 131072` (needs a gpt-oss-20b variant with a 131,072-token
context), or `--reader-api openai --reader-model gpt-4o-mini --reader-ctx 128000` (paid; Stage 4 only).

## Inputs and outputs

**Items** (`--items`, `tam/tier1/items.py`). Items are already in rank order and Tier 1 never re-sorts them,
because AML "preserves participant response order". Accepted formats:

```
{"qa_id": "...", "items": [{"content": "...", "message_ids": ["..."], "score": 0.83}, ...]}   # arm output, JSONL
{"qa_id": "...", "data": [{"id": "...", "content": "...", "score": 0.8, "created_at": "..."}]}  # Search JSON
{"qa_id": "...", "response": {"data": [...]}}                                                 # wrapped
```

A JSON document holding one record, a list of such records, `{"questions": [...]}`, or
`{qa_id: items-or-Search-JSON}` is also accepted. The first line is exactly what `scripts/compare_arms.py
--dump-items` writes. For Search JSON, `message_ids` is `[id]`. Only `content` reaches the reader, as in AML.
`message_ids` feeds `evidence_in_context`: the share of the question's labelled evidence that made it into the
kept prefix, which links Tier 1 back to Tier 0. More than 100 items fails AML's contract. Tier 1 keeps the
first 100 and flags `truncated_to_top_k`.

**Per-question row** (`<dataset>_<arm>_<budget>.jsonl`):

- identity: `qa_id`, `category`, `governance`, `abstention`, `question`, `gold`
- context: `n_items`, `n_kept`, `prompt_tokens_o200k`, `items_tokens_o200k`, `kept_message_ids`,
  `evidence_in_context`, `context_fallback`
- reader: `answer`, and `reader_call` with model, wall seconds, the model's own prompt and completion tokens,
  finish reason, cached flag, and Ollama's load, prompt-eval and eval durations
- judge: `judge` holds the raw response, label or rubric scores with reasons, the `event_ordering` metrics and
  alignment decisions, and every call record
- result: `score` (s_i) and `error`

**Summary** (`.summary.json`, plus a run-level `summary.json`):

- mean s_i overall, by `category`, by `governance` and by abstention
- error counts and context statistics
- the measured Qwen/o200k token ratio
- per-call latency and throughput for reader, judge and equivalence calls, counting only uncached calls
- for BEAM, the dataset score under each of the three event-ordering readings

## Faithfulness to AML

Source: the official repo `AML-memory/agent-memory-leaderboard` at `1b8142b`. The local clone is
`~/research/aml-typedb-memory/a2-repo/agent-memory-leaderboard/`, and its findings are in
`~/research/aml-typedb-memory/a2-repo/NOTES.md` §4–6. The "Disclosed production parameters" are in the
2026-07-31 README fork `forks/ckirstenhaleq/README.md:24-42`.

### Reproduced exactly

| Element | AML | Tier 1 |
| --- | --- | --- |
| LoCoMo / LongMemEval answer template | `OPEN_ENDED_ANSWER_TEMPLATE`, `data/locomo-refined/pipeline.py:21-47` (same text at `data/longmemeval-s/pipeline.py:18-44`) | verbatim; a test re-reads the AML file |
| Binary judge | `ACCURACY_PROMPT`, `data/locomo-refined/pipeline.py:50-90`, filled by regex (`:130-140`), so the judge sees literal `{{ }}` | verbatim, same regex fill |
| Binary parse | first non-greedy `{...}`, `label` upper-cased and in {CORRECT, WRONG} (`:143-151`) | same code; s_i = 1 if CORRECT else 0 |
| BEAM answer template | `ANSWER_GENERATION_FOR_RAG`, `data/beam/pipeline.py:24-42` (upstream BEAM `src/prompts.py` @3e12035), `<context>`/`<question>` regex fill (`:171-173`) | verbatim |
| BEAM rubric judge | `UNIFIED_LLM_JUDGE_BASE_PROMPT` `:45-115`, cut at `## OUTPUT FORMAT:` and given `BATCH_OUTPUT_FORMAT` `:118-129` plus the preamble `:197-198`; all nuggets in **one** call as `[i] criterion` (`:190-198`) | verbatim, batched |
| BEAM parse | fenced or bare JSON, else greedy `{.*}`; `scores` list; every index once; score in {0, 0.5, 1}; non-empty reason (`:201-243`) | same code |
| BEAM s_i | `llm_judge_score` = mean of nugget scores (`:420`) | same |
| Event ordering | alignment `:302-341`: answer split on `"\n"`, each line YES/NO-compared with each unused rubric event (`EQUIVALENCE_SYSTEM_PROMPT` `:132-135`, max_tokens 8, "yes" in reply); `event_ordering_metrics` `:344-388`: F1, τ_b over the union with a tie rank, `final_score` = F1 × (τ_b+1)/2 | same code, sequential like AML |
| Answer parameters | temperature 0; BEAM `max_tokens` 512 (`:253-258`, `:439`); LoCoMo/LME send none (`complete()` takes `max_tokens` but never sends it, `:154-165`); text `.strip()`ped | same (see the safety cap below) |
| Judge parameters | temperature 0; BEAM judge max_tokens 1024 and `response_format: json_object` (`:404-410`, `:448`); Qwen3-14B with `enable_thinking=false` (`:259-263`; production: "Qwen JSON requests set enable_thinking=false") | temperature 0; 1024; Ollama `format: "json"`; native `think: false` for every judge call |
| Aggregation | s_i ∈ [0,1]; dataset score = mean; Overall = 100·Σs_i/N (organiser, issue #18) | mean s_i; also by category, by governance tag and by abstention |
| Abstention | no special case anywhere in AML's pipelines: LongMemEval `_abs` items use the same binary prompt against their gold ("You did not mention this information..."), BEAM abstention items use their rubric nugget | same; reported as its own group |

### Readings chosen where AML's code is ambiguous

1. **Budget scope and unit.** AML's API guide: "The shared 128,000-token Answer window reserves 8,192 output
   tokens and 2,048 safety tokens, leaving 117,760 input tokens. If needed, Answer keeps a token-counted prefix
   of Search candidates in returned rank order; the question, options, instructions, and archived Search
   response remain intact." Tier 1 reads this as: the **whole rendered prompt** fits the budget in o200k_base
   tokens (gpt-4o-mini's tokenizer). Candidates are dropped **whole** from the end, never cut mid-item, and
   there is no skipping ahead to a smaller later item. The template and question are never cut.
   `--scope items` counts only the joined items instead, which matches how Tier 0 counts its budget columns.
   The template costs about 290 o200k tokens for LoCoMo/LME (288 with AML's default names) or 73 for BEAM, so
   the two readings differ by about 3.5% at 8,192. Third-party AML replicas disagree:
   - TianXiMem hard-cuts the joined LoCoMo memories at the token limit, mid-item
     (`adapters/harness-TianXiMem/eval/harness/judge_items.py:500-507`);
   - matrixorigin counts the whole serialised prompt plus a 256-token margin
     (`adapters/harness-matrixorigin-memory_benchmarks/agent_memory_leaderboard/src/evaluation.py:180-184`).
2. **Slot and separator.** AML does not publish the orchestrator's record. The kept items go in as one list in
   the first slot each pipeline reads, and AML's own `memory_text` (`:97-104`) joins it with `"\n"`:
   - LoCoMo and LongMemEval: `speaker_1_memories`. `speaker_2_memories` is `""`, because one user_id per sample
     means one ranked list.
   - BEAM: `context`, the first key `context_text` reads (`:156-159`). The "Memories for user" wrapper never
     appears.

   Content is passed verbatim. `id`, `score` and `created_at` are not shown (the platform "reads only the
   declared fields"; only CL-bench renders `created_at`). The TianXiMem replica, which runs the official
   pipeline files unmodified, makes the same choices.
3. **Speaker names.** LoCoMo-Refined uses the conversation's `speaker_a` / `speaker_b`, for example "Memories
   for user Caroline:". LongMemEval has no speaker names, so the record carries none and AML's defaults apply:
   "speaker 1" / "speaker 2" (`:110-112`). The message contents already start with `User:` / `Assistant:`.
4. **BEAM event-ordering s_i.** The code writes `llm_judge_score` for every BEAM row and adds an
   `event_ordering` block for these questions. It never says which value is the score. **Tier 1 uses
   `final_score` = F1 × (τ_b+1)/2.** Three reasons:
   - production runs a dedicated "BEAM event alignment" phase (16 workers), which would be wasted if unused;
   - AML names that value `final_score`;
   - upstream BEAM also scores event ordering by the alignment, not the rubric mean.

   Upstream reports `tau_norm` (BEAM `src/evaluation/report_results.py:42-45`), not `final_score`. Each row
   records all three values, every BEAM summary gives the dataset score under each, and `--eo-score` switches.
   The choice moves BEAM by about 1/10 of the event-ordering delta, because event ordering is 10% of BEAM.
5. **Unparseable judge output.** AML's public run aborts. Tier 1 scores the question 0, sets
   `error: "judge-parse: ..."`, and counts it in the summary. The one exception is an event_ordering question
   scored by the alignment: it keeps its alignment score, because that score does not depend on the rubric
   reply, and it is still flagged. The judge text is cached, so a rerun gives the same verdict.

### What differs from AML, and why it is acceptable for comparing arms

| Difference | Effect | Mitigation |
| --- | --- | --- |
| Reader: qwen3:30b-a3b-instruct-2507 Q4_K_M instead of gpt-4o-mini | Absolute scores are not AML's. The local reader answers more verbosely, and the strict refined judge penalises extras. | Tier 1 exists for **paired deltas between arms** on identical prompts. Stage 4 re-reads with the paid reader through `--reader-api openai`. |
| Context 32,768, budgets 8,192 / 30,000 instead of 117,760 | Arms that rely on very long contexts are under-tested | 30,000 is the largest budget that fits; overflow is shrunk and flagged; the 117,760 hook needs a 128k reader |
| Qwen tokenizer ≠ o200k (1.16× LoCoMo, 1.06× BEAM) | A 30,000 o200k budget can exceed the reader's context | `truncate: false` + `context_fallback`; budgets stay in o200k so they mean the same as AML's |
| Judge: Ollama qwen3:14b Q4_K_M instead of Qwen/Qwen3-14B on SiliconFlow (unquantised) | Verdicts may differ on borderline answers | `scripts/judge_agreement.py`: at least 97% agreement with `qwen3:14b-q8_0` on 300 stratified answers before trusting Tier 1 |
| `response_format: json_object` becomes Ollama `format: "json"` | Both constrain the output to JSON | none needed |
| Safety caps where AML sends no `max_tokens`: reader 1,024, binary judge 1,024 | None seen in the smoke run (answers ~15–45 tokens, binary judge ~15) | every hit is flagged (`safety_cap_hit`) and counted |
| Production's answer request "intentionally does not send max_tokens" (README fork), while `data/beam/pipeline.py` sends 512 for BEAM | Unknown which applies in production | Tier 1 follows the pipeline code (512) |
| Retries, timeouts and concurrency differ (AML: 6 attempts, 120–180 s, 32 answer / 15 judge workers) | None on scores | n/a |
| Determinism: no seeds anywhere in AML; temperature 0 | Ollama greedy decoding can still vary with batching | the cache freezes the first output of every call, so a rerun scores the same text |

## Smoke run (2026-10-31)

Items came from the Tier 0 single-message ranking: NumpyRanker over the cached qwen3-embedding:0.6b vectors,
top_k 100, with item content `[YYYY-MM-DD HH:MM] <label>: text`. Questions were category-stratified with seed 0,
and the reader and judge ran on the Mac at concurrency 2.

- **28 distinct questions**: 15 LoCoMo-Refined and 10 BEAM 100K at 8,192, plus 3 of those BEAM questions
  again at 30,000.
- **Two modes**: the first runs were interleaved (`runs/tier1/smoke_20261031/`). The 5 extra LoCoMo
  questions ran phased (`runs/tier1/smoke_20261031_phased/`), which replayed the first 10 from cache.
- **Shared Mac**: another job was embedding datasets on the Mac the whole time, so every speed below is
  pessimistic.
- **One extra embedding call**: Tier 0 embeds only questions with evidence, so one BEAM abstention query was
  missing from the cache and was embedded with `--allow-embed`.

| Run | n | Score (0–100) | Mean kept items | Median prompt (o200k) | Evidence in context |
| --- | --- | --- | --- | --- | --- |
| LoCoMo-Refined, 8,192 | 15 | 26.7 (first 10: 10.0) | 100 of 100 | 4,626 | 0.94 |
| BEAM 100K, 8,192 | 10 (one per category) | 18.0 (event ordering by `final_score`; 19.2 by rubric mean, 20.6 by `tau_norm`) | 37.9 of 100 | 7,683 | 0.76 |
| BEAM 100K, 30,000 | 3 (temporal, multi-session, abstention) | 0.0 (the same 3 also scored 0 at 8,192) | 79 of 100 | 29,600 | 0.83 |

These scores mean little at this n; the run was a plumbing check. All 28 questions finished with no reader
errors, no judge parse errors, no safety-cap hits and no context fallbacks. At 30,000 the BEAM prompts came to
29,868–30,670 Qwen tokens (1.03 per o200k token), so they fit.

Looking at the answers:

- The judge is strict and plausible. "kickboxing, taekwondo, and rock climbing" against gold "Kickboxing,
  Taekwondo" is WRONG under the refined judge's extra-items rule.
- The reader is verbose and sometimes confabulates. On the abstention question it invented "12 attendees ...
  lively" at both budgets.
- qwen3:14b with thinking off returns fenced JSON with no explanation sentence. AML's parser accepts it.

Per-call cost. Ollama splits each call into load, prompt eval and generation, and reports time queued behind
other calls to the same model separately. The compute figures below exclude both load and queueing.

| Call | Prompt tokens (Qwen) | Output tokens | Compute per call | Prompt eval | Generation | Wall per call (as run) |
| --- | --- | --- | --- | --- | --- | --- |
| Reader, LoCoMo 8k | 5,200–6,500 | 12–15 | 13–18 s | 370–420 tok/s | 16–26 tok/s | 32 s interleaved, 35 s phased (incl. queue) |
| Reader, BEAM 8k | 8,169 | 43 | 24 s | 372 tok/s | 20 tok/s | 49.5 s interleaved |
| Reader, BEAM 30k | 30,326 | 14 | 154 s | 198 tok/s | 18 tok/s | 223 s interleaved |
| Judge, binary | 665 | 15 | 2.2 s | 170–190 tok/s | 11 tok/s | 17 s interleaved (12 s of it model reload), 5 s phased |
| Judge, BEAM rubric | 1,050 | 168 (reasons) | 20 s | 180 tok/s | 11.8 tok/s | 49 s interleaved |
| Equivalence (event ordering) | 86 | 2 | 0.5 s | | | 0.54 s; 27 calls for the one event-ordering question |

Wall clock: the 10 interleaved LoCoMo questions took 246 s and the 10 BEAM questions 521 s. The 5 new LoCoMo
questions took 118 s phased, including two model loads, and about 19.5 s per question in steady state.

## Wall-clock estimates for full passes (phased, Mac shared as above)

Ollama serialises calls to one model, so a pass takes about Σ reader compute + Σ judge compute plus two model
loads. The estimates use the measured rates: reader prompt eval about 370 tok/s at 8k and 198 tok/s at 30k,
the Qwen/o200k ratios (1.16 for LoCoMo, about 1.05 for LongMemEval, 1.03–1.06 for BEAM), and the judge costs
above. "Arm fills the budget" means the prompt reaches the budget, as a session- or window-level arm will. A
single-message arm on LoCoMo never exceeds about 5,800 o200k tokens.

| Dataset | Questions | 8,192, single-message arm | 8,192, arm fills the budget | 30,000, arm fills the budget |
| --- | --- | --- | --- | --- |
| LoCoMo-Refined | 1,382 | ≈ 7.5 h (19.5 s/q) | ≈ 11 h (29 s/q) | ≈ 62 h (161 s/q) |
| LongMemEval-S | 500 | (fills) | ≈ 3.8 h (27 s/q) | ≈ 22 h (158 s/q) |
| BEAM 100K | 400 | (fills) | ≈ 5 h (45 s/q: reader 24, rubric judge 20, alignment 1.5) | ≈ 19.5 h (176 s/q) |
| BEAM 1M | 700 | (fills) | ≈ 9 h | ≈ 34 h |

Reading the table:

- **At 8,192, one dataset per arm fits overnight.** Single-message LoCoMo takes 7.5 h, and the arm-comparison
  workload of LongMemEval-S plus BEAM 100K takes about 9 h.
- **At 30,000, full passes do not fit overnight.** Prompt eval is about 2× slower per token at 30k, and
  prompts are about 4× longer.
- **Three ways to shorten 30k runs:**
  - Run a stratified subset (`--limit`). For example, 300 LoCoMo questions take about 13 h, and 200 BEAM
    100K questions about 10 h.
  - Run on an idle Mac. Expect 1.3–2× faster, because the embedding job and the second resident model
    currently share the GPU.
  - Raise `OLLAMA_MAX_LOADED_MODELS`. This only matters with `--interleaved`.
- **The cache makes repeats free**:
  - re-judging, for example the judge-agreement check, which reuses the qwen3:14b verdicts from the run;
  - the 30k pass of any arm whose items all fit within 8k;
  - a second arm that returns the same items for a question.

## Surprises in AML's pipelines (beyond NOTES.md §6)

1. **BEAM event ordering scores a list of short topic labels against raw answer lines.** The reference list is
   the rubric nuggets themselves, for example `["Core functionality", "Transaction error handling", ...]`.
   The system list is `answer.split("\n")` (`data/beam/pipeline.py:424`). The consequences:
   - an answer that puts its events on one line scores F1 ≈ 0, whatever its order;
   - blank lines and preamble lines count as false positives;
   - an unmatched line that happens to be textually identical to a nugget still counts as a match (`:336-341`,
     `:368`).

   Answer format matters as much as order. Upstream BEAM reports `tau_norm` for event ordering
   (`report_results.py:42-45`), AML computes `final_score`, and neither says what enters s_i.
2. **Upstream BEAM's judge never fills `<question>`.** `compute_metrics.py:347-349` and its siblings replace only
   `<rubric_item>` and `<llm_response>`, so upstream's judge sees the literal text `<question>`. AML fills it
   (`:192-195`) and batches every nugget into one call. One malformed reply therefore costs the whole question,
   where upstream lost only one nugget.
3. **One judge reply sets the score for every nugget.** AML's batch prompt tells the judge to score each
   criterion "independently", but in a single reply. In the smoke run, qwen3:14b gave 168 tokens of reasons per
   BEAM question, so BEAM judging costs as much as reading. With `max_tokens` 1024, a question with many
   nuggets and long reasons risks truncated JSON, which aborts AML's public run. The TianXiMem replica saw a
   256-token cap truncate 129 of 250 judge replies on another dataset.
4. **Answer `max_tokens` differs between code and production.** The production README says the answer request
   "intentionally does not send max_tokens", while the BEAM pipeline sends 512. In the LoCoMo/LME pipelines
   `--max-tokens 256` is parsed but never sent.
5. **The Qwen tokenizer costs 16% more than o200k on LoCoMo**, mostly digits in timestamps, against 3–6% on
   BEAM. A memory format heavy in dates spends the reader's budget faster than AML's o200k counter shows.
