# Stage 0 datasets

Four public benchmarks prepared as the Agent Memory Leaderboard (AML) platform would send them to our Add and
Search endpoints, plus the evidence labels the platform never sends. The format is `docs/DATA_FORMAT.md`; the
code is `tam/datasets/`; the contract tests are `tests/test_datasets.py`.

```
python scripts/prepare_datasets.py all            # or: locomo_refined longmemeval_s beam_100k beam_1m
python scripts/prepare_datasets.py beam_1m --force # re-download and rebuild
python scripts/prepare_datasets.py locomo_refined --locomo-shape official   # default: alluser
python scripts/prepare_datasets.py beam_100k --beam-markers strip           # default: keep
python -m pytest tests/test_datasets.py            # fixture end-to-end tests + contract checks
```

Raw downloads land in `data/raw/<name>/`, outputs in `data/prepared/<name>/` (both gitignored). Every input
is pinned (git commit + sha256 or git blob id, Hugging Face commit + LFS sha256) and verified on download. A
re-run is a no-op unless the pinned inputs, the rendering options or the loader code changed. A full first run
takes a few minutes, mostly downloads (≈450 MB raw); data/ then holds ≈900 MB (raw + prepared).

Rendering options (recorded in each manifest and in its `input_fingerprint`, so switching rebuilds):

| Option | Dataset | Values | Effect |
| --- | --- | --- | --- |
| `--locomo-shape` | locomo_refined | `alluser` (default), `official` | `alluser`: every message role `user`, speaker only in the content label. `official`: the dataset's roles. Content, ids, chunks and evidence are byte-identical between the two (checked on the full dataset). |
| `--beam-markers` | beam_100k, beam_1m | `keep` (default), `strip` | `strip` removes BEAM's `->-> b,n` turn markers (`beam.strip_markers`; all 31,734 markers in both splits, none left behind, no message emptied). Shorter content can move Add boundaries. |

`TAM_LOCOMO_LOCAL_DIR` (optional, `os.pathsep`-separated) names local copies of LoCoMo-Refined: they are used
only if the pinned download fails, and their sha256 match is recorded in the manifest (`local_copy_matches`).

Tests: `tests/test_datasets.py` runs each loader end to end on tiny synthetic raw inputs in `tests/fixtures/`
(source formats mimicked: captions, labels, persona names, the system → `user:` fold, BEAM id restarts,
LongMemEval label hygiene, both LoCoMo shapes, both marker modes) and the same contract validator over every
prepared dataset. Contract checks on prepared data skip, with the reason, when a dataset is not prepared.

## Summary

| | LoCoMo-Refined | LongMemEval-S | BEAM 100K | BEAM 1M |
| --- | ---: | ---: | ---: | ---: |
| samples (= user_ids) | 10 | 500 | 20 | 35 |
| source sessions | 272 | 23,867 | 90 | 350 |
| source turns | 5,882 | 246,750 | 5,732 | 74,630 |
| messages sent (after 8,000-char splits) | 5,882 | 246,957 | 5,800 | 74,948 |
| Adds | 399 | 33,785 | 1,080 | 14,311 |
| Adds per user (mean) | 40 | 68 | 54 | 409 |
| words per Add, p50 / p99 | 452 / 763 | 1,169 / 1,994 | 1,719 / 1,999 | 1,702 / 1,998 |
| questions | 1,382 | 500 | 400 | 700 |
| questions with evidence | 1,380 | 479 | 355 | 609 |
| evidence references (resolved) | 1,979 | 896 | 1,094 | 5,159 |
| evidence unresolved | 1 | 0 | 0 | 0 |
| evidence ambiguous | 0 | 0 | 0 | 198 |
| governance `temporal` | 299 | 133 | 80 | 140 |
| governance `knowledge_update` | 0 | 78 | 40 | 70 |
| governance `contradiction` | 0 | 0 | 40 | 70 |
| messages without timestamp | 0 | 0 | 0 | 0 |

The exact figures for a given preparation are in each `manifest.json` (`counts`, `notes`).

## How the platform renders conversations (shared by all loaders)

What AML documents, what participants observed in real traffic, and what we had to choose. Sources: AML API
guide (`site-contract/` in the AML study), the third-party capture of a Cycle-2 formal run
(`adapters/harness-TianXiMem/eval/harness/add_shape.py`, `batching.py`), and the AML study's local replay
(`local-harness/aml_local_run.py`); all under `~/research/aml-typedb-memory/a2-repo/`.

| Rule | Status | Implementation (`tam/datasets/common.py`) |
| --- | --- | --- |
| One Add per slice of one source session; a new slice at 20 messages or 2,000 words, whichever first; never across sessions | documented | `chunk_messages`: a new chunk starts when the current one has 20 messages or the next message would take it over 2,000 words |
| Words are counted by the platform's "frozen Adapter" | documented, counter unpublished | whitespace tokens of the rendered content (label included). The capture's per-Add p99 is 2,056 words, so the real counter differs slightly |
| A single message over 2,000 words | undocumented | sent alone in its own Add (BEAM 100K has 7 such messages, BEAM 1M 6, all ≤ 8,000 chars) |
| Speaker label inside `content`: `"<label>: <text>"` | observed (93.9% of captured messages) | `render_message` |
| A source `system` message arrives as role `user`, label `user` | observed (byte-level) | `render_message` (none of these four datasets has one) |
| Messages over ≈8,000 characters, label included, are split into consecutive same-role messages, each re-labelled | observed (2,514 captured messages of exactly 8,000 chars, none longer) | `split_labelled`: pieces of `label + ": " + slice`, slices concatenate to the full text; ids `<id>#p1`, `#p2`, ... |
| Messages keep source order; `timestamp` is Unix ms, omitted when the source has none | documented | |
| One `user_id` per sample; every question of the sample searched under it with `top_k` 100 | documented | `options` is null for all four datasets (no multiple choice) |

Choices where AML's behaviour is unknown, applied the same way in every loader:

* **Session dates go in `timestamp` only, not in the text.** The capture shows content starting with the
  speaker label, so no date prefix is added. (One captured probe family, HaluMem, carried a `[Time: ...]`
  prefix instead; none of ours.)
* **Source times without a zone are read as UTC**, matching the example in DATA_FORMAT.md (conv-26 session 1,
  "1:56 pm on 8 May, 2023" = 1683554160000). The organisers work in UTC+8; if the platform reads times in UTC+8,
  every timestamp is 8 hours earlier, enough to move LoCoMo's "12:xx am" sessions to the previous day.
* **Every message of a session carries the session's time.** The sources give one time per session (LoCoMo,
  LongMemEval) or per batch (BEAM). We add no synthetic per-message offsets (the AML study's local harness
  added +1 s per message; the third-party harness notes a synthetic 60 s clock in captured traffic, apparently
  for datasets without times). Order within a session is the message order.
* **Text is sent verbatim** (no stripping; the capture had 3,669 messages with edge whitespace).
* **Empty source turns are not sent** (contract: content must be non-empty). Only LongMemEval has them (12).

## LoCoMo-Refined (`locomo_refined`)

* **Source**: github.com/mem-eval-suite/LoCoMo_refined @ `887091190789e8d6760e70b9edd696539923dc4f` (v1.0.0,
  current main), `data/public/conversations.jsonl` (sha256 `abbe2200…`) and `questions.jsonl`
  (sha256 `4dd84cf6…`). Downloaded from GitHub; byte-identical to both local copies in the AML study
  (recorded in `manifest.json` → `local_copy_matches` when `TAM_LOCOMO_LOCAL_DIR` names them).
* **Licence**: CC BY-NC 4.0 (derived from snap-research/locomo, also CC BY-NC 4.0). Non-commercial: fine for
  local evaluation, check with counsel before any other use.
* **Shape**: 10 users (conversations, two humans each); one Add session per LoCoMo session (session ids keep
  LoCoMo's 1-based numbering, `…:s1`); message ids are LoCoMo's `dia_id` (`locomo_refined:conv-26:D1:3`).
* **Rendering**:
  * Content `"<real name>: <text>"`. **Roles: `alluser` by default**: every message is role `user` and the
    speaker is only in the content label. The third-party capture saw the scored LoCoMo pool (23/23 scored
    users, which is the Streaming pool) at 100% role `user` (`adapters/harness-TianXiMem/eval/harness/
    add_shape.py`, `tests/test_harness.py:240`). `--locomo-shape official` uses the dataset's own `role` field
    instead (speaker_a → `user`, speaker_b → `assistant`); that harness's default shape keeps source roles
    (82.9% of all captured messages, across datasets, kept theirs). Only `role` differs between the two.
  * **Image turns** (1,226 turns with a BLIP caption, 910 of them with an image URL): AML's rendering is
    unpublished, so the caption is appended as `" [shares a photo: <caption>]"` (the AML study's local-harness
    rendering; LoCoMo's own scripts use `" and shared <caption>."` or `"[shares <caption>]"`). Image URLs and
    the image search `query` are not sent. 521 of the 1,382 questions are image-related (`_multimodal`).
  * Timestamp: the session `date_time`, as UTC, on every message of the session.
* **Questions**: `qa_id` `locomo_refined:conv-26:q<qa_index>` (`_source_id` keeps `conv-26#q0000`); `answer`
  is the list of acceptable answers. Categories keep LoCoMo's codes (LoCoMo-Refined does not change them and
  dropped category 5, adversarial): 1 multi-hop 213, 2 temporal 299, 3 open-domain 68, 4 single-hop 802.
  Category 2 → governance `temporal`.
* **Surprises**: 5 evidence strings are malformed in the source. Four are repaired mechanically (`"D8:6; D9:17"`,
  two space-separated lists, zero-padded `"D30:05"`); `"D"` (conv-42 q172) cannot be resolved and is the one
  unresolved reference. Two questions have no evidence at all. Sessions are short (21.6 turns on average), so
  every Add is bounded by the 20-message rule (max 801 words).

## LongMemEval-S (`longmemeval_s`)

* **Source**: huggingface.co/datasets/xiaowu0162/longmemeval-cleaned @ `98d7416c24c778c2fee6e6f3006e7a073259d48f`
  (current main, 2025-09 cleaned release), `longmemeval_s_cleaned.json`, 277,383,467 bytes, sha256 = LFS oid
  `d6f21ea9…`. Parsed as a stream (one haystack at a time).
* **Licence**: MIT.
* **Shape**: 500 questions, each with its own haystack of 38–62 sessions (mean 47.7) → 500 users. Ids are
  positional and opaque: user `longmemeval_s:q042` (file order), session `…:s<haystack position>`, message
  `…:s<pos>:t<turn index>`.
* **Label hygiene**: source session ids carry `answer_` on evidence sessions, turns carry `has_answer`, and 30
  question ids end in `_abs`. None of these reach the Add payload (users, sessions and messages use positional
  ids; the original `question_id` is `_source_id` in questions.jsonl). `tests/test_datasets.py` greps the
  non-underscore payload: `has_answer` never occurs; `answer_` occurs only as `answer_start`/`answer_end`
  identifiers inside source code that users pasted (12 + 12 occurrences, recorded in `leak_check`).
* **Rendering**: `"User: <text>"` / `"Assistant: <text>"` (labels seen verbatim in the capture); roles kept.
  Timestamp: the session's `haystack_dates` value (`2023/05/20 (Sat) 02:21`) as UTC, on every message of the
  session. 190 turns over 8,000 characters are split (409 parts; longest turn 76,560 chars).
* **Questions**: `query` = `question`; `answer` as given (468 strings, 32 integers); `category` = `category_raw`
  = `question_type` (multi-session 133, temporal-reasoning 133, knowledge-update 78, single-session-user 70,
  single-session-assistant 56, single-session-preference 30). Governance: knowledge-update →
  `knowledge_update`, temporal-reasoning → `temporal`. `question_date` → `question_time` (ISO, UTC); AML's
  pipeline never sends it. Abstention items (30, `_abs`) keep their question type and get `_abstention: true`;
  LongMemEval's own retrieval metrics skip them.
* **Evidence**: turns with `has_answer: true` (896 turns: the user turn and usually the assistant reply).
  Session-level evidence (`answer_session_ids`) is kept as `_evidence_sessions` (opaque session ids). 21
  questions have no `has_answer` turn; all 21 are abstention items (the other 9 abstention items do have
  evidence turns).
* **Surprises**:
  * **Haystacks share sessions.** 246,750 turns are sent in total but there are only 199,509 unique (source
    session, turn) pairs over 19,195 unique source sessions (23,867 haystack sessions). A shared session has
    identical content in every haystack, so per-user isolation is what keeps questions apart.
  * 211 of 500 haystacks are not in chronological order; sessions are sent in source order.
  * 1,475 haystack sessions are dated after their question's `question_date`.
  * 12 turns are empty (none is evidence) and are not sent.
  * Chunks bind on words here: Adds average 1,169 words, and 301 of 33,785 reach 20 messages.

## BEAM 100K (`beam_100k`) and BEAM 1M (`beam_1m`)

* **Source**: github.com/mohammadtavakoli78/BEAM @ `3e12035532eb85768f1a7cd779832b650c4b2ef9`, the
  `UPSTREAM_COMMIT` that AML's `data/beam/pipeline.py` pins (later commits only touch evaluation code). Per
  conversation: `chats/<100K|1M>/<id>/chat.json`, `probing_questions/probing_questions.json`, and
  `main_spec.txt` (persona profile). Each file is verified against its git blob id in the tree of that commit
  (tree listing cached as `data/raw/<name>/git-tree-3e12035532eb.json`).
  * Why GitHub and not the Hugging Face parquet: AML's traffic labels BEAM user turns with the persona name,
    which is in HF `user_profile` and, identically, in GitHub `main_spec.txt`; the GitHub files are plain JSON
    (no pyarrow needed) and are the commit AML pins. Checked once on 2026-10-31 against HF `Mohammadta/BEAM`
    (datasets-server, revision `3205395e897e7318c7b094ef4e6047b9b82dbb03`): chat, persona name and probing
    questions identical for all 20 100K conversations and for 1M conversations 1, 5, 26 and 34.
* **Licence**: MIT (GitHub repo); the HF card says CC BY-SA 4.0. Attribution required either way.
* **Shape**: one user per conversation (20 and 35); one session per BEAM batch (3–5 per 100K conversation, 10
  per 1M conversation), session id `…:b<batch_number>`; message id `…:b<batch>:m<BEAM message id>`. The 1M
  loader handles one conversation at a time (each chat.json is ≈5 MB; BEAM 1M is ≈4.6 M characters per user).
* **Rendering**: user turns `"<persona name>: <text>"` (name from `Name:` in main_spec.txt, e.g. `Craig Baker`),
  assistant turns `"Assistant: <text>"`, as seen in the capture. Text is verbatim, including BEAM's
  `->-> <batch>,<n>` turn markers at the end of most user turns (2,199 messages in 100K, 29,535 in 1M); whether
  AML strips them is unknown. They are kept by default; `--beam-markers strip` removes them. (The prepared BEAM
  files of 2026-10-31 were built with `keep`, before the switch existed; their content equals `keep`.) Timestamp: the batch's `time_anchor` (`March-15-2024`, on the batch's first
  message) as midnight UTC on every message of the batch; every batch has one. Long turns are split at 8,000
  characters (20 turns in 100K, 213 in 1M); 7 messages in 100K and 6 in 1M are over 2,000 words (all ≤ 8,000
  chars) and sit alone in their Add.
* **Questions**: 20 per conversation, 2 per ability, in a fixed ability order; `qa_id`
  `beam_100k:conv-1:<ability>:<i>`. `category` = ability. Governance: knowledge_update → `knowledge_update`,
  contradiction_resolution → `contradiction`, temporal_reasoning and event_ordering → `temporal`. `answer` is
  the item's `answer` / `ideal_answer` / `ideal_response` / `ideal_summary` / `expected_compliance` (whichever the
  ability has); AML judges against the rubric, kept as `_rubric`. `_abstention` marks the abstention ability.
* **Evidence**: `source_chat_ids`, which are BEAM message ids, so evidence is message level. They come as a list,
  a list with nested lists (event ordering groups), or a dict of lists (`first_statement`/`second_statement`,
  `original_info`/`updated_info`, `first_event`/`second_event`); all are flattened. They point at user turns
  and, for summarization, information extraction and multi-session reasoning, also at assistant turns.
  Abstention questions have no evidence by design; 1 preference-following and 4 summarization items per split
  also have none.
* **Surprise (1M only)**: conversations 5, 26, 33 and 34 restart BEAM's message ids at a later batch (5 at
  batch 10, 26 at batch 9, 33 at batch 10, 34 at batch 8), so 198 `source_chat_ids` (in 41 questions) name two
  messages. BEAM generated these ids by showing an LLM `chat_id: <id>` lines, so the reference is genuinely
  ambiguous. They are not guessed: they go to `_evidence_ambiguous` as candidate pairs and are counted in
  `evidence_ambiguous`; 16 questions are left with no unambiguous evidence. (A word-overlap check suggests
  the earlier copy is meant in about 4 of 5 cases, which is not reliable enough to label with.)

## Label noise in the sources

Hand-reading a sample of questions against their evidence found about 5% questionable evidence in the
datasets themselves (not introduced by the loaders). Examples:

* `beam_100k:conv-14:knowledge_update:1` "How many cupcakes did I order for the event?" (gold "30 cupcakes"):
  `source_chat_ids` point at messages 132 and 156, which are about Netflix buffering and a movie-marathon
  list. The cupcake turns are messages 66 and 118.
* `locomo_refined:conv-42:q43` "What is something Nate gave to Joanna that brings her a lot of joy?" (stuffed
  toy pup): evidence D13:9 fits, D24:2 (Joanna revising a recipe) does not.
* `locomo_refined:conv-50:q53` "Where was Calvin located in the last week of October 2023?" (Boston): evidence
  D28:1 mentions a party at his Japanese house, not Boston.

Evidence recall is therefore an upper-bounded, slightly noisy proxy: a few percent of misses are label errors.
The labels are used as given; nothing is relabelled.

## Open questions for the organisers

These would change the rendering and are listed so they can be confirmed (AML study NOTES §11, items 5 and 9):
roles of two-human LoCoMo dialogues (source roles vs all `user`); how image captions are rendered; whether the
date is ever put in the text; the timezone of `timestamp`; per-message vs per-session timestamps; the
Adapter word counter; whether BEAM's `->->` markers are stripped; whether AML's private "refined" bundles
(e.g. LongMemEval-Refined) differ from these public files.
