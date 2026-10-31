# Prepared dataset format

Every dataset loader in `tam/datasets/` writes the same three files under `data/prepared/<dataset>/`.
The harness, the Tier 0 recall check and the replay client read only these files, never the raw downloads.
The aim is to reproduce what the Agent Memory Leaderboard (AML) platform sends to Add and Search, plus the
evidence labels the platform never sends, kept in fields that start with an underscore.

Fields starting with `_` are **harness-only**. The replay client strips them before calling the service, and
the service must never see them. Anything that would leak a label (LongMemEval's `answer_` session prefixes,
`has_answer` flags, LoCoMo category codes) lives only in `_` fields or in `questions.jsonl`.

## `adds.jsonl`: one AML Add request per line, in platform order

```json
{"request_id": "locomo_refined:conv-26:chunk-0",
 "user_id": "locomo_refined:conv-26",
 "session_id": "locomo_refined:conv-26:s1",
 "messages": [{"role": "user", "content": "Caroline: Hey Mel! ...", "timestamp": 1683554160000}],
 "_message_ids": ["locomo_refined:conv-26:D1:1"],
 "_session_index": 0,
 "_chunk_index": 0}
```

- `messages[i]` follows the AML contract: `role` is `user` or `assistant`; `content` is a non-empty string
  that already carries the speaker label (`"<label>: "`) the way the platform renders it; `timestamp` is Unix
  milliseconds and is omitted when the source has none. Do not add a second speaker label.
- `_message_ids[i]` is the stable id of `messages[i]`: `<dataset>:<sample>:<source turn ref>`. When a long
  source turn is split into several messages (the platform splits at about 8,000 characters), every part
  gets the source id plus `#p<n>`, and evidence matches any part.
- Chunking follows the platform: within one source session, a new chunk starts at 20 messages or 2,000
  words, whichever comes first. Chunks never span sessions.
- Order is the platform's: by sample, then source session, then chunk.
- `user_id` is one isolation scope per sample (conversation, or LongMemEval question haystack).
- Ids are readable here for debugging. The live platform sends opaque ids, so the service must never parse them.

## `questions.jsonl`: one Search call per line

```json
{"qa_id": "locomo_refined:conv-26:q12",
 "user_id": "locomo_refined:conv-26",
 "query": "When did Caroline go to the LGBTQ support group?",
 "options": null,
 "answer": "7 May 2023",
 "category": "temporal",
 "evidence": ["locomo_refined:conv-26:D1:3"],
 "question_time": null,
 "after_add_index": null,
 "governance": null}
```

- `query` and `options` are exactly what Search receives (`options` is a list of strings or null).
- `answer` is the gold answer as the dataset gives it (string, or list for list answers).
- `category` is the dataset's own category, mapped to a readable name. The raw code goes in `category_raw`.
- `evidence` lists message ids from `adds.jsonl`. Empty when the dataset has no evidence label for the
  question; such questions are excluded from recall metrics and counted separately.
- `question_time` is the dataset's notion of "now" for the question (ISO 8601), when it has one. AML does not
  send it; it is for analysis only.
- `after_add_index`: for interleaved replays, the number of this user's Adds that precede the question.
  Null means after all of them.
- `governance` tags questions that exercise the typed layer, for Stage 3 pooling: `knowledge_update`,
  `contradiction`, `deletion`, `temporal`, or null. Set only from the dataset's own labels, never by a model.

## `manifest.json`

```json
{"dataset": "locomo_refined", "source": "<url>", "revision": "<commit or file sha256>",
 "license": "...", "prepared_at": "...", "loader_version": 1,
 "counts": {"samples": 10, "sessions": 272, "messages": 5882, "adds": 399, "questions": 1382,
            "questions_with_evidence": 1380, "evidence_unresolved": 1},
 "notes": ["anything surprising about this dataset"]}
```

`evidence_unresolved` counts evidence references that did not map to a message. It should be zero, and any
non-zero value is listed in `notes` with examples.

## Changes

Minimal extensions made while writing the first four loaders (`tam/datasets/`, 2026-10-31). None changes what
the service receives; all of them are harness-side.

1. **Split parts are numbered from 1**: `<id>#p1`, `<id>#p2`, ... An unsplit message has no suffix.
2. **`_chunk_index` is the chunk's position within its source session** (0, 1, ...); the number in
   `request_id` (`chunk-<n>`) counts the user's Adds across all sessions. `_session_index` is the session's
   0-based position within the user.
3. **Unresolved evidence leaves `evidence`.** A reference that names no message is removed from `evidence`
   and kept in `_evidence_unresolved` (counted in `evidence_unresolved`). A reference that names more than one
   message (BEAM 1M restarts its message ids in four conversations) is not guessed: it is removed from
   `evidence`, its candidate ids are listed as a group in `_evidence_ambiguous`, and the manifest counts it in
   `evidence_ambiguous`. A question whose evidence is all ambiguous has `evidence: []`.
4. **More harness-only question fields** (all optional, all start with `_`): `_source_id` (the dataset's own
   question id), `_abstention` (true for questions whose correct answer is that the memory lacks it),
   `_evidence_sessions` (LongMemEval session-level evidence, as session ids of `adds.jsonl`), `_rubric` and
   `_difficulty` (BEAM), `_multimodal` (LoCoMo `is_multi_modality`). `category_raw` is always present.
5. **`answer` may also be a number** when the dataset gives one (32 LongMemEval answers are integers).
6. **Governance for LoCoMo temporal questions.** The `questions.jsonl` example above shows `governance: null`
   on a LoCoMo temporal question; the loader tags LoCoMo category 2 as `temporal`, like LongMemEval's
   temporal-reasoning and BEAM's temporal_reasoning/event_ordering, since it is the dataset's own label.
7. **Extra manifest keys**: `input_fingerprint` (pinned inputs + loader code; the prepare script skips a
   dataset whose fingerprint is unchanged), `files` (pins and where each raw file came from), more `counts`
   (`source_messages`, `split_parts`, `evidence_refs`, `evidence_ambiguous`, `messages_without_timestamp`,
   `empty_sessions`, `max_add_words`, `max_message_chars`, `categories`, `governance`, plus per-dataset
   extras), and per-dataset blocks: `leak_check` (LongMemEval: label-like tokens that occur naturally in the
   source text), `local_copy_matches` (LoCoMo-Refined), `hf_equivalent` (BEAM).
8. **Rendering options are recorded in the manifest** and are part of `input_fingerprint`, so switching one
   rebuilds: `add_shape` (LoCoMo-Refined: `alluser`, the default, or `official`) and `markers` (BEAM: `keep`, the
   default, or `strip`). Neither changes message ids or evidence. `add_shape` changes only `role`; `strip`
   shortens content, so it can move Add boundaries.
9. The manifest example above now shows the actual LoCoMo-Refined counts (it showed 310 Adds and 1,540
   questions; the prepared dataset has 399 and 1,382).
