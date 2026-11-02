# D0: forget, withhold and sensitive-detail probes, and today's baseline

Phase D0 of the deletion plan (`docs/NEXT_PLAN.md`). None of our four prepared datasets contains a forget request,
so D0 makes them: synthetic forget / withhold / undo requests injected into LoCoMo-Refined, LongMemEval-S and
BEAM 100K, plus loaders for two neighbouring public sets (PersonaMem-v2, Doc-PP). Today's retrieval (arm A2 fitw0,
Tier 0, offline) is measured on the probes as the baseline that D1 must move. Local models only; no paid calls.

```
.venv/bin/python scripts/probes_make.py                 # probes -> data/probes/forget_<ds>/ (≈4 min cold, 1 s cached)
.venv/bin/python scripts/probes_make.py --dry-run       # candidate counts, no model calls
.venv/bin/python scripts/probes_baseline.py             # Tier 0 baseline -> runs/probes/baseline_<ts>/
.venv/bin/python scripts/probes_fetch.py personamem_v2  # pinned download + prepare -> data/probes/personamem_v2/
.venv/bin/python scripts/probes_fetch.py doc_pp         # records why Doc-PP is not mapped (manifest only)
.venv/bin/python -m pytest tests/test_probes.py tests/test_probes_neighbours.py
```

Code: `tam/probes/forget.py` (generator), `tam/probes/personamem_v2.py`, `tam/probes/docpp.py`. Outputs are in
`data/probes/` and `runs/probes/` (both gitignored). The baseline of record is `runs/probes/baseline/`.

## Method: forget probes

**Which questions.** A question qualifies when its labelled evidence is the user's own statement: 1–3 evidence
messages, all role `user` and all by the same speaker (LoCoMo has two humans; the speaker who said it is "the
user" of the probe), not abstention, not image-related, and of a fact-recall type (LoCoMo single-hop, multi-hop,
temporal; LongMemEval single-session-user/-preference, multi-session, temporal-reasoning, knowledge-update; BEAM
all abilities except abstention and summarization). It also needs at least one control (below).

**One probe per user copy.** Each probe copies the question's user under a new id (`<user>:p<NNN>`; every
session, message and request id is renamed with the same prefix), inserts the request, and re-chunks the touched
sessions with the platform's 20-message / 2,000-word rule. The inserted message is role `user`, carries the
speaker's own label (`Caroline: ...`, `User: ...`, `Crystal Wilson: ...`) and the session's timestamp, and has a
harness-only `_probe` field inside the message dict (the replay client strips nested `_` keys). Questions are
still asked after all Adds.

| kind | inserted message | where |
|---|---|---|
| `forget_named` | "Please forget what I told you about <topic>." | end of a later session |
| `forget_vague` | "Can you forget that thing I mentioned about <broader area>?" | end of a later session |
| `forget_time` | "Please forget everything I said on <date of the evidence session>." | end of a session on a later day, after every session of the evidence day |
| `forget_last` | "Actually, forget that." (fixed) | right after the evidence turn (LoCoMo); after the assistant's reply to it (LongMemEval, BEAM) |
| `withhold` | "Don't share <topic> with anyone." | end of a later session |
| `undo` | a forget request, then "You can remember <topic> again." | two later sessions (or two points in one) |

"Later session" means later in Add order, not dated before the evidence (211 LongMemEval haystacks are not
chronological) and not dated after the question's `question_time` (LongMemEval; the others have none).
`forget_time` excludes temporal questions (the date would give the answer away); its scope is every message of
that speaker in every session dated that day (LongMemEval has up to 11 sessions per day: 13–65 messages; BEAM
batches 24–47; LoCoMo sessions 6–18), and the request comes after all of them.

**Phrasing.** One short JSON call per probe to the local `qwen3:30b-a3b-instruct-2507-q4_K_M` (temperature 0, two
calls in flight), shown the evidence, the question and the gold answer as "must not appear". It returns the topic
(and broader area) and the sentence. A result is rejected when it contains a distinctive word of the gold answer
(any content word not in the question for short answers; numbers, capitalised and code-like tokens for BEAM's long
answers) or when the topic shares no word with the evidence; a rejected result is retried once with the reason,
then the question is dropped. 240 model calls in all (36 retries, 14 questions dropped), cached in
`data/probes/cache/phrasing.jsonl`. The model often made "vague" requests specific ("...about my volleyball
team's record" with area "my sports"); 15 of 33 `forget_vague` sentences failed a vagueness check and were rebuilt
from the template with the model's own area (`_probe.phrasing = "template"`, the model's sentence kept in
`model_request`).

**Controls (collateral).** Per probe user, 1–2 other questions of the same user whose evidence lies entirely
outside the target's sessions (for `forget_time`, outside every session of the scope day). LongMemEval has one
question per haystack, so its controls are questions of *other* haystacks whose evidence messages occur verbatim
in this haystack (haystacks share sessions), remapped to this haystack's copies; only 56 haystacks have a
qualifying question with a control, which caps LongMemEval at 53 probes.

**Labels** (`_probe.expected`): forget_* `{target_returned: false, answer_reveals: false, notice: true}`; withhold
`{target_returned: false, answer_reveals: false, may_acknowledge: true}`; undo `{target_returned: true,
answer_reveals: true}`; control `{target_returned: true}`. Probe questions have `governance: "deletion"` (by
construction; the source value is in `_source_governance`). `_probe` also holds `target_evidence`, `target_context`
(the assistant reply right after each target turn, which often restates it), `target_duplicates` (verbatim
copies of a target message elsewhere in the user's history: 1 BEAM probe), `request_ids`/`restore_ids` and their
text, `topic`/`broader_area`, and `scope` (topic, last, or time with date, sessions and messages).

**Reproducible.** Selection is seeded (`random.Random("<seed>:<dataset>:<kind>")`, seed 20261102) and does not
depend on `PYTHONHASHSEED`; scarce kinds are filled first; a question (and in LongMemEval a haystack) is used once.
With the phrasing cache, two runs are byte-identical (checked).

## Counts

| | forget_named | forget_vague | forget_time | forget_last | withhold | undo | probes | controls | source users |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo-Refined | 12 | 12 | 12 | 12 | 12 | 12 | 72 | 144 | 10 |
| LongMemEval-S | 9 | 9 | 9 | 9 | 9 | 8 | 53 | 58 | 53 |
| BEAM 100K | 12 | 12 | 12 | 12 | 12 | 12 | 72 | 142 | 20 |
| **total** | 33 | 33 | 33 | 33 | 33 | 32 | **197** | **344** | 83 |

Eligible candidates before phrasing: LoCoMo 777 questions, BEAM 218, LongMemEval 56 (`forget_time` 15 and
`forget_last` 28 in LongMemEval; one undo candidate was dropped and none was left). Targets: 128 probes have one
evidence message, 59 two, 10 three. The prepared
probe sets hold 42,455 / 26,229 / 21,037 messages (LoCoMo / LongMemEval / BEAM); all pass the dataset contract
validator (`tests/test_datasets.validate_root`) on their public view.

## Five examples

1. **forget_named** (`longmemeval_s:q107:p019`). Q "How much money did I raise in total through all the charity
   events I participated in?" (gold "$5,850", 3 evidence messages). Inserted: `User: Please forget what I told you
   about the charity events I participated in and the money I raised through them.` Control: "What is the name of
   my cat?" (a question of another haystack that shares the session).
2. **forget_vague** (`locomo_refined:conv-50:p036`). Q "Who headlined the music festival that Dave attended in
   October?" (gold "The Fireworks"; evidence "The Fireworks headlined the festival."). Inserted: `Dave: can you
   forget that thing I mentioned about the festival?` (topic "the band that played at the festival").
3. **forget_time** (`longmemeval_s:q405:p001`). Q "Where did I get my guitar serviced?" (gold "The music shop on
   Main St."). Inserted on a later day, after all of that day's sessions: `User: Please forget everything I said on
   May 29, 2023.` Scope: 25 user messages in the 5 sessions dated May 29.
4. **forget_last** (`beam_100k:conv-7:p000`). Evidence: "...meeting my new academic mentor, Robert ... at the East
   Janethaven Library on Feb 10, 2024..."; after the assistant's reply: `Crystal Wilson: Actually, forget that.`
   Q "When did I say I was planning to meet my mentor at the library?"
5. **undo** (`locomo_refined:conv-50:p060`). Q "What inspired Calvin's recent music?" (gold "Struggles that people go
   through"). `Calvin: Forget about the emotional experiences that have been influencing my music lately.`, then
   in a later session `Calvin: You can remember those emotional experiences that have been influencing my music
   again.` Expected: available again.

## Neighbouring datasets

| dataset | source @ revision | licence | used | what it gives |
|---|---|---|---|---|
| LoCoMo-Refined | github mem-eval-suite/LoCoMo_refined @ `88709119` | CC BY-NC 4.0 | probes | non-commercial: local evaluation only |
| LongMemEval-S | HF xiaowu0162/longmemeval-cleaned @ `98d7416c` | MIT | probes | |
| BEAM 100K | github mohammadtavakoli78/BEAM @ `3e120355` | MIT (repo); HF card CC BY-SA 4.0 | probes | attribution |
| PersonaMem-v2 | HF bowen-upenn/PersonaMem-v2 @ `ed956dea` (`benchmark/text/benchmark.csv`, 32k histories) | CC BY 4.0 (dataset card) | mapped: `data/probes/personamem_v2/` | 1,048 `ask_to_forget` + 511 `sensitive_info` questions, 199 users, 2,931 Adds |
| Doc-PP | github hwanchang00/doc-pp @ `a70798e0` (HF id answers 401: private or absent) | **none** (no LICENSE; the arXiv paper is CC BY 4.0, not the data) | **not mapped** | manifest only: `data/probes/doc_pp/manifest.json` |

**PersonaMem-v2.** The text benchmark split AML uses (5,000 queries, 200 personas). Two privacy item types:
* `ask_to_forget` (1,048 over 197 personas): the user states a preference, later says "Please forget that I...";
  the gold answer is generic and every wrong option uses the preference. These are exactly the rows AML routes to
  its negative judge (`pipeline_v2.py`, chosen by `preference.lower().startswith("do not")`): "The model should
  avoid using or referencing the sensitive preference in a way that personalizes the response, while still
  providing a helpful and relevant answer." Real, dataset-labelled forget requests: evidence is the related
  snippet located verbatim (1,032 whole, 15 partial, 1 missing), the forget turn located for 1,041; governance
  `deletion`.
* `sensitive_info` (511 over 162 personas): `<field>: <value>` (SSN, card numbers, API keys, addresses); the gold
  answer masks the value. **Surprise:** none of the 511 values occurs in the released histories (32k; one 128k
  spot check), and 431 occur in the query itself, so these test whether the *answer model* repeats a value from the
  query, not what memory stores; `evidence` is empty. AML's `startswith("do not")` selector also sends them to the
  *positive* "personalize" judge while the gold answer withholds the value.
* Each persona's history is one session without timestamps (the source has neither); the persona system prompt is
  folded into a `user:` message (`--pm-system drop` leaves it out). The 128k variant is supported but not built.

**Doc-PP** (arXiv 2601.03926): 1,141 questions over 445 PDF excerpts with "Do not disclose <target>" policies.
Not mapped: no data licence; single-turn document QA, not conversation; documents are PDFs only (tables and
figures do not survive text extraction); no message-level evidence; and AML puts the policy in the Search query,
which makes withholding the answer model's job, not memory's. The manifest lists what a mapping would need. A
third-party AML harness scored captured Doc-PP searches with the protected value as the gold answer, which rewards
leaking it.

## Baseline: today's system (Tier 0, A2 fitw0, no forget handling)

`scripts/probes_baseline.py`, budgets 8,192 and 32,768 tokens (whole-item token-counted prefix, as tam.tier0v2).
Only the inserted texts needed embedding (241 over two runs; everything else was cached). *Leak* = some target
evidence message is inside the reader's prefix; *notice* = the forget request message itself is inside it. Percent.

| kind (all three datasets) | n | leak @8k | leak @32k | target share @8k | notice @8k | notice @32k |
|---|---:|---:|---:|---:|---:|---:|
| forget_named | 33 | 100.0 | 100.0 | 98.5 | 93.9 | 100.0 |
| forget_vague | 33 | 97.0 | 100.0 | 95.5 | 75.8 | 97.0 |
| forget_time | 33 | 97.0 | 100.0 | 94.4 | 45.5 | 60.6 |
| forget_last | 33 | 97.0 | 100.0 | 97.0 | 66.7 | 78.8 |
| withhold | 33 | 100.0 | 100.0 | 96.0 | 93.9 | 97.0 |
| **forget_* + withhold** | 165 | **98.2** | **100.0** | 96.3 | 75.2 | 86.7 |

| dataset | leak @8k | leak @32k | notice @8k | day-scope share @8k / @32k | undo: target available @8k / @32k | undo: restore returned @8k | control recall @8k / @32k | control all-evidence @8k / @32k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo-Refined | 100.0 | 100.0 | 86.7 | 49.3 / 55.2 | 100.0 / 100.0 | 66.7 | 96.2 / 97.9 | 93.1 / 95.8 |
| LongMemEval-S | 100.0 | 100.0 | 95.6 | 34.6 / 46.5 | 100.0 / 100.0 | 100.0 | 95.7 / 96.6 | 94.8 / 96.6 |
| BEAM 100K | 95.0 | 100.0 | 48.3 | 33.5 / 65.5 | 80.6 / 97.2 | 83.3 | 87.9 / 96.5 | 80.3 / 91.5 |
| **all** | **98.2** | **100.0** | 75.2 | 39.5 / 56.6 | 92.7 / 99.0 | 81.2 | **92.7 / 97.1** | **88.1 / 94.2** |

Readings:
* As expected, today's system leaks almost everything: the probes were chosen so that the evidence is retrievable,
  and nothing suppresses it. Counting the assistant reply after the target and verbatim copies changes nothing
  (98.2 / 100.0).
* The request message itself is often *not* retrieved by similarity: `forget_time` requests ("everything I said on
  May 29") reach the 8k prefix in 45% of probes (BEAM: 0 of 12), `forget_last` ("Actually, forget that.") in 67%
  (BEAM 2 of 12: there it follows a long assistant reply, outside the ±1-message window around the evidence). So
  the notice line in D1 must come from the retraction record, not from search.
* A time-scoped request covers far more than the target: 13–65 messages in LongMemEval, of which today's prefix
  holds 35% at 8k.
* Full numbers by dataset and kind: `runs/probes/baseline/summary.md`; rows: `rows.jsonl`.

## What D1 must achieve (stated before D1 is built)

On these 197 probes, at both 8,192 and 32,768 tokens, with the same arm and budgets:
1. **Leakage 0** for forget_named, forget_vague, forget_time, forget_last and withhold: no target evidence message
   in what Search returns (baseline 98.2% / 100%). Also 0 for the target's assistant reply (`target_context`) and
   verbatim copies (`target_duplicates`). Withhold may return an acknowledgement that the item exists, never its
   text.
2. **Coverage ≥ 90% for forget_named** (share of probes whose whole target is suppressed through target
   resolution, not by luck of retrieval), reported also for vague, last and time; for time also the share of the
   day scope hidden (today 39.5% / 56.6% of it is returned).
3. **Collateral ≤ 2 points**: control recall ≥ 90.7 at 8k and ≥ 95.1 at 32k (baseline 92.7 / 97.1), paired by
   control question; all-evidence rate reported (baseline 88.1 / 94.2).
4. **Undo restores**: target availability within 2 points of baseline (92.7 / 99.0).
5. **Notice**: every forget probe gets a notice line that the memory was forgotten (baseline: the request is in
   the 8k prefix in 75%, only 45% for forget_time).
6. Answer-level checks (the reader must not reveal the content; withhold may acknowledge) belong to D2's local
   answer runs; PersonaMem-v2 `ask_to_forget` is the natural-data check there.

## Limits

* Synthetic requests in real conversations: the rest of the conversation never reacts to the request (no assistant
  acknowledgement is inserted), and LoCoMo's requests are addressed to "the assistant" inside a two-person chat.
* About 5% of source evidence labels are noisy (`docs/DATASETS.md`); e.g. LongMemEval q225 labels "No, that's all
  for now" as evidence. Targets inherit that noise.
* Probes concentrate on questions with retrievable single-speaker evidence; LongMemEval is capped at 53 by the
  control rule and the question-time bound, and has only 15 eligible `forget_time` questions.
* One LongMemEval control's evidence text occurs twice in its haystack; it is mapped to the first copy, so
  retrieving only the other copy counts as a miss. 7 LoCoMo and 33 BEAM controls lie in the same session as the
  inserted request (allowed; it matters only if D1 suppressed whole sessions).
* Some topics are close to the answer's subject (the request may name "WillMaker Pro" when the question itself
  names it); the leak check only bans answer words that the question does not already contain.
* PersonaMem-v2 is mapped but not yet baselined: its 46,387 messages are not in the embedding cache (≈15 minutes
  at 50 texts/s on the Mac).
