# Service contract

The memory service implements AML's memory-api-v1.1 (Textual track) plus two admin endpoints that only the
local harness uses. The AML text quoted here comes from the platform's API guide; see the design notes for
sources.

Base URL: `TAM_SERVICE_URL`, default `http://127.0.0.1:8090`. Auth: when `TAM_SERVICE_TOKEN` is set, every
endpoint except `GET /health` requires `Authorization: Bearer <token>` (AML also allows `Token` and
`X-Api-Key`; accept all three).

## `POST /add`

Request, exactly as AML sends it:

```json
{"request_id": "...", "user_id": "...", "session_id": "...",
 "messages": [{"role": "user", "content": "Caroline: ...", "timestamp": 1683554160000}]}
```

Response `200`: `{"success": true, "request_id": ..., "user_id": ..., "session_id": ...}`, every id echoed byte
for byte. Return only after the write is persisted and searchable.

- **Idempotent.** A retry carries the same `request_id` and payload. It must return the same success reply and
  must not store anything twice. A reused `request_id` with a different payload returns `409` (AML does not
  retry 409 for Search, but does for Add, so the service must make the second attempt succeed or fail
  deterministically; log it).
- `timestamp` is optional Unix milliseconds. Content is stored verbatim, whitespace included.
- Invalid payloads return `400` with a message. Never `200` with `success: false`.
- `role` is required but not interpreted. A missing or non-string role is malformed (400), as the contract says
  every message includes one. Any role string is accepted, because AML never retries a 400 and a rejected chunk
  would be lost: the service stores it as the speaker when the schema allows it (`user`, `assistant`, `system`,
  `tool`) and as `user` otherwise. AML's scored LoCoMo traffic sends every message as `user`, with the speaker
  only in the content label, so nothing reads meaning into the role.
- AML retries Add on 408, 409, 425, 429, 500, 502, 503, 504 and 524, up to 32 attempts with the same payload.

## `POST /search`

```json
{"query": "...", "user_id": "...", "top_k": 100, "options": ["A. ...", "B. ..."]}
```

Response `200`: `{"data": [{"id": "...", "content": "...", "score": 0.87, "created_at": "2026-07-01T12:00:00Z"}]}`

- At most `top_k` items, ranked; every item has a non-empty `id` and `content`. `score` and `created_at` are
  optional. Only this user's records, ever.
- An unknown `user_id` returns `{"data": []}`.
- The reader sees only `content`, so content carries the date and the speaker label:
  `"[2023-05-08 13:56] Caroline: ..."`.
- An item is one message (`id` `msg_<message_id>`) or, with the default `fit` assembly, a window of consecutive
  messages of one session (`id` `win_<first message_id>_<last message_id>`, one message per line, the date on the
  first line and again when the day changes). See "Search" below.
- AML retries Search on 408, 425, 429, 500, 502, 503, 504. A request may run up to 30 minutes.
- `top_k` is required, an integer of at least 1 (`400` otherwise); values above 1000 are treated as 1000.
  `options` must be a list of strings or null; Stage 1 accepts it and does not use it.

## `GET /health`

Unauthenticated, `200` when the service and TypeDB are ready.

## Admin endpoints (local harness only; disabled unless `TAM_ADMIN=1`)

`POST /admin/user_stats` with `{"user_id": ...}` returns

```json
{"user_id": "...", "messages": 1234, "distinct_messages": 1234, "add_requests": 62, "sessions": 9,
 "content_digest": "<hex>"}
```

`content_digest` is sha256 over the sorted list of hex sha256 digests of every stored message's verbatim
`content` (one digest per stored message, duplicates included, so a duplicated write changes the digest).
The replay computes the same value from `adds.jsonl` to prove no write was lost, duplicated or altered.
Exactly, in Python:

```python
digests = sorted(hashlib.sha256(c.encode("utf-8")).hexdigest() for c in contents)  # one per stored message
content_digest = hashlib.sha256("".join(digests).encode("ascii")).hexdigest()       # plain concatenation
```

- `messages` counts the stored messages; `distinct_messages` counts their distinct message ids (equal unless an
  id was stored twice); `add_requests` counts recorded Add requests (idempotent replays add nothing); `sessions`
  counts distinct sessions.
- An unknown `user_id` returns zeros and the digest of the empty list, `sha256(b"")`
  (`e3b0c442...b855`), with status 200.

`POST /admin/owner` with `{"ids": ["...", ...]}` returns `{"owners": {"<id>": "<user_id or null>"}}`, so the
replay can prove that no Search result belongs to another user. Ids are Search item ids (`msg_<32 hex>`, or
`win_<32 hex>_<32 hex>` for a window, which has an owner only when its first and last message share one, or
`pack_<base>+<32 hex>+...` for a packed item (SH1), which has an owner only when every message it names shares one); an id
that names no stored message maps to null.

`GET /admin/metrics` returns the service's counters (Adds written and replayed, 409s, commit conflicts, slot waits,
sidecar repairs) and its startup report.

# Implementation (Stages 1 and 2)

Stage 1 is the verbatim backbone: Add and Search on TypeDB with vectors, plus a BM25 keyword sidecar. Stage 2 adds
the budget-aware window assembler to Search (`fit`, the default). There are no typed memories yet.

```
python -m server.ctl start                                    # the pinned TypeDB vector build
python scripts/run_service.py --port 8090 [--embedder ollama|hash] [--admin] [--db tam]
python scripts/run_service.py --rebuild-keywords [--user ID]  # rebuild the sidecar from TypeDB (service stopped)
python scripts/probe_load.py --users 200 --minutes 10         # short load probe (starts its own service)
```

| setting | default | meaning |
|---|---|---|
| `TAM_DB` / `--db` | `tam` | the one shared TypeDB database |
| `TAM_EMBEDDER` / `--embedder` | `ollama` | `ollama` is the cached `tam.models.Embedder`; `hash` is `HashEmbedder` (deterministic, no model; tests and load runs) |
| `TAM_ADMIN=1` / `--admin` | off | enables `/admin/*` |
| `TAM_SERVICE_TOKEN` | unset | require this token (Bearer, Token or X-Api-Key) on everything but `/health` |
| `TAM_WRITE_SLOTS` | 4 | Add transactions open at once toward TypeDB |
| `TAM_SEARCH_SLOTS` | 8 | Searches processed at once |
| `TAM_READ_SLOTS` | 16 | read queries open at once toward TypeDB |

Code: `tam/service/core.py` (`MemoryService`, transport-independent), `app.py` (stdlib threaded HTTP),
`queries.py` (the query library), `assemble.py` (Search items: the `fit` window assembler), `keywords.py` (the
sidecar). Files: the sidecar is `var/sidecar/<db>.sqlite`,
the request log `var/service/requests.log` (one JSON line per request with latency and phase timings, user ids as
12-hex hashes, never message content).

## Data layout

One `memory_space` per AML `user_id` (`user_key` is the user_id verbatim). Per Add, in **one write transaction**:

- `session`, keyed `<sha256(user_id)[:16]>:<session_id>`, owned by the space (created on first use);
- one `chat_source` per message: `message_id` = 32 hex of sha256 over (user_id, request_id, index) (the Search id
  is `msg_` + it), `speaker` from role (see above), `speaker_name` from a first `"<label>: "` prefix (first line,
  under 100 characters; informational only), verbatim `content`, `said_at` from `timestamp` (UTC), `seq` (order
  within the user across all Adds, contiguous), `recorded_at`, `msg_embedding`; owned by the space and contained
  in the session;
- one `add_request`: `request_id` = 32 hex of sha256 over (user_id, request_id), `payload_hash` = sha256 of the
  canonical JSON of the payload (sorted keys, contract fields only), `recorded_at`; owned by the space.

`message_id` and `request_id` are stored as hashes, so they are scoped by user and never parsed. `user_key` is the
platform's user_id verbatim. Long ids that share a prefix are not a lookup problem on this build: a string
attribute's id is an 8-byte prefix plus an 8-byte hash, and equality lookups seek on both (see
`encoding/graph/thing/vertex_attribute.rs` in the pinned branch).

## Add

1. Validate (400), hash the payload, embed the messages (outside every lock).
2. Take the per-user lock (Adds of one user are serialised in-process, so concurrent chunks never race on the
   same space or session strings), then a write slot.
3. In the write transaction, **first read the add_request ledger**: same hash, return the identical success reply
   without writing; different hash, 409. Otherwise insert everything and commit.
4. Commit conflicts (`STC2`: two users storing the same long text or the same vector at once; every vector insert
   takes an exclusive lock on its hash) are retried with jittered backoff (up to 10 attempts within 60 s). A lost
   HTTP exchange (timeout, reset) while TypeDB is healthy is retried once; the retry re-reads the ledger, so a
   commit that landed but whose response was lost is answered as a replay, never written twice. TypeDB down: 503.
5. After the commit, write the sidecar rows (idempotent). If that fails the Add returns 500; AML's retry is a
   replay, and a replay always re-inserts any missing sidecar rows of its request.

The per-user `seq` counter, and the facts that a space or session exists, are cached in-process after our own
commits and dropped on any failed attempt. This assumes one service process writes the database.

## Search

Two assemblies (`TAM_ASSEMBLY`): `fit`, the default, is the Stage 2 budget-aware window assembler and reproduces the
offline arm A2 `fit` exactly (docs/STAGE2.md, "Served parity"); `msg` is the Stage 1 single-message Search that the
soak runs. Both share the ranking:

1. Embed the query with the query instruction (`embed_queries`), truncated to 8,192 tokens for the embedder only.
2. Vector recall: the per-user bound exact-cosine shape (bind the space by `user_key`, then its messages, then
   their `msg_embedding`, then `cosine_similarity_search(..., -1.0)`), top `TAM_RECALL_N` (200; a larger `top_k`
   raises it up to 400), rounded up to a registered template limit (50, 100, 200, 400, 1000, 2000). Never the unbound
   shape across users.
3. Keyword recall, only when the keyword weight is above 0: BM25 top `TAM_KEYWORD_N` (200) from the sidecar for this
   user (at most 64 query terms, each quoted, ORed).
4. Weighted reciprocal-rank fusion, k = 60: score = 1/(60 + vector rank) + w/(60 + BM25 rank), ties in order of first
   appearance (vector list first). `w` is `TAM_KEYWORD_WEIGHT`: 0 under `fit` (vectors only, the Stage 2 pick), 1
   under `msg` (Stage 1), unless set.

**`fit`** then builds the items (`tam/service/assemble.py`):

5. Fetch the fused candidates in fused order with their content, time, `seq` and session key
   (`fetch_messages_meta`, which binds the user's space: an id the space does not own is dropped, the isolation
   post-filter). The first `max(top_k, 100) + 16` come at once, the rest only if the fill step reaches them.
6. The top 100 candidates are the seeds. Every session a seed belongs to is walked once (`session_index`: the
   `seq` and message id of each of its messages; it binds the space and requires it to own the session). A
   message's position in its session is its rank by `seq` there, so neighbours are the previous and next message of
   the same session even when other sessions' Adds came in between. TypeDB has no (session, seq) index, so this
   walk is the main cost of the assembler for users with long sessions.
7. Spans: each seed's window is its position ±1, clipped to the session. A window that overlaps or touches a span of
   the same session joins the first such span (which keeps its earlier rank and score) and absorbs any later span it
   now touches; otherwise it opens a new span, unless `top_k` spans exist already. The members of the widest rung's
   spans (seeds 100), which hold every narrower rung's spans, are the fused candidates already fetched plus the rest
   by message id through `fetch_messages` (which requires the space to own each message). Every span must come back
   whole, and every item's messages must have come from a template that bound the user's space.
8. For seeds N = 100, 50, 20, 10, 5, 0 (`FIT_LADDER`), widest first: the spans of the top N seeds, one item per span,
   then single messages in fused order (skipping messages a span holds) until `top_k` items. The first N whose whole
   list fits `TAM_ANSWER_BUDGET` (default 32,768; AML's reader accepts 117,760, see the table below) is returned: o200k_base tokens of each item's
   content, special-token text counted as plain text, plus 4 framing tokens per item. N = 0 is the single-message
   list, returned even when it does not fit (the reader keeps a prefix).

**The user-turn prior (S0, default on).** Memories cite only the user's own turns and those are short next to the
assistant's replies, so with a small reader budget the role decides what fits. Before step 6, `fit` builds the list the
service would serve without the prior and takes its reading prefix, fuses the vector candidates with their user turns
(weighted RRF), keeps at most `cap` messages from outside that prefix in their fused place and moves the rest behind
it, then runs steps 6 to 8 on the result. It needs every candidate's speaker, so the fused candidates are fetched in
one batch of up to 200 (`fetch_messages_meta_spk` and its live twins), and the session walk covers the seeds of both
lists. docs/S0.md has the definition, the parity with the offline arm and the numbers.

**The tail pack (SH1, `TAM_TAIL_PACK`, default off).** With the prior's path active, a list that holds `top_k` items and
fits the reader's budget usually leaves part of the budget unused (a median 5.5k of 32k tokens on BEAM 1M). The pack
fills it: the last item is extended with the next-ranked candidates of the capped fused list that no item holds yet, each
as `[date] content` on its own line, greedily in that order (a candidate that does not fit is skipped), until the budget is
used. The item count stays `top_k`, the 99 earlier items are unchanged, and the list stays within the budget; the last
item's tokens are counted exactly. The extended item's `id` is `pack_<base>+<message_id>+<message_id>...`: the id of the
item it extends (`<message_id>` or `<first>_<last>`) followed by every appended message, so `/admin/owner`, the isolation
check and the hidden-message check see every message it holds (the id is long: about 33 characters per appended message).
Its `score` and `created_at` are those of the item it extends. Offline definition and the measurement: docs/R2.md (P-pack,
pool 200); the service reproduces it (docs/SH1.md).

**Resolved dates (SH1, `TAM_DATES`, default on since 10 November after DT3; `0` turns it off).** `fit` assembly only. After assembly, relative time expressions in the
returned items get the resolved date right after the phrase: `"... went hiking yesterday [= 19 May 2023] ..."`
(DT1, docs/DT1.md: rules only, no model, the 21 relative kinds; the completion rule that dates a bare "May 3" stays off). The
anchor is the date of the `[YYYY-MM-DD HH:MM]` prefix of the line, which is the UTC date of the stored timestamp (the
datasets' own wall-clock date for LoCoMo and LongMemEval). A user whose timestamps are all exactly 16:00:00 UTC (a date-only
source read at UTC+8, DT1's `date_only_shifted`) is anchored on the next day. The user's flag is read once with one grouped
query (`user_said_at`), kept current by the Adds this process commits (a user created by this process never needs the
scan), and checked per user over all timestamps. The assembler counts the annotated text everywhere it counts tokens
(rung, the prior's baseline prefix and cap, the pack), so the list still fits `TAM_ANSWER_BUDGET` as the reader sees it.
Ids, scores and times are unchanged. With the pack on, the pack comes first and the annotation is counted inside it.

**Version groups (DR2, `TAM_VERSION_GROUPS`, default off).** `fit` assembly only. After assembly and date annotation, the user's own sentences (25 to 400
characters) of the first 30 items are embedded with the service's embedder (one vector per distinct sentence, kept in a 200,000-entry LRU, so a
repeated Search embeds nothing), sentences whose cosine to the query is at least 0.55 are linked when H (half IDF-weighted word overlap, half
cosine) is at least 0.30, and every linked group with at least two distinct UTC dates becomes one block (at most 3 blocks of 6 sentences, best
first, date order, the last marked `(latest)`). Blocks come first, then the notices, then the list; the block items' `id` is `vg_` plus the
message ids, joined by `+` (so the owner endpoint, the isolation check and the hidden-message check see every message a block holds). Only
messages the Search itself fetched for the returned items are used; they are already free of hidden messages and cut of hidden spans, and a
block naming a hidden or foreign message raises instead of being served. If the embedder fails the list is served without blocks
(`search_vg_errors`). Counters: `search_version_groups`; request log fields `vg` and `vg_ms`.

**`msg`** fetches content and time for the best `top_k + 16` fused ids (`fetch_messages`, the same post-filter) and
returns at most `top_k` single messages.

Items. One message: `id` `msg_<message_id>`, `content` `"[YYYY-MM-DD HH:MM] <verbatim content>"` (UTC; no prefix
without a timestamp), `created_at` its ISO UTC time (omitted when unknown). A window: `id`
`win_<first message_id>_<last message_id>` (stable: seq only grows, so a window's members never change), `content`
one message per line with the date and time on the first line and again whenever the day changes, `created_at` its
earliest time. `score` is the fused score of the message, or of a window's best-ranked seed, rounded to 6 places.
An unknown user gets `{"data": []}`. The request log adds the phase timings (`vector_ms`, `meta_ms`, `layout_ms`
for the session walk, `windows_ms` for the member fetch, `assemble_ms` for building and counting the rungs), the
rung chosen (`rung`), the list's `tokens`, and the number of `windows`; `/admin/metrics` counts
`search_fit_rung_<N>`, `search_over_budget` and `search_gapped_sessions`.

| setting | default | meaning |
|---|---|---|
| `TAM_ASSEMBLY` / `--assembly` | `fit` | `fit` (windows, budget-aware) or `msg` (Stage 1: single messages) |
| `TAM_KEYWORD_WEIGHT` / `--keyword-weight` | 0 under `fit`, 1 under `msg` | BM25's weight in the fusion; 0 skips the sidecar |
| `TAM_RECALL_N` / `--recall-n` | 200 | vector candidates (at most 2,000) |
| `TAM_KEYWORD_N` / `--keyword-n` | 200 | BM25 candidates |
| `TAM_ANSWER_BUDGET` / `--answer-budget` | 32,768 | `fit`: the token budget the whole list must fit. AML's reader accepts 117,760, but with the real reader (gpt-4o-mini) a list that fills ~100k tokens scores 5.7 points lower on BEAM 100K than a 32k list (docs/P1.md) |
| `TAM_USERTURN` | on | `fit` over vectors only (keyword weight 0): rank the user's own turns up before the assembler runs (the "user turns first" prior, docs/S0.md). `0`/`off` restores the Stage 2 Search exactly. Ignored under `msg` and with a keyword weight above 0 |
| `TAM_USERTURN_W` / `TAM_USERTURN_CAP` | by budget | the prior's RRF weight and new-message cap; default is the offline arm's cross-fitted choice for `TAM_ANSWER_BUDGET` (docs/S0.md) |
| `TAM_TAIL_PACK` | off | fill the unused part of the reader's budget with the next-ranked candidates, in the last item (R2 P-pack, docs/SH1.md). Needs the prior's path (`TAM_USERTURN` on, `fit`, keyword weight 0); otherwise inactive. `1`/`on`/`true`/`yes` turns it on |
| `TAM_DATES` | on | write resolved dates after relative time expressions in the returned items, relative rules only, counted in the assembler's budget (DT1, docs/SH1.md). `fit` assembly; ignored under `msg`. `1`/`on`/`true`/`yes` turns it on |
| `TAM_VERSION_GROUPS` | off | `off` / `on` / `gated` (`0`/`1` also read). Return the user's statements about the same thing at different dates as up to three leading items `vg_<message_id>+<message_id>...` ("Statements about this over time: [date] ... (latest)"), built from the first 30 items after assembly and date annotation (VG1/VG2, docs/DR2.md). `gated`: a block only if the question has a cue word (current, now, still, change, ...) or the block's statements differ. Nothing is removed from the folder; the tail items that no longer fit `TAM_ANSWER_BUDGET` (the blocks are counted in it) or `top_k` are dropped whole. `fit` assembly only; ignored under `msg`. Off is the Search without it, byte for byte |

`TAM_ASSEMBLY=msg` alone reproduces the Stage 1 soak's Search. The startup report (`/admin/metrics`) carries the
effective Search configuration under `startup.search`.

**Latency** (`scripts/search_latency.py`, 2026-10-31): one Search at a time, `top_k` 100, answer budget 117,760,
100 cached questions per user after 5 warm-up Searches, the service and TypeDB at `nice 10` on the shared machine.
The database holds 22 users and 16,537 messages: BEAM 100K's 20 users, a 10,228-message user built from six BEAM 1M
users (60 sessions of about 170 long messages), and LoCoMo conv-49 (509 messages, 25 sessions). Milliseconds;
"service" is the request log's own time, "client" adds HTTP.

| user | assembly | client p50 | client p95 | service p50 | recall | fused rows | session walk | members | build + count |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,228 messages | `fit` | 824 | 920 | 823 | 443 | 49 | 271 | 31 | 17 |
| 10,228 messages | `msg` (Stage 1) | 474 | 510 | 474 | 439 | 20 (fetch) | | | |
| 509 messages | `fit` | 161 | 169 | 119 | 29 | 47 | 23 | 17 | 1 |
| 509 messages | `msg` (Stage 1) | 91 | 96 | 49 | 29 | 18 (fetch) | | | |

The assembler adds about 350 ms at 10k messages and 70 ms at 500, far below AML's 30-minute Search limit. At 10k
messages the exact per-user recall (scoring every one of the user's vectors) and the session walk dominate; the
10k user's lists choose rung 50 (99 of 100 questions), about 96,000 tokens. A first version walked a session once
per window instead of once per Search; its session queries took about 670 ms for this user, against 300 ms now. A
per-user cache of session layouts in the service would remove the walk; it is not built, because it adds state to
keep coherent with TypeDB.

## Query library and startup check

Every TypeQL statement is a named template in `tam/service/queries.py` (27, including the window templates
`fetch_messages_meta` and `session_index`); values travel only as `given` rows, never formatted into TypeQL. At
startup the service waits for TypeDB, creates the database and schema if missing, probes the embedder, then checks
every template: the HTTP API's `analyze` endpoint (parse and type inference) and a dry
run of every template with sample values in one write transaction that is closed without commit (this catches
what analysis cannot, such as a wrong `given` type). The first failure stops startup with the template's name. It
then compares the sidecar's row count with TypeDB's message count and rebuilds the sidecar on a mismatch.

## Failure behaviour

- TypeDB unreachable or restarting: 503 within about a second (AML retries 503); `/health` turns 503; requests
  recover by themselves when TypeDB is back (a 401 triggers a fresh sign-in). TypeDB answering but losing
  exchanges: bounded retries, then 503.
- Waiting more than 120 s for a write, read or search slot: 503.
- The TypeDB client keeps keep-alive connections in a pool (`tam/typedb.py`), so a busy service does not leave
  thousands of sockets in TIME_WAIT.

## Keyword sidecar

SQLite FTS5 (stdlib sqlite3, WAL), `unicode61` tokenizer with diacritics removed, an external-content table
`msg(message_id, user_key, utok, content)`. `utok` is an indexed per-user token (`u` + 24 hex of
sha256(user_id)) ANDed into every query, plus an SQL filter on `user_key`; BM25 gives it weight 0. IDF statistics
are global across users. CJK text is tokenised as whole runs between spaces and punctuation, so CJK keyword recall
is poor (vector recall still works); a trigram tokenizer is the later fix. `--rebuild-keywords` holds the sidecar's
write lock for the whole rebuild: stop the service first.

## Known limits of the TypeDB alpha under load (Stage 1 probe, 2026-10-31)

- **Write ceiling.** Every commit inserts its vectors into the in-memory HNSW index inside the commit path, about
  1 ms per vector, under one write lock per vector type. Commits without vectors take 1 to 2 ms. Adds plateau at
  about 40 per second (300 messages per second) alone, whatever the number of concurrent writers.
- **Reads and commits share one lock.** Vector values live only in the index, behind one `RwLock` per vector
  attribute type (`concept/index/vector_index.rs`). Exact per-user scoring reads each of the user's vectors through
  that lock, and each vector insert takes it exclusively. A recall that takes about 30 ms alone (500 messages)
  takes 200 to 500 ms while Adds are committing. `TAM_SEARCH_SLOTS` and `TAM_WRITE_SLOTS` trade Search
  throughput against Add throughput; they cannot remove the contention.
- **Recall cost depends on the database's mix of users (Stage 2 latency probe).** In a database of two users where
  one owns 95% of the 10,737 vectors, the 509-message user's recall took 416 ms instead of 33 ms (the same user in
  the 10-user LoCoMo database), with identical results. With the 20 BEAM 100K users added (16,537 vectors, 22
  spaces) it took 42 ms again. This fits the planner pricing an unbound search at n/2 (server/README.md) against
  a bound plan priced by messages per space, and leaving the bound plan when one space holds about half of all
  vectors (not profiled). AML's database holds many users, so latency probes need a realistic mix of users.
