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
replay can prove that no Search result belongs to another user. Ids are Search item ids (`msg_<32 hex>`); an id
that names no stored message maps to null.

`GET /admin/metrics` returns the service's counters (Adds written and replayed, 409s, commit conflicts, slot waits,
sidecar repairs) and its startup report.

# Implementation (Stage 1)

Stage 1 is the verbatim backbone: Add and Search on TypeDB with vectors, plus a BM25 keyword sidecar. There are no
typed memories yet.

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
`queries.py` (the query library), `keywords.py` (the sidecar). Files: the sidecar is `var/sidecar/<db>.sqlite`,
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

1. Embed the query with the query instruction (`embed_queries`), truncated to 8,192 tokens for the embedder only.
2. Vector recall: the per-user bound exact-cosine shape (bind the space by `user_key`, then its messages, then
   their `msg_embedding`, then `cosine_similarity_search(..., -1.0)`), top 200 (more when `top_k` is larger, up
   to 400). Never the unbound shape across users.
3. Keyword recall: BM25 top 200 from the sidecar for this user (at most 64 query terms, each quoted, ORed).
4. Reciprocal-rank fusion, k = 60; `score` is the fused score.
5. Fetch content and time for the best `top_k + 16` ids with a query that again binds the user's space: an id the
   space does not own is dropped (the isolation post-filter), and the reply keeps at most `top_k` items.

`content` is `"[YYYY-MM-DD HH:MM] <verbatim content>"` (UTC), with no prefix when the message had no timestamp;
`created_at` is the ISO UTC time, omitted when unknown. An unknown user gets `{"data": []}`.

## Query library and startup check

Every TypeQL statement is a named template in `tam/service/queries.py`; values travel only as `given` rows, never
formatted into TypeQL. At startup the service waits for TypeDB, creates the database and schema if missing, probes
the embedder, then checks every template: the HTTP API's `analyze` endpoint (parse and type inference) and a dry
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
