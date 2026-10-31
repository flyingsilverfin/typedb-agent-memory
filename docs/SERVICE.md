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

`POST /admin/owner` with `{"ids": ["...", ...]}` returns `{"owners": {"<id>": "<user_id or null>"}}`, so the
replay can prove that no Search result belongs to another user.
