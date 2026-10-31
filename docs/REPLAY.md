# Replay: contract check and Stage 1 soak

The replay harness plays the AML platform against any service that implements [SERVICE.md](SERVICE.md). It is
how Stage 1 ("can TypeDB carry the AML contract under load?") gets judged. It never imports the service: it only
speaks HTTP to a URL, so the same commands work against the TypeDB service, the mock, or anything else.

| Piece | What it is |
| --- | --- |
| `tam/replay/client.py` | AML-faithful async client: AML's retry codes, attempt limits, backoff and Retry-After handling, the same bytes on every attempt, AML's validation of 200 responses |
| `scripts/contract_check.py` (`tam/replay/contract.py`) | 25 named checks of the contract, with fresh ids each run |
| `scripts/soak.py` (`tam/replay/soak.py`, `workload.py`, `verify.py`, `stats.py`) | the Stage 1 soak: hours of AML-shaped traffic with faults and restarts, then proof that nothing was lost, duplicated or leaked |
| `scripts/mock_service.py` | in-memory SERVICE.md implementation with fault and "broken" modes, to test the harness itself |
| `tests/test_replay.py` | unit tests, the contract check and eight soak scenarios against the mock (about 2 minutes) |

## Quick start

The harness needs the admin endpoints, which the service turns on with `TAM_ADMIN=1`.

```
# the service, with admin endpoints and a token; record its PID so the soak can watch it
TAM_ADMIN=1 TAM_SERVICE_TOKEN=secret .venv/bin/python scripts/run_service.py --port 8090 &
echo $! > var/service.pid

# contract check (about a minute; exit 0 iff no FAIL; JSON in runs/contract/<timestamp>.json)
.venv/bin/python scripts/contract_check.py --url http://127.0.0.1:8090 --token secret

# what the soak will send, without sending it
.venv/bin/python scripts/soak.py --plan-only

# the 12-hour Stage 1 soak, restarting TypeDB every hour under load; the database stops growing after
# 3 passes (≈1M messages) and the steady state keeps the load on until the 12 hours are up
.venv/bin/python scripts/soak.py --url http://127.0.0.1:8090 --token secret --hours 12 --max-passes 3 \
    --restart-cmd '.venv/bin/python -m server.ctl restart' --restart-every 60 \
    --watch-pid-file var/service.pid --watch-pid-file var/typedb/server.pid
```

The token can also come from `TAM_SERVICE_TOKEN`. The restart command runs through the shell from the repo root.
Outputs go to `runs/soak/<timestamp>/`; the gate is printed at the end and written to `gate.json`. Exit code 0
means the gate passed, 1 that it failed, 2 a setup error (service not healthy, admin endpoints off, or a run tag
that already has data).

To try the harness without the real service:

```
.venv/bin/python scripts/mock_service.py --port 8099 --pid-file runs/mock.pid &
.venv/bin/python scripts/soak.py --url http://127.0.0.1:8099 --datasets locomo_refined,beam_100k \
    --max-users-per-dataset 3 --min-users 10 --big-messages 500 --hours 0.05 --adds 8 --searches 4 \
    --checkpoint-minutes 0.5 --time-scale 0.01 --watch-pid-file runs/mock.pid \
    --restart-cmd '.venv/bin/python scripts/mock_service.py --restart-running http://127.0.0.1:8099' \
    --restart-every 1
```

## How a soak run fits together

```
 data/prepared/<ds>/adds.jsonl ── one streaming pass: offset, ids, sha256 of every message (≈30 MB in all)
            │
            ▼
 workload plan: big users + pass1..passN of every dataset user, largest first
            │
            ▼
 dispatcher ── ≤ 48 active users per dataset ──► 64 Add workers, one user each, that user's Adds in order
                                                    │  (payload re-read from disk, `_` fields stripped,
                                                    │   same bytes on every retry)
                                                    ├──► POST /add ──► acknowledged? count it as expected state
                                                    ├──► 5% re-sent after success, 1% first attempt timed out
                                                    └──► after k acknowledged Adds: release that user's
                                                         "early" questions (40%), the rest after its last Add
                                                              │
                                     32 Search workers ◄──────┘ (early questions first)
                                            │
                                            └──► POST /search ──► every returned id ──► POST /admin/owner
 restart hook (every N min) ──► shell command; time until /health is 2xx again
 health + PID watch (every 5 s) ──► outages, crashes, RSS
 checkpoint (every 5 min) ──► progress.jsonl, plus /admin/user_stats on 25 finished users
 no Add work left, --max-passes reached, time not up ──► steady state: random Searches of finished users at
                                                        full concurrency + byte-identical re-sends of
                                                        acknowledged Adds at 20/s + new Adds of fresh
                                                        users at 0.5/s; restarts continue
 end (duration, natural end, or Ctrl-C) ──► /admin/user_stats for every user ──► gate.json
```

Think of it as an auditor riding along with the platform: the soak keeps a ledger of every Add the service
acknowledged (what AML would believe is stored), and at the end it asks the service to account for each user's
ledger, message by message, through a digest.

## The AML client

Every rule is AML's, from the API guide and the organisers' answer to GitHub issue #19 (AML study
`~/research/aml-typedb-memory/a2-repo/NOTES.md` §2 and §7).

| Rule | Add | Search |
| --- | --- | --- |
| Retried statuses | 408, 409, 425, 429, 500, 502, 503, 504, 524 | 408, 425, 429, 500, 502, 503, 504 (409 and other 4xx are permanent) |
| Attempts per round | 32, same `request_id`, same bytes | 6 |
| Backoff between attempts | 10, 20, 40, then 60 s | 1.5, 3, 6, 12, 20 s |
| 429 | Retry-After honoured up to 60 s; 60 s when absent | same |
| Timeouts | 1,800 s I/O, 10 s connect | same |
| A 200 that still fails | `success` not `true`, or any id not echoed byte for byte | no `data` array, more than `top_k` items, an item without non-empty `id` / `content` |
| Requeue after a failed round | none (not disclosed) | up to 3 (Cycle 1 disclosure), to the back of the queue |

Every attempt's status and latency is recorded. `--time-scale` multiplies every wait (backoff and Retry-After) so
tests run the same schedule in milliseconds; real soaks keep 1.0.

What this budget means for restarts: an Add survives about 29 minutes of downtime (31 waits adding up to
1,750 s), but a Search round only 42.5 s, and with three requeues about 3 minutes. A TypeDB restart that takes
longer than that fails Searches that were in flight, which `no_failed_requests` reports even if
`restart_ready_s` stays under its 5-minute limit.

## The contract check

`scripts/contract_check.py` runs 25 checks with ids under a fresh tag (`cc-<random>`), so it can be re-run
against the same database. PASS, FAIL (a contract violation, or something AML would fail the stage for), WARN
(allowed by AML but worth fixing, or not provable), SKIP. Exit 0 iff nothing FAILs.

| Check | What it proves |
| --- | --- |
| `health_unauthenticated` | `GET /health` answers 2xx with no credentials |
| `admin_endpoints` | `/admin/user_stats` and `/admin/owner` work (everything that proves storage needs them) |
| `auth_enforced` | with `--token`: 401/403 without or with a wrong token on Search, Add and admin; Bearer, Token and X-Api-Key all accepted |
| `add_echo_basic` | 200, `success: true`, ids echoed, `user_stats` matches |
| `add_echo_odd_ids` | 8 id sets echoed byte for byte, stored and searchable under the exact id: unicode, edge whitespace, quotes/backslash/newline, opaque `u_<64hex>`, 500-char, NFD, TypeQL-injection-like, `%2F` and `../`; a trimmed or NFC-normalised id must not see the record |
| `immediately_searchable` | a record is returned by the very next Search after its Add returned (3 rounds) |
| `search_result_shape` | ids unique, scores descending, no surprise fields (WARN only) |
| `content_carries_date_and_speaker` | returned content has the speaker label and the date, which is all the reader sees (WARN only) |
| `user_isolation` | two users with near-identical text never see each other's record; every returned id resolves to the searching user |
| `idempotent_retry` | the same request sent twice in a row and twice at once is stored once (`user_stats`) |
| `request_id_conflict` | a reused `request_id` with a different payload gets 409 both times and changes nothing; a deterministic other answer is WARN |
| `top_k_respected` | with 120 matching records, `top_k` 1, 5, 100 return at most that many (and not zero) |
| `unknown_user_empty` | `200 {"data": []}` for a user that never added anything |
| `options_accepted` | multiple-choice `options[]` accepted |
| `malformed_add_rejected` | 16 broken Adds (missing fields, `messages` not a list or empty, empty or non-string content, bad or missing role, string timestamp, empty user_id, invalid JSON, array body) get 400 and store nothing; a 2xx, 5xx or an AML-retried 4xx (408/409/425/429) is FAIL, another 4xx is WARN |
| `malformed_search_rejected` | 9 broken Searches get 400 |
| `chunk_20_messages` | a 20-message Add is stored whole |
| `chunk_2000_words` | a 2,000-word Add is stored whole; a marker at its very end is searchable (WARN if not) |
| `message_8000_chars` | one 8,000-character message stored verbatim (digest); a marker in its middle is searchable (WARN if not) |
| `no_timestamp` | messages without `timestamp` are accepted and searchable |
| `query_32k_tokens` | a 32,000-token query (o200k_base, gpt-4o-mini's tokenizer) returns 200 within AML's limit; WARN above 30 s |
| `unicode_roundtrip` | CJK, Japanese, Korean, Arabic, emoji ZWJ sequences, NFD accents, edge whitespace, CRLF, U+2028 stored verbatim (digest) and returned unnormalised |
| `concurrent_adds_same_session` | 8 Adds to one user and session at once all persist (count, `add_requests`, digest) |
| `aborted_add_then_retry` | Adds whose first attempt the client abandons (after 1 ms to 200 ms) and then retries are stored exactly once, checked 1 s and 2 s later |
| `ids_stable` | the same Search twice returns the same ids in the same order (WARN only) |

## The soak workload, and how it maps to AML's traffic

`--plan-only` prints it. With the four prepared datasets and the defaults:

| | users | Adds | messages | questions |
| --- | ---: | ---: | ---: | ---: |
| LongMemEval-S × 3 passes | 1,500 | 101,355 | 740,871 | 1,500 |
| BEAM 1M × 3 | 105 | 42,933 | 224,844 | 2,100 |
| BEAM 100K × 3 | 60 | 3,240 | 17,400 | 1,200 |
| LoCoMo-Refined × 3 | 30 | 1,197 | 17,646 | 4,146 |
| big users (BEAM 1M conv 1–5, 6–10) | 2 | 3,919 | 21,790 | 240 |
| **total** | **1,697** | **152,644** | **1,022,551** | **9,186** |

The big users have 10,228 and 11,562 messages, 60 sessions each. What happens when the workload is done before
`--hours` is up:

* **`--max-passes N` (recommended): steady state.** The database stops growing at N passes (`--max-passes 3` is
  the table above, ≈1M messages: TypeDB keeps the HNSW index in memory at ≈4 KB per 1024-d vector, ≈4 GB here,
  and this container has 24 GB) and the soak switches to the steady state below. `--max-passes` also caps the
  base workload when it is smaller than `--min-users` would need.
* **No `--max-passes`: growth.** Further passes (`pass4:`, `pass5:`, ...) keep the load on until time is up, so
  the database grows for the whole run.
* `--no-extend` without steady state: the soak ends with the workload.

### Steady state

On by default when `--max-passes` is set and `--hours` is not up (`--steady-state` / `--no-steady-state` force
it). It starts once no Add work is left and the ingest phase's queued Searches are done, and runs until `--hours`
or Ctrl-C:

* **Searches** at full concurrency (`--searches`): each worker asks a question chosen uniformly at random from the
  users whose Adds were all acknowledged, with AML's retry rules and requeues. Their ids are owner-checked at
  `--steady-owner-sample` (default 0.2; the ingest phase keeps `--owner-sample`, default 1.0); if the owner
  checker falls 2,000 Searches behind, further steady submissions are skipped and counted (`skipped_backlog`).
* **Re-sends** at `--steady-add-rate` per second (default 20): a uniformly random acknowledged Add, re-read from
  disk and sent byte for byte as the first time, through the same `--adds` slots (so a slow service lowers the
  rate rather than piling up requests). Each must answer the same success, and none may change any
  `user_stats`: the final verification expects exactly the ingest phase's state.
* **Fresh writes** at `--steady-fresh-add-rate` new Adds per second (default 0.5) so that restarts happen under
  write load, not on a quiet, checkpointed index. They go to `--steady-fresh-users` (default 4) scratch users at a
  time, `<run tag>:fresh<k>:<source user>`, built from the passes after the last one sent (`make_pass(n)` for
  n > `--max-passes`, shuffled so the datasets mix) so the content is realistic. Each fresh user gets its Adds in
  order, one in flight, with AML's retry rules; when one is finished the next starts. Fresh Adds are acknowledged
  writes like any other: the final verification checks every fresh user exactly like an ingest user
  (`user_stats` and digest; an Add cut off by the end of the run counts as indeterminate), and once a fresh user
  is complete its questions join the steady Search pool. At 0.5/s, 12 hours of steady state add at most ≈21,600
  Adds (≈150k messages) on top of the capped database.
* **Restarts, checkpoints, the health and PID watch and the sampled `user_stats` check** carry on.

progress.jsonl lines carry `phase` (`ingest`, `steady`, then `draining`, `verifying`, `done`); from the switch on,
a `steady` block has the steady Searches, the re-sends and the fresh writes (`steady.fresh`: users, Adds and
messages acknowledged, failures, throughput and latency over the window and since the switch) and their owner
checks. gate.json has a `phases` block with `ingest` and `steady` side by side (duration, counts, latency
percentiles, restarts, owner checks; `steady.fresh` adds Adds, messages, latency percentiles, attempts and
statuses), and two extra criteria, `steady_search_p99_s` and `steady_add_p99_s`.

| Aspect | AML (source) | Soak |
| --- | --- | --- |
| Scale | textual suite "over 1,500 histories and tasks", ≈150M history characters (NOTES §8) | passes of all four datasets under `<tag>:pass<n>:` prefixes until ≥ 1,500 users (`--min-users`) |
| Add shape | one Add per ≤ 20 messages / 2,000 words of one source session, speaker label in content, 8,000-char splits (NOTES §3, DATASETS.md) | the prepared `adds.jsonl` as is, `_` fields stripped |
| Add concurrency | `max_add_concurrency` 16–64; Cycle 1: 64 global workers, 48 records per dataset (NOTES §2, §7) | `--adds 64`, `--per-dataset-cap 48` |
| Scheduling | Cycle 1: "global-largest-next-record-v1" by estimated chunk count | `--order largest-first` (by Add count) |
| Order within a user | undocumented; asked in issue #19, unanswered | default one Add in flight per user, in order; `--per-user-concurrency N` sends N at once (out-of-order arrival) |
| Search concurrency | `search_concurrency` 16–256; Cycle 1: 32 workers | `--searches 32` |
| Interleaving | 88.3% of users get all their Adds before any Search, yet 41% of scorable questions were asked before the user's last Add (third-party Cycle-2 capture, NOTES §3) | `--early-share 0.4` of every user's questions released after a random number (1 to n−1) of its acknowledged Adds, ahead of the rest. This spreads interleaving over every user, which is harsher than AML's few heavy users |
| Search shape | one per question, `top_k` 100, `options` omitted for open questions | same (`--top-k`) |
| Ids | Cycle 1 readable, Cycle 2 opaque `u_<64hex>` / `r_<64hex>` | readable by default (debugging); `--opaque-ids` sends `u_/s_/r_<sha256>` |
| Per-user scale | BEAM 1M users ≈ 2,100 messages | two ≈ 10k-message users: 1,800–2,100 sequential Adds and Searches over a large user |

## Faults

| Fault | Option (default) | What it proves |
| --- | --- | --- |
| duplicate re-send | `--dup-rate 0.05`, after a random delay ≤ `--dup-delay 2` s, concurrent with the user's next Adds | a retry of an acknowledged write returns the same success and stores nothing (checked by the digest) |
| client timeout | `--timeout-rate 0.01`: the first attempt gets a timeout of 10–90% of the recent median Add latency, then the normal retry | the service copes with an abandoned request whose retry arrives while the first may still be running |
| restart | `--restart-cmd CMD --restart-every MIN` | load continues through the restart; failed requests are retried by AML's rules; time from the command's start to the first 2xx `/health` is measured |
| service faults | (the mock's `--faults`) | the client's retry paths |

Each restart writes `restart-<n>.log` (the command's output) and records exit code, command time, ready time and
when `/health` was first seen failing (proof the restart really took the service down). The command should return
once the restart is under way or done; readiness is timed to the first 2xx `/health` after it exits. A command that
also restarts the service must rewrite the service's pid file (`var/service.pid`): a PID change inside a restart
window (plus `--restart-grace`) is expected, but without the new PID the watch loses the service's RSS and crash
detection for the rest of the run.

## Outputs

`runs/soak/<timestamp>/`:

* `config.json`: arguments (the token is not written) and the workload size.
* `progress.jsonl`: one line per checkpoint and a final one. Per endpoint, over the window and cumulatively:
  throughput (requests and messages per second), latency p50/p95/p99/max/mean end to end and per attempt,
  status counts per attempt, final errors; an attempts histogram; users started/completed; in-flight Adds;
  Searches queued, requeued, asked before the last Add; faults; restarts; `/health` counts and outages; PID and
  RSS of every `--watch-pid-file`; owner-check counts; the sampled `user_stats` check.
* `errors.jsonl`: every failed request round (Search rounds that were then requeued included).
* `requests.jsonl`: every request, with `--request-log`.
* `report.json`: everything above plus verification details and up to 50 examples of each kind of problem.
* `gate.json`: the gate.

## The gate

| Criterion | Passes when | Why |
| --- | --- | --- |
| `no_crash` | no watched PID dies or changes outside a restart window (plus `--restart-grace` 30 s); `/health` never fails for `--outage-threshold` 30 s or more outside one; `/health` is 2xx at the end | a crash mid-run fails AML's evaluation |
| `no_failed_requests` | every Add (fresh ones included) ended in a valid 200 within 32 attempts, every Search within 6 attempts × (1 + 3 requeues), every duplicate and steady-state re-send succeeded, every steady-state Search succeeded | AML fails the stage on a failed or invalid response |
| `no_lost_or_duplicated_write` | for every user, `/admin/user_stats` equals the acknowledged Adds: `messages`, `add_requests`, `sessions`, `content_digest` (also on the users sampled at checkpoints) | AML only scores what was stored; a lost write is a missing memory, a duplicate skews ranking |
| `no_cross_user_row` | every id returned by every Search (`--owner-sample 1.0`) resolves through `/admin/owner` to the searching user; unknown ids count too; at least one id was checked and none was left unchecked | `user_id` is AML's only isolation field |
| `search_p99_s` < 30 | p99 of Search rounds, end to end (retry waits and restart windows included) | the Stage 1 latency budget for Search |
| `add_p99_s` < 60 | p99 of Adds, end to end (retry waits and restart windows included), leaving out the Adds whose first attempt the soak timed out on purpose and the duplicate re-sends; the all-Adds p99 is shown next to it | the Stage 1 budget for Add; the injected faults would otherwise put the soak's own 10 s backoff right at p99 |
| `steady_search_p99_s` < 30, `steady_add_p99_s` < 60 | the same latency budgets for steady-state Searches and, separately, for fresh Adds and for re-sends (each p99 under 60 s; end to end, restart windows included; only when the steady state ran) | load on a full database, through restarts under write load. Each restart stalls up to `--steady-fresh-users` fresh Adds for the length of the outage plus AML's backoff, so frequent long restarts show up in the fresh p99 first |
| `restart_ready_s` < 300 | every restart got back to a 2xx `/health` in under 5 minutes, and `/health` was seen failing during at least one restart (otherwise the command restarted nothing, or `/health` does not check TypeDB) | the recovery budget. A run without restarts FAILs this criterion unless `--restart-optional` is given (then SKIP) |

How the write check works: the soak hashes every message of every acknowledged Add when it indexes the dataset,
and computes SERVICE.md's `content_digest` (sha256 over the sorted hex sha256 of each stored message) for each
user's acknowledged Adds. SERVICE.md does not say how the sorted list is serialised, so the check accepts plain
concatenation (what the service and the mock use), newline-joined, or a JSON list, and reports which one matched.
`distinct_messages` is accepted as either the message count or the number of distinct contents. An Add that
failed or was cancelled at shutdown may or may not have been stored: the user still passes if storing those Adds
once each (or not at all) explains the stats (up to 8 such Adds per user); the report counts these
`ok_with_indeterminate`.

A harness error (an exception inside the soak, including a background watchdog that died) also fails the gate;
the first 20 tracebacks are printed and kept in `report.json`. Verification is skipped (and the write criterion
fails as "not verified") when `/health` is not 2xx again within `--ready-timeout` at the end; it also stops
querying after 20 failed `/admin/user_stats` calls instead of waiting on each user.

## Stopping and restarting

Ctrl-C or SIGTERM stops dispatch, gives in-flight requests `--signal-drain-seconds` (30 s), drains the owner
checks, verifies every user, and writes the report and the gate. A second Ctrl-C cancels in-flight requests and
any wait (owner checks, a restart in progress, readiness, verification) and skips verification (the write
criterion then fails as "not verified"); a third abandons everything and still writes the report. At the end of `--hours`, in-flight requests get
`--drain-seconds` (300 s) and queued Searches are dropped. A soak is not resumable: start a new one, which gets a
new run tag (`soak<UTC timestamp>`, or `--run-tag`), so it never collides with earlier data; the soak refuses to
start if its first user already has messages.

## AML behaviour we had to assume

* **Transport errors are retried** (connection refused or reset, a timed-out attempt) like a retryable status,
  with the same backoff. AML says requests "may run up to 30 minutes" and timeouts map to 408 in its error table;
  the organisers' answer to issue #19 lists attempts per round but not which errors count.
* **Retry-After is read only on 429**, and values above 60 s are capped at 60 s (AML: "honors a valid Retry-After
  value up to 60 seconds"). No jitter.
* **A 2xx other than 200** (e.g. 202) is a final contract error: 202 needs an approved status URL, which we do not
  register.
* **One Add in flight per user** by default: Cycle 1's per-record workers and per-dataset record cap suggest a
  worker owns a sample, but AML never answered the question; run once with `--per-user-concurrency 4` as well.
* **Search requeues** (3, to the back of the queue) come from the Cycle-1 disclosure; Add requeues are assumed to
  be zero. Cycle 1's "adaptive concurrency reduction after five retryable 5xx" is not modelled (the soak keeps
  full pressure, which is harsher).
* **Interleaving** is applied to every user's questions, not concentrated in 12% of users as observed.
* **A worker holds its slot while it waits to retry**, as a thread-per-worker client would; the platform's real
  slot accounting is unknown.
* **No Streaming traffic**: the "Streaming online QA feedback" and trajectory Adds seen in the capture are not
  replayed.

## Testing the harness

`python -m pytest tests/test_replay.py` (about 2 minutes) runs the client's retry rules against a scripted
transport, the verification maths, the workload plan (and the full Stage 1 plan size when the datasets are
prepared), the contract check against the mock (all pass) and against a mock that stores retries twice (FAIL),
and eight soak scenarios in parallel on random ports over small synthetic datasets: a 2-minute soak with four or
five simulated restarts and client faults (gate PASS), one pass against a mock that fails about 15% of requests and
drops connections after committing (gate PASS, with retries recorded), a mock that silently drops one
acknowledged write (`no_lost_or_duplicated_write` FAIL), a mock that leaks one row from another user
(`no_cross_user_row` FAIL), a Ctrl-C mid-run (final report written, verification clean, and the gate failing only on
the restarts it was never given), a service without admin endpoints (setup error, exit 2), a one-pass run that
then holds about 40 s of steady state with fresh writes through restarts (gate PASS; fresh Adds retried across
the restarts; every fresh user verified), and a steady state against a
service that stores every retry again (`no_lost_or_duplicated_write` FAILs on duplicates that only the steady
re-sends could have caused).
