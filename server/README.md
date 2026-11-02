# TypeDB server: the pinned vector-search snapshot

Vector search is not in any TypeDB release yet. This project runs a **public CI snapshot** of the open pull request
[typedb/typedb#8014](https://github.com/typedb/typedb/pull/8014) (branch `vector-search-impl-indexing`), pinned to
commit `ecb0ed89b9f8949db8be56bd48b4a37501b0e1cb` (2026-10-29). The server reports itself as TypeDB CE 3.14.1.

- `pin.json` holds the commit, the PR, and a URL and sha256 for each platform (linux-arm64, linux-x86_64, mac-arm64).
  It also records the last check for a newer branch head (`candidate_newer`).
- `fetch.py` downloads and verifies the archive for this machine.
- `ctl.py` starts, stops and inspects the server.
- `VALIDATION.md` holds the latest check of this build: the schema tests and the vector-scale timings.

**There is no Docker image for the vector branch.** Only the raw-archive snapshot jobs run on the branch. The Docker,
apt and Homebrew snapshot jobs run on `master` only, so use the archives below.

## Quick start (Linux and macOS)

From the repository root, with the project venv (`uv sync` creates it):

```sh
.venv/bin/python -m server.fetch          # download, verify sha256, unpack (about 35 MB); a second run is a no-op
.venv/bin/python -m server.ctl start      # waits until /health answers
.venv/bin/python -m server.ctl status     # exit 0 = running and healthy, 1 = running but unhealthy, 3 = not running
.venv/bin/python -m pytest -m server      # schema and function checks on a throwaway database
.venv/bin/python -m server.ctl stop
```

`start` fetches the snapshot itself if `fetch` has not run yet. Run these from the repository root. The scripts and
tests import `server` and `tam` from there; `uv sync` installs the project in editable mode, which puts the root on
the path.

| command | what it does |
|---|---|
| `fetch [--platform auto\|linux-arm64\|linux-x86_64\|mac-arm64] [--force]` | download to `server/dist/<sha12>/`, check the archive sha256 and the server binary's sha256 against `pin.json`, unpack into `server/dist/<sha12>/<platform>/` |
| `ctl start [--profile \| --rust-log SPEC] [--timeout S]` | start in the background and wait for health. `--profile` sets `RUST_LOG=info,database=trace,query=trace`, which prints a per-query execution profile into `server.out` |
| `ctl stop [--timeout S]` | SIGTERM, then SIGKILL after the timeout. Only the PID in `var/typedb/server.pid`, and only after checking that the process is `tam_typedb_srv` |
| `ctl restart [start options]` | stop (with its default 60 s timeout), then start |
| `ctl status` | PID, health, version, ports and paths |
| `ctl logs [-n N]` | tail of `server.out` and of TypeDB's own log file |

### Process name and files

- **Binary.** `ctl` runs a copy of the snapshot's `server/typedb_server_bin` named `tam_typedb_srv`, so no other
  supervisor or watchdog pattern matches it. Before signalling, `ctl` checks the process name and that its command
  line carries this checkout's `--storage.data-directory`, so another checkout's server is never touched:
  - Linux: `/proc/<pid>/comm` and `/proc/<pid>/cmdline`.
  - macOS: `ps -p <pid> -o stat= -o comm=` and `ps -ww -p <pid> -o args=`.
  - Zombies count as stopped. In containers whose PID 1 does not reap children, a stopped server can linger as a
    zombie. It holds no port or memory.
- **Runtime files.** Everything lives under `var/typedb/`, which is gitignored: `data/` (databases), `logs/`
  (`server.out` plus TypeDB's own log), and `server.pid`. Set `TAM_VAR_DIR` to move it.

### macOS notes

- On Apple Silicon `auto` selects `mac-arm64`, a zip archive. `fetch` restores the executable bits that `zipfile`
  drops.
- Intel Macs are not pinned. Cloudsmith also publishes `typedb-all-mac-x86_64` for the same commit. Add it to `pin.json`
  if you need it.
- Files downloaded by `fetch` (urllib, with curl as the fallback) do not get the Gatekeeper quarantine flag. If you
  unpacked a browser download instead, clear the flag with `xattr -dr com.apple.quarantine server/dist`.
- **Inside the dev container on the Mac**, `auto` selects `linux-arm64`, and everything works as on Linux.
- **Native server, client in a container.** `ctl` binds to the host and port in `TAM_TYPEDB_HTTP` and
  `TAM_TYPEDB_GRPC`. Start the native server with `TAM_TYPEDB_HTTP=http://0.0.0.0:38829 TAM_TYPEDB_GRPC=0.0.0.0:31829`,
  then set the container's `TAM_TYPEDB_HTTP=http://host.docker.internal:38829`.

## Flags and ports

`ctl` always passes:

| flag | why |
|---|---|
| `--experimental-vector-search-enabled=true` | without it, any define with a `vector` value type is rejected |
| `--development-mode.enabled=true` | local development server (hidden flag; the banner says "in development mode") |
| `--diagnostics.reporting.metrics=false`, `--diagnostics.reporting.errors=false`, `--diagnostics.monitoring.enabled=false` | no telemetry, no monitoring port |
| `--server.listen-address=127.0.0.1:31829` | gRPC (`TAM_TYPEDB_GRPC`) |
| `--server.http.listen-address=127.0.0.1:38829` | HTTP API, used by `tam/typedb.py` (`TAM_TYPEDB_HTTP`) |
| `--storage.data-directory=var/typedb/data`, `--logging.directory=var/typedb/logs` | runtime files |

The archive's `server/config.yml` supplies everything else. The default credentials are `admin` / `password`, a local
development default only (`TAM_TYPEDB_USER`, `TAM_TYPEDB_PASSWORD`).

## Three crash patterns to avoid

On this snapshot, each of these panics and **terminates the server process**. They were found by probes on 2026-10-30.
When one happens, the client raises `tam.typedb.ServerDied`, `ctl status` reports "down", and `ctl logs` shows the
panic. `ctl start` brings the server back: it replays the WAL into the index.

1. **A query vector bound from a stored attribute**, such as `let $qv = $stored_embedding;` followed by a search with
   `$qv`. This panics at `plan.rs:1602` ("Would require multiple assignments to the same variable").
   - **Do this instead:** always send the query vector from the client, as `given $q: vector(1024, "float32");` with
     a `givenRows` value (`tam.typedb.vector_given`), or as a literal.
2. **A schema function with a vector parameter used in the search**, such as
   `fun recall($p: …, $q: vector(1024, "float32")) -> …: … cosine_similarity_search(…, $q, …)`. This panics at define
   time (`function.rs:488`).
   - **Do this instead:** inline the recall pattern in each query.
   - Functions without a vector parameter are safe. That covers the five schema functions, and a query-local
     `with fun space_now(...)`.
3. **Matching on vector equality**, such as `match $m has mem_embedding vector([...], "float32");` or
   `has mem_embedding == $v` in a `match`. It works on tiny data but panics in some data states (`value.rs:396`).
   - **Do this instead:** never look things up by vector value. Use keys such as `message_id` or `user_key`.
   - Writing a vector with `insert … has msg_embedding == $e` is fine.

## Planner caveat: when the HNSW index is used

The planner is cost-based, and its cost model for `cosine_similarity_search` decides everything:

- **Pricing.**
  - A search whose attribute variable is already bound costs 0: it is an exact cosine per bound vector.
  - An unbound search (the HNSW path) is priced at n/2 rows, where n is the number of distinct vectors of that
    attribute type. **The threshold is ignored.**
- **Consequence.** Any match in which something else can bind `$e`, for example `$m has msg_embedding $e`, is planned as
  a scan of every owner plus an exact check. **Joins bypass the index.** At 20,000 messages a one-stage global search
  with an ownership join takes about 600 ms, the same as brute force.
- **Use one of two shapes** (both are tested in `tests/test_schema.py`, timed in `VALIDATION.md`):
  - **Per-user bound** (AML Search: one user, top-k). Bind the user's `memory_space` by `user_key`, then its messages,
    or `let $m in current_memories($sp, $now)`, then their embeddings, then search. The search scores exactly that
    user's vectors.
    - It is exact (recall 1.0) and insensitive to the threshold.
    - Cost grows with the user's item count, not with the database: about 15–30 ms for 500 messages.
    - For memories, put the search in a second `match` stage after `current_memories`. That pins the plan.
  - **Two-stage** (global or cross-user search). Stage 1 is the search alone in its `match`, so the attribute is
    unbound and the planner uses HNSW: `sort $s desc; limit K;`. Stage 2 joins messages, owners and spaces.
    - It takes 6–14 ms at threshold 0.5 over 20,000 vectors.
    - Over-fetch in stage 1. Bit-identical embeddings are one shared attribute, so one stage-1 row can expand to
      several messages.
- **On the index path the threshold is the only cost control.** HNSW starts at k = 128 and multiplies k by 4 while
  the k-th hit is still above the threshold. At threshold 0.0, k grows to the whole index: about 610 ms at 20,000
  vectors.
- **Do not build per-user top-k from a global index search plus a post-filter.** Its recall@100 was 0.60 at threshold
  0.0.
- **Pipeline limitation.** A `reduce` stage drops `given` variables (`[REP44]`). To compute `$now` in the same query as
  the search, use a query-local `with fun space_now(...) -> datetime` rather than a `reduce` stage.

## Other behaviour of this build

- **Re-defining the schema fails.** Defining `schema/memory.tql` a second time on the same database fails with
  `[FUN5] A function with name 'current_memories' already exists`. Use `scripts/load_schema.py --db NAME --recreate`
  (a fresh database) until there is a migration path.
- **Deleted vectors stay in the index.** They are never removed, so search cost grows under insert/delete churn.
- **The index lives in RAM**, about 4.2 KB per 1024-d vector.
- **Search returns attributes, not owners.** Identical vectors share one attribute, and a global search returns every
  owner. Isolation holds because ownership is on the entity, not the vector.

## Moving the pin

1. Check the PR head: `gh pr view 8014 -R typedb/typedb --json headRefOid,updatedAt,commits`.
2. Check that Cloudsmith has a snapshot for that commit:
   `https://api.cloudsmith.io/v1/packages/typedb/public-snapshot/?query=name:typedb-all-linux-arm64&sort=-date`.
3. Record it as `candidate_newer` in `pin.json`.
4. Try it: update the `pinned` block and the platform URLs and sha256 values (archive and `server/typedb_server_bin`).
   Then run `python -m server.fetch` and `python -m server.ctl restart`.
5. Validate:
   - `pytest -m server`;
   - `python scripts/check_vector_scale.py --with-tests`, which rewrites `VALIDATION.md`.
6. Keep the new pin only if both pass and the crash patterns above have been re-probed or are still avoided.

## More query pitfalls on this build (found 2026-11-01)

- `is` inside a disjunction branch fails with `[QPL1]`.
- A four-branch disjunction with `let` marker assignments per branch crashed the server (`immediate_executor.rs:611`).
- Function results are not cached per row; avoid calling a function once per candidate inside a large join.
- `let $b, $w in f($a)` inside disjunction branches is rejected (`[CEX7]`); put the disjunction inside one function.
- A variable bound in only one branch of a disjunction is not part of its answers: rows that differ only in it
  collapse, so grouped sums undercount. Bind the key variable in every branch.

## Reproduced issues (non-vector, 2026-11-02)

Minimal reproductions with `run.sh alpha|release` are in `repro/I1`..`repro/I11` (see `repro/README.md`). The two
that crash the server: a read query where a branch-local disjunction variable feeds a cartesian intersection
(`repro/I4`), and a match with no variables such as `match a sub b;` (`repro/I11`).
