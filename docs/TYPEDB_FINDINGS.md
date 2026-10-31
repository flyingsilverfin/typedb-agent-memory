# Findings for the TypeDB vector-search branch

Build: PR typedb/typedb#8014, commit `ecb0ed89` (29 October 2026), linux-arm64 snapshot, development mode and
`--experimental-vector-search-enabled=true`. Workload: an agent-memory service writing chat messages with one
1024-d float32 vector each, under the Agent Memory Leaderboard's load shape (64 concurrent 20-message writes,
32 concurrent per-user similarity reads). Host: shared aarch64 container, 10 vCPU, 24 GB, overlay filesystem.
Status: draft, to be completed with the 12-hour soak's final numbers.

## 1. One lock per vector attribute type serialises commits and reads

`concept/index/vector_index.rs`: each vector attribute type has one `TypeVectorIndex { index: RwLock<Index> }`.

- `add` takes `index.write()` once per vector, and `apply_commit` calls it for every stored vector of the
  commit. `prepare` (capacity growth, called from validation) also takes `write()`.
- `get` takes `index.read()` and copies the vector into a fresh `Vec<f32>`. Vector values are stored only in
  the index (RocksDB keeps an empty value), so a bound exact cosine over a user's N vectors takes the read
  lock N times.
- Concurrent commits run on their own threads with no global commit mutex, so they serialise on this lock and
  block every reader of that attribute type.

Measured effect (10-minute probe, 200 users, 64 writers and 32 readers):

| Measure | Value |
|---|---|
| Write commits, ceiling regardless of writer count | ~40/s (~300 vectors/s) |
| Commit without vectors / with 8 vectors | 1–2 ms / ~9 ms |
| Per-user exact recall over ~500 vectors, idle | 28 ms |
| The same recall while writes commit, p50 / p95 | 169 / 508 ms |

Not yet separated: how much of the write ceiling is this lock rather than the per-commit WAL sync on a slow
filesystem. A probe with the same writes minus the vector attribute would settle it.

**Suggested fix.** usearch's dense index supports concurrent `add` and `search`; only `reserve` needs
exclusivity. Take the lock shared for add, get and search; take it exclusively only for capacity growth (which
`prepare` already does ahead of the commit) and for saving. Add a commit's vectors under one guard rather than
one per vector. Reuse a buffer in `get` instead of allocating per call.

## 2. Checkpoint saves hold the index lock for the whole save

`write_live_file` holds `index.read()` while `index.save()` writes the whole index file. Writers need
`write()`, so every commit that inserts vectors waits for the save. Dirty indexes are re-saved at each
60-second checkpoint, which at 1M 1024-d vectors is a ~4 GB file.

## 3. Shutdown does not checkpoint

The only caller of `checkpoint_and_close` is import (`database/database_manager.rs`); the shutdown handler only
signals shutdown. A restart therefore loads the last checkpoint and replays the WAL tail into the index one
vector at a time. Measured restarts to ready under write load in the soak: 31 s and 47 s (about 0.3M and
0.6M vectors), 5 s for a restart soon after a checkpoint. Acceptable for this workload, but it grows with the
write rate and the index size.

## 4. Smaller items

- A `reduce` stage drops a `given` vector variable (`[REP44]`); a query-local function is the workaround.
- Defining a schema that contains functions twice on one database fails (`[FUN5] … already exists`), so
  re-running a schema file is not idempotent.
- The mac-arm64 snapshot is published as `.zip` (the `.tar.gz` URL returns 404), and the download host returns
  403 to Python's default User-Agent.
- Already known from earlier validation: the planner prices an unbound similarity search at n/2 rows, so joins
  bypass HNSW; three server panics (`let $qv = $attr`, a function with a vector parameter, vector equality in
  some data states).

## What worked

So far (soak in progress): no crash, panic, lost write or cross-user row, with restarts under load. Per-user
exact ranking matched numpy's exact ranking on real embeddings (1,367 of 1,380 identical top-100 lists, the rest
tie-order only, max similarity difference 5e-7).
