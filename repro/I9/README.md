# I9: concurrent first inserts of the same string value longer than 16 bytes fail with `[STC2]`

When several write transactions that overlap in time each insert an owner of the same **new** string value, every
commit after the first fails with `[STC2]` once the value is longer than **16 UTF-8 bytes**. At 16 bytes or fewer, a
value that already exists, or relations to a hub that owns the value, never conflict. The cause is the hashed
encoding of long strings, which takes an exclusive lock per (type, 64-bit hash). The two builds behave identically.

## Builds tested

| build | how it was run | server binary sha256 | `GET /v1/version` (verbatim) |
|---|---|---|---|
| ALPHA, vector branch `ecb0ed89` (PR #8014) | `server.ctl`, `--development-mode.enabled=true` | `aa6326af…9371f79` (matches `server/pin.json`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` |
| RELEASE 3.14.1, linux-arm64 | `server.ctl` with `TAM_TYPEDB_DIST`, development mode | `05607a48…3a12933` | `{"distribution":"TypeDB CE","version":"3.14.1"}` |

## Minimal steps

Schema:

```typeql
define
  attribute name, value string;
  entity item, owns name;
```

Data: none.

Query: open N = 4 write transactions together. In each one, run the same query with the same value V, which is not in
the database yet:

```typeql
insert $x isa item, has name "<V>";
```

Then commit the four transactions one after another. All four snapshots are taken before the first commit, so the
outcome is deterministic. Do this once with a 16-byte V and once with a 17-byte V, for example
`"5f874da2b30f929d"` and `"6b8b7b1d222f6ddac"`.

## Expected vs actual

**Expected.** All four commits succeed at any length, leaving four `item`s that own one deduplicated `name`
attribute. That is what happens at 16 bytes.

**Actual.** At 17 bytes or more, the first commit succeeds and the other three fail with this error, verbatim from the
HTTP API (identical on both builds):

```
[STC2] Commit in database 'i9_min' failed with isolation conflict: Transaction uses a lock held by a concurrent commit.
[SST1] Snapshot commit failed due to storage commit error.
[DCT4] Snapshot error.
[SRV19] Data commit failed.
[TSV5] Data transaction commit failed.
[HSR16] Transaction error.
```

Length sweep (`i9.py sweep`): every length from 8 to 64 bytes, five variants, and 4 overlapping transactions per
cell. Each cell counts the `STC2` failures out of a possible 3. The results were identical on ALPHA and RELEASE.

| variant (each of the 4 transactions runs…) | L = 8…16 | L = 17…64 |
|---|---|---|
| `insert $x isa item, has name V;` with V **new** | 0 | **3** |
| `put $x isa item, has name V;` with V **new** (number of items afterwards) | 0 (**4 items**) | **3** (1 item) |
| `insert … has name V;` where V was **committed earlier** (owned by a hub) | 0 | 0 |
| `match $h isa hub, has name V; insert $x isa item; link (hub: $h, item: $x);` | 0 | 0 |
| a **different** new V_i per transaction, all sharing their first 8 bytes | 0 | 0 |

The limit is in bytes, not characters: `"é"×8` (16 bytes) gives 0 conflicts and 9 two-byte characters (18 bytes)
give 3. The reported range of "between 17 and 24 characters" is exactly **> 16 bytes**.

Threaded writers with retry (`i9.py soak`): 4 writers × 25 rounds, all writers in a round starting together, retry on
`STC2`. Again identical on both builds:

| what each writer inserts in a round | commits | `STC2` retries |
|---|---|---|
| the same new 16-byte value | 100 | 0 |
| the same new 17-byte value | 100 | 75 |
| the same new 64-byte value | 100 | 74–75 |
| one constant 64-byte value, new only in round 0 | 100 | 3 |
| a link to a hub that owns a 64-byte value | 100 | 0 |

**Reproduces on ALPHA: yes. Reproduces on RELEASE 3.14.1: yes**, with identical numbers.

## Why: the source (alpha checkout `vector-branch/typedb`; the release lines are noted where they differ)

1. **String IDs have a fixed width of 16 bytes plus a tail byte.**
   - A string uses `ValueEncodingLength::Long` = 17 bytes (`encoding/graph/thing/vertex_attribute.rs:283`; release
     `:274`).
   - The last of those bytes is a tail byte, which leaves `INLINE_OR_PREFIXED_HASH_LENGTH` = 16 (`:748`; release
     `:712`).
2. **A value of 16 bytes or fewer is inline.**
   - `is_inlineable`: `string.len() <= 16` (`:767-769`).
   - The key holds the whole value, and the tail byte holds the length.
   - It is written with a plain `snapshot.put`, with no lock (`encoding/graph/thing/vertex_generator.rs:359-362`).
   - Two transactions that write the same inline value write the identical key. The commit check treats two equal puts
     as compatible: `storage/record.rs:150-155` marks it `PutAction::Nop` (`storage/isolation_manager.rs:323`).
3. **A value longer than 16 bytes is hashed.**
   - The ID is the first 8 bytes of the value, a 64-bit hash, and a disambiguator tail
     (`vertex_attribute.rs:750-751`).
   - The tail is chosen by probing the (type, prefix, hash) bucket in the transaction's own snapshot
     (`encoding/graph/common/value_hasher.rs:85-133`).
   - Two transactions could therefore give the same tail to two *different* values that collide.
   - To prevent that, a value the snapshot does not see yet (`New`) takes an **exclusive lock on (type, hash)**
     (`vertex_generator.rs:373` and `:429-431`). The lock key does not include the value.
4. **The conflict check.**
   - Two concurrent exclusive locks on the same key give `IsolationConflict::ExclusiveLock`
     (`storage/record.rs:181-184`).
   - That surfaces as `StorageCommitError::Isolation`, code 2, which is `[STC2]` (`storage/storage.rs:768`, message
     at `storage/isolation_manager.rs:350`).
5. **A value that is already committed (`Existing`) takes only an unmodifiable lock** (`vertex_generator.rs:369`,
   `:423-425`). That lock conflicts only with a concurrent delete, which is why the "existing" and "hub-link" rows
   show 0. A relation to a hub creates no attribute at all.
   - Its cardinality locks are skipped for objects created in the same transaction, and the default `plays`
     cardinality is unchecked (`concept/thing/thing_manager.rs:2251-2298`).
6. **History: why the 3.12 report saw more conflicts.** Before typedb#7977 ("Reduce isolation conflicts from
   concurrent large attribute writes", merged 2026-09-21, first released in 3.13.6), *every* write of a hashed string
   took the exclusive bucket lock, even when the value already existed (3.12.0 `create_attribute_id_string`).
   - On 3.12, all concurrent writes of a shared long value conflict. That is the reporter's experience.
   - On 3.13.6 and later, including both builds here, only the concurrent **first creation** conflicts.
   - This is why our soak (`docs/SERVICE.md`) sees only *occasional* conflicts on shared message contents.
7. **Vectors (alpha only) still take the lock every time.** The lock is taken for `Existing` and `New` alike:
   `VectorAttributeID::build_hashed_id` discards the distinction (`vertex_attribute.rs:1091`), and
   `create_attribute_id_vector` always locks (`vertex_generator.rs:468-471`).
   - `i9.py vector` measured 3 of 3 conflicts for a new equal vector, **and 3 of 3 for a vector committed beforehand**.
   - So two users who store the same text at once also conflict on its embedding, however often that text was stored
     before.

## Verdict: a limitation (a deliberate implementation trade-off), not required by attribute semantics, and avoidable

- **No data loss and no wrong result.** The losing commit fails cleanly, and a retry succeeds because the value now
  exists. The code documents this behaviour: "Concurrent creation of a value that does not yet exist will lead to an
  isolation error … (the user should retry)" (`vertex_generator.rs:340-342`). So it is not a bug.
- **Attribute uniqueness does not require this serialisation.**
  - Inline strings (16 bytes or fewer) are deduplicated just as strictly, yet they commit concurrently without
    conflict, because equal puts merge as no-ops.
  - The lock guards a different case: two *different* values with the same 8-byte prefix and 64-bit hash getting the
    same disambiguator tail.
  - The lock key is (type, hash), with no value in it, so it also fires for byte-identical values. In that case both
    transactions compute the same key and store the same bytes, which would be safe to merge.
- **Suggested fix (a sketch).**
  - Drop the exclusive bucket lock for new hashed values.
  - Instead, make a concurrent put of a *different* value to the same hashed key a conflict. Today
    `storage/record.rs:156-157` maps that case to `PutAction::Overwrite`.
  - Equal values would then merge like inline strings, and a conflict would remain only for a real 64-bit hash
    collision within one 8-byte prefix.
  - The delete and re-create edge case that #7977 discusses needs the same care.
  - Separately, give vectors the `Existing` → unmodifiable split that #7977 gave strings.
- **Side finding: `put` is not a concurrent upsert.** Four overlapping `put`s of a new ≤16-byte value create **4
  duplicate items** with no error. At 17 bytes or more, the hash lock happens to serialise them, leaving 1 item and 3
  `STC2`. If an owner must be unique, declare `@key` or `@unique` on the attribute. That constraint takes a lock keyed
  by the value, at any length (`thing_manager.rs:2196-2222`). Not tested here.

## Workarounds for applications

1. **Treat `STC2` as retryable**, with jittered backoff and idempotent writes. The retry sees the value as existing and
   commits. In the soak, 100 commits needed 75 retries, about one per losing writer.
2. **Create a shared value once before fanning out.** Commit the user, session or source entity that owns the value
   first, then let the concurrent writers reuse it: 0 conflicts. The value must stay owned, because ownerless
   attributes are removed at commit.
3. **Model a shared long value as one hub entity linked by relations**, rather than having every row own the long
   string: 0 conflicts.
4. **Keep shared identifiers to 16 UTF-8 bytes or fewer** where possible. They are inline and never conflict. Count
   bytes, not characters. Unique per-row keys of any length, such as UUIDs, are unaffected, because distinct values
   do not conflict even when they share a prefix.
5. **When identical content from different writers is likely**, for example the same message text stored by two
   users at once, route writes of that content through one writer, sharded by content hash.
   - On the alpha this also covers embeddings: pre-creating a value does not help vectors.
   - Alternatively, deduplicate the content into one content entity that owns the text and the embedding, and link
     each message to it.

## Files

- `run.sh`: `bash repro/I9/run.sh alpha|release` starts the build, prints the binary sha256 and `/v1/version`, runs
  `i9.py minimal` (16 vs 17 bytes, 4 overlapping inserts, plus the existing-value control), prints
  `REPRODUCED` or `NOT REPRODUCED`, and stops the server.
- `i9.py`: the modes `minimal`, `sweep [--n 4] [--lengths 8-64]`, `soak [--writers 4 --rounds 25]`, and `vector`
  (alpha only). It uses the server at `TAM_TYPEDB_HTTP`.
- Raw outputs, gitignored: `var/repro/I9/{alpha,release}/{sweep,soak}.txt`, `var/repro/I9/alpha/vector.txt`,
  `var/repro/I9/run_{alpha,release}.txt`.
