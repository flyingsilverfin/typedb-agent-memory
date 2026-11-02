# I6: a disjunction drops rows that differ only in a branch-local variable, but the answer stream still shows them

A disjunction is deduplicated over the variables it returns, and a variable that occurs in only one branch is not
returned, so `reduce` counts rows that differ only in that variable once (sum 12 over 2 rows here, where the
printed rows add up to 17 over 3). The reduce result is TypeQL's documented semantics; the bug is that the server
still sends the dropped duplicates as answer rows, so the plain `match` disagrees with its own `reduce`, `distinct`
cannot remove them, and how many rows print depends on branch order (the I3 side observation is this same bug).

## Builds tested

| Build | Server | `GET /v1/version` | Reproduces |
| --- | --- | --- | --- |
| ALPHA | vector-search branch at `ecb0ed89` (`server/dist/ecb0ed89b9f8`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **yes** |
| RELEASE | 3.14.1 (`server/dist/release-3.14.1/linux-arm64`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **yes** |

Both builds ran in development mode (`--development-mode.enabled=true`, set by `server.ctl`), over the HTTP API.
Every number below is the same on both builds.

## Minimal steps

```typeql
# schema
define attribute val, value integer; entity a, owns val; entity b, owns val;

# data: two a's that both own the attribute val 5, one b that owns val 7
insert $a1 isa a, has val 5; $a2 isa a, has val 5; $b1 isa b, has val 7;

# control, no disjunction: $x is never used later, yet both rows count         -> sum=10 count=2
match $x isa a, has val $v; reduce $s = sum($v), $n = count;

# trigger: $x and $y each occur in one branch only
match { $x isa a, has val $v; } or { $y isa b, has val $v; };                    # prints 3 rows: $v = 7, 5, 5
match { $x isa a, has val $v; } or { $y isa b, has val $v; };
reduce $s = sum($v), $n = count;                                                 # sum=12 count=2

# corrected: the distinguishing key under one name in every branch               -> sum=17 count=3
match { $k isa a, has val $v; } or { $k isa b, has val $v; };
reduce $s = sum($v), $n = count;
```

**Expected (what the printed rows and SQL-style `UNION ALL` suggest):** `sum=17 count=3`.
**Actual (both builds):** `sum=12 count=2`. The plain `match` prints 3 rows, but its `reduce` counts 2: the two
`$v = 5` rows differ only in `$x`, which is local to the first branch, so they collapse into one. No error is
raised. In N1 the same shape (`{ ...synset $y... } or { ...tag $t... }`) made `wsd_mass` return 24.58 instead of
40.04 for a memory whose 12 keys carry 9 distinct IDF values. Grouping (`groupby`) changes nothing: the collapse
happens inside the match, before the reduce.

### The printed duplicate is a row the server itself counts as zero

```typeql
match { $x isa a, has val $v; } or { $y isa b, has val $v; }; offset 2;                          # prints 1 row ($v = 5)
match { $x isa a, has val $v; } or { $y isa b, has val $v; }; offset 2; reduce $n = count;       # count=0
match { $x isa a, has val $v; } or { $y isa b, has val $v; }; distinct;                          # still prints 3 rows
```

`fetch { "v": $v }` on the same match also returns 3 documents. The anonymous-variable form, `match $_ isa a, has
val $v;`, prints 1 row and counts 1: there the duplicate is never produced, so nothing leaks.

### Branch order (same mechanism as the I3 side observation)

```typeql
match { $x has val $v; } or { $x has val $v; $v == 5; };    # prints 5 rows: a1:5 a2:5 a1:5 a2:5 b1:7;  reduce count = 3
match { $x has val $v; $v == 5; } or { $x has val $v; };    # prints 3 rows: a1:5 a2:5 b1:7;            reduce count = 3
```

There is no branch-local variable here: the two `(a, 5)` rows satisfy both branches. The deduplicated answer set
(3) does not depend on order; only the number of rows that leak into the answer stream does. The I3 query behaves
the same on both builds: `match $x isa item; $y isa item; { $x is $y; } or { $x isa item; };` prints 4 rows and
with the branches swapped prints 6, while `reduce $n = count` gives 4 both ways. So it is not a separate
order-dependence bug in the answers; it is this leak.

## Why (alpha source `/home/user/research/aml-typedb-memory/vector-branch/typedb`; the same lines are in 3.14.1)

1. **Branch-local variables are not returned.** The match stage selects only "visible" named variables
   (`compiler/executable/pipeline.rs:305-307`). A variable is visible only "if it's not local to some subpattern"
   (`ir/pattern/mod.rs:71-77`). The disjunction copies just the selected variables out of each branch
   (`executor/read/nested_pattern_executor.rs:46-55`), so `$x` and `$y` are gone and both `a` rows become `{$v=5}`.
2. **Every disjunction is wrapped in a distinct** (`executor/read/step_executor.rs:269-273`,
   `// Hack: wrap it in a distinct`). The mapper does not remove a duplicate. It sets the row's multiplicity to 0
   and the first copy's to 1 (`executor/read/stream_modifier.rs:246-260`, lines 254 and 256).
3. **`reduce` honours multiplicity**: `count += row.multiplicity()` and `sum += value * multiplicity`
   (`executor/reduce_executor.rs:202`, `455-456`). So reduce sees the deduplicated set: 2 rows, 12.
4. **The answer encoders ignore it.** The HTTP read loop encodes every row, whatever its multiplicity
   (`server/service/http/transaction_service.rs:1167-1182`; 3.14.1: `1131-1146`; the write paths carry
   `// TODO: Consider multiplicity?`). The gRPC encoder has `// TODO: multiplicity?` (`server/service/grpc/row.rs:30`;
   not tested here). So the zero-multiplicity copy is sent to the client.
5. **`distinct` cannot remove it.** `DistinctStageIterator` hashes the whole row
   (`executor/pipeline/modifiers.rs:445`), and the row's `Hash`/`Eq` include multiplicity and provenance
   (`executor/row.rs:124-129`). `{$v=5}` with multiplicity 1 and the same row with multiplicity 0 are "different".
6. **Why order matters.** A batch whose rows are all multiplicity 0 is dropped whole (`executor/batch.rs:78-79`,
   `executor/read/pattern_executor.rs:255-256`). Whether a duplicate is sent therefore depends on whether it lands
   in a batch next to a live row, which depends on plan and branch order.

Compare tabled (recursive) functions: their deduplication builds a new batch without the duplicates
(`executor/read/tabled_functions.rs:154`), so nothing leaks there. They still deduplicate, which is the related
recursive-function finding (equal-valued routes undercount on 3.14.1).

Upstream already knows the mechanism. In typedb/typedb#7541 (open, Aug 2025), a TypeDB engineer wrote: "Current
TypeQL semantics require disjunctions to deduplicate. Since the `PatternExecutor` works on `FixedBatch`es, it sets
the multiplicity of duplicate rows to 0. The TypeDB service wrongly ignores multiplicity", and "the
DistinctStageIterator does not de-duplicate if the provenance or multiplicity are different." The fix PR,
typedb/typedb#7542 ("Fix distinct stage"), is still open and changes only `executor/pipeline/modifiers.rs`.

## What the docs say

- TypeQL reference, data model, "Variable modes"
  (https://typedb.com/docs/typeql-reference/data-model/#modes): output variables "occur in some constraint, or in
  ALL branches of a disjunction"; in the example, "`$lvl` is internal to the second branch of the disjunction".
  Also: "An important aspect of internal variables is they do not lead to result duplication", e.g.
  `match $x isa user; friendship ($x, $_);` "will return exactly the set of users (instead of a copy of the same
  user for each of their friends)."
- Match stage (https://typedb.com/docs/typeql-reference/pipelines/match/): "For each input row, the match stage
  outputs all combinations of data for its output variables (i.e., those variables that have not already been
  bound in earlier stages, and which are not internal to the stage)."
- Disjunctions (https://typedb.com/docs/typeql-reference/patterns/disjunctions/): "A variable that occurs in only
  one branch AND not outside the disjunction is considered local to the branch. Results to the following query
  will only contain answers for `$x`."
- Against that: the distinct page (https://typedb.com/docs/typeql-reference/pipelines/distinct/) gives `match
  { $p isa user; } or { $p has name "John"; }; distinct;` as the way to "Remove duplicate answers that may result
  from using `or` patterns", which only makes sense because of the leak. Under the documented semantics those
  duplicates should not exist, and on 3.14.1 `distinct` does not always remove them (section above).

## Verdict: the aggregate is by design; the duplicate answer rows are a bug (known upstream, unfixed)

- **By design:** `sum=12 count=2` is what the documented semantics give. Answers are the distinct combinations
  of the stage's output variables. A branch-local variable is internal ("do not lead to result duplication"), so
  rows that differ only in it are one answer. The engine implements exactly that on purpose (step 2). The I6
  "undercount" is a bag-semantics expectation meeting set semantics. The same principle shows in tabled recursive
  functions. It does not apply to a named variable outside the disjunction: the control keeps both rows although
  `$x` is never used again. Multiplicity therefore depends on where a variable sits.
- **Bug:** the server sends the deduplicated copies as answers (HTTP rows, `fetch` documents). A `match` then
  prints rows that its own `reduce` does not count, `offset 2` prints a row that counts as 0, `distinct` leaves the
  duplicate, and the visible row count changes with branch order. This is what makes the set semantics look like
  an undercount, and it is the I3 4-vs-6 observation. Upstream issue #7541 is open; fix PR #7542 is open and covers
  only `distinct`.
- **Docs gap:** no page says what this means for aggregates: `reduce` over a disjunction counts each distinct
  combination of returned variables once. The `distinct` page implies the opposite.

## Workaround

Bind whatever makes a row distinct under one name in every branch, as the corrected query does with `$k`. N1's
`wsd_mass` binds `$k` to a synset in one branch and a tag concept in the other. A branch that has no natural key
must still bind the shared variable to something unique per row (N1 uses the candidate memory itself, through its
key). A branch that leaves `$k` unbound is rejected with `[REP44]` (docs/NIGHT_LEX.md). Do not rely on the number
of printed rows of a disjunction. Always count with `reduce`, or deduplicate in the client by the returned
variables.

## Suggested fix

1. **Server:** skip rows with multiplicity 0 when encoding answers (HTTP `transaction_service.rs` read loop and
   `grpc/row.rs:30`; for rows with multiplicity > 1, emit each copy).
2. **Executor:** better, have the disjunction's `DistinctMapper` drop duplicates from the batch rather than zero
   them, as `add_batch_to_table` does for tabled functions. Then every consumer (`offset`, `limit`, encoders) sees
   the same stream.
3. **`distinct` stage:** compare variable values only, not multiplicity or provenance (PR #7542).
4. **Docs:** state the consequence on the disjunctions and reduce pages ("rows that differ only in a branch-local
   variable are one answer; bind a key in every branch to count them separately") and fix the `distinct` example.

## Side observation (separate, docs vs server)

The reduce page says `count(<var>)` is the "number of distinct values of the variable". On both builds,
`match $x isa a, has val $v; reduce $n = count($v);` returns 2 for two rows with the same `val 5`, so it counts
rows where `$v` is bound, not distinct values.

## Run it

```
bash repro/I6/run.sh alpha      # or: release
```

The script starts the build through `server.ctl` in development mode (ALPHA on HTTP 40060, RELEASE on 40065) and
creates a database `i6`. It runs the control, the trigger (rows and reduce), the corrected query, the zero-row
evidence and the branch-order pair. It prints `REPRODUCED` or `NOT REPRODUCED` for the collapse, plus one line each
for the leak and the order dependence. Then it deletes the database and stops the server. Runtime state goes to
`var/repro/I6/<build>`.
