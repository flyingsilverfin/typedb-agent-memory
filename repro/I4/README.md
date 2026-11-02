# I4: a disjunction branch that joins on a branch-local variable crashes the server

A read query whose disjunction branch binds a variable used only inside that branch (`$m`), then joins on it
(`$m has tag $k; $b has tag $k;`), kills the TypeDB server process with a panic at
`executor/read/immediate_executor.rs:611` as soon as the join hits a cartesian product. Two branches, one entity
type, one attribute type and two entities are enough, and it reproduces on both the pinned vector alpha and the
3.14.1 release; the four branches and `let $d = 1;` markers of the original report are not part of the trigger.

Run it with `bash repro/I4/run.sh alpha` or `bash repro/I4/run.sh release`. The script starts the build in
development mode, loads the data into a fresh database `i4`, runs a control query and the repro query, prints
REPRODUCED or NOT REPRODUCED with the panic lines from the server log, and stops the server.

## Builds tested (2026-11-02, linux-arm64)

| Build | `GET /v1/version` | Server binary sha256 | Reproduces |
|---|---|---|---|
| ALPHA: vector branch `ecb0ed89b9f8` (PR #8014) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | `aa6326af…` | **yes**, 12 of 12 runs |
| RELEASE: 3.14.1 (`server/dist/release-3.14.1`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | `05607a48…` | **yes**, 9 of 9 runs |

Runs counted: `run.sh` 3 times per build, plus harness runs of the same schema, data and query (each with the
statistics wait below). The 3.14.1 source on GitHub and today's `master` have the same line 611.

## Minimal repro

```typeql
# schema transaction
define
  attribute tag, value string;
  entity item, owns tag @card(0..);

# write transaction
insert
  $x isa item, has tag "x", has tag "a", has tag "b";
  $y isa item, has tag "a", has tag "b";

# read transaction, sent at least ~1 s after the insert commits (see "Trigger", condition 3)
match
  { $m has tag "x"; $m has tag $k; $b has tag $k; }
  or { $b has tag $k; };
```

**Expected:** 5 rows of `($b, $k)`, the (owner, tag) pairs. The control query below gives exactly that on both
builds:

```typeql
match
  $m has tag "x";
  { $m has tag $k; $b has tag $k; } or { $b has tag $k; };
select $b, $k;
```

**Actual:** the server process exits mid-query. The client gets no TypeDB error code. curl prints
`curl: (52) Empty reply from server`, the next request gets `Connection refused`, and `/health` stops answering
until the server is started again (the data survives). The server log (`var/repro/I4/<build>/typedb/logs/server.out`)
holds the panic. This is the alpha's, verbatim; the release's is identical apart from the numbers:

```
ERROR ThreadId(132) common/logger/log_panic.rs:101: A panic occurred panic.payload="range end index 4 out of range for slice of length 2" panic.location="executor/read/immediate_executor.rs:611:23"

thread 'tokio-rt-worker' (41827) panicked at executor/read/immediate_executor.rs:611:23:
range end index 4 out of range for slice of length 2
stack backtrace:
   0: __rustc::rust_begin_unwind
   1: core::panicking::panic_fmt
   2: core::slice::index::slice_index_fail::do_panic::runtime
   3: core::slice::index::slice_index_fail
   4: executor::read::immediate_executor::IntersectionExecutor::may_activate_cartesian
   5: executor::read::immediate_executor::IntersectionExecutor::compute_next_row
   6: executor::read::immediate_executor::ImmediateExecutor::batch_continue
   7: executor::read::pattern_executor::PatternExecutor::batch_continue
   8: executor::read::pattern_executor::may_push_nested
   9: executor::read::pattern_executor::PatternExecutor::batch_continue
  10: executor::read::pattern_executor::may_push_nested
  11: executor::read::pattern_executor::PatternExecutor::batch_continue
  12: <executor::match_executor::BatchIterator<Snapshot> as core::iter::traits::iterator::Iterator>::next
  ...
```

The first number is 3 or 4 from run to run (row positions are assigned in hash-map order); the second is 2. The
original incident (`var/tags/typedb/logs/server.out`, 2026-11-01T17:52:23Z, the four-branch tag-overlap query) has
the same location and frames 0–14, with "range end index 30 out of range for slice of length 16". The text of that
four-branch query was not saved, so the repro is rebuilt from the mechanism.

## Trigger

The server crashes when all four of these hold. Line numbers are from the alpha's source (`ecb0ed89`, checked out at
`/home/user/research/aml-typedb-memory/vector-branch/typedb`). Lines 560–760 of `immediate_executor.rs` are
identical in the 3.14.1 tag.

1. **A nested pattern**: a disjunction branch (or a `try` block). The branch receives the parent's row, and its
   own variables get row positions numbered after the positions of the disjunction's outputs
   (`compiler/executable/match_/planner/mod.rs:332`).
2. **A branch-local variable used as a join input and then dropped.** `$m` is bound in the branch, used by
   `$m has tag $k`, and not needed afterwards. The planner sizes each step's output row by the highest position
   it *outputs* (`planner/mod.rs:234`), so the join step that consumes `$m` outputs a row of width 2 (`$k`, `$b`)
   while its input row is 3–4 wide.
3. **That step is a sorted intersection of two or more iterators.** Here the plan is
   `[$m has $k] ∩ Reverse[$b has $k]` sorted on `$k`. The planner picks this plan only from real statistics. In the
   first ~40 ms after the insert commits, before the background statistics refresh, it orders the branch
   differently and the same query returns 5 rows. With smaller data (`x{x,a,b} y{a}`, `x{x,a} y{a,b}`,
   `x{x,a} y{a} z{a}`) the plan also differs and the query runs.
4. **The intersection hits a cartesian product.** One iterator has a second tuple with the same `$k` (tag `a` has
   two owners). Then `IntersectionExecutor::may_activate_cartesian` calls `CartesianIterator::activate`, which
   copies the whole input row into a buffer sized by the step's *output* width:
   `self.input_row[..input_row.len()].clone_from_slice(input_row);` (`executor/read/immediate_executor.rs:611`,
   buffer allocated at `:580` with the `output_width` passed at `:219`). A 4-wide row into a 2-wide buffer panics.
   The non-cartesian path guards this exact mismatch (`if position.as_usize() < input_row.len()`, `:514`), so a
   join without duplicate sort values runs fine.

Variants (on both builds unless noted; each with the statistics wait):

| Variant | Result |
|---|---|
| The repro above (2 branches, 1 local `$m`) | crash |
| Two locals: `{ $m has tag "x"; $l has tag "y"; $m has tag $k; $l has tag $k; $b has tag $k; } or { $b has tag $k; }`, data `x{x,a,b} y{y,a,b}` | crash in every run after the statistics refresh (15 on alpha, 9 on release) |
| The same with `let $d = 1;` / `let $d = 2;` markers in the branches | crash |
| The same with 4 branches (3 copies of `{ $b has tag $k; }`) | crash |
| Local bound outside the disjunction (the control query) | 5 rows |
| The branch alone, no disjunction (`match $m has tag "x"; $m has tag $k; $b has tag $k; select $b, $k;`) | 5 rows |
| `try { … }` with `$a` bound outside and one local `$l` inside | crash in 1 of 2 runs per build (plan widths vary) |
| `not { … }` with the same body as the `try` row | runs (0 rows, correct) |
| The repro sent right after the insert (statistics not refreshed yet) | 5 rows (3 of 3 runs per build) |
| The repro on smaller data: `x{x,a,b} y{a}`, `x{x,a} y{a,b}`, `x{x,a} y{a} z{a}` | 4 rows each (other plan) |

So branch count and `let` markers are incidental: in the original four-branch query they only changed how many
branch-local positions existed (up to 29) and which plan the branches got.

## Verdict: bug, severe

A valid read-only query takes down the whole server: every open transaction is lost, and any user with read
access can do it. It depends on data statistics, so a query that passed tests on a small dataset can start
crashing once data grows. The executor already handles a narrower output row in the non-cartesian path
(`:514`), so the cartesian path is an oversight, not a limitation or a design choice.

## Workaround

Do not let a disjunction or `try` branch join on a variable bound only inside it. Bind that variable outside the
nested pattern, as in the control query, or run the branch as its own query. Binding outside changes the meaning
when the outer binding can be empty (then the other branches return nothing either). In that case split the
branches into separate queries, or move the local work into a function. Restarting with `server.ctl start`
recovers the server, and no data is lost.

## Suggested fix

Size the cartesian buffer from the row actually received, in `CartesianIterator::activate`
(`executor/read/immediate_executor.rs:611`):

```rust
self.input_row.clear();
self.input_row.extend_from_slice(input_row);
```

Truncating the copy instead would be wrong: `reopen_iterator` (`:729`) rebuilds the iterators from
`self.input_row` and needs the dropped input `$m` at its original position. An alternative is for the planner to
make an intersection step's `output_width` at least the highest input position plus one. A regression test is the
schema, data and query above (two entities, five ownerships).
