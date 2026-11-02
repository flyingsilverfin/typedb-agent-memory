# I3: `is` inside disjunction branches fails to plan ([QPL1])

A disjunction whose branches all bind the two sides of an `is`, at least one of them through `is` alone, e.g.
`match $x isa item; $y isa item; { $x is $y; } or { $y is $x; };`, fails at compile time with `[QPL1] Planning
failed as no valid pattern ordering was found by the query planner (this is a bug!)`, on both builds, although the
same constraint without the disjunction returns its 2 rows. It is a known, still-open planner bug
(typedb/typedb#7583, reported on 3.5.0): the IR counts `is` as binding both of its sides, so the planner tries the
disjunction before either side is bound, and that one failed attempt aborts the whole plan.

## Builds tested

| Build | Server | `GET /v1/version` | Reproduces |
| --- | --- | --- | --- |
| ALPHA | vector-search branch at `ecb0ed89` (`server/dist/ecb0ed89b9f8`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **yes** |
| RELEASE | 3.14.1 (`server/dist/release-3.14.1/linux-arm64`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **yes** |

Both builds ran in development mode (`--development-mode.enabled=true`, set by `server.ctl`). On both builds the
failure is deterministic (30 of 30 runs) and does not depend on data: an empty database fails the same way.

## Minimal steps

```typeql
# schema
define entity item;

# data (only to give the expected answer; the error happens with no data too)
insert $a isa item; $b isa item;

# control: the constraint without a disjunction           -> 2 rows ($x and $y are the same item)
match $x isa item; $y isa item; $x is $y;

# trigger
match $x isa item; $y isa item; { $x is $y; } or { $y is $x; };

# smallest trigger (one variable)
match $x isa item; { $x is $x; } or { $x is $x; };
```

**Expected:** the trigger returns the control's answers: the 2 rows where `$x` and `$y` are the same item.

**Actual (both builds, verbatim):**

```
[QPL1] Planning failed as no valid pattern ordering was found by the query planner (this is a bug!)
[MCP1] Error during planning of match stage.
[ECP5] Error compiling match stage into executable.
[QEX10] Error compiling query.
[TSV11] Query failed.
[HSR16] Transaction error.
```

## What triggers it and what does not

The trigger is narrower than "`is` inside a disjunction". It fails when one branch binds both sides of an `is`
through `is` alone, and every other branch also binds both of those variables (an `is` counts as binding), so the
disjunction asks the outer pattern for neither of them. Both builds give the same results:

| Query (after `match $x isa item; $y isa item;`) | Result |
| --- | --- |
| `{ $x is $y; } or { $y is $x; };` | QPL1 |
| `{ $x is $y; } or { $x is $y; $x isa item; };` | QPL1 |
| `{ $x is $y; $y isa item; } or { $x is $y; };` | QPL1 |
| `{ $x is $y; } or { $x is $y; } or { $y is $x; };` | QPL1 |
| `{ $x is $y; } or { $x isa item; };` ($y absent from branch 2) | works |
| `{ $x is $y; } or { $x is $z; };` (with `$z isa item;`) | works |
| `{ $x is $y; } or { not { $x is $y; }; };` | works |
| `try { $x is $y; };` | works |
| `{ $y isa item; $x is $y; } or { $y isa item; $y is $x; };` | works, 2 rows |

The tag-overlap shape from docs/STAGE3_TAGS.md (bind a concept through `is` in one branch, by a real constraint
in another) fails the same way, e.g. `match $a isa item; $b isa item; { $b is $a; } or { $b isa item; $b is $a; };`.

## Why (alpha source, `/home/user/research/aml-typedb-memory/vector-branch/typedb`)

1. The IR marks **both** sides of `is` as `AlwaysBinding`: `ir/pattern/constraint.rs:812`
   (`Constraint::Is(is) => _all_binding(is.ids())`; line 776 in 3.14.1).
2. A disjunction ORs its branches' modes (`ir/pattern/disjunction.rs:111-125`). `AlwaysBinding | AlwaysBinding`
   stays `AlwaysBinding` (`ir/pattern/mod.rs:454`). So when every branch "binds" `$x` and `$y`, the disjunction
   needs no inputs. When one branch leaves `$y` out, the result is `LocallyBindingInChild` (`mod.rs:456`), which
   the parent turns into a required input (`mod.rs:502`). That is why the contrast queries work.
3. The planner then treats the disjunction as valid at the very first step, before `$x` or `$y` is bound
   (`compiler/executable/match_/planner/vertex/mod.rs:664-666`, which checks only the required inputs).
4. To cost that candidate it plans each branch with the variables bound so far, here none
   (`vertex/mod.rs:689-704`). Inside the branch, `IsVertex::is_valid` needs one side already bound
   (`vertex/mod.rs:397-399`), so the branch's beam search ends empty and returns `ExpectedPlannableConjunction`,
   which is QPL1 (`planner/plan.rs:82`, `plan.rs:706-707`).
5. `beam_search_plan` propagates that error with `let extension = extension?;` (`plan.rs:680`; 668 in 3.14.1). One
   candidate that cannot be costed yet aborts the whole planning, although a valid order exists: bind `$x` and
   `$y` first, then run the disjunction as a check.

The RELEASE 3.14.1 source on GitHub has the same lines (checked: the `is` binding mode, `IsVertex::is_valid`,
`DisjunctionVertex::is_valid`, the branch costing and the `extension?` propagation).

## Verdict: bug (known upstream as typedb/typedb#7583, open)

- The query is valid TypeQL. It passes parsing and IR validation and fails only in the planner, whose own message
  says "(this is a bug!)".
- A valid plan exists, and equivalent forms run: the control without `or`, and the workaround below.
- Upstream issue #7583 ("Is constraint considering ids as both binding and non-binding rules out valid patterns",
  opened 2025-09-23 against 3.5.0, still open) reports the same root cause with a three-branch
  `{ $place is $country; } or { ...; $parent is $country; } or { ... }` query. This repro is a smaller instance
  that still fails on 3.14.1.

## Workaround

In every branch that binds a variable only through `is`, restate a cheap binding constraint for one side of the
`is`, usually the type constraint the variable already has outside:

```typeql
match $x isa item; $y isa item;
  { $y isa item; $x is $y; } or { $y isa item; $y is $x; };     # 2 rows, same as the control
```

Other options: (a) keep one branch from mentioning the variable, so the disjunction has to wait for it (as in
`{ $x is $y; } or { $x isa item; }`); (b) use no `is` alias at all, and reuse the same variable in the branch,
which is what `tam/tags/db.py` does (`$k` in both roles of the same-tag branch).

## Suggested fix

- **Planner (smallest change):** in `beam_search_plan`, treat a nested pattern that cannot be planned with the
  current inputs as "not valid yet": skip that extension instead of returning the error (`plan.rs:680`).
  Alternatively, make `DisjunctionVertex::is_valid` (`vertex/mod.rs:664`) also require that each branch can be
  planned with the bound variables.
- **IR (root cause, #7583):** model `is` as "binds one side when the other side is bound", not "always binds
  both". The upstream note warns that `let $x = f(); $y is $x; let $z = g($y);` needs `is` to bind one side, so
  simply removing the binding ids is not enough.

## Side observation (separate issue, not I3)

Row multiplicity of a disjunction depends on the plan. On both builds,
`match $x isa item; $y isa item; { $x is $y; } or { $x isa item; };` returns 4 rows, and the same query with the
branches swapped returns 6. The likely cause, not verified in the plan, is whether the planner runs the
disjunction as a check after both variables are bound (each row once) or as the step that binds `$x` (one row per
matching branch). Code that counts or sums over disjunctions should not depend on duplicates (see
docs/TYPEDB_FINDINGS.md §5).

## Run it

```
bash repro/I3/run.sh alpha      # or: release
```

The script starts the build through `server.ctl` in development mode (ALPHA on HTTP 40030, RELEASE on 40035) and
creates a database `i3`. It runs the control, the trigger, the smallest trigger, the contrast and the workaround,
then prints `REPRODUCED` or `NOT REPRODUCED` with the evidence. Finally it deletes the database and stops the
server. Runtime state goes to `var/repro/I3/<build>`.
