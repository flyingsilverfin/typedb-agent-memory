# I5: function-call value bindings in disjunction branches are rejected with `[CEX7]`

If two branches of a disjunction each bind the same value variable with a function call (`let $w in f();` or
`let $w = f();`), the query fails with `[CEX7] Variable 'w' cannot be assigned to multiple times in the same
branch.`, although the same disjunction with expression bindings (`let $w = 1;`) is accepted. The check that
records function-call value types ignores branch scoping. This is a bug, and it shows identically on the alpha
build and on the 3.14.1 release.

## Builds tested

| Build | How it was started | `GET /v1/version` |
|---|---|---|
| ALPHA, pinned vector branch `ecb0ed89` | `server.ctl start`, development mode | `{"distribution":"TypeDB CE","version":"3.14.1"}` |
| RELEASE, TypeDB CE 3.14.1 linux-arm64 | `server.ctl start` with `TAM_TYPEDB_DIST=server/dist/release-3.14.1/linux-arm64`, development mode | `{"distribution":"TypeDB CE","version":"3.14.1"}` |

Run it with `bash repro/I5/run.sh alpha` or `bash repro/I5/run.sh release`. Each run takes a few seconds, uses a
fresh database `i5`, and stops the server at the end.

## Minimal steps

Schema (one function, no types):

```typeql
define fun f() -> { integer }: match let $x = 1; return { $x };
```

Data: none.

Query (read transaction):

```typeql
match { let $w in f(); } or { let $w in f(); };
```

## Expected vs actual

**Expected:** one answer, `$w = 1`. This is what the same disjunction with expression bindings returns
(`match { let $w = 1; } or { let $w = 1; };` gives `[{w: 1}]` on both builds).

**Actual (both builds, verbatim):**

```
[CEX7] Variable 'w' cannot be assigned to multiple times in the same branch.
[QUA3] Error inferring correct expression types.
[QEX8] Error analysing query.
Near 1:41
-----
--> match { let $w in f(); } or { let $w in f(); };
                                            ^
-----
[TSV11] Query failed.
[HSR16] Transaction error.
```

| | ALPHA | RELEASE 3.14.1 |
|---|---|---|
| Reproduces? | **Yes** | **Yes** (output identical to ALPHA, line for line) |

### What triggers it (tried on both builds, same results)

| Shape | Result |
|---|---|
| `{ let $w in f(); } or { let $w in f(); }`, a stream returning a value | CEX7 |
| `{ let $w = one(); } or { let $w = one(); }`, a scalar function | CEX7 |
| The shape found in the project: `{ let $b, $w in out($a); } or { let $b, $w in inn($a); }` with `out`, `inn` `-> { node, integer }` | CEX7 on `w` |
| The same, but the functions return the attribute: `-> { node, score }` | OK, 2 rows |
| Only concepts returned: `{ let $b in outn($a); } or { let $b in innn($a); }` | OK |
| Expressions: `{ let $w = 1; } or { let $w = 2; }` | OK, 2 rows |
| A function in one branch, an expression in the other: `{ let $w = one(); } or { let $w = 1; }` | `[CEX18] The variable 'w' cannot be assigned to, as it was already assigned in a previous stage.` This is also wrong: there is only one stage. |
| The repro disjunction as the body of a function | CEX7 at schema commit (`FIN0`, `FUN2`, `SCT5`, ...) |
| `let $w = one(); not { let $w = one(); }` | CEX7, which is correct. It mirrors the spec scenario "A value variable must have exactly one assignment constraint recursively". |

So the trigger is a **value-typed** function return bound to the same variable in two or more sibling disjunction
branches. Neither the stream form nor the tuple matters.

## Verdict: bug

1. **The message is false.** It says "in the same branch", but the two assignments are in different branches.
2. **It contradicts the language's own rule for `let`.** The behaviour spec (typedb-behaviour
   `query/language/expression.feature`) allows one assignment per branch. Scenario "A value variable must have
   exactly one assignment constraint in the same branch of a pipeline" lists
   `{ let $v = $a * 2; } or { let $v = $h * 2; };` as a passing query. A function-call `let` is the same kind of
   assignment. The function tests (`query/functions/usage.feature`, the CEX7 cases around lines 146 to 164) only
   reject duplicates within one branch, and none of them uses a disjunction. Concept-typed function returns in
   branches are already accepted, so the restriction only applies to value types.
3. **Where it comes from (identical logic in both builds).** In `compiler/annotation/pipeline.rs`,
   `collect_value_types_of_function_call_assignments` walks the whole match block:
   - ALPHA: lines 730 to 781; called at line 237; the duplicate check that raises CEX7 is at line 750.
   - 3.14.1: lines 718 to 767; the duplicate check is at line 738.

   It recurses into every disjunction branch (line 770 on ALPHA, 756 on 3.14.1) and puts each value-typed return
   into one map for the whole stage, `running_annotations.values`. When a sibling branch inserts the same variable
   a second time, that counts as a duplicate. Expression bindings go through `index_expressions_disjunction`
   instead (`compiler/annotation/expression/block_compiler.rs:134-163`, the same in both builds). That function
   indexes each branch on its own and then merges the branches, which is why `let $w = 1;` in each branch is
   accepted. Because the map is filled before `compile_expressions` runs, a function-call value variable from this
   same stage also looks like "a previous stage" to the check at `block_compiler.rs:79-83`. That produces the
   wrong CEX18 in the mixed case.

**Suggested fix:** collect function-call value types per branch, the way `index_expressions_disjunction` does.
Reject duplicates only within one branch, or against the enclosing conjunction. Merge sibling branches and require
one value type across them (otherwise raise CEX19, as expressions do). Also keep this stage's function-call
variables out of the previous-stage check in `compile_expressions`.

## Workarounds (all verified on both builds by `run.sh`)

- **W1, inline:** give each branch its own name and copy it into `$w` with an expression:
  `match { let $v in f(); let $w = $v; } or { let $u in f(); let $w = $u; }; select $w;` returns `[{w: 1}]`.
- **W2, one function** (what the project uses, e.g. `hst_edges`): put the disjunction inside a function whose
  branches are plain patterns, each ending in its own `let $w = ...;`, then call the function once:
  `fun f_or() -> { integer }: match { let $w = 1; } or { let $w = 1; }; return { $w };`. The branches inside that
  function must not themselves bind `$w` by function calls, or the commit fails with the same CEX7.
- **W3:** if the value comes from an attribute, return the attribute (`-> { node, score }`) instead of a value.
  Concept-typed returns are not checked.

Related but distinct: typedb/typedb#8038 (open). There, a recursive tuple-returning function called in two
disjunction branches, already using different variable names per branch as in W1, panics the server at
`immediate_executor.rs:508`. Be careful with W1 when the function is recursive. A search of typedb/typedb issues
for "assigned to multiple times" and "CEX7" found no existing report of I5.
