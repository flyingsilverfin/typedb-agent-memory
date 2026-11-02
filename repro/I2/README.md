# I2: a `reduce` stage drops `given` variables ([REP44] in a later stage)

A `given` variable is not in scope after a `reduce` stage unless it is listed in `groupby`, so a later stage that
uses it fails with `[REP44] The variable 'q' must be bound to a value before it's used.` This happens with any
given type (integer, string, datetime, vector) on both the vector alpha and release 3.14.1, and it follows from
TypeDB's documented scoping (given variables are columns of input rows, and `reduce` keeps only grouped and reduced
variables), so it is by design; the real problems are an unhelpful error message and a silent-rebinding hazard.

## Builds tested

| Build | `GET /v1/version` | Reproduces? |
|---|---|---|
| ALPHA: pinned vector branch `ecb0ed89b9f8` (typedb/typedb#8014) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **Yes** |
| RELEASE: TypeDB CE 3.14.1, linux-arm64 | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **Yes** |

Both builds return the same version string. Both ran in development mode (`--development-mode.enabled=true`).

## Minimal steps

- **Schema:** none. **Data:** none. An empty database is enough because the error is raised at compile time.
- **Query** (read transaction, `POST /v1/query`):

  ```typeql
  given $q: integer;
  match let $v = 1;
  reduce $c = count;
  match let $r = $q;
  ```

  with `"givenRows": [{"q": 10}]`. The `string` (`"abc"`) and `datetime` (`"2026-01-02T03:04:05"`) versions behave
  the same way. The original case used `given $q: vector(1024, "float32")` on the alpha.
- **Run it:** `bash repro/I2/run.sh alpha` or `bash repro/I2/run.sh release`. The script starts that build, runs the
  three typed cases and two controls, prints `REPRODUCED` or `NOT REPRODUCED`, and stops the server.

## Expected vs actual

**Expected** (if given values were query-wide parameters): one row, `r = 10`.

**Actual:** HTTP 400, code `REP44`. The message is the same on both builds:

```
[REP44] The variable 'q' must be bound to a value before it's used.
[QEX7] Error in provided query.
Near 1:72
-----
--> given $q: integer; match let $v = 1; reduce $c = count; match let $r = $q;
                                                                           ^
-----
[TSV11] Query failed.
[HSR16] Transaction error.
```

Controls (both builds): without the `reduce` stage, the query returns `{q: 10, r: 10, v: 1}`. With
`reduce $c = count groupby $q;`, it returns `{c: 1, q: 10, r: 10}`.

## Related behaviour (both builds unless noted)

| Query shape | Result |
|---|---|
| `select $v;` then a stage that uses `$q` | `[REP44]`. `select` drops given variables in the same way. |
| `reduce ...; select $m, $q;` | `[REP18] The variable 'q' was not available in the stage.` |
| A vector given used after `reduce` (alpha only; release cannot parse `vector(...)`) | `[REP44]` (or `[REP18]` in `select`). `groupby $q` on the vector works. |
| Function parameter `$k` used after a `reduce` inside a `with fun` body | `[REP44]` (wrapped in `FRP4`). Function arguments are scoped the same way. |
| Two given rows (`q=10`, `q=20`), 2 matches each, `reduce $c = count;` | `c = 4`: one count across both input rows |
| Same, `reduce $c = count groupby $q;` | `{q:10, c:2}`, `{q:20, c:2}` |
| **After `reduce`, `match $y isa e, has n $q;` with given `q = 1`** | **No error; returns rows with `q = 1` and `q = 2`.** `$q` is silently a new, unbound variable. |

## Verdict: by design (documented scoping), with a diagnostics gap

This is not a bug in the scoping rule.

1. **The docs say reduce drops other variables.** typedb-docs `typeql-reference/.../pipelines/reduce.adoc`
   says: "Its output rows contain only the reduced variables and the grouping variables, and later stages ... can use
   them. All other variables are dropped." No exception is listed for given variables.
2. **Given variables are row columns, not constants.** `pipelines/given.adoc` says the pipeline "expects input
   'rows'". In the source, the given rows become the pipeline's initial batch, replacing the single empty row
   (`query/query_manager.rs:590-618`). With several given rows, a `reduce` without `groupby $q` combines rows that
   have different `$q` values (`c = 4` above), so no single `$q` exists afterwards. Keeping `$q` would be ill-defined
   unless it is grouped.
3. **The code treats given variables like any other input variable.** `translate_given_stage`
   (`ir/translation/pipeline.rs:306-319`) registers each given variable through `register_input_variable`
   (`ir/translation/mod.rs:64-73`). That is the same path function parameters take (`new_function_pipeline`,
   `ir/translation/mod.rs:52-62`). The variable enters `last_stage_visible_variables`. The reduce translation then
   keeps only grouped and reduced variables (`ir/translation/reduce.rs:72-74`), and `select` keeps only the selected
   ones (`ir/translation/modifiers.rs:27`).
4. **Why the error says "unbound".** A later stage that names `$q` gets a new variable. In an expression or
   comparison, that variable must already be bound, so block validation raises `UnboundRequiredVariable` = REP44
   (`ir/pipeline/block.rs:207-224`, `ir/lib.rs:264-270`). In a `has`/`isa` position, the new variable is simply bound
   by the match (the silent-rebinding row above).
5. **The release has the same code.** The lines `reduce.rs:74`, `modifiers.rs:27` and `mod.rs:64/71` are identical
   at tag `3.14.1`. The alpha changes nothing here.

**What is weak:**

- The message names neither the stage that dropped `$q` nor the fix.
- Reusing a given-declared name after it has been dropped silently rebinds it, which can give wrong results with no
  error.
- `given.adoc` does not mention that `reduce`/`select` drop given variables.

## Workaround / suggested fix

- **Workaround (simplest):** add the given variable to `groupby`, for example
  `reduce $now = max($t) groupby $sp, $q;`. This keeps `$q`, and it is the correct semantics when given rows are
  batched (one aggregate per input row). It works for vector givens on the alpha.
  - **Caveat:** with `groupby`, empty input gives no row instead of a single `count = 0` row. Tested:
    `reduce $c = count` returns `[{c: 0}]`, while `... groupby $q` returns `[]`.
- **Workaround (the one in use):** move the aggregate into a query-local `with fun ... return max($t);` and call it
  with `let $now = f(...)`. The outer pipeline never has a `reduce`, so `$q` stays in scope.
- **Suggested fix (TypeDB):**
  - Keep the scoping rule.
  - When a later stage refers to a name that an earlier `reduce`/`select` dropped, raise a specific error, for
    example "`$q` was dropped by the reduce stage at 1:NN; add it to `groupby` to keep it".
  - Reject or warn when a given-declared name is rebound after it has been dropped.
  - Add a sentence to `given.adoc` saying that given variables follow normal stage scoping.
