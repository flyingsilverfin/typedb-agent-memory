# I7: analyze accepts a `given` value compared with an attribute of an incomparable value type

A query that declares `given $v: integer;` and compares `$v` with a `string` attribute passes
`POST /v1/transactions/{id}/analyze` with no error, and its answer even reports both value types. Executing it
then either silently returns no answers (when the row carries the declared integer type) or fails while decoding
the given row with `[GVN7]` (when the row carries the attribute's string type).

## Builds tested

| Build | `GET /v1/version` | Reproduces? |
|---|---|---|
| ALPHA: vector-search snapshot `ecb0ed89b9f8` (typedb/typedb#8014), `--development-mode.enabled=true --experimental-vector-search-enabled=true` | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **yes** |
| RELEASE: 3.14.1 linux-arm64, `--development-mode.enabled=true` | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **yes** |

Both builds give identical output for every step below.

## Minimal steps

```
bash repro/I7/run.sh alpha      # or: release
```

```typeql
# schema (schema transaction)
define attribute name, value string; entity person, owns name;
# data (write transaction)
insert $p isa person, has name "1";
# query
given $v: integer; match $p isa person, has name == $v; select $p;
```

1. Open a read transaction and `POST /v1/transactions/{id}/analyze` with `{"query": "<query>"}`.
2. `POST /v1/query` (read) with the query and `"givenRows": [{"v": {"kind": "value", "valueType": "integer", "value": 1}}]`.
3. The same with `"givenRows": [{"v": {"kind": "value", "valueType": "string", "value": "1"}}]`.
4. The same with a bare JSON value, as `tam/service/queries.py` sends rows: `"givenRows": [{"v": "1"}]`.
5. Control: `given $v: string; ...` (otherwise identical) with the string row of step 3.

## Expected vs actual

Expected: step 1 fails with a type error, because the analyzer knows both types and they are incomparable
(the comparable categories are integer/double/decimal with each other, and every other value type only with itself).

Actual (both builds):

| Step | Result |
|---|---|
| 1. analyze | **200 OK, no error.** The answer annotates `$v` as `"valueTypes": ["integer"]` and the attribute variable as `{"kind": "attributeType", "label": "name", "valueType": "string"}` |
| 2. run, integer row | **0 answers, no error, no warning** (silently matches nothing) |
| 3. run, string row | `[GVN7] The provided value '"1"' has type 'string' and could not be decoded as the value type 'integer'.`<br>`[QEX24] An error occurred while decoding the given rows.`<br>`[TSV11] Query failed.`<br>`[HSR16] Transaction error.` |
| 4. run, bare `"1"` | 0 answers (the HTTP layer parses the string `"1"` as integer 1). A bare non-numeric string such as the service's user key fails with `[TQL0] ... [GVN3] An error occurred while parsing the provided value '...'` instead |
| 5. control | 1 answer |

Contrasts, same schema and same analyze endpoint: `given $v: integer; match $p isa person, has name $n; let $x = $n + $v; select $p;`
fails analyze with `[CEX6] Expression operation '+' cannot be used with left type 'string' and right type 'integer'.`
With a second attribute `attribute age, value integer;`, comparing two attribute variables
`match $n isa name; $a isa age; $n == $a; select $n;` fails analyze with
`[INF6] Type-inference derived an empty-set for some variable`. Only a comparison between an attribute and a
*value* (a `given` variable, a `let` variable or a literal) goes unchecked: `has name == 1` and
`let $v = 1; ... has name == $v` also pass analyze and return 0 answers. A related write-side case:
`given $v: integer; insert $p isa person, has name == $v;` passes analyze and fails only at execution with
`[DVL15] Attribute type 'name' expects values of type 'string' but received value '1' of type 'integer'.`

## Why (alpha source, `/home/user/research/aml-typedb-memory/vector-branch/typedb`; 3.14.1 line numbers in brackets)

- Analyze is not weaker than execution. `QueryManager::analyse` (`query/query_manager.rs:384`) runs the same
  `annotate_preamble_and_pipeline` (`:428`) as the execution path (`annotate_and_compile_query`, `:494`, call at
  `:524`). Execution's compile step accepts the query too; it fails later, either decoding the rows
  (`validate_and_decode_given`, `query/query_manager.rs:590`; GVN7 is `query/given_rows.rs:119`) or not at all.
- Type inference checks comparisons only between two thing variables. Comparisons are not used to propagate types
  (`compiler/annotation/inference/type_seeder.rs:398` [396]) and the pruning edge is seeded only "if
  `vertices.contains_key(cmp.right()) && vertices.contains_key(cmp.left())`" (`:534-535` [531-532]). A value
  variable or literal is not a vertex of the type graph, so `comparable_categories`
  (`ir/pattern/constraint.rs:2657`, `encoding/value/value_type.rs:288`) is never consulted for it. Two attributes
  go through `impl BinaryConstraint for Comparison` (`type_seeder.rs:1360-1445`), which prunes incomparable
  attribute types and so produces INF6.
- At run time an incomparable pair is simply false: `executor/instruction/checker.rs:498-503` [495-500] returns
  `Ok(false)` when neither value is trivially castable to the other's category.
- The write type check skips comparisons altogether (`compiler/annotation/write_type_check.rs:113`), hence DVL15.

## Verdict: bug (a missing compile-time check), not specific to analyze or to `given`

- The same mismatch *is* a compile-time error everywhere else the compiler can see both types: attribute vs
  attribute comparisons (INF6), arithmetic (CEX6), and `sort` over incomparable value types
  (`validate_sort_variables_comparable`, `compiler/annotation/pipeline.rs:444`).
- All the information is present at annotation time: the declared `given` types are the pipeline's input
  annotations (`pipeline.rs:137-145`) and analyze already prints both types side by side.
- The outcome is a silently empty answer, the most expensive failure mode for an application.
- What is by design: returning false at run time for incomparable values (`checker.rs:503`) is needed when a
  variable may hold several attribute types (for example `$a isa $t; $a == 1`). The check should therefore error
  only when *no* pair of possible types is comparable, which is exactly the rule INF6 already applies to two
  attributes.

Severity: low to medium. Nothing crashes, but typed parameters give a false sense of safety.

## Workaround

1. Keep the dry run in `check_library`, **with asserted answer counts**: a template whose `given` type is wrong
   for its use either fails decoding (GVN3/GVN7) or returns too few rows. A dry run that only checks for errors
   misses it whenever the sample value happens to decode (step 4). (In `tests/test_service.py`, the wrong
   `find_space` template is caught by the GVN3 decode error on the random user key; the `expect=1` assertion of
   the second `find_space` call would catch it too.)
2. Without executing anything: walk the analyze answer and flag every `comparison` constraint whose two sides
   have no comparable value types. Use the variable annotations: `tag: "value"` gives `valueTypes`; `tag:
   "instance"` gives each attribute type's `valueType`; a literal side carries `valueType`. `run.sh` step 6
   implements this in about 25 lines (`incomparable_comparisons`). Against the service's 27 templates on the
   memory schema it flagged none, and it flagged the integer `find_space` variant from `tests/test_service.py`.
   It does not cover insert-side value mismatches (DVL15); those still need the dry run.

## Suggested fix

After expression and `given` annotation, add a validation pass mirroring `validate_sort_variables_comparable`: for
each `Comparison` with at least one value side (given variable, `let` variable, literal), collect the possible value
types of both sides (attribute types' value types or the value variable's type) and raise an error naming the
comparison and both types when no pair is in `Comparator::comparable_categories`. The write type check
(`write_type_check.rs:113`) could apply the same rule to `insert ... has <attr> == <value>`.
