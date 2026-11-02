# I10: a function called once per row reruns for every row, even when the argument is the same; shared attribute vs relation joins

(a) **Reproduced on both builds.** A function used in a match is run again for every input row, even when the
argument is identical on every row. Calling a 100-row `return sum` function on 8,000 rows that all carry the same
hub takes about 1.5 s; calling it once before the fan-out takes about 20 ms. (b) **Not reproduced as stated.** For
the same two-hop traversal (item -> tag -> items), going through a shared attribute instance is not consistently
slower than going through a relation. Which of the two wins changes from one fresh load to the next. The one-hop
stored edge is the only path that is faster every time, so the project's 124 -> 79 ms gain came from storing the
edge, not from using a relation instead of an attribute.

## Builds tested

| Build | Server | `GET /v1/version` | (a) reproduces | (b) reproduces |
| --- | --- | --- | --- | --- |
| ALPHA | vector-search branch at `ecb0ed89` (`server/dist/ecb0ed89b9f8`, server bin sha256 `aa6326af…`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **yes** | no |
| RELEASE | 3.14.1 (`server/dist/release-3.14.1/linux-arm64`, server bin sha256 `05607a48…`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | **yes** | no |

Both builds ran in development mode (`--development-mode.enabled=true`, passed by `server.ctl`) on linux-arm64.
`bash repro/I10/run.sh alpha|release` loads two synthetic databases in about 10 s and times every variant. The
variants run interleaved (round robin), and each figure is the median of 9 runs measured at the HTTP client. The
script prints the tables below and stops the server; the whole run takes about 1 m 45 s. The full
15-repetition runs gave the same part (a) figures to within 10%; part (b) moved with each load, as
shown below. The pieces:

- `bench.py`: the schemas, the loaders and the query variants.
- `run.sh`: starts the server, runs the benchmark and stops the server.

## (a) A function rerun for every row with the same argument

```typeql
define
attribute id, value integer;
attribute w, value double;
entity hub, owns id @key, owns w @card(0..), plays link:hub;
entity item, owns w @card(0..), plays link:item;
relation link, relates item, relates hub;
fun mass($h: hub) -> double:
  match $h has w $w;
  return sum($w);                      # 100 weights per hub: mass = 5050
```

**Data:** hubs 1, 2 and 3 have 500, 2,000 and 8,000 items linked to them. Each item owns `w` 1.0 to 5.0; those
weights matter only for the `item_*` rows of the table. Every query returns the same correct total, `N * 5050`
(the `item_*` rows return `N * 15`).

```typeql
# one call: the planner binds $h first                                    (fn_hoisted)
match $h isa hub, has id 3; link(item: $i, hub: $h); let $m = mass($h); reduce $t = sum($m);
# one call per row, same stage: the planner enters from the items        (fn_late)
match $i isa item, has w 1.0; link(item: $i, hub: $h); $h has id 3; let $m = mass($h); reduce $t = sum($m);
# one call per row: the call sits in the next stage                       (fn_next_stage)
match $h isa hub, has id 3; link(item: $i, hub: $h); match let $m = mass($h); reduce $t = sum($m);
# the body inlined into the join (N * 100 rows)                           (inlined)
match $h isa hub, has id 3; link(item: $i, hub: $h); $h has w $w; reduce $t = sum($w);
# one call, in an earlier stage                                           (fn_prior_stage)
match $h isa hub, has id 3; let $m = mass($h); match link(item: $i, hub: $h); reduce $t = sum($m);
```

**Expected:** all of these cost about the same as the join alone, because the argument has a single distinct value.
**Actual:** the cost grows with the number of rows, at about 0.18 ms for each repeated call:

| median ms (columns = rows) | ALPHA 500 | 2,000 | 8,000 | RELEASE 500 | 2,000 | 8,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| join_only (no function) | 2.0 | 7.0 | 26.3 | 2.3 | 6.6 | 27.0 |
| fn_hoisted (1 call) | 1.8 | 5.2 | 19.1 | 2.2 | 5.1 | 19.9 |
| **fn_late (N calls, same stage)** | **89.7** | **362.2** | **1453.9** | **98.4** | **367.3** | **1529.1** |
| **fn_next_stage (N calls)** | **90.4** | **364.4** | **1441.4** | **95.8** | **365.5** | **1515.4** |
| inlined (N x 100 rows) | 139.5 | 601.6 | 2526.6 | 161.4 | 653.9 | 2906.5 |
| fn_prior_stage (1 call) | 2.4 | 6.1 | 19.3 | 2.3 | 5.8 | 21.4 |
| item_fn_per_row: `let $m = imass($i)`, distinct args | 27.0 | 109.4 | 435.1 | 31.2 | 110.5 | 447.9 |
| item_groupby: `$i has w $w; reduce $m = sum($w) groupby $i` | 9.4 | 37.7 | 156.5 | 10.9 | 37.4 | 160.4 |

- **Repeated argument.** The per-row variants are about 75 times slower than one call at 8,000 rows, and their
  cost grows almost exactly with the row count (x15.9 for 16 times the rows).
- **Inlining makes it worse.** It multiplies the rows by 100 before the reduce.
- **Distinct arguments.** When every argument really is different, a per-row call still costs about 2.8 times a
  grouped `reduce ... groupby`. That is the per-call overhead of setting up a nested executor. It explains the
  project's `tag_mass($b)` figure: 94 ms per call against 33 ms for a grouped-sum stage, in docs/STAGE3_TAGS.md.
  Caching would not help this case.

**Why (alpha source, `/home/user/research/aml-typedb-memory/vector-branch/typedb`):**

- **The call path.** A call to a non-recursive function is compiled into an `InlinedCallExecutor`. That executor
  wraps one `PatternExecutor` holding the function's whole body (`executor/read/step_executor.rs:213-236`).
- **Per row.** The caller splits each batch into single rows (`MapBatchToRowsForNested`,
  `executor/read/pattern_executor.rs:128-134`). For each row it builds the argument row and calls
  `inner.prepare(...)` (`:312-319`). `prepare` resets every step of the body (`:65-80`), and the `return sum`
  collecting stage then drains the whole body again (`:212-229`).
- **No cache.** Nothing on this path is keyed by argument values. `ExecutableFunctionRegistry` says only "Keep this
  abstraction in case we introduce function plan caching" (`compiler/executable/function/mod.rs:32`), and that
  refers to plans, not results. Real inlining is listed only as an idea (`compiler/transformation/transform.rs:41`).
- **The engine already memoises recursive functions.** Only cycle-breaking recursive functions are tabled
  (`compiler/executable/function/recursion_analyser.rs:52-57`). Their answers are stored in
  `TabledFunctions.state: HashMap<CallKey, …>`, where `CallKey { function_id, arguments }`
  (`executor/read/tabled_functions.rs:32-35, 213-217`). One `TabledFunctions` lives for each `MatchExecutor`
  (`executor/match_executor.rs:31, 52`), so it is shared by all the input rows of a stage. A later call with the
  same key reads the stored answers (`executor/read/tabled_call_executor.rs:137-150`).
- **The planner cannot see repeated arguments.** It gives each call a fixed cost: the chained cost of the
  function's match stages (`compiler/executable/function/executable.rs:104-111`;
  `compiler/executable/match_/planner/plan.rs:532`, "TODO: Use the real cost when we have function planning").
  `FunctionCallVertex::cost_and_metadata` ignores the ordering (`compiler/executable/match_/planner/vertex/mod.rs:367-375`).
  So nothing makes the planner prefer an order that binds the argument before the fan-out, and `fn_late` is planned
  starting from the items.

## (b) The same traversal through a shared attribute vs through a relation

```typeql
define
attribute id, value integer;
attribute tag, value string;
entity item, owns id @key, owns tag, plays tagging:item, plays edge:origin, plays edge:target;
entity tagnode, owns tag @key, plays tagging:tag;
relation tagging, relates item, relates tag;
relation edge, relates origin, relates target;
```

**Data:** M items (M = 1,000, 4,000 or 16,000) all own the same tag attribute instance `"g<M>"`. Each item is also
linked to one `tagnode` by a `tagging` relation, and the probe item has a stored `edge` to all M items. Every query
returns M.

```typeql
match $a isa item, has id 0; $a has tag $t; $b isa item, has tag $t; reduce $n = count;                   # via_attribute
match $a isa item, has id 0; tagging(item: $a, tag: $g); tagging(item: $b, tag: $g); reduce $n = count;  # via_relation
match $a isa item, has id 0; edge(origin: $a, target: $b); reduce $n = count;                            # stored_edge
```

| median ms (columns = sharers) | ALPHA 1,000 | 4,000 | 16,000 | RELEASE 1,000 | 4,000 | 16,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| via_attribute | 2.9 | 10.5 | 38.7 | 3.4 | 12.9 | 49.2 |
| via_relation | 3.1 | 12.4 | 45.3 | 3.0 | 11.2 | 44.0 |
| stored_edge (one hop) | 2.5 | 9.5 | 35.3 | 2.5 | 8.9 | 32.9 |

**Expected (the claim):** going through the attribute is about 1.6 to 1.9 times slower, as in the project's
124 vs 79 ms and 191 vs 99 ms. **Actual:** the attribute and relation paths are within about 15% of each other,
and which one wins changed from load to load:

| Run | Attribute (ms, 16,000 sharers) | Relation (ms) |
| --- | ---: | ---: |
| Alpha, 3 fresh loads | 38.7 / 41.5 / 38.7 | 59.9 / 45.7 / 45.3 |
| Release, 4 fresh loads | 37.2 / 49.7 / 49.2 / 41.1 | 55.3 / 54.7 / 44.0 / 58.2 |
| Release, re-measured 3 x 31 runs on a settled database | 46–48 | 40–42 |

The first load on each build (alpha 38.7 / 59.9, release 41.1 / 58.2) used an earlier loader and timed the
variants one after another instead of interleaved. Within any one database the figures repeat to within a few
percent. The stored one-hop edge is the cheapest path in
every run: 32 to 37 ms.

**The project's shape** (part C in `bench.py`). 16,000 items in 16 spaces share one tag, and the query counts the
1,000 that are in the probe's own space:

- **With a `holding(space: $s, item: $b)` filter:** the attribute path takes 4.2–4.7 ms and the relation path
  4.8–5.6 ms. The planner enters through the space, so the fan-out across spaces never happens.
- **With a per-space tag value or per-space stored edges:** 2.4–3.6 ms.

**Why both paths cost the same (source):**

- **Attribute path.** A HasReverse key is `[has_reverse][attribute][owner]`, with the owner type right after the
  attribute (`encoding/graph/thing/edge.rs:208-221`). Listing the `item` owners of one attribute instance is
  therefore a single prefix scan (`concept/thing/thing_manager.rs:1402-1437`). Strings are never decoded on this
  path.
- **Relation path.** `tagging` qualifies for the role-player index: the relates cardinalities sum to 2, and the
  limit is `RELATION_INDEX_THRESHOLD = 5` (`concept/type_/type_manager/type_reader.rs:437-450`,
  `resource/constants.rs:145`). So each `tagging(...)` constraint is rewritten into a single `IndexedRelation`
  scan from player to player (`compiler/transformation/relation_index.rs:57-66`).
- **Result.** Both paths are two range scans with keys of similar size.
- **Why the project still got faster.** Its stored `tag_link` replaced more than the attribute hop: each row also
  lost a `tag_use` weight lookup with a threshold, a `not { $b is $a; }` check and an `ownership` join (compare
  `tag_edges` and `t_links` in `tam/graph/graph.tql`). One hop that carries its own weight is cheaper by design.

## Verdict

- **(a) is a limitation, a missing optimisation, and worth filing as a performance enhancement.**
  - Results are correct; only the cost is wrong.
  - Within one read snapshot a function's answers depend only on its arguments, and the engine already memoises
    by `CallKey` for tabled (recursive) functions.
  - Memoising untabled calls per (function, argument values) within a stage would turn `fn_late` and
    `fn_next_stage` from about 1.5 s into about 20 ms.
  - No matching upstream issue turned up (a `gh issue list -R typedb/typedb` search on 2026-11-02).
  - Points to raise when filing:
    - A cache for stream-returning functions needs a memory bound, which single-value returns do not.
    - `CallKey` hashes the row's multiplicity and provenance along with the values (`executor/row.rs:124-129`,
      `tabled_call_executor.rs:83-88`), so a simple reuse of the tabled path would miss hits.
    - A cheaper planner-side alternative is to cost a call by the number of distinct values its arguments can
      take, so the call is placed before the fan-out.
- **(b) is by design, not a bug, and not worth filing.**
  - For the same two-hop traversal, a shared attribute instance is not slower than a relation; storage state
    moves the numbers more than the choice of encoding does.
  - Storing the derived edge is faster because it removes a hop and the joins that run on every row.

## Workaround and guidance

1. **Bind a repeated argument before the fan-out.** Call the function in an earlier stage:
   `match ...; let $m = f($h); match <fan-out using $h>; ...`. Or anchor the argument in the same stage so the
   planner calls the function first. Check the plan by timing: if the cost grows with the row count, the call is
   running once per row.
2. **Prefer a grouped reduce for distinct per-candidate values.** Use `$b has w $w; reduce $m = sum($w) groupby $b`
   rather than `let $m = f($b)` on every candidate: it is about 2.8 times cheaper. Do not inline a reduce body into
   a join, because that multiplies the rows.
3. **For values reused across queries,** store them as derived attributes refreshed in batches (as
   docs/STAGE3_TAGS.md suggests for tag masses).
4. **For (b),** keep tags as shared attributes when that is convenient. Store per-scope derived edges, with their
   weight on the edge, only for traversals that are hot and run on every row.
