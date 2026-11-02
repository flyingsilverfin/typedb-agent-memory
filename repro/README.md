# TypeDB issue reproductions

Minimal, self-contained reproductions of non-vector TypeDB issues met while building this project. Each folder
has a README (summary, builds tested, steps, expected vs actual, verdict, workaround, source references) and
`run.sh alpha|release`, which starts that build in development mode through `server/ctl.py`, runs the repro,
prints REPRODUCED or NOT REPRODUCED with the evidence, and stops the server.

Builds: `alpha` is the pinned vector-search snapshot (typedb#8014 at ecb0ed89); `release` is TypeDB CE 3.14.1
(`TAM_TYPEDB_DIST=server/dist/release-3.14.1/linux-arm64`). Both report version 3.14.1; the READMEs record the
binary sha256.

| Id | Issue | Kind | Alpha | 3.14.1 | Verdict | Upstream |
|---|---|---|---|---|---|---|
| I4 | Read query crashes the server: branch-local disjunction variable feeding a cartesian intersection (`immediate_executor.rs:611`) | crash | yes | yes | severe bug, fix suggested | none found |
| I11 | Match with no variables (`match a sub b;`) crashes the server; `\u` escapes and long-string lookups are fixed | crash | yes | yes | bug | none found |
| I6 | Duplicate rows with zero multiplicity reach HTTP clients; row counts depend on branch order | wrong rows | yes | yes | bug | typedb#7541 (open) |
| I7 | Comparing incomparable types passes type-checking and silently returns nothing | silent result | yes | yes | bug | none found |
| I3 | `is` inside a disjunction fails to plan (QPL1) | error | yes | yes | bug | typedb#7583 (open) |
| I5 | Function value bound under one name in sibling branches rejected (CEX7) | error | yes | yes | bug | none found |
| I1 | Defining a schema that contains functions twice fails (FUN5); define should be idempotent | error | yes | yes | bug, low | none found |
| I9 | Concurrent creation of the same new string > 16 bytes conflicts (STC2); equal vectors always conflict on the alpha; `put` is not a concurrent upsert | concurrency | yes | yes | limitation | typedb#7977 (partial) |
| I8 | HTTP server never closes idle keep-alive connections; a lost commit response cannot be told from a failed commit | connections | yes | yes | worth changing; limitation | none found |
| I2 | `reduce` drops query parameters (REP44); misleading error; reusing the name after a reduce silently rebinds it | error | yes | yes | by design, weak diagnostics | none found |
| I10 | Non-recursive function re-executed per row for the same argument (shared attribute vs relation: not reproduced) | performance | yes | yes | missing optimisation | none found |
