# I1: re-running a `define` that contains a function fails with `[FUN5]`

Running the same `define` twice on one database succeeds for types but fails as soon as the query contains a `fun`.
The error is `[FUN5] A function with name '…' already exists`, so a schema file with functions cannot be re-applied.
It reproduces on both the pinned vector alpha and the 3.14.1 release. The docs say `define` is idempotent, so this is
a bug.

Run it with `bash repro/I1/run.sh alpha` or `bash repro/I1/run.sh release`. The script starts the build in
development mode, uses a fresh database `i1`, prints REPRODUCED or NOT REPRODUCED and stops the server.

## Builds tested (2026-11-02, linux-arm64)

| Build | `GET /v1/version` | Server binary | Reproduces |
|---|---|---|---|
| ALPHA: vector branch `ecb0ed89b9f8` (PR #8014) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | sha256 `aa6326af…` | **yes** |
| RELEASE: 3.14.1 (`server/dist/release-3.14.1`) | `{"distribution":"TypeDB CE","version":"3.14.1"}` | sha256 `05607a48…` | **yes** |

Both builds report the same version string. Only the binary hash (and the alpha's
`--experimental-vector-search-enabled` flag) tells them apart.

## Minimal repro

The repro needs no data. Each step below is its own schema transaction followed by a commit.

```typeql
# SCHEMA
define
attribute name value string;
fun all_names() -> { name }: match $n isa name; return { $n };
```

1. `SCHEMA` succeeds.
2. `define attribute name value string;` (the type alone, run again) succeeds. Types are idempotent.
3. `SCHEMA` again, the same text as step 1, **fails**.

**Expected:** step 3 is a no-op, as step 2 is. The docs say "Define queries are idempotent, meaning they can be applied
multiple times without changing the result of the initial application". They raise an error only when "a definition
conflicts with an existing definition" (typedb-docs `typeql-reference/…/schema/define.adoc`, "Behavior"). An
identical function does not conflict.

**Actual:** both builds give the same error, and the whole transaction is aborted. This is the release output,
verbatim:

```
[FUN5] A function with name 'all_names' already exists
[DEX30] An error occurred by defining the function
[QEX2] Failed to execute define query.
Near 3:1
-----
    define
    attribute name value string;
--> fun all_names() -> { name }: match $n isa name; return { $n };
    ^
-----
[TSV10] Aborting transaction due to failed schema query.
[HSR16] Transaction error.
```

## Verdict: bug, low severity

The cause is that `define` checks whether a function's name already exists but never compares the bodies. The
references below are to the alpha source; the same code is at the same lines in tag 3.14.1.

- **Functions:** `FunctionManager::define_functions` looks up the function name and returns `FunctionAlreadyExists`
  whenever the name exists (`function/function_manager.rs:115-139`, the check is at line 134). It never compares the
  stored definition with the new one. `query/define.rs:140-151` calls it for every `fun` in a define.
- **Types and structs:** each statement is classified with `DefinableStatus` as `DoesNotExist`, `ExistsSame` or
  `ExistsDifferent`. `ExistsSame` is a no-op (`query/define.rs:193`, `:228`, `:644`; `query/definable_status.rs`).
  Functions skip this classification.
- **Docs:** the documented contract is that `define` is idempotent and errors only on a conflicting definition. An
  identical function body is not a conflict.

It is not by design in the sense of "use `redefine` instead". `redefine fun` exists, but it fails when the function
does not exist yet (`[FUN1] Function was not found` / `[REX38]`, `function_manager.rs:210`, run W3b). Neither
statement alone gives a re-runnable schema file.

There is a minor inverse inconsistency. The redefine docs say an error is returned if "the redefinition matches the
definition and does nothing". Yet `redefine` with an identical function body succeeds (run W1), because
`redefine_function` sets `anything_redefined = true` unconditionally (`query/redefine.rs:1014`).

## Workarounds (all verified by run.sh on both builds)

- **W1:** `redefine fun all_names() -> …;` works once the function exists, even with an unchanged body. It handles one
  function per query and fails if the function is missing (W3b).
- **W2 (idiomatic):** in one schema transaction, send `undefine fun all_names;` and then the unchanged `define`. This
  is atomic and handles both a changed body and an unchanged one.
- **W4:** makes W2 safe on a fresh database. An `undefine` of a missing function also fails and aborts the
  transaction, so first read `GET /v1/databases/<db>/schema` (plain text). Then undefine only the file's functions
  that are already stored, followed by the `define`. This was verified on a fresh database (nothing to undefine) and
  on a re-run (`all_names` undefined, then redefined).
- **Current project practice:** `scripts/load_schema.py --recreate` still works, but only for fresh loads.

**Suggested fix:** in `define_functions`, when the name exists, load the stored definition and compare it with the new
one, using the parsed form without spans and whitespace rather than the raw `unparsed` text. Skip the function when they
are equal; keep `FUN5` for a different body. This is the same `ExistsSame` / `ExistsDifferent` rule that types already
follow.
