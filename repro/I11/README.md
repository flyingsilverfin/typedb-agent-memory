# I11: regression check of three older, non-vector TypeDB findings

```sh
bash repro/I11/run.sh alpha      # or: release
```

`run.sh` starts the chosen build through `server.ctl`, in development mode. It then runs `i11.py`, which prints
REPRODUCED or NOT REPRODUCED for each check with its evidence, and finally stops the server. A copy of the output
goes to `var/repro/I11/<build>/run.out`. A run takes about 20 s, and the largest load is 30,000 small inserts.

| # | finding | first seen | ALPHA | RELEASE 3.14.1 | verdict |
|---|---|---|---|---|---|
| 1 | `\uXXXX` escapes in string literals panic the server | TypeDB 3.8 | not reproduced | not reproduced | **fixed** (TypeQL #438) |
| 2 | variable-free schema match panics with `assertion failed: num_input_variables > 0` | TypeDB 3.8 | **reproduced** | **reproduced** | **still present**; master has the same asserts |
| 3 | equality lookup on a long string scans every value sharing its first 8 bytes | TypeDB 3.13.6 | not reproduced | not reproduced | **fixed** (TypeDB #8001, in 3.14.0-rc0 and later) |

## Builds tested (2026-11-02, both with `--development-mode.enabled=true`)

| build | binary | `GET /v1/version` |
|---|---|---|
| ALPHA | `server/dist/ecb0ed89b9f8/linux-arm64` (typedb/typedb#8014 snapshot, commit ecb0ed89) | `{"distribution":"TypeDB CE","version":"3.14.1"}` |
| RELEASE | `server/dist/release-3.14.1/linux-arm64` (official 3.14.1) | `{"distribution":"TypeDB CE","version":"3.14.1"}` |

Both builds return the same version string. `i11.py` therefore also prints the path of the binary that is running,
taken from the start record in `server.out`.

Do not use `server.ctl status` to tell them apart. Its `build` line shows the pin (`ecb0ed89b9f8 ...`) even when
`TAM_TYPEDB_DIST` points at the release.

---

## 1. `\uXXXX` escapes in TypeQL string literals crash the server

**Summary.** The Alhazen project reported this on TypeDB 3.8. TypeQL 3.8.2, which TypeDB 3.8.3 uses, handled a
`\u` escape with `b'u' => todo!("Unicode escape handling")` (`rust/value.rs:353` at typeql tag 3.8.2). That
`todo!()` panics the server.

The fix is typedb/typeql#438, "Implement unicode unescaping" (commit 8e2524a, 2026-04-09). It accepts:
- `\uXXXX`, with exactly 4 hex digits;
- `\u{X…}`, with 1 to 6 hex digits.

Anything else becomes the error `[TQL06] invalid escape sequence`. Which builds have the fix:
- **RELEASE (3.14.1)** uses TypeQL tag 3.14.0, which includes #438.
- **ALPHA** uses TypeQL rev 1b0d336, which includes #438.
- TypeQL 3.10.1 (TypeDB 3.10.3) is the oldest release confirmed to include it.

**Minimal steps.**
```
define attribute s, value string; entity e, owns s;          # schema tx
insert $x isa e, has s "caf\u00e9";                         # write tx  (the 3.8 trigger)
match $x isa e, has s $v; $v == "caf\u00e9";                # read tx
```

**Expected (3.8 behaviour):** the server panics in the parser and exits.

**Actual (both builds):**
- The insert commits.
- The lookup returns `'café'`, so the escape is decoded and matches.
- `"\u0041\u{1F600}"` gives `'A😀'`.
- These return a clean `[TQL06] TypeQL Error: Encountered invalid escape sequence …`, and the server stays up:
  - malformed escapes (`\uZZZZ`, `\u12`, a bare `\u`);
  - lone surrogates (`\uud83d`);
  - JSON-style surrogate pairs (`\uD83D\uDE00`).

| | ALPHA | RELEASE |
|---|---|---|
| reproduces? | **NO**: escapes decode, the server stays up | **NO**: same |

**Verdict: FIXED.** Pre-decoding escapes on the client is no longer needed to avoid a crash.

**Residual friction.** TypeQL rejects a surrogate pair such as `\uD83D\uDE00`. That is exactly what
`json.dumps` (with its default `ensure_ascii=True`) and JavaScript produce for characters outside the Basic
Multilingual Plane, such as emoji. Workarounds:
- send raw UTF-8;
- emit `\u{1F600}` instead;
- escape string values with a TypeQL-aware helper such as `tam.typedb.string_literal`, not a JSON encoder.

**Note for anyone re-running this by hand.** In this environment, a valid `\uXXXX` typed into a tool call was
decoded into the character before it reached the file, so the query never contained an escape. `i11.py` builds the
backslash with `chr(92)` for that reason. Check the bytes that go over the wire.

---

## 2. A variable-free schema match panics: `assertion failed: num_input_variables > 0`

**Summary.** A match constraint whose two sides are both labels or literals crashes the server, provided type
inference finds it satisfiable. Examples:
- `pipeline-note sub note`, `note owns s`, `note plays r:a` (both sides labels);
- `1 == 1` (both sides literals).

Such a constraint reaches check lowering in the planner with zero variables, and an `assert!` panics. The panic
happens in a tokio worker and the whole server process exits. Every open transaction on every database is lost, and
the server has to be restarted.

A variable elsewhere in the same `match` does not help. The constraint itself must contain one.

**Where it panics:**
- ALPHA source at `/home/user/research/aml-typedb-memory/vector-branch/typedb`:
  - The `binary!` macro in `ConjunctionPlan::may_make_check_step` asserts at
    `compiler/executable/match_/planner/plan.rs:1869`. Rust reports the call site of the macro as the panic location:
    `:1897` (Sub), `:1901` (Owns), `:1909` (Plays).
  - The `Comparison` arm asserts at `plan.rs:1574`.
- RELEASE (tag 3.14.1): the macro assertion is at `:1840`, the call sites are `:1868`, `:1872` and `:1880`, and the
  comparison arm is at `:1562`.
- typedb master (77d1bd0e11, 2026-10-29) still has both asserts, at `:1562` and `:1840`.

**Minimal steps.**
```
define entity note; entity pipeline-note sub note;           # schema tx
match pipeline-note sub note;                                # read tx -> server exits
```

**Expected:** the query answers with one empty row, because the constraint holds, or returns a clean error.

**Actual (RELEASE):** the HTTP connection drops, `server.ctl status` reports the server as not running, and the log
`var/repro/I11/release/typedb/logs/` contains:
```
ERROR ThreadId(40) common/logger/log_panic.rs:101: A panic occurred panic.payload="assertion failed: num_input_variables > 0" panic.location="compiler/executable/match_/planner/plan.rs:1868:17"
thread 'tokio-rt-worker' (31029) panicked at compiler/executable/match_/planner/plan.rs:1868:17:
assertion failed: num_input_variables > 0
stack backtrace:
   0: __rustc::rust_begin_unwind
   1: core::panicking::panic_fmt
   2: core::panicking::panic
   3: compiler::executable::match_::planner::plan::ConjunctionPlan::may_make_check_step
   4: compiler::executable::match_::planner::plan::ConjunctionPlan::lower
   5: compiler::executable::match_::planner::compile
   6: compiler::executable::pipeline::compile_stage
   7: compiler::executable::pipeline::compile_stages_and_fetch
   8: compiler::executable::pipeline::compile_pipeline_and_functions
   9: query::query_manager::annotate_and_compile_query
  10: query::query_manager::QueryManager::prepare_read_pipeline
  11: <tokio::runtime::blocking::task::BlockingTask<T> as core::future::future::Future>::poll
  ...
```
ALPHA logs the same panic and the same backtrace at `plan.rs:1897:17`.

**Variants.** Both builds behaved identically, in read and in schema transactions:

| query | result |
|---|---|
| `match pipeline-note sub note;` | **crash** (Sub) |
| `match pipeline-note sub! note;` | **crash** (Sub) |
| `match note owns s;` | **crash** (Owns) |
| `match note plays r:a;` | **crash** (Plays) |
| `match 1 == 1;` | **crash** (Comparison: ALPHA `:1574`, RELEASE `:1562`) |
| `match pipeline-note sub note; $x isa note;` | **crash**: a variable elsewhere does not help |
| `match $x isa note; 1 == 1;` | **crash** |
| `match note sub pipeline-note;` (false) | 0 rows, no crash. Inference prunes it before planning |
| `match other owns s;` (false) | 0 rows, no crash |
| `match r relates a;` | 1 row, no crash |
| `match not { other sub note; };` | 1 row, no crash |
| `match pipeline-note label pipeline-note;` | clean error `[REP30]` |
| `match $t label pipeline-note; $t sub note;` (workaround) | 1 row, no crash |

| | ALPHA | RELEASE |
|---|---|---|
| reproduces? | **YES**: panic at `plan.rs:1897:17`, server exits | **YES**: panic at `plan.rs:1868:17`, server exits |

**Verdict: STILL PRESENT** from 3.8 through 3.14.1, on the alpha branch and on master. Any user who can run a read
query can take the server down with it.

**Workaround.**
- Bind one side to a variable: `match $t label pipeline-note; $t sub note;`.
- Agent-facing query guards should reject a `sub`/`owns`/`plays` constraint or comparison whose two sides are both
  labels or literals.

---

## 3. An equality lookup on a long string scans every value with the same first 8 bytes

**Summary.** On TypeDB 3.13.6, `match $x isa doc, has path "<long string>";` took about 13 ms against about 1 ms when
10,000 stored values shared the first 8 bytes. That was measured 2026-10-16 with `/home/user/typedb-rc-test/strprefix.py`;
`results-3136-strprefix.txt` holds 13.07 / 0.99 / 1.00 ms.

How long strings are stored, in ALPHA's source:
- Strings over 16 bytes are stored under an 8-byte order-preserving prefix plus an 8-byte hash
  (`encoding/graph/thing/vertex_attribute.rs:748-751`).
- Since #7869, equality had seeked by the prefix alone, so it scanned the whole bucket.

typedb/typedb#8001, "Fix attribute equality regression" (commit f48fc4ca34), first shipped in 3.14.0-rc0. In ALPHA's
source:
- Equality now becomes `AttributeValueLookup::Exact` (`concept/thing/thing_manager.rs:3666-3686`).
- It seeks the exact prefix-plus-hash key (`write_prefix_for_equality`, `vertex_attribute.rs:857`).
- Ranges keep the prefix-only seek (`write_prefix_for_comparison`, `vertex_attribute.rs:875`).

ALPHA contains the fix: on GitHub, ecb0ed89 is 32 commits ahead of f48fc4ca34 and 0 behind.

**Minimal steps.**
```
define attribute path, value string; entity doc, owns path;
# 10,000 docs per group, inserted 500 per query:
#   shared prefix  : "matters/000123/some-long-document-file-name.docx"   (45 bytes, all start "matters/")
#   distinct prefix: "<md5[:8]>/000123/some-long-document-file-name.docx"
#   short          : "k0000123"                                          (<= 16 bytes, stored inline)
match $x isa doc, has path "matters/005000/some-long-document-file-name.docx";   # 50 timed lookups per group, one read tx
```

**Expected (3.13.6 behaviour):** shared prefix about 13 ms, distinct and short about 1 ms.

**Actual.** Median of 50 lookups over HTTP inside one read transaction, which includes the round trip:

| build | shared 8-byte prefix | distinct prefixes | short | control: narrow range, shared vs distinct |
|---|---|---|---|---|
| ALPHA (run 1) | 0.73 ms | 0.80 ms | 0.70 ms | (control added after this run) |
| ALPHA (run 2) | 1.13 ms | 1.28 ms | 1.13 ms | 29.46 ms vs 1.35 ms |
| RELEASE | 0.77 ms | 0.71 ms | 0.62 ms | 28.29 ms vs 1.68 ms |

The control query is `$p >= v; $p < v+"x"`. A range still seeks by the 8-byte prefix by design. Its large gap shows
that this harness can see a bucket scan, so the flat equality numbers are a real result, not a blind spot.

The check reports REPRODUCED only when shared-prefix lookups are more than 3x slower than distinct-prefix lookups and
the gap exceeds 2 ms.

| | ALPHA | RELEASE |
|---|---|---|
| reproduces? | **NO** (ratio 0.88–0.90) | **NO** (ratio 1.09) |

**Verdict: FIXED.** It is fixed in 3.14.0-rc0 and later and in the alpha branch, which matches the 3.14.0-rc1
re-test on 2026-10-21. Point lookups by long shared-prefix keys, such as `path` or `uri`, are safe again.

**Residual.** Range comparisons on long strings still scan the whole 8-byte bucket. That is by design, and it took
about 28–36 ms at 10,000 values. Avoid narrow range filters on long keys that share a prefix in hot paths. Use
equality, or a short key of 16 bytes or less.
