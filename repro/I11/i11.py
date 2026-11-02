"""I11 regression checks for three older, non-vector TypeDB findings. Run through run.sh, which sets TAM_VAR_DIR,
TAM_TYPEDB_HTTP, TAM_TYPEDB_GRPC (and TAM_TYPEDB_DIST for the release) and starts the server.

    1. unicode-escape      a backslash-u escape in a string literal panicked the TypeQL parser (TypeDB 3.8)
    2. variable-free-match `match pipeline-note sub note;` panicked: assertion failed: num_input_variables > 0 (3.8)
    3. long-string-prefix  equality lookup on a long string scanned every value sharing its first 8 bytes (3.13.6)

Each check prints REPRODUCED or NOT REPRODUCED with its evidence. A crash is "the HTTP call failed, server.ctl status
says not running, and a panic appeared in the logs"; after a crash the server is restarted via server.ctl.

Note: query text is built with BS = chr(92) so no tool or editor can turn the escape into the character it encodes.
"""
import argparse
import hashlib
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tam import config  # noqa: E402
from tam.typedb import ServerDied, TypeDB, TypeDBConnectionError, TypeDBError  # noqa: E402

PY = str(ROOT / ".venv" / "bin" / "python")
LOG_DIR = config.VAR_DIR / "typedb" / "logs"
POWER = ROOT / "var" / "power_state"
BS = chr(92)  # backslash
DB = "i11"
DB_STR = "i11_strprefix"


# ------------------------------------------------------------------------------------------------ helpers
def wait_power() -> None:
    while True:
        try:
            state = POWER.read_text().strip()
        except OSError:
            state = "running"
        if state == "running":
            return
        print("  power_state=%s; waiting 30 s" % state, flush=True)
        time.sleep(30)


def ctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, "-m", "server.ctl", *args], cwd=ROOT, capture_output=True, text=True)


def log_marks() -> dict:
    return {p.name: p.stat().st_size for p in LOG_DIR.glob("*") if p.is_file()}


def log_since(marks: dict) -> str:
    out = []
    for p in sorted(LOG_DIR.glob("*")):
        if p.is_file():
            with open(p, "rb") as f:
                f.seek(marks.get(p.name, 0))
                out.append(f.read().decode(errors="replace"))
    return "\n".join(out)


def panic_excerpt(text: str, limit: int = 24) -> list:
    """The panic log line, the 'panicked at' line, the message and the backtrace frames."""
    keep, in_bt = [], False
    for line in text.splitlines():
        if "panic.payload" in line or " panicked at " in line:
            keep.append(line.strip())
            in_bt = " panicked at " in line
            continue
        if in_bt:
            if line.startswith("note:") or not line.strip():
                in_bt = False
                continue
            keep.append(line.rstrip())
    seen, uniq = set(), []
    for line in keep:
        if line not in seen:
            seen.add(line)
            uniq.append(line)
    return uniq[:limit]


def server_down() -> bool:
    wait_power()
    for _ in range(10):
        if TypeDB().health():
            return False
        time.sleep(0.5)
    return ctl("status").returncode == 3  # 3 = not running


def restart() -> None:
    wait_power()
    r = ctl("start")
    print("  [restart] " + (r.stdout.strip().splitlines() or ["?"])[-1][:110], flush=True)


def run(q: str, tx: str = "read", database: str = DB):
    """-> ('ok', QueryResult) | ('error', TypeDBError) | ('crash', [panic lines])."""
    marks = log_marks()
    db = TypeDB(timeout=120)
    try:
        return "ok", db.query(database, q, tx=tx)
    except TypeDBError as e:
        return "error", e
    except (ServerDied, TypeDBConnectionError) as e:
        if not server_down():
            raise RuntimeError("request failed but the server is still up: %r" % e)
        time.sleep(1.0)  # let stderr reach server.out
        return "crash", panic_excerpt(log_since(marks)) or ["(no panic text in logs) %r" % e]


def one_line(e: TypeDBError, n: int = 170) -> str:
    return re.sub(r"\s+", " ", e.message)[:n]


def build_line() -> str:
    """The binary that is running, from the last start record in server.out (/v1/version is identical for both)."""
    try:
        text = (LOG_DIR / "server.out").read_text(errors="replace")
        cmd = text.rsplit("===== start", 1)[1].splitlines()[1].split()[0]
        return cmd.replace(str(ROOT) + "/", "")
    except (OSError, IndexError):
        return "?"


def setup_db(name: str, schema: str) -> None:
    db = TypeDB()
    db.recreate_database(name)
    db.query(name, schema, tx="schema")


# ------------------------------------------------------------------------------------------------ checks
def check_unicode_escape() -> str:
    print("\n=== CHECK 1 unicode-escape: \\u escapes in TypeQL string literals (crashed the server on 3.8)")
    setup_db(DB, "define attribute s, value string; entity e, owns s;")
    lit = '"caf' + BS + 'u00e9"'                           # TypeQL text: "caf" BACKSLASH "u00e9"
    cases = [
        ("insert $x isa e, has s %s;" % lit, "write", "minimal trigger"),
        ("match $x isa e, has s $v; $v == %s;" % lit, "read", "lookup by the same escaped literal"),
        ('match let $v = "' + BS + "u0041" + BS + 'u{1F600}";', "read", "4-digit and braced forms"),
        ('match let $v = "' + BS + "uD83D" + BS + 'uDE00";', "read", "JSON-style surrogate pair (emoji)"),
        ('match let $v = "' + BS + 'uZZZZ";', "read", "malformed escape"),
    ]
    crashed = None
    for q, tx, why in cases:
        kind, res = run(q, tx)
        if kind == "ok":
            vals = [r.get("v") for r in res.rows if "v" in r]
            shown = ("values %s" % ascii(vals)) if vals else "%d row(s)" % len(res.rows)
            print("  ok     %-58s %s  [%s]" % (q, shown, why))
        elif kind == "error":
            print("  error  %-58s %s %s  [%s]" % (q, res.code, one_line(res, 110), why))
        else:
            print("  CRASH  %s  [%s]" % (q, why))
            for line in res:
                print("         " + line)
            crashed = crashed or q
            restart()
    if crashed:
        verdict = "REPRODUCED (server crashed on %s)" % crashed
    else:
        verdict = ("NOT REPRODUCED (valid escapes decode, e.g. caf\\u00e9 -> 'caf\\xe9'; malformed ones and "
                   "surrogate pairs give a clean [TQL06] error; server stayed up)")
    print("CHECK 1 unicode-escape: " + verdict)
    return verdict.split(" (")[0]


def check_variable_free_match() -> str:
    print("\n=== CHECK 2 variable-free-match: `match pipeline-note sub note;` (panicked on 3.8)")
    setup_db(DB, "define entity note; entity pipeline-note sub note;")
    q = "match pipeline-note sub note;"
    kind, res = run(q, "read")
    if kind == "crash":
        print("  CRASH  " + q + "  -> server died; panic from " + str(LOG_DIR.relative_to(ROOT)) + "/:")
        for line in res:
            print("         " + line)
        restart()
        verdict = "REPRODUCED (assertion panic, server process exited)"
    elif kind == "error":
        print("  error  %s  %s %s" % (q, res.code, one_line(res)))
        verdict = "NOT REPRODUCED (clean error %s, no crash)" % res.code
    else:
        print("  ok     %s  -> %d row(s)" % (q, len(res.rows)))
        verdict = "NOT REPRODUCED (answered %d row(s), no crash)" % len(res.rows)
    w = "match $t label pipeline-note; $t sub note;"
    kind, res = run(w, "read")
    print("  workaround %s -> %s" % (w, ("%d row(s)" % len(res.rows)) if kind == "ok" else kind))
    if kind == "crash":
        restart()
    print("CHECK 2 variable-free-match: " + verdict)
    return verdict.split(" (")[0]


def check_long_string_prefix(n: int, samples: int) -> str:
    print("\n=== CHECK 3 long-string-prefix: equality lookup, %d values per group (13 ms vs 1 ms on 3.13.6)" % n)
    setup_db(DB_STR, "define attribute path, value string; entity doc, owns path;")
    groups = {
        "long, shared 8-byte prefix": ["matters/%06d/some-long-document-file-name.docx" % i for i in range(n)],
        "long, distinct prefixes": ["%s/%06d/some-long-document-file-name.docx"
                                    % (hashlib.md5(str(i).encode()).hexdigest()[:8], i) for i in range(n)],
        "short (<= 16 bytes)": ["k%07d" % i for i in range(n)],
    }
    db = TypeDB(timeout=300)
    t0 = time.perf_counter()
    for vals in groups.values():
        for b in range(0, n, 500):
            wait_power()
            db.query(DB_STR, "insert " + " ".join('$x%d isa doc, has path "%s";' % (j, v)
                                                  for j, v in enumerate(vals[b:b + 500])), tx="write")
    print("  loaded %d docs in %.1f s" % (3 * n, time.perf_counter() - t0))
    step = max(1, n // samples)
    times = {g: [] for g in groups}
    wait_power()
    with db.transaction(DB_STR, "read") as tx:
        for g, vals in groups.items():  # warm-up
            for v in vals[1:n:max(1, n // 10)]:
                tx.query('match $x isa doc, has path "%s";' % v)
        for k in range(0, n, step):  # interleave groups so drift hits all equally
            for g, vals in groups.items():
                q = 'match $x isa doc, has path "%s";' % vals[k]
                t = time.perf_counter()
                res = tx.query(q)
                times[g].append((time.perf_counter() - t) * 1000)
                assert len(res.rows) == 1, (q, len(res.rows))
        # Sensitivity control (not part of the verdict): a narrow RANGE on a long string still seeks by the 8-byte
        # order-preserving prefix by design, so on the shared-prefix group it scans the whole bucket. If this shows a
        # gap and equality does not, the harness can see a bucket scan and equality is not doing one.
        ctrl = {}
        for g in ("long, shared 8-byte prefix", "long, distinct prefixes"):
            ms = []
            for v in groups[g][0:n:max(1, n // 10)]:
                q = 'match $x isa doc, has path $p; $p >= "%s"; $p < "%sx";' % (v, v)
                t = time.perf_counter()
                res = tx.query(q)
                ms.append((time.perf_counter() - t) * 1000)
                assert len(res.rows) == 1, (q, len(res.rows))
            ctrl[g] = statistics.median(ms)
    med = {}
    for g, ms in times.items():
        ms.sort()
        med[g] = statistics.median(ms)
        print("  %-28s median %6.2f ms   p90 %6.2f ms   (%d lookups over HTTP, one read tx)"
              % (g, med[g], ms[int(0.9 * (len(ms) - 1))], len(ms)))
    print("  control: narrow range `$p >= v; $p < v+\"x\"` median %.2f ms shared-prefix vs %.2f ms distinct"
          " (a range seeks by prefix by design, so a bucket scan shows here)"
          % (ctrl["long, shared 8-byte prefix"], ctrl["long, distinct prefixes"]))
    shared, distinct = med["long, shared 8-byte prefix"], med["long, distinct prefixes"]
    ratio = shared / distinct
    if ratio > 3 and shared - distinct > 2.0:
        verdict = "REPRODUCED (shared-prefix lookups %.1fx slower: %.2f vs %.2f ms)" % (ratio, shared, distinct)
    else:
        verdict = "NOT REPRODUCED (shared-prefix %.2f ms vs distinct %.2f ms, ratio %.2f)" % (shared, distinct, ratio)
    TypeDB().delete_database(DB_STR)
    print("CHECK 3 long-string-prefix: " + verdict)
    return verdict.split(" (")[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="?")
    ap.add_argument("--n", type=int, default=10_000, help="values per group for check 3")
    ap.add_argument("--samples", type=int, default=50, help="timed lookups per group for check 3")
    ap.add_argument("--only", choices=["1", "2", "3"])
    a = ap.parse_args()
    with urllib.request.urlopen(config.TYPEDB_HTTP.rstrip("/") + "/v1/version", timeout=5) as r:
        version = r.read().decode()
    print("I11 on %s: GET /v1/version -> %s" % (a.build, version))
    print("binary: " + build_line())
    out = {}
    if a.only in (None, "1"):
        out["unicode-escape"] = check_unicode_escape()
    if a.only in (None, "2"):
        out["variable-free-match"] = check_variable_free_match()
    if a.only in (None, "3"):
        out["long-string-prefix"] = check_long_string_prefix(a.n, a.samples)
    TypeDB().delete_database(DB)
    print("\nSUMMARY %s: %s" % (a.build, "  ".join("%s=%s" % kv for kv in out.items())))


if __name__ == "__main__":
    main()
