"""Scale check for the pinned TypeDB build: does it behave like the 2026-10-30 alpha validation?

Loads 20,000 chat_source messages with 1024-d msg_embedding vectors over 40 users (500 each; seeded, anisotropic
like real text embeddings), then times two recall shapes, 10 query vectors per (shape, threshold) after 2 warm-ups:

  per_user   bind the user's memory_space, its messages and their embeddings, then cosine_similarity_search in the
             same match: $e is bound, so the search scores those 500 vectors exactly (RESULTS.md shape (iv)).
  two_stage  stage 1 is the search alone (attribute unbound -> HNSW index), sort, limit 200; stage 2 joins
             messages, owners and spaces (RESULTS.md shape (iii)).

Reference (RESULTS.md, same data model, aarch64 container): per_user 14-24 ms (re-measure, p7), two_stage 6-14 ms
at threshold 0.5. Writes server/VALIDATION.md and raw JSON to var/scale_check/.

    python scripts/check_vector_scale.py [--db NAME] [--reuse] [--keep] [--runs 10] [--no-restart] [--with-tests]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tam.config import REPO_ROOT, VAR_DIR
from tam.schema import SCHEMA_VERSION, define_schema
from tam.typedb import TypeDB, vector_given, vector_given_json

DIM = 1024
N_SPACES, PER_SPACE = 40, 500
N_TOPICS, N_SUB, TOPICS_PER_SPACE = 100, 10, 8
N_GENERIC_VECS, GENERIC_PER_VEC = 5, 10
W = dict(g=np.sqrt(0.10), t=np.sqrt(0.30), s=np.sqrt(0.25), n=np.sqrt(0.35))
SEED = 4242
BATCH = 500
THRESHOLDS = ("0.5", "0.2", "0.0")
REFERENCE = {  # RESULTS.md (2026-10-30): client median ms; per_user from the uninterleaved re-measure (p7)
    ("per_user", "0.5"): "14", ("per_user", "0.2"): "16", ("per_user", "0.0"): "24",
    ("two_stage", "0.5"): "6 (14 interleaved)", ("two_stage", "0.2"): "30 (52 interleaved)",
    ("two_stage", "0.0"): "627 (677 interleaved)",
}

G = 'given $q: vector(1024, "float32"); '
SHAPES = {
    "per_user": G + 'match $sp isa memory_space, has user_key "{u}"; $_ isa ownership, links (owner: $sp, owned: $m); '
                    '$m isa chat_source, has msg_embedding $e, has message_id $mid; '
                    'let $e, $s in cosine_similarity_search(msg_embedding, $q, {thr}); '
                    'sort $s desc; limit 10; select $mid, $s;',
    "two_stage": G + 'match let $e, $s in cosine_similarity_search(msg_embedding, $q, {thr}); sort $s desc; limit 200; '
                     'match $m isa chat_source, has msg_embedding $e, has message_id $mid; '
                     '$_ isa ownership, links (owner: $sp, owned: $m); $sp isa memory_space, has user_key $u; '
                     'sort $s desc; limit 10; select $mid, $u, $s;',
}
NOOP = G + 'match $sp isa memory_space, has user_key "{u}"; select $sp;'


# ------------------------------------------------------------------------------------------------ data
def _unit_rows(rng: np.random.Generator, n: int) -> np.ndarray:
    x = rng.standard_normal((n, DIM))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def build() -> dict:
    """v = sqrt(.10) G + sqrt(.30) topic + sqrt(.25) subtopic + sqrt(.35) noise: unrelated cos ~0.10, same topic ~0.40,
    same subtopic ~0.65. 50 'generic' messages share 5 bit-identical vectors across users (attribute dedup)."""
    rng = np.random.default_rng(SEED)
    g = _unit_rows(rng, 1)[0]
    topics = _unit_rows(rng, N_TOPICS)
    subs = _unit_rows(rng, N_TOPICS * N_SUB).reshape(N_TOPICS, N_SUB, DIM)
    space_topics = np.stack([rng.choice(N_TOPICS, TOPICS_PER_SPACE, replace=False) for _ in range(N_SPACES)])
    space_of = np.repeat(np.arange(N_SPACES), PER_SPACE)
    topic_of = np.array([space_topics[sp][rng.integers(TOPICS_PER_SPACE)] for sp in space_of])
    sub_of = rng.integers(N_SUB, size=len(space_of))
    x = W["g"] * g + W["t"] * topics[topic_of] + W["s"] * subs[topic_of, sub_of] + W["n"] * _unit_rows(rng, len(space_of))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    generic = _unit_rows(rng, N_GENERIC_VECS) * W["n"] + W["g"] * g
    generic /= np.linalg.norm(generic, axis=1, keepdims=True)
    for j, i in enumerate(rng.choice(len(x), N_GENERIC_VECS * GENERIC_PER_VEC, replace=False)):
        x[i] = generic[j // GENERIC_PER_VEC]
    seq = np.tile(np.arange(PER_SPACE), N_SPACES)
    return dict(g=g, topics=topics, subs=subs, space_topics=space_topics, X=x.astype(np.float32), space_of=space_of,
                seq=seq, order=rng.permutation(len(x)))


def make_queries(d: dict, n: int, seed: int) -> list[tuple[int, np.ndarray]]:
    """n (space, query vector) pairs, each drawn from a random user's own topic and subtopic."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sp = int(rng.integers(N_SPACES))
        t = int(d["space_topics"][sp][rng.integers(TOPICS_PER_SPACE)])
        s = int(rng.integers(N_SUB))
        noise = rng.standard_normal(DIM)
        q = W["g"] * d["g"] + W["t"] * d["topics"][t] + W["s"] * d["subs"][t, s] + W["n"] * noise / np.linalg.norm(noise)
        out.append((sp, (q / np.linalg.norm(q)).astype(np.float32)))
    return out


def ukey(sp: int) -> str:
    return "pu-%02d" % sp


def mid(d: dict, i: int) -> str:
    return "pm-%02d-%04d" % (d["space_of"][i], d["seq"][i])


# ------------------------------------------------------------------------------------------------ server helpers
def server_rss_mb() -> float | None:
    try:
        from server import ctl
        pid = ctl.read_pid()
        if not ctl.is_ours(pid):
            return None
        if sys.platform.startswith("linux"):
            for line in Path("/proc/%d/status" % pid).read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return int(out) / 1024 if out else None
    except Exception:
        return None


def restart_server() -> float | None:
    """Restart via server.ctl so statistics reflect the loaded data. Returns seconds to healthy, or None if this
    tool does not manage the running server."""
    from server import ctl
    if not ctl.is_ours(ctl.read_pid()):
        print("server not started by server.ctl; skipping the post-load restart", flush=True)
        return None
    ctl.stop()
    t0 = time.time()
    if ctl.start() != 0:
        raise SystemExit("restart failed")
    return time.time() - t0


def machine() -> dict:
    ram_gb = None
    try:
        if sys.platform.startswith("linux"):
            kb = int(next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal")).split()[1])
            ram_gb = kb / 1024 / 1024
        elif sys.platform == "darwin":
            ram_gb = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    except Exception:
        pass
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or cpu
    return {"nproc": os.cpu_count(), "ram_gb": round(ram_gb, 1) if ram_gb else None, "cpu": cpu,
            "os": platform.platform(), "python": platform.python_version()}


# ------------------------------------------------------------------------------------------------ steps
def load(client: TypeDB, db: str, d: dict) -> dict:
    define_schema(client, db, recreate=True)
    client.query(db, "insert " + " ".join('$s%d isa memory_space, has user_key "%s";' % (sp, ukey(sp))
                                          for sp in range(N_SPACES)), tx="write")
    ins = ('given $ukey: string, $mid: string, $c: string, $t: datetime, $seq: integer, $e: vector(1024, "float32"); '
           'match $sp isa memory_space, has user_key == $ukey; '
           'insert $m isa chat_source, has message_id == $mid, has speaker "user", has content == $c, '
           'has said_at == $t, has recorded_at == $t, has seq == $seq, has msg_embedding == $e; '
           '(owner: $sp, owned: $m) isa ownership; reduce $n = count;')
    base = dt.datetime(2026, 1, 1)
    n = len(d["X"])
    t0 = time.time()
    for b in range(0, n, BATCH):
        idx = d["order"][b:b + BATCH]
        rows = []
        for i in idx:
            t = (base + dt.timedelta(minutes=int(d["seq"][i]))).isoformat()
            rows.append('{"ukey":"%s","mid":"%s","c":"message %d of %s","t":"%s","seq":%d,"e":%s}' % (
                ukey(d["space_of"][i]), mid(d, i), d["seq"][i], ukey(d["space_of"][i]), t, d["seq"][i],
                vector_given_json(d["X"][i])))
        res = client.query(db, ins, tx="write", given_rows_json="[" + ",".join(rows) + "]")
        assert res.scalar("n") == len(idx), "batch %d inserted %s of %d" % (b // BATCH, res.scalar("n"), len(idx))
        print("  batch %2d/%d %.1fs" % (b // BATCH + 1, math.ceil(n / BATCH), res.seconds), flush=True)
    secs = time.time() - t0
    return {"messages": n, "seconds": round(secs, 1), "per_second": round(n / secs)}


def counts(client: TypeDB, db: str) -> dict:
    def c(q: str) -> int:
        return client.query(db, q + " reduce $n = count;").scalar("n")
    return {"messages": c("match $m isa chat_source;"), "ownerships": c("match $o isa ownership;"),
            "distinct_msg_embedding": c("match $e isa msg_embedding;")}


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]  # nearest rank: with 10 runs p95 is the maximum


def run_block(client: TypeDB, db: str, d: dict, shape: str, thr: str, queries, warm) -> dict:
    x64 = d["X"].astype(np.float64)
    norms = np.linalg.norm(x64, axis=1)
    for sp, q in warm:
        client.query(db, SHAPES[shape].format(u=ukey(sp), thr=thr), given_rows=[{"q": vector_given(q)}])
    ms, recalls, foreign, errors = [], [], 0, []
    for sp, q in queries:
        res = client.query(db, SHAPES[shape].format(u=ukey(sp), thr=thr), given_rows=[{"q": vector_given(q)}])
        ms.append(res.seconds * 1000)
        sims = x64 @ q.astype(np.float64) / (norms * np.linalg.norm(q.astype(np.float64)))
        idx = np.where(d["space_of"] == sp)[0] if shape == "per_user" else np.arange(len(sims))
        idx = idx[sims[idx] >= float(thr)]
        exact = {mid(d, i) for i in idx[np.argsort(-sims[idx], kind="stable")[:10]]}
        got = res.column("mid")
        recalls.append(len(set(got) & exact) / len(exact) if exact else float(not got))
        if shape == "per_user":
            foreign += sum(1 for m in got if not m.startswith("pm-%02d-" % sp))
        if len(got) != min(10, len(idx)):
            errors.append("rows %d, expected %d" % (len(got), min(10, len(idx))))
    return {"shape": shape, "thr": thr, "runs": len(ms), "p50_ms": round(statistics.median(ms), 1),
            "p95_ms": round(pct(ms, 95), 1), "min_ms": round(min(ms), 1), "max_ms": round(max(ms), 1),
            "recall10_mean": round(statistics.mean(recalls), 4), "recall10_min": round(min(recalls), 4),
            "foreign_rows": foreign, "row_count_issues": errors, "ms": [round(m, 2) for m in ms]}


def run_tests() -> str:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", "server", "tests/test_schema.py"], cwd=REPO_ROOT,
                       capture_output=True, text=True)
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    return lines[-1] if lines else "pytest produced no output (exit %d)" % r.returncode


def write_markdown(path: Path, info: dict) -> None:
    pin = json.loads((REPO_ROOT / "server" / "pin.json").read_text())["pinned"]
    m = info["machine"]
    L = ["# Pinned build validation", "",
         "Generated by `scripts/check_vector_scale.py` on %s. Re-run it after changing the pin." % info["date"], "",
         "## Build and machine", "",
         "- **Build:** `%s` (%s, branch `%s`), server reports %s, flags %s." % (
             pin["sha12"], pin["pr"], pin["branch"], info["server_version"],
             ", ".join("`%s`" % f for f in pin["required_flags"])),
         "- **Schema:** `schema/memory.tql` v%s." % SCHEMA_VERSION,
         "- **Machine:** %s, %s CPUs, %s GB RAM, Python %s (%s). Shared container: treat latencies as indicative." % (
             m["os"], m["nproc"], m["ram_gb"], m["python"], m["cpu"]),
         "- **Client:** one Python stdlib HTTP client (`tam/typedb.py`); query vectors as JSON `givenRows`. Latency is "
         "client wall-clock per query, including about %.1f ms (p50) to send the 1024-d vector and run a no-op match." %
         info["noop_p50_ms"], ""]
    if info.get("tests"):
        L += ["## Schema tests", "", "`pytest -m server tests/test_schema.py`: **%s**." % info["tests"], ""]
    ld, c = info["load"], info["counts"]
    L += ["## Data", "",
          "- %d chat_source messages over %d users (%d each), 1024-d `msg_embedding`, seeded anisotropic vectors "
          "(unrelated cosine about 0.10, same topic 0.40, same subtopic 0.65)." % (c["messages"], N_SPACES, PER_SPACE),
          "- Counts after load: %d messages, %d ownerships, %d distinct `msg_embedding` attributes (50 generic "
          "messages share 5 vectors)." % (c["messages"], c["ownerships"], c["distinct_msg_embedding"]),
          ("- Load: %.1f s, %d messages/s, batches of %d given rows." % (ld["seconds"], ld["per_second"], BATCH))
          if ld else "- Load: reused an existing database.",
          "- Restart to healthy after the load: %s. Server RSS after the queries: %s." % (
              "%.1f s" % info["restart_s"] if info["restart_s"] is not None else "not restarted",
              "%.0f MB" % info["rss_mb"] if info["rss_mb"] else "n/a"), "",
          "## Recall latency (%d query vectors per row, after 2 warm-ups)" % info["runs"], "",
          "p95 is nearest-rank, so with 10 runs it is the slowest run. Rows ran in this order, one block at a time.", "",
          "| shape | threshold | p50 ms | p95 ms | min ms | recall@10 mean (min) | foreign rows | RESULTS.md 2026-10-30 |",
          "|---|---|---|---|---|---|---|---|"]
    for b in info["blocks"]:
        L.append("| %s | %s | %.1f | %.1f | %.1f | %.3f (%.2f) | %s | %s |" % (
            b["shape"], b["thr"], b["p50_ms"], b["p95_ms"], b["min_ms"], b["recall10_mean"], b["recall10_min"],
            b["foreign_rows"] if b["shape"] == "per_user" else "n/a", REFERENCE.get((b["shape"], b["thr"]), "")))
    L += ["", "## Verdict", ""] + ["- " + v for v in info["verdict"]] + [
        "", "Shapes: `per_user` binds the user's space, messages and embeddings, then searches in the same match "
        "(exact scoring of that user's 500 vectors). `two_stage` searches alone first (HNSW), keeps 200, then joins "
        "messages and owners. Exact query text is in `scripts/check_vector_scale.py`. Raw numbers: `%s`." % info["raw"],
        ""]
    path.write_text("\n".join(L))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scale check for the pinned TypeDB build (writes server/VALIDATION.md).")
    ap.add_argument("--db", default="tam_scale_check")
    ap.add_argument("--reuse", action="store_true", help="reuse the database if it already holds the data")
    ap.add_argument("--keep", action="store_true", help="keep the database afterwards")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--no-restart", action="store_true", help="skip the post-load restart (statistics refresh)")
    ap.add_argument("--with-tests", action="store_true", help="also run pytest -m server and record the summary")
    ap.add_argument("--out", default=str(REPO_ROOT / "server" / "VALIDATION.md"))
    a = ap.parse_args(argv)

    client = TypeDB(timeout=1800)
    if not client.health():
        raise SystemExit("TypeDB is not running at %s (python -m server.ctl start)" % client.base)
    d = build()
    info: dict = {"date": dt.date.today().isoformat(), "machine": machine(), "runs": a.runs, "load": None,
                  "restart_s": None}
    v = client.version()
    info["server_version"] = "%s %s" % (v["distribution"], v["version"])
    if a.with_tests:
        info["tests"] = run_tests()
        print("tests:", info["tests"], flush=True)

    have = client.database_exists(a.db) and a.reuse and counts(client, a.db)["messages"] == len(d["X"])
    if not have:
        print("loading %d messages into %s" % (len(d["X"]), a.db), flush=True)
        info["load"] = load(client, a.db, d)
        print("loaded:", info["load"], flush=True)
        if not a.no_restart:
            info["restart_s"] = restart_server()
            client = TypeDB(timeout=1800)
    info["counts"] = counts(client, a.db)
    print("counts:", info["counts"], flush=True)

    qs = make_queries(d, a.runs, seed=99)
    warm = make_queries(d, 2, seed=1234)
    noop = []
    for sp, q in warm + qs:
        noop.append(client.query(a.db, NOOP.format(u=ukey(sp)), given_rows=[{"q": vector_given(q)}]).seconds * 1000)
    info["noop_p50_ms"] = statistics.median(noop[2:])
    blocks = []
    for shape, thr in [("per_user", t) for t in THRESHOLDS] + [("two_stage", t) for t in THRESHOLDS]:
        b = run_block(client, a.db, d, shape, thr, qs, warm)
        blocks.append(b)
        print({k: b[k] for k in ("shape", "thr", "p50_ms", "p95_ms", "recall10_mean", "foreign_rows")}, flush=True)
    info["blocks"] = blocks
    info["rss_mb"] = server_rss_mb()

    pu = {b["thr"]: b for b in blocks if b["shape"] == "per_user"}
    ts = {b["thr"]: b for b in blocks if b["shape"] == "two_stage"}
    verdict = []
    alpha_pu = {"0.5": 14.0, "0.2": 16.0, "0.0": 24.0}  # RESULTS.md p7 re-measure, client median ms
    ratios = {t: pu[t]["p50_ms"] / alpha_pu[t] for t in THRESHOLDS}
    verdict.append("per_user p50 is %s ms at thresholds %s, against %s ms on the alpha (ratio %s): %s." % (
        "/".join("%.1f" % pu[t]["p50_ms"] for t in THRESHOLDS), "/".join(THRESHOLDS),
        "/".join("%.0f" % alpha_pu[t] for t in THRESHOLDS), "/".join("%.2f" % ratios[t] for t in THRESHOLDS),
        "same behaviour (within 1.5x on a shared host)" if max(ratios.values()) <= 1.5 else
        "SLOWER than the alpha by more than 1.5x"))
    verdict.append("two_stage p50 at threshold 0.5 is %.1f ms against 6-14 ms on the alpha: %s." % (
        ts["0.5"]["p50_ms"], "within range" if ts["0.5"]["p50_ms"] <= 14 else
        ("within 1.5x" if ts["0.5"]["p50_ms"] <= 21 else "SLOWER than the alpha by more than 1.5x")))
    bad = [b for b in blocks if b["recall10_min"] < 1.0 or b["foreign_rows"] or b["row_count_issues"]]
    verdict.append("recall@10 is 1.0 for every query and shape, with no foreign rows." if not bad else
                   "recall/row issues in: %s" % ", ".join("%s@%s" % (b["shape"], b["thr"]) for b in bad))
    info["verdict"] = verdict

    raw_dir = VAR_DIR / "scale_check"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / ("%s.json" % time.strftime("%Y%m%dT%H%M%S"))
    info["raw"] = os.path.relpath(raw, REPO_ROOT)
    raw.write_text(json.dumps(info, indent=1))
    write_markdown(Path(a.out), info)
    print("\n".join(verdict))
    print("wrote %s and %s" % (a.out, raw))
    if not a.keep:
        client.delete_database(a.db)
    return 0


if __name__ == "__main__":
    sys.exit(main())
