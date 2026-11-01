"""T1 step 5: the tag form in TypeDB, parity with the Python scores, and query latency.

    cd /home/user/typedb-agent-memory
    export TAM_VAR_DIR=$PWD/var/tags TAM_TYPEDB_HTTP=http://127.0.0.1:39229 TAM_TYPEDB_GRPC=127.0.0.1:32229
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/tags_typedb.py all [--variant text] [--tau 0.8] [--n 200]
    .venv/bin/python -m server.ctl stop

`load`: the 20 B1 users' memories with their tags (variant), tag concepts with embeddings, per-user df / IDF.
`edges`: near-synonym edges from the HNSW index (one two-stage lookup per tag, threshold = tau), checked against
exact numpy cosine. `check`: grouped df and IDF recomputed in TypeQL against Python. `bench`: for a seeded sample
of n memories, TypeDB's top-10 under E and S(tau) against tam.tags.score (equal up to ties), and the latencies.
Writes runs/tags/typedb.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.tags import derive as D, score as S                    # noqa: E402
from tam.tags.db import TagDB, same_up_to_ties                   # noqa: E402

B1 = ROOT / "runs/typed/b1/sample"
OUT = ROOT / "runs/tags/typedb.json"


def load_users(variant: str) -> dict:
    users = {}
    for p in sorted(B1.iterdir(), key=lambda p: int(p.name.rsplit("-", 1)[1]) if p.is_dir() else 0):
        if not (p / "store.json").exists():
            continue
        dump = json.loads((p / "store.json").read_text())
        uid = dump["user_id"]
        ts = D.user_tag_sets(dump, variant)
        by = {m["mid"]: m for m in dump["memories"]}
        mids = list(ts)
        tl = [ts[m] for m in mids]
        users[uid] = {"mids": mids, "tags": tl, "idf": S.idf(tl),
                      "df": Counter(t for x in tl for t in set(x)),
                      "memories": [{"id": f"{uid}/{m}", "text": by[m]["text"], "slot": by[m]["slot"], "tags": ts[m]}
                                   for m in mids]}
    return users


def stats(xs):
    xs = sorted(xs)
    return {"n": len(xs), "median_ms": round(1000 * float(np.median(xs)), 1),
            "p90_ms": round(1000 * float(np.percentile(xs, 90)), 1),
            "p99_ms": round(1000 * float(np.percentile(xs, 99)), 1), "max_ms": round(1000 * xs[-1], 1)}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["load", "edges", "check", "bench", "all"])
    ap.add_argument("--variant", default="text")
    ap.add_argument("--tau", type=float, default=0.8, help="edge threshold (the lowest tau benchmarked)")
    ap.add_argument("--bench-taus", default="0.8,0.9")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--db", default="tags")
    a = ap.parse_args(argv)
    from tam.models import Embedder
    from tam.typedb import TypeDB
    client = TypeDB(timeout=600)
    client.signin()
    tdb = TagDB(client, a.db)
    users = load_users(a.variant)
    tags = sorted({t for u in users.values() for x in u["tags"] for t in x})
    vecs = Embedder().embed(tags)
    tag_vecs = {t: vecs[i] for i, t in enumerate(tags)}
    report = json.loads(OUT.read_text()) if OUT.exists() else {}
    report.update({"variant": a.variant, "tau": a.tau, "users": len(users),
                   "memories": sum(len(u["mids"]) for u in users.values()), "distinct_tags": len(tags)})

    if a.step in ("load", "all"):
        counts = tdb.create(users, tag_vecs)
        print("load", counts, flush=True)
        report["load"] = counts

    if a.step in ("edges", "all"):
        # one HNSW lookup per tag; edges = hits at cosine >= tau (self excluded), checked against exact cosine
        t0 = time.time()
        X = np.stack([tag_vecs[t] for t in tags]).astype(np.float64)
        lat, edges, recall_hits, recall_total, extra = [], {}, 0, 0, 0
        for i, t in enumerate(tags):
            hits, sec = tdb.search_tags(tag_vecs[t], a.tau, fetch=400)
            lat.append(sec)
            got = {h for h, s in hits if h != t}
            exact = X @ X[i]
            truth = {tags[j] for j in np.flatnonzero(exact >= a.tau) if j != i}
            recall_hits += len(got & truth)
            recall_total += len(truth)
            extra += len(got - truth)
            for h, s in hits:
                if h != t:
                    edges[tuple(sorted((t, h)))] = s
            if i % 500 == 0:
                print(f"  searched {i}/{len(tags)} ({time.time() - t0:.0f} s)", flush=True)
        el = [(x, y, v) for (x, y), v in sorted(edges.items())]
        n = tdb.add_similar(el)
        report["edges"] = {"tau": a.tau, "edges": n, "search_latency": stats(lat),
                           "hnsw_recall_vs_exact": round(recall_hits / recall_total, 4) if recall_total else None,
                           "exact_pairs_directed": recall_total, "hits_not_in_exact": extra,
                           "seconds": round(time.time() - t0, 1)}
        print("edges", report["edges"], flush=True)

    if a.step in ("check", "all"):
        bad_df, bad_idf, max_err, n_rows = 0, 0, 0.0, 0
        for uid, u in users.items():
            got = tdb.df(uid)
            bad_df += sum(1 for t, c in u["df"].items() if got.get(t) != c) + len(set(got) - set(u["df"]))
            for r in tdb.idf_check(uid):
                n_rows += 1
                err = abs(float(r["err"]))
                max_err = max(max_err, err)
                bad_idf += abs(float(r["w"]) - u["idf"][r["t"]]) > 1e-9
        report["check"] = {"df_mismatches": bad_df, "idf_rows": n_rows, "idf_stored_vs_python_mismatch": bad_idf,
                           "idf_typeql_ln_max_abs_error": max_err}
        print("check", report["check"], flush=True)

    if a.step in ("bench", "all"):
        rng = random.Random(0)
        pool = [(uid, i) for uid, u in users.items() for i in range(len(u["mids"]))]
        sample = rng.sample(pool, a.n)
        taus = [float(x) for x in a.bench_taus.split(",")]
        py = {}
        for uid in {u for u, _ in sample}:
            u = users[uid]
            ut = S.UserTags(uid, u["mids"], u["tags"], u["idf"])
            # Python's S uses the exact cosine matrix; TypeDB's uses the edges found through the HNSW index
            G = S.tag_similarity(ut, tag_vecs)
            py[uid] = {"E": S.exact(ut), **{f"S{t}": S.soft(ut, G, t) for t in taus}}
        res = {name: {"ok": 0, "fail": [], "lat": []} for name in ["E"] + [f"S{t}" for t in taus]}
        for n_done, (uid, i) in enumerate(sample):
            u = users[uid]
            mid = f"{uid}/{u['mids'][i]}"
            for name in res:
                if name == "E":
                    top, sec = tdb.exact(mid, a.k)
                else:
                    top, sec = tdb.soft(mid, float(name[1:]), a.k)
                M = py[uid][name]
                res[name]["lat"].append(sec)
                scores = {f"{uid}/{u['mids'][j]}": float(M[i, j]) for j in range(len(u["mids"])) if j != i}
                ok, why = same_up_to_ties(top, scores, a.k)
                if ok:
                    res[name]["ok"] += 1
                else:
                    res[name]["fail"].append({"memory": mid, "why": why})
            if n_done % 50 == 0:
                print(f"  bench {n_done}/{len(sample)}", flush=True)
        report["bench"] = {name: {"n": len(sample), "equal_up_to_ties": r["ok"], "failures": r["fail"][:10],
                                  "latency": stats(r["lat"])} for name, r in res.items()}
        print("bench", json.dumps({k: {kk: v[kk] for kk in ("equal_up_to_ties", "latency")}
                                   for k, v in report["bench"].items()}), flush=True)

    OUT.write_text(json.dumps(report, indent=1))
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
