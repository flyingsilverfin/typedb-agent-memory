"""N2 step 3: typed facets in TypeDB and the relation classification as pre-registered TypeQL, with parity against the
Python classifier (tam/norm/relate.py) and latency.

    export TAM_VAR_DIR=$PWD/var/norm TAM_TYPEDB_HTTP=http://127.0.0.1:39429 TAM_TYPEDB_GRPC=127.0.0.1:32429
    .venv/bin/python -m server.ctl start
    .venv/bin/python scripts/norm_typedb.py [--sets judged,beam,slot] [--single 40]

Candidates: the judged links, the BEAM labelled pairs (both store sets, both pair selections) and every same-slot
pair, deduplicated by memory pair. Writes runs/norm/typedb.json (parity, mismatches, timings).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.norm.data import beam_pairs, judged_pairs, slot_pairs  # noqa: E402
from tam.norm.db import NormDB, all_queries, restrict  # noqa: E402
from tam.norm.relate import classify  # noqa: E402
from tam.norm.values import facets, said_key  # noqa: E402


def mem_uid(store: str, user: str, mid: str) -> str:
    return f"{Path(store).resolve().relative_to(ROOT)}|{user}|{mid}"


def collect(sets: list[str], version: str = "v1") -> tuple[dict, list, dict]:
    pairs = []
    if "judged" in sets:
        pairs += judged_pairs()
    if "beam" in sets:
        from tam.models import Embedder
        e = Embedder()
        for s in ("local", "p2"):
            for sel in ("question", "sim"):
                pairs += [p for p in beam_pairs(s, e, sel) if p.a]
    if "slot" in sets:
        for s in ("local", "p2"):
            pairs += slot_pairs(s)
    mems, cands, py = {}, [], {}
    seen = set()
    for p in pairs:
        a, b = (p.a, p.b) if said_key(p.a) <= said_key(p.b) else (p.b, p.a)
        ua, ub = mem_uid(p.store, p.user, a["mid"]), mem_uid(p.store, p.user, b["mid"])
        if (ua, ub) in seen:
            continue
        seen.add((ua, ub))
        fa, fb = facets(a), facets(b)
        mems[ua], mems[ub] = fa, fb
        cid = f"c{len(cands):05d}"
        cands.append((cid, ua, ub))
        r = classify(fa, fb, version)
        py[cid] = (r.label, r.rule)
    return mems, cands, py


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="judged,beam,slot")
    ap.add_argument("--db", default="norm")
    ap.add_argument("--single", type=int, default=40, help="candidates classified one at a time (latency)")
    ap.add_argument("--out", default=str(ROOT / "runs/norm/typedb.json"))
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    a = ap.parse_args(argv)
    t0 = time.time()
    mems, cands, py = collect(a.sets.split(","), a.version)
    t_norm = time.time() - t0
    ndb = NormDB(database=a.db)
    ndb.create()
    load = ndb.load(mems, cands)
    mo = ndb.max_ord()
    print(f"{len(mems)} memories, {len(cands)} candidates; normalise {t_norm:.1f} s; load {load}; max_ord {mo}",
          flush=True)
    run = ndb.classify(max_ord=mo, version=a.version)
    print(f"batch classify: {run['queries']} queries, {run['seconds']} s", flush=True)
    got = ndb.labels()
    same_label = sum(1 for c in py if c in got and got[c][0] == py[c][0])
    same_rule = sum(1 for c in py if c in got and got[c] == py[c])
    mism = [{"cand": c, "python": py[c], "typedb": got.get(c),
             "a": next(x for x in cands if x[0] == c)[1], "b": next(x for x in cands if x[0] == c)[2]}
            for c in py if got.get(c) != py[c]]
    print(f"parity: label {same_label}/{len(py)}, label+rule {same_rule}/{len(py)}", flush=True)
    for m in mism[:30]:
        print("  MISMATCH", m["cand"], m["python"], m["typedb"], m["a"], m["b"])
    # one candidate at a time, as the resolver would ask online
    single = []
    if a.single:
        ndb.reset_classification()
        rng = random.Random(0)
        ids = rng.sample([c[0] for c in cands], min(a.single, len(cands)))
        for cid in ids:
            r = ndb.classify(cand_id=cid, max_ord=mo, version=a.version)
            single.append(r["seconds"])
        got1 = ndb.labels()
        single_parity = sum(1 for c in ids if got1.get(c) == py[c])
        print(f"single-pair: {len(ids)} pairs, median {statistics.median(single):.3f} s, "
              f"p90 {sorted(single)[int(0.9 * len(single)) - 1]:.3f} s, parity {single_parity}/{len(ids)}", flush=True)
    out = {"version": a.version, "memories": len(mems), "candidates": len(cands), "normalise_s": round(t_norm, 2), "load": load,
           "max_ord": mo, "batch": run, "parity_label": [same_label, len(py)], "parity_rule": [same_rule, len(py)],
           "mismatches": mism,
           "single": {"n": len(single), "median_s": statistics.median(single) if single else None,
                      "p90_s": sorted(single)[int(0.9 * len(single)) - 1] if single else None,
                      "all": single},
           "python_classify_s_per_pair": None}
    t = time.time()
    for _ in range(3):
        for cid, ua, ub in cands:
            classify(mems[ua], mems[ub], a.version)
    out["python_classify_s_per_pair"] = (time.time() - t) / (3 * len(cands))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"python classify: {out['python_classify_s_per_pair'] * 1e6:.0f} us per pair", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
