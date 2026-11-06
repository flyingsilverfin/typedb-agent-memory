"""E2: the family functions in TypeDB against the dumped stores (parity and latency of the Search templates).

    .venv/bin/python scripts/typed_e2_parity.py --variant claim85 [--n 200]   # -> runs/e2/parity_<variant>.json

For a seeded sample of memories of the variant's database (e2_<variant>): `family_mates` (Q_MATES) must return
exactly the other memories that store.json puts in the same family; `family_current` (Q_FAMILY_CURRENT) the members
no supersession replaced; `subject_families` (Q_SUBJECT_FAMILIES) the families of the subject and of its parts.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.typed.family import VARIANTS, FamilyIndex  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="claim85")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args(argv)
    db = TypeDB()
    fam = FamilyIndex(db, f"e2_{a.variant}", None, VARIANTS[a.variant])
    stores = {}
    for p in sorted((ROOT / "runs/e2/stores" / a.variant).glob("*/store.json")):
        d = json.loads(p.read_text())
        stores[p.parent.name] = d
    members = defaultdict(set)
    current = defaultdict(set)
    by_subject = defaultdict(set)
    allm = []
    for udir, d in stores.items():
        dead = {s["superseded"] for s in d["supersessions"]}
        parent = {s["sid"]: s["parent"] for s in d["subjects"]}
        for m in d["memories"]:
            full = f"{udir}:{m['mid']}"
            members[m["family"]].add(full)
            if m["mid"] not in dead:
                current[m["family"]].add(full)
            sid = m["subject_id"]
            while sid:                                  # a family counts for its subject and every whole above it
                by_subject[sid].add(m["family"])
                sid = parent.get(sid)
            allm.append((full, m["family"], m["subject_id"]))
    rng = random.Random(0)
    sample = rng.sample(allm, min(a.n, len(allm)))
    res = {"variant": a.variant, "memories": len(allm), "families": len(members), "sample": len(sample)}
    ok_m = ok_c = ok_s = 0
    t_m, t_c, t_s = [], [], []
    bad = []
    for full, fid, sid in sample:
        t0 = time.time()
        got = set(fam.mates(full))
        t_m.append(time.time() - t0)
        ok_m += got == members[fid] - {full}
        t0 = time.time()
        cur = set(fam.current(fid))
        t_c.append(time.time() - t0)
        ok_c += cur == current[fid]
        t0 = time.time()
        sf = set(fam.subject_families(sid))
        t_s.append(time.time() - t0)
        ok_s += sf == by_subject[sid]
        if got != members[fid] - {full} or cur != current[fid] or sf != by_subject[sid]:
            bad.append(full)
    ms = lambda xs: round(1000 * statistics.median(xs), 1)  # noqa: E731
    res.update({"family_mates_equal": ok_m, "family_current_equal": ok_c, "subject_families_equal": ok_s,
                "median_ms": {"family_mates": ms(t_m), "family_current": ms(t_c), "subject_families": ms(t_s)},
                "p90_ms": {"family_mates": round(1000 * sorted(t_m)[int(0.9 * len(t_m))], 1)},
                "mismatches": bad[:10]})
    (ROOT / f"runs/e2/parity_{a.variant}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
