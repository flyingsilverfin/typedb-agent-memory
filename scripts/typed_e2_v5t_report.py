"""E2 re-extraction diagnostic (docs/E2.md section 7): determinism of the v5t replay, and the two-user comparison of
the v5t store with the replay variants and the baselines on the same users. In-sample, two users, never a verdict.

    export TAM_VAR_DIR=$PWD/var/e2 TAM_TYPEDB_HTTP=http://127.0.0.1:40629 TAM_TYPEDB_GRPC=127.0.0.1:33629
    .venv/bin/python scripts/typed_e2_v5t_report.py determinism      # -> runs/e2/v5t_determinism.json
    .venv/bin/python scripts/typed_e2_v5t_report.py score            # -> runs/e2/scores/*_2u.json, runs/e2/v5t_diag.json
    .venv/bin/python scripts/typed_e2_v5t_report.py bootstrap        # -> runs/e2/v5t_bootstrap.json (paired, by label)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

U2 = ["beam_100k:conv-1", "beam_100k:conv-3"]
V5T = ROOT / "runs/e2/v5t"
V5T_R = ROOT / "runs/e2/v5t_replay"
OUT = ROOT / "runs/e2"
VARIANTS = ("slot", "name80", "name72", "claim85", "name80c85", "head", "b1", "p2")


def udir(u: str) -> str:
    return u.replace(":", "_")


def determinism() -> int:
    res = {}
    for u in U2:
        a = json.loads((V5T / udir(u) / "store.json").read_text())
        b = json.loads((V5T_R / udir(u) / "store.json").read_text())
        r = {}
        for k in ("memories", "supersessions", "conflicts", "subjects", "family_log", "guarded_links", "decisions"):
            r[k] = {"n_run": len(a.get(k) or []), "n_replay": len(b.get(k) or []), "equal": a.get(k) == b.get(k)}
        ma, mb = {m["mid"]: m for m in a["memories"]}, {m["mid"]: m for m in b["memories"]}
        r["memory_fields_differing"] = Counter(k for mid in ma if mid in mb for k in ma[mid]
                                               if ma[mid].get(k) != mb[mid].get(k))
        r["memory_fields_differing"] = dict(r["memory_fields_differing"])
        r["memories_only_in_one"] = len(set(ma) ^ set(mb))
        r["identical"] = all(v["equal"] for v in r.values() if isinstance(v, dict) and "equal" in v)
        res[u] = r
    res["all_identical"] = all(v["identical"] for k, v in res.items() if k in U2)
    (OUT / "v5t_determinism.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["all_identical"] else 1


def shares(src: Path, u: str) -> dict:
    from tam.bench import stores as ST
    d = json.loads((src / udir(u) / "store.json").read_text())
    live = ST.live(d)
    c = Counter(m["subject_id"] for m in live)
    n = len(live) or 1
    s0 = sum(v for k, v in c.items() if k.endswith(":s0000"))
    other = [v for k, v in c.items() if not k.endswith(":s0000")]
    return {"memories": len(live), "subjects_with_memories": len(c), "s0_share": round(s0 / n, 3),
            "largest_other_share": round(max(other) / n, 3) if other else 0.0,
            "families": len({m.get("family") or m["slot"] for m in live}),
            "fine_slots": len({m.get("fine_slot") or m["slot"] for m in live}),
            "supersessions": len(d.get("supersessions") or []), "conflicts": len(d.get("conflicts") or [])}


def score() -> int:
    import typed_e2_score as S
    import typed_e2_diag as DG
    from tam.bench import labels as L
    from tam.bench import score as SC
    from tam.bench import stores as ST
    from tam.models import Embedder
    srcs = {"v5t_2u": V5T}
    for v in VARIANTS:
        srcs[f"{v}_2u"] = S.store_dir(v)
    res = {}
    for name, src in srcs.items():
        r = S.score_one(name, src, U2, boot=False)
        beam = r["pairs"]["beam_100k"]["all"]
        res[name] = {
            "rows_check_ok": r["rows_check_ok"],
            "pairs_covered": sum(1 for x in r["rows"]["pairs"] if x["covered"] and x["dataset"] == "beam_100k"),
            "pairs": {k: beam.get(k) for k in ("K/slot", "T", "H/pseudo", "H/own")},
            "same": r["same_counts"],
            "tokens": r["tokens_per_add"], "volume": {u: r["per_user_volume"][u] for u in U2},
            "families_per_user": r["families_per_user"], "fine_slots_per_user": r["fine_slots_per_user"],
        }
        if name == "v5t_2u":
            res[name]["shares"] = {u: shares(V5T, u) for u in U2}
        else:
            base = srcs[name] if isinstance(srcs[name], Path) else None
            if base is not None and (base / udir(U2[0]) / "store.json").exists() and v_has_subjects(base):
                res[name]["shares"] = {u: shares(base, u) for u in U2}
    # where the label pairs meet in the hierarchy (post-hoc, as section 6)
    emb = Embedder()
    grain = {}
    for name in ("v5t_2u", "slot_2u", "claim85_2u", "name72_2u"):
        d = S.SUBSETS / name
        dumps = ST.load_store_dir(d)
        vec = SC.Vectors(emb)
        vec.need([m["text"] for x in dumps.values() for m in ST.live(x)])
        anchors = []
        for p in L.load("same_thing")["pairs"]:
            if p["user"] in dumps:
                j = p["judgments"][0]
                anchors += [L.anchor_text(j["store"], p["user"], j["a_mid"]), L.anchor_text(j["store"], p["user"], j["b_mid"])]
        vec.need([t for t in anchors if t])
        rows = DG.grain(dumps, vec)
        grain[name] = {}
        for sub in ("excl_b1", "excl_p2"):
            rs = [r for r in rows if r[sub]]
            grain[name][sub] = {"same": dict(Counter(r["level"] for r in rs if r["same"])),
                                "not_same": dict(Counter(r["level"] for r in rs if not r["same"]))}
    res["grain"] = grain
    (OUT / "v5t_diag.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))
    return 0


def bootstrap(n_boot: int = 4000, seed: int = 0) -> int:
    """v5t minus another store on the same labels: recall, kept apart and recall + kept apart - 1 (paired bootstrap over
    labels; anti-conservative, since the 2 users' labels cluster). Descriptive; chosen after the scores were seen."""
    import numpy as np
    rng = np.random.default_rng(seed)
    R = {k: {r["id"]: r for r in json.loads((OUT / "scores" / f"{k}_2u.json").read_text())["rows"]["same"]}
         for k in ("v5t", "slot", "name72", "name80")}

    def stats(rows):
        tp = sum(r["pred"] and r["same"] for r in rows)
        fn = sum((not r["pred"]) and r["same"] for r in rows)
        tn = sum((not r["pred"]) and (not r["same"]) for r in rows)
        fp = sum(r["pred"] and (not r["same"]) for r in rows)
        rec, ka = tp / (tp + fn), tn / (tn + fp)
        return rec, ka, rec + ka - 1

    res = {"n_boot": n_boot, "seed": seed, "note": "paired bootstrap over labels, 2 users: anti-conservative"}
    for sub in ("excl_b1", "excl_p2"):
        for other in ("name72", "slot", "name80"):
            ids = [i for i in R["v5t"] if i in R[other] and R["v5t"][i][sub]]
            a, b = [R["v5t"][i] for i in ids], [R[other][i] for i in ids]
            base = np.array(stats(a)) - np.array(stats(b))
            ds = []
            for _ in range(n_boot):
                ix = rng.integers(0, len(ids), len(ids))
                ds.append(np.array(stats([a[i] for i in ix])) - np.array(stats([b[i] for i in ix])))
            ds = np.array(ds)
            lo, hi = np.percentile(ds, 2.5, axis=0), np.percentile(ds, 97.5, axis=0)
            res[f"{sub}: v5t - {other}"] = {
                "n": len(ids),
                **{m: {"diff": round(float(base[j]), 3), "ci95": [round(float(lo[j]), 3), round(float(hi[j]), 3)]}
                   for j, m in enumerate(("recall", "kept_apart", "recall+kept_apart-1"))}}
    (OUT / "v5t_bootstrap.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


def v_has_subjects(base: Path) -> bool:
    try:
        d = json.loads((base / udir(U2[0]) / "store.json").read_text())
        return bool(d.get("subjects")) and any("subject_id" in m for m in d["memories"])
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"determinism": determinism, "score": score, "bootstrap": bootstrap}.get(cmd, lambda: print(__doc__) or 2)())
