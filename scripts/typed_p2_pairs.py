"""P2 step 3-4: key quality of the gpt-4o-mini extraction on BEAM 100K's labelled pairs, and the v4t floor.

    .venv/bin/python scripts/typed_p2_pairs.py [--stores runs/typed/p2/stores] [--out runs/typed/p2/pairs]

Pair recall and MRR on the 80 labelled pairs (2 knowledge-update + 2 contradiction per user), as T1
(scripts/tags_eval.py, tam/tags/evaluate.py, tie-breaks averaged over 10 seeds, denominator all 80 pairs) for:
exact keys (K: same slot, same "same thing?" variant), K+T, text cosine T, and E / H with the real tags (prompt v4)
in four variants (tam/typed/tagged.py), against T1's pseudo-tag numbers on B1's local extraction
(runs/tags/results.json; bar: H r@1 >= 0.55 and MRR >= 0.65).

Pre-registered before any number was read: the primary real-tag score is H(real) = 0.5 E(real tags, per-user IDF)
+ 0.5 T. The tag variant used for v4t grouping is chosen by MRR (any side) on the odd users and reported on the even
ones. The v4t floor: k = 3 neighbours; a pair is joined at floor f when, from some memory of one side, a memory of
the other side is among its top-3 H neighbours with H >= f; the floor is the largest f in 0.30, 0.35, ..., 0.80 whose
joined share on the odd users' 40 pairs is at least 90% of the share with no floor.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.onto import metrics as OM  # noqa: E402
from tam.tags import evaluate as EV, score as S  # noqa: E402
from tam.typed import tagged as TG  # noqa: E402

KS = (1, 5, 10)
FLOORS = tuple(round(0.30 + 0.05 * i, 2) for i in range(11))
K_NEIGHBOURS = 3


def conv_no(uid: str) -> int:
    return int(uid.rsplit("-", 1)[1])


def variant_key(m: dict) -> str:
    return m["key"] if m["card"] == "one" else m["slot"]


def bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> list:
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(axis=1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", default=str(ROOT / "runs/typed/p2/stores"))
    ap.add_argument("--out", default=str(ROOT / "runs/typed/p2/pairs"))
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args(argv)
    stores, out = Path(a.stores), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from tam.models import Embedder
    emb = Embedder()
    users = sorted((p.name.replace("beam_100k_", "beam_100k:") for p in stores.iterdir()
                    if p.is_dir() and p.name.startswith("beam_100k_") and (p / "store.json").exists()), key=conv_no)
    dumps = {u: json.loads((stores / u.replace(":", "_") / "store.json").read_text()) for u in users}
    texts = sorted({m["text"] for d in dumps.values() for m in TG.live_memories(d)})
    tv = emb.embed(texts)
    text_vecs = {t: tv[i] for i, t in enumerate(texts)}
    pairs = OM.beam_pairs("beam_100k", users)
    qv = emb.embed_queries([p.question for p in pairs])
    qvecs = {p.qa_id: qv[i] for i, p in enumerate(pairs)}
    by_user = defaultdict(list)
    for p in pairs:
        by_user[p.user_id].append(p)

    ranks: dict = defaultdict(lambda: defaultdict(list))
    rows, joined = [], defaultdict(lambda: defaultdict(list))
    tag_stats = {}
    for u in users:
        d = dumps[u]
        nb = {v: TG.Neighbourhood(d, text_vecs, v) for v in TG.VARIANTS}
        base = nb["real"]
        mems = base.mems
        n = len(mems)
        mats = {"T": base.T}
        K = S.same_key([m["slot"] for m in mems])
        mats["K/slot"] = K
        mats["K/variant"] = S.same_key([variant_key(m) for m in mems])
        mats["K/slot+T"] = 2.0 * K + base.T
        for v, h in nb.items():
            mats[f"E/{v}"] = h.E
            mats[f"H/{v}"] = h.H
        tag_stats[u] = {v: float(np.mean([len(h.tags[m]) for m in h.mids])) for v, h in nb.items()}
        om = OM.memories(d, "slot")
        assert [m.mid for m in om] == base.mids
        tiebreaks = [np.random.default_rng(1000 * s + conv_no(u)).permutation(n) for s in range(a.seeds)]
        for p in by_user[u]:
            A = [base.index[m.mid] for m in OM.citing(om, p.side_a)]
            B = [base.index[m.mid] for m in OM.citing(om, p.side_b)]
            covered = bool(A) and bool(B)
            meta = {"qa_id": p.qa_id, "user": u, "kind": p.kind, "covered": covered, "n_a": len(A), "n_b": len(B),
                    "k_any_slot": covered and any(K[i, j] > 0 and i != j for i in A for j in B)}
            if covered:
                sims = np.stack([text_vecs[m["text"]] for m in mems]) @ qvecs[p.qa_id]
                a_star, b_star = max(A, key=lambda i: sims[i]), max(B, key=lambda i: sims[i])
                meta["A"] = [mems[i]["text"] for i in A][:3]
                meta["B"] = [mems[i]["text"] for i in B][:3]
            rows.append(meta)
            for name, M in mats.items():
                any_, anch = [], []
                for tb in tiebreaks:
                    if not covered:
                        any_.append(math.inf)
                        anch.append(math.inf)
                        continue
                    cache: dict = {}
                    any_.append(EV.pair_rank(M, A, B, tb, cache))
                    anch.append(min(EV.side_rank(M, [a_star], B, tb, cache), EV.side_rank(M, [b_star], A, tb, cache)))
                ranks[name]["any"].append(any_)
                ranks[name]["anchored"].append(anch)
            # v4t floor: is the other side among a memory's top-3 H neighbours at or above f?
            for v, h in nb.items():
                for f in (0.0,) + FLOORS:
                    hit = False
                    if covered:
                        for src, dst in ((A, B), (B, A)):
                            for i in src:
                                nbr = {h.index[x] for x in h.neighbours(h.mids[i], K_NEIGHBOURS, f)}
                                if nbr & (set(dst) - {i}):
                                    hit = True
                    joined[v][f].append(hit)
        print(f"{u}: {len(by_user[u])} pairs, {n} memories", flush=True)

    def table(sel=None):
        idx = [i for i, m in enumerate(rows) if sel is None or sel(m)]
        res = {}
        for name, modes in ranks.items():
            res[name] = {}
            for mode, per_pair in modes.items():
                per_seed = [EV.summarise([per_pair[i][s] for i in idx], KS, nd=None) for s in range(a.seeds)]
                res[name][mode] = EV.mean_summaries(per_seed)
        return res

    pr = {"all": table(), "covered": table(lambda m: m["covered"]),
          "knowledge_update": table(lambda m: m["kind"] == "knowledge_update"),
          "contradiction": table(lambda m: m["kind"] == "contradiction"),
          "dev_odd": table(lambda m: conv_no(m["user"]) % 2 == 1),
          "test_even": table(lambda m: conv_no(m["user"]) % 2 == 0)}

    def per_pair(name, metric):
        vals = []
        for rs in ranks[name]["any"]:
            if metric == "rr":
                vals.append(np.mean([1.0 / r if math.isfinite(r) else 0.0 for r in rs]))
            else:
                vals.append(np.mean([r <= metric for r in rs]))
        return np.array(vals)
    boot = {}
    for x, y in (("H/real", "T"), ("H/real", "K/slot+T"), ("H/real", "H/pseudo"), ("H/real+text", "H/pseudo"),
                 ("H/real+key", "H/real"), ("E/real", "E/pseudo"), ("H/pseudo", "T")):
        boot[f"{x} vs {y}"] = {"mrr": bootstrap(per_pair(x, "rr"), per_pair(y, "rr")),
                               "r@1": bootstrap(per_pair(x, 1), per_pair(y, 1))}
    # the v4t tag variant: best H on the odd users by MRR (any side); the floor rule above
    hv = max(TG.VARIANTS, key=lambda v: (pr["dev_odd"][f"H/{v}"]["any"]["mrr"], pr["dev_odd"][f"H/{v}"]["any"]["r@10"]))
    odd = [i for i, m in enumerate(rows) if conv_no(m["user"]) % 2 == 1]
    share = {f: float(np.mean([joined[hv][f][i] for i in odd])) for f in (0.0,) + FLOORS}
    ok = [f for f in FLOORS if share[f] >= 0.9 * share[0.0]]
    floor = max(ok) if ok else FLOORS[0]
    all_share = {v: {str(f): round(float(np.mean(joined[v][f])), 3) for f in (0.0,) + FLOORS} for v in TG.VARIANTS}
    # neighbours above the floor per memory (group size - 1), over all users, for the chosen variant
    sizes = []
    for u in users:
        h = TG.Neighbourhood(dumps[u], text_vecs, hv)
        sizes += [len(h.neighbours(m, K_NEIGHBOURS, floor)) for m in h.mids]
    t1 = json.loads((ROOT / "runs/tags/results.json").read_text())["pairs"]["recall"]["all"]
    t1_ref = {k: t1[k]["any"] for k in ("T", "K/slot", "K/slot+T", "E/text/user", "H0.5:E/text/user")}
    res = {"users": users, "pairs": len(rows), "covered": sum(m["covered"] for m in rows),
           "covered_by_kind": {k: sum(m["covered"] for m in rows if m["kind"] == k)
                               for k in ("knowledge_update", "contradiction")},
           "k_any_slot": sum(m["k_any_slot"] for m in rows), "recall": pr, "bootstrap": boot,
           "t1_local_pseudo": t1_ref, "t1_bar": {"H r@1": 0.55, "H mrr": 0.65},
           "bar_met_H_real": {"r@1": pr["all"]["H/real"]["any"]["r@1"] >= 0.55,
                              "mrr": pr["all"]["H/real"]["any"]["mrr"] >= 0.65},
           "v4t": {"variant": hv, "floor": floor, "k": K_NEIGHBOURS, "odd_joined_share": share,
                   "joined_share_all_users": all_share,
                   "neighbours_above_floor": {"mean": round(float(np.mean(sizes)), 2),
                                              "hist": {str(k): sizes.count(k) for k in range(K_NEIGHBOURS + 1)}}},
           "tags_per_memory": {v: round(float(np.mean([s[v] for s in tag_stats.values()])), 2) for v in TG.VARIANTS},
           "rows": rows}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    lines = ["| Score | r@1 | r@5 | r@10 | MRR | anchored r@1 | anchored MRR | KU r@1 / MRR | CR r@1 / MRR |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for name in ("K/slot", "K/variant", "K/slot+T", "T", "E/real", "E/real+key", "E/real+text", "E/pseudo",
                 "H/real", "H/real+key", "H/real+text", "H/pseudo"):
        r, an = pr["all"][name]["any"], pr["all"][name]["anchored"]
        ku, cr = pr["knowledge_update"][name]["any"], pr["contradiction"][name]["any"]
        lines.append(f"| {name} | {r['r@1']:.3f} | {r['r@5']:.3f} | {r['r@10']:.3f} | {r['mrr']:.3f} | "
                     f"{an['r@1']:.3f} | {an['mrr']:.3f} | {ku['r@1']:.2f} / {ku['mrr']:.2f} | "
                     f"{cr['r@1']:.2f} / {cr['mrr']:.2f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({k: res[k] for k in ("pairs", "covered", "covered_by_kind", "k_any_slot", "bootstrap",
                                          "t1_local_pseudo", "bar_met_H_real", "v4t", "tags_per_memory")}, indent=1,
                     default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
