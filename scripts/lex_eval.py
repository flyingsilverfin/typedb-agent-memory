"""N1: does lexical knowledge decide which tags (and so which memories) name the same thing? Pair recall / MRR of
every normalisation and matching variant on the labelled pairs, against T1's baselines (T, E, S, H), with an honest
odd / even user split.

    .venv/bin/python scripts/lex_eval.py --set b1|p2|lme [--seeds 10] [--acr runs/lex/acronyms.json]
        [--defn runs/lex/definitions.json] [--tag runs/lex] [--only REGEX]

Reads the store set (tam/lex/data.py), the cached embeddings of memory texts, questions, tag strings and WordNet
glosses (scripts/lex_embed.py embeds the glosses first). Writes runs/lex/results_<set>.json (every number, per-pair
reciprocal ranks for bootstraps) and prints the main table.

Rank, ties, denominators: as T1 (tam/tags/evaluate.py): the pair's rank is the best rank of an other-side memory in
the neighbour list of any memory of either side; ties broken by fixed random orders, averaged over seeds;
denominator all pairs (uncovered = miss).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.lex import data as LD, variants as VR  # noqa: E402
from tam.lex.match import RelSpec, gloss_text  # noqa: E402
from tam.lex.normalize import Acronyms, acronyms_from_wordnet  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402
from tam.onto import metrics as OM  # noqa: E402
from tam.tags import evaluate as EV, score as S  # noqa: E402

KS = (1, 5, 10)
BETA = 0.5
GLOSS_TAUS = (0.7, 0.75, 0.8, 0.85, 0.9)
EMB_TAUS = (0.8, 0.9)
SENSE_MODES = ("first", "cap3", "usense")
RELS = {"syn": RelSpec(), "syn+hyp1": RelSpec(hyp_k=1), "syn+hyp2": RelSpec(hyp_k=2),
        "syn+mero": RelSpec(mero=0.5), "syn+der": RelSpec(deriv=0.8), "syn+sim": RelSpec(sim=0.8),
        "allrel": RelSpec(hyp_k=2, mero=0.5, deriv=0.8, sim=0.8)}
NORMS = (("base", False, False), ("fold", False, False), ("porter", False, False), ("snowball", False, False),
         ("lemma", False, False), ("lemma", True, False), ("lemma", False, True), ("lemma", True, True),
         ("first", False, False), ("wsd", False, False), ("usense", False, False), ("lemma+first", False, False),
         ("lemma+usense", False, False),
         # post-hoc (added after seeing WSD pick verb senses for noun tags): noun senses first
         ("wsdn", False, False), ("usensen", False, False))


def norm_name(n, c, a, acr_tag="acr"):
    return n + ("+colloc" if c else "") + (f"+{acr_tag}" if a else "")


def bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> list:
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(axis=1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def user_configs(u: VR.UserData, kit: VR.Kit, dump: dict, acr_tag: str, with_defn: bool,
                 only: re.Pattern | None) -> dict[str, np.ndarray]:
    mats: dict[str, np.ndarray] = {"T": u.T}
    mems = {m["mid"]: m for m in LD.live(dump)}
    K = S.same_key([mems[m]["slot"] for m in u.mids])
    mats["K/slot+T"] = 2.0 * K + u.T
    for n, c, a in NORMS:
        if a and kit.acr is None:
            continue
        nn = norm_name(n, c, a, acr_tag)
        matchers = {}
        if (n, c, a) == ("base", False, False):
            matchers["tagemb"] = ("tagemb", EMB_TAUS)
        if (n, c, a) == ("lemma", False, False):
            for rn, spec in RELS.items():
                for mode in SENSE_MODES:
                    matchers[f"rel:{rn}:{mode}"] = ("rel", (spec, mode))
            for mode in SENSE_MODES:
                matchers[f"gloss:{mode}"] = ("gloss", (mode, GLOSS_TAUS))
            if with_defn:
                matchers["defn:usense"] = ("defn", ("usense", GLOSS_TAUS))
                matchers["defn:first"] = ("defn", ("first", GLOSS_TAUS))
                matchers["llmdef"] = ("llmdef", GLOSS_TAUS)
        if only is not None:
            matchers = {k: v for k, v in matchers.items() if only.search(f"{nn}/{k}")}
            if not only.search(nn) and not matchers:
                continue
        tl = VR.tag_lists(u, kit, n, c, a)
        out = VR.matrices(u, kit, tl, matchers)
        for k, M in out.items():
            name = f"{nn}" if k == "E" else f"{nn}/{k}"
            form = "E" if k == "E" else "S"
            mats[f"{form}/{name}"] = M
            mats[f"H/{name}"] = BETA * M + (1 - BETA) * u.T
    return mats


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=LD.SETS)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--acr", default=None, help="extra acronym table JSON {acronym: [expansions]} (merged with "
                                                 "WordNet's)")
    ap.add_argument("--defn", default=None, help="definitions JSON {tag: definition} for tags not in WordNet")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="regex over config names (debug)")
    a = ap.parse_args(argv)
    t0 = time.time()
    lex = Lexicon.load()
    from tam.models import Embedder
    emb = Embedder()
    dumps = LD.load_dumps(a.set)
    users = list(dumps)
    datas = {}
    texts = set()
    for uid, d in dumps.items():
        mems = LD.live(d)
        texts.update(m["text"] for m in mems)
    assert LD.uncached(emb, sorted(texts)) == 0, "memory texts must be cached"
    tv = LD.embed_map(emb, texts)
    alltags = set()
    for uid, d in dumps.items():
        mems = LD.live(d)
        tags = LD.base_tags(a.set, d)
        datas[uid] = VR.UserData(uid, [m["mid"] for m in mems], [m["text"] for m in mems], tags,
                                 {m["mid"]: tv[m["text"]] for m in mems})
        for ts in tags.values():
            alltags.update(ts)
    # gloss vectors: only cached ones are used (scripts/lex_embed.py)
    syn, _ = LD.reachable_synsets(lex, [a.set], 3)
    syn = sorted(syn)
    gt = [gloss_text(lex, s) for s in syn]
    miss = LD.uncached(emb, gt)
    if miss:
        raise SystemExit(f"{miss} gloss texts not embedded yet: run scripts/lex_embed.py --sets {a.set}")
    gv = emb.embed(gt)
    gvec = {s: gv[i] for i, s in enumerate(syn)}
    tag_vecs = None
    if LD.uncached(emb, sorted(alltags)) == 0:
        tag_vecs = LD.embed_map(emb, alltags)
    else:
        print("tag strings not all embedded: T1's S (tagemb) skipped", flush=True)
    acr_table = acronyms_from_wordnet(lex, lex.upper)
    acr_tag = "acr"
    if a.acr:
        extra = json.loads(Path(a.acr).read_text())
        for k, v in extra.items():
            acr_table.setdefault(k.lower(), [])
            for e in v:
                if e.lower() not in acr_table[k.lower()]:
                    acr_table[k.lower()].append(e.lower())
        acr_tag = "acr2"
    defn_vecs = None
    if a.defn:
        dd = json.loads(Path(a.defn).read_text())
        items = {t: f"{t}: {x}" for t, x in dd.items() if x}
        miss = LD.uncached(emb, list(items.values()))
        print(f"definitions: {len(items)}, {miss} to embed", flush=True)
        dv = emb.embed(list(items.values()), progress=True)
        defn_vecs = {t: dv[i] for i, t in enumerate(items)}
    kit = VR.Kit(lex, gvec, tag_vecs, Acronyms(acr_table, lex), defn_vecs)
    only = re.compile(a.only) if a.only else None

    pairs = LD.pairs_for(a.set, users)
    qv = emb.embed_queries([p.question for p in pairs])
    qvecs = {p.qa_id: qv[i] for i, p in enumerate(pairs)}
    by_user = defaultdict(list)
    for p in pairs:
        by_user[p.user_id].append(p)
    print(f"{a.set}: {len(users)} users, {sum(len(d.mids) for d in datas.values())} memories, {len(pairs)} pairs, "
          f"{len(gvec)} gloss vectors ({time.time() - t0:.0f} s)", flush=True)

    ranks: dict = defaultdict(lambda: defaultdict(list))
    rows = []
    for uid in users:
        u = datas[uid]
        if not by_user[uid]:
            continue
        mats = user_configs(u, kit, dumps[uid], acr_tag, defn_vecs is not None, only)
        om = OM.memories(dumps[uid], "slot")
        assert [m.mid for m in om] == u.mids
        n = len(u.mids)
        tbs = [np.random.default_rng(1000 * s + LD.conv_no(uid)).permutation(n) for s in range(a.seeds)]
        for p in by_user[uid]:
            A = [u.index[m.mid] for m in OM.citing(om, p.side_a)]
            B = [u.index[m.mid] for m in OM.citing(om, p.side_b)]
            covered = bool(A) and bool(B)
            meta = {"qa_id": p.qa_id, "user": uid, "kind": p.kind, "covered": covered, "n_a": len(A),
                    "n_b": len(B), "A": [u.mids[i] for i in A], "B": [u.mids[i] for i in B]}
            if covered:
                sims = np.stack([u.tvec[m] for m in u.mids]) @ qvecs[p.qa_id]
                a_star, b_star = max(A, key=lambda i: sims[i]), max(B, key=lambda i: sims[i])
            rows.append(meta)
            for name, M in mats.items():
                any_, anch = [], []
                for tb in tbs:
                    if not covered:
                        any_.append(math.inf)
                        anch.append(math.inf)
                        continue
                    cache: dict = {}
                    any_.append(EV.pair_rank(M, A, B, tb, cache))
                    anch.append(min(EV.side_rank(M, [a_star], B, tb, cache), EV.side_rank(M, [b_star], A, tb, cache)))
                ranks[name]["any"].append(any_)
                ranks[name]["anchored"].append(anch)
        print(f"  {uid}: {len(by_user[uid])} pairs, {n} memories, {len(mats)} configs ({time.time() - t0:.0f} s)",
              flush=True)

    def table(sel=None):
        idx = [i for i, m in enumerate(rows) if sel is None or sel(m)]
        res = {}
        for name, modes in ranks.items():
            res[name] = {}
            for mode, per_pair in modes.items():
                per_seed = [EV.summarise([per_pair[i][s] for i in idx], KS, nd=None) for s in range(a.seeds)]
                res[name][mode] = EV.mean_summaries(per_seed)
        return res

    odd = lambda m: LD.conv_no(m["user"]) % 2 == 1          # noqa: E731
    pr = {"all": table(), "covered": table(lambda m: m["covered"]),
          "knowledge_update": table(lambda m: m["kind"] == "knowledge_update"),
          "contradiction": table(lambda m: m["kind"] == "contradiction"),
          "dev_odd": table(odd), "test_even": table(lambda m: not odd(m))}
    per_pair = {}
    for name, modes in ranks.items():
        rs = modes["any"]
        per_pair[name] = {"rr": [float(np.mean([1.0 / r if math.isfinite(r) else 0.0 for r in x])) for x in rs],
                          **{f"hit@{k}": [float(np.mean([r <= k for r in x])) for x in rs] for k in KS},
                          "median_rank": [float(np.median(x)) for x in rs]}
    res = {"set": a.set, "users": users, "pairs": len(rows), "covered": sum(m["covered"] for m in rows),
           "seeds": a.seeds, "configs": sorted(ranks), "recall": pr, "per_pair": per_pair, "rows": rows,
           "acr_table_size": len(acr_table), "acr_tag": acr_tag, "gloss_vectors": len(gvec),
           "defn": a.defn, "seconds": round(time.time() - t0, 1)}
    out = Path(a.out) if a.out else ROOT / f"runs/lex/results_{a.set}{'_' + acr_tag if a.acr else ''}" \
                                             f"{'_defn' if a.defn else ''}{'_only' if a.only else ''}.json"
    out.write_text(json.dumps(res, default=float))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")
    base = "H/base"
    for name in sorted(ranks, key=lambda n: -pr["all"][n]["any"]["mrr"])[:25] + [base, "T", "E/base"]:
        r = pr["all"][name]["any"]
        print(f"{name:45s} r@1 {r['r@1']:.3f} r@5 {r['r@5']:.3f} r@10 {r['r@10']:.3f} MRR {r['mrr']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
