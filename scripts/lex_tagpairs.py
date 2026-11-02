"""N1: which tag pairs does each matcher link, and are they the same thing? Counts per matcher, and a blind sample of
linked tag pairs for an annotator (tag-level precision: does lexical knowledge separate deadline / due date from
allow / open where the bare-word embedding cannot?).

    .venv/bin/python scripts/lex_tagpairs.py stats [--sets b1,p2,lme]
    .venv/bin/python scripts/lex_tagpairs.py make  [--per 30] [--seed 0]       # runs/lex/tagpairs/{items,key}.json
    .venv/bin/python scripts/lex_tagpairs.py score                              # after labels.json exists

Pairs are distinct tags of one user (lemma-normalised; tags that are equal after normalisation are not pairs).
Matchers: WordNet synonyms / hypernyms within 1-2 / meronyms / derivation / similar, with the per-user sense or
the first three senses; gloss-embedding cosine at 0.80 / 0.85 / 0.90; T1's bare tag-string cosine at 0.80 / 0.85 /
0.90; local-LLM definitions (when runs/lex/definitions_oov.json exists).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.lex import data as LD, match as MT, variants as VR  # noqa: E402
from tam.lex.match import RelSpec, gloss_text  # noqa: E402
from tam.lex.normalize import Normaliser, normalise_sets  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402

OUT = ROOT / "runs/lex/tagpairs"
REL_M = {"syn": RelSpec(), "hyp1": RelSpec(syn=0.0, hyp_k=1, lam=0.8), "hyp2": RelSpec(syn=0.0, hyp_k=2, lam=0.8),
         "mero": RelSpec(syn=0.0, mero=0.5), "der": RelSpec(syn=0.0, deriv=0.8), "sim": RelSpec(syn=0.0, sim=0.8)}
TAUS = (0.8, 0.85, 0.9)


def collect(sets: list[str], with_defn: bool = True) -> dict:
    lex = Lexicon.load()
    from tam.models import Embedder
    emb = Embedder()
    N = Normaliser(lex)
    defn_vecs = None
    dp = ROOT / "runs/lex/definitions_oov.json"         # the OOV definitions (BEAM tags), frozen before the WordNet-tag run
    if with_defn and dp.exists():
        dd = json.loads(dp.read_text())
        items = {t: f"{t}: {x}" for t, x in dd.items() if x}
        if LD.uncached(emb, list(items.values())) == 0:
            dv = emb.embed(list(items.values()))
            defn_vecs = {t: dv[i] for i, t in enumerate(items)}
    links: dict[str, dict] = defaultdict(dict)          # matcher -> (a, b) -> example
    vocab_sizes = {}
    for st in sets:
        dumps = LD.load_dumps(st)
        syn, _ = LD.reachable_synsets(lex, [st], 3)
        syn = sorted(syn)
        gv = emb.embed([gloss_text(lex, s) for s in syn])
        gvec = {s: gv[i] for i, s in enumerate(syn)}
        texts = {m["text"] for d in dumps.values() for m in LD.live(d)}
        tv = LD.embed_map(emb, texts)
        alltags = {t for d in dumps.values() for ts in LD.base_tags(st, d).values() for t in ts}
        lemmas = {N(t, "lemma") for t in alltags}
        tag_vecs = LD.embed_map(emb, lemmas) if LD.uncached(emb, sorted(lemmas)) == 0 else None
        kit = VR.Kit(lex, gvec, tag_vecs, None, defn_vecs)
        nv = 0
        for uid, d in dumps.items():
            mems = LD.live(d)
            u = VR.UserData(uid, [m["mid"] for m in mems], [m["text"] for m in mems], LD.base_tags(st, d),
                            {m["mid"]: tv[m["text"]] for m in mems})
            tl = normalise_sets(u.tags, "lemma", N)
            vocab = sorted({t for ts in tl.values() for t in ts})
            nv += len(vocab)
            ex = {}
            for mid, ts in tl.items():
                for t in ts:
                    ex.setdefault(t, mid)
            text_of = dict(zip(u.mids, u.texts))
            mats = {}
            for mode in ("usense", "cap3"):
                sf = VR.sense_fn(u, kit, tl, mode)
                for rn, spec in REL_M.items():
                    mats[f"wn:{rn}:{mode}"] = (MT.relation_G(lex, vocab, sf, spec), 0.01)
                G = MT.gloss_G(vocab, sf, gvec)
                for tau in TAUS:
                    mats[f"gloss:{mode}@{tau}"] = (G, tau)
                if defn_vecs is not None and mode == "usense":
                    Gd = MT.gloss_G(vocab, sf, gvec, extra=defn_vecs)
                    for tau in TAUS:
                        mats[f"defn:{mode}@{tau}"] = (Gd, tau)
                    Gl = MT.gloss_G(vocab, lambda t: [], {}, extra=defn_vecs)
                    for tau in TAUS:
                        mats[f"llmdef@{tau}"] = (Gl, tau)
            if tag_vecs is not None:
                X = np.stack([tag_vecs[t] for t in vocab]).astype(np.float64)
                Ge = X @ X.T
                for tau in TAUS:
                    mats[f"tagemb@{tau}"] = (Ge, tau)
            for name, (G, tau) in mats.items():
                ii, jj = np.nonzero(np.triu(G, 1) >= tau)
                for i, j in zip(ii, jj):
                    a, b = vocab[i], vocab[j]
                    key = (a, b)
                    if key not in links[name]:
                        links[name][key] = {"set": st, "user": uid, "a": a, "b": b, "g": round(float(G[i, j]), 3),
                                            "text_a": text_of[ex[a]], "text_b": text_of[ex[b]]}
        vocab_sizes[st] = nv
    return {"links": links, "vocab_sizes": vocab_sizes}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stats", "make", "score"))
    ap.add_argument("--sets", default="b1,p2,lme")
    ap.add_argument("--per", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output directory (default runs/lex/tagpairs)")
    ap.add_argument("--matchers", default=None, help="regex: sample only these matchers (make)")
    ap.add_argument("--labels", default="labels.json", help="label file in the output directory (score)")
    a = ap.parse_args(argv)
    global OUT
    if a.out:
        OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("stats", "make"):
        c = collect(a.sets.split(","))
        links = c["links"]
        if a.matchers:
            import re as _re
            links = {k: v for k, v in links.items() if _re.search(a.matchers, k)}
        stats = {name: {"pairs": len(v), "by_set": {s: sum(1 for x in v.values() if x["set"] == s)
                                                   for s in a.sets.split(",")}}
                 for name, v in sorted(links.items())}
        (OUT / "stats.json").write_text(json.dumps({"vocab_sizes": c["vocab_sizes"], "matchers": stats}, indent=1))
        for name, s in stats.items():
            print(f"{name:24s} {s['pairs']:7d}  {s['by_set']}")
        if a.cmd == "stats":
            return 0
        rng = random.Random(a.seed)
        chosen: dict[tuple, dict] = {}
        membership: dict[tuple, list] = defaultdict(list)
        for name in sorted(links):
            keys = sorted(links[name])
            rng.shuffle(keys)
            for k in keys[: a.per]:
                chosen.setdefault(k, links[name][k])
        # every sampled pair is scored under every matcher that links it (not only the one it was drawn for)
        for k in chosen:
            for name in links:
                if k in links[name]:
                    membership[k].append(name)
        items = list(chosen.items())
        rng.shuffle(items)
        out_items, key = [], {}
        for i, (k, x) in enumerate(items):
            pid = f"p{i:03d}"
            flip = rng.random() < 0.5
            ta, tb = (x["b"], x["a"]) if flip else (x["a"], x["b"])
            xa, xb = (x["text_b"], x["text_a"]) if flip else (x["text_a"], x["text_b"])
            out_items.append({"id": pid, "tag_1": ta, "context_1": xa, "tag_2": tb, "context_2": xb})
            key[pid] = {"pair": list(k), "set": x["set"], "user": x["user"], "matchers": membership[k],
                        "drawn_for": [n for n in sorted(links) if k in links[n]]}
        # reuse labels of an earlier sample for identical items (same tags, same contexts, either order)
        reuse = {}
        for prev in [p for p in (ROOT / "runs/lex").glob("tagpairs*") if p.is_dir() and p != OUT]:
            if not (prev / "items.json").exists():
                continue
            pit = {x["id"]: x for x in json.loads((prev / "items.json").read_text())}
            for lf in ("labels.json", "labels_b.json"):
                if not (prev / lf).exists():
                    continue
                for pid, v in json.loads((prev / lf).read_text()).items():
                    x = pit[pid]
                    for kk in ((x["tag_1"], x["context_1"], x["tag_2"], x["context_2"]),
                               (x["tag_2"], x["context_2"], x["tag_1"], x["context_1"])):
                        reuse.setdefault(lf, {})[kk] = v
        for lf, table in reuse.items():
            got = {}
            for x in out_items:
                kk = (x["tag_1"], x["context_1"], x["tag_2"], x["context_2"])
                if kk in table:
                    got[x["id"]] = table[kk]
            (OUT / lf.replace(".json", "_reused.json")).write_text(json.dumps(got, indent=1, ensure_ascii=False))
            print(f"{lf}: {len(got)} of {len(out_items)} items reuse an earlier label")
        (OUT / "items.json").write_text(json.dumps(out_items, indent=1, ensure_ascii=False))
        (OUT / "key.json").write_text(json.dumps({"seed": a.seed, "per": a.per, "pairs": key,
                                                  "sampled_from": {n: len(v) for n, v in links.items()}}, indent=1))
        print(f"{len(out_items)} distinct pairs -> {OUT / 'items.json'}")
        return 0
    # score
    key = json.loads((OUT / "key.json").read_text())
    labels = json.loads((OUT / a.labels).read_text())
    lab = {k: v["label"] if isinstance(v, dict) else v for k, v in labels.items()}
    sizes = key["sampled_from"]
    per_draw = key["per"]
    # inclusion probability of a pair: drawn for at least one matcher that links it (independent draws of `per`
    # pairs from each matcher's link set)
    incl = {}
    for pid, k in key["pairs"].items():
        miss = 1.0
        for m in k["matchers"]:
            miss *= 1.0 - min(1.0, per_draw / sizes[m])
        incl[pid] = 1.0 - miss
    cats = ("same", "broader-narrower", "part-whole", "related", "unrelated")
    per = defaultdict(lambda: defaultdict(float))
    raw = defaultdict(lambda: defaultdict(int))
    for pid, k in key["pairs"].items():
        if pid not in lab:
            continue
        for m in k["matchers"]:
            per[m][lab[pid]] += 1.0 / incl[pid]
            raw[m][lab[pid]] += 1
    rows = {}
    from tam.onto.metrics import wilson
    # bootstrap interval of the weighted same share: resample the labelled pairs each matcher links
    items_of = defaultdict(list)
    for pid, k in key["pairs"].items():
        if pid in lab:
            for m in k["matchers"]:
                items_of[m].append((1.0 / incl[pid], lab[pid]))
    rng = np.random.default_rng(0)

    def ci(m, cat):
        w = np.array([x for x, _ in items_of[m]])
        y = np.array([1.0 if l == cat else 0.0 for _, l in items_of[m]])
        idx = rng.integers(0, len(w), (2000, len(w)))
        sh = (w[idx] * y[idx]).sum(1) / w[idx].sum(1)
        return [round(float(np.percentile(sh, 2.5)), 3), round(float(np.percentile(sh, 97.5)), 3)]
    for m in sorted(per):
        w = per[m]
        tot = sum(w.values())
        n = sum(raw[m].values())
        share = {c: round(w.get(c, 0.0) / tot, 3) for c in cats}
        rows[m] = {"linked_pairs": sizes.get(m), "labelled": n, "weighted_share": share,
                   "same_or_kind": round(share["same"] + share["broader-narrower"], 3),
                   "raw_counts": dict(raw[m]), "same_raw_wilson": wilson(raw[m].get("same", 0), n),
                   "same_ci": ci(m, "same"), "unrelated_ci": ci(m, "unrelated")}
        print(f"{m:24s} links {sizes.get(m):6d} labelled {n:3d}  same {share['same']:.2f}  kind "
              f"{share['broader-narrower']:.2f}  part {share['part-whole']:.2f}  related {share['related']:.2f}  "
              f"unrelated {share['unrelated']:.2f}  same CI {rows[m]['same_ci']}")
    (OUT / a.labels.replace("labels", "scores")).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
