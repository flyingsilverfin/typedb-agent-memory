"""N1 diagnostics: where do lexical links fall? For every matcher, the share of labelled pairs whose two sides gain
at least one NEW tag link (two different lemma tags linked by the matcher, not already shared exactly), against the
share of all memory pairs of the same users that gain one (the base rate). A matcher can only help pair recall
when its links fall on labelled pairs more often than on random pairs (lift > 1) and on enough of them.

    .venv/bin/python scripts/lex_diag.py --set b1|p2|lme [--acr runs/lex/acronyms.json] [--defn runs/lex/definitions.json]

Writes runs/lex/diag_<set>.json: per matcher {labelled: share, base: share, lift, labelled pairs gaining a link
and the linking tags}.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.lex import data as LD, match as MT, variants as VR  # noqa: E402
from tam.lex.match import RelSpec, gloss_text  # noqa: E402
from tam.lex.normalize import Acronyms, acronyms_from_wordnet, normalise_sets  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402
from tam.onto import metrics as OM  # noqa: E402

REL_M = {"syn": RelSpec(), "hyp1": RelSpec(syn=0.0, hyp_k=1), "hyp2": RelSpec(syn=0.0, hyp_k=2),
         "mero": RelSpec(syn=0.0, mero=0.5), "der": RelSpec(syn=0.0, deriv=0.8), "sim": RelSpec(syn=0.0, sim=0.8)}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=LD.SETS)
    ap.add_argument("--acr", default=None)
    ap.add_argument("--defn", default=None)
    a = ap.parse_args(argv)
    lex = Lexicon.load()
    from tam.models import Embedder
    emb = Embedder()
    dumps = LD.load_dumps(a.set)
    users = list(dumps)
    syn, _ = LD.reachable_synsets(lex, [a.set], 3)
    syn = sorted(syn)
    gv = emb.embed([gloss_text(lex, s) for s in syn])
    gvec = {s: gv[i] for i, s in enumerate(syn)}
    texts = {m["text"] for d in dumps.values() for m in LD.live(d)}
    tv = LD.embed_map(emb, texts)
    alltags = {t for d in dumps.values() for ts in LD.base_tags(a.set, d).values() for t in ts}
    from tam.lex.normalize import Normaliser
    _N = Normaliser(lex)
    lemmas = sorted({_N(t, "lemma") for t in alltags})
    # tagemb (T1's bare-string cosine) on the lemma vocabulary: only when every lemma string is embedded
    tag_vecs = LD.embed_map(emb, lemmas) if LD.uncached(emb, lemmas) == 0 else None
    if tag_vecs is None:
        print("lemma strings not all embedded: tagemb row skipped", flush=True)
    table = acronyms_from_wordnet(lex, lex.upper)
    if a.acr:
        for k, v in json.loads(Path(a.acr).read_text()).items():
            table.setdefault(k.lower(), [])
            table[k.lower()] += [e.lower() for e in v if e.lower() not in table[k.lower()]]
    defn_vecs = None
    if a.defn:
        dd = json.loads(Path(a.defn).read_text())
        items = {t: f"{t}: {x}" for t, x in dd.items() if x}
        dv = emb.embed(list(items.values()))
        defn_vecs = {t: dv[i] for i, t in enumerate(items)}
    kit = VR.Kit(lex, gvec, tag_vecs, Acronyms(table, lex), defn_vecs)
    pairs = LD.pairs_for(a.set, users)
    by_user = defaultdict(list)
    for p in pairs:
        by_user[p.user_id].append(p)

    stats = defaultdict(lambda: {"lab": 0, "lab_n": 0, "base": 0, "base_n": 0, "examples": []})
    for uid in users:
        d = dumps[uid]
        mems = LD.live(d)
        u = VR.UserData(uid, [m["mid"] for m in mems], [m["text"] for m in mems], LD.base_tags(a.set, d),
                        {m["mid"]: tv[m["text"]] for m in mems})
        tl = normalise_sets(u.tags, "lemma", kit.norm)
        vocab = sorted({t for ts in tl.values() for t in ts})
        vix = {t: i for i, t in enumerate(vocab)}
        n = len(u.mids)
        M = np.zeros((n, len(vocab)), dtype=bool)
        for i, m in enumerate(u.mids):
            for t in tl[m]:
                M[i, vix[t]] = True
        Gs = {}
        for mode in ("usense", "cap3"):
            sf = VR.sense_fn(u, kit, tl, mode)
            for rn, spec in REL_M.items():
                Gs[f"wn:{rn}:{mode}"] = MT.relation_G(lex, vocab, sf, spec) > 0.0
            G = MT.gloss_G(vocab, sf, gvec)
            for tau in (0.8, 0.85, 0.9):
                Gs[f"gloss:{mode}@{tau}"] = G >= tau
            if defn_vecs is not None and mode == "usense":
                Gd = MT.gloss_G(vocab, sf, gvec, extra=defn_vecs)
                for tau in (0.8, 0.85, 0.9):
                    Gs[f"defn:{mode}@{tau}"] = Gd >= tau
                Gl = MT.gloss_G(vocab, lambda t: [], {}, extra=defn_vecs)
                for tau in (0.8, 0.85, 0.9):
                    Gs[f"llmdef@{tau}"] = Gl >= tau
        if tag_vecs is not None:
            base_vocab = vocab  # tagemb on lemma tags: embed lemma strings only when cached
            if all(t in tag_vecs for t in base_vocab):
                X = np.stack([tag_vecs[t] for t in base_vocab]).astype(np.float64)
                Ge = X @ X.T
                for tau in (0.8, 0.85, 0.9):
                    Gs[f"tagemb@{tau}"] = Ge >= tau
        # acronym and collocation additions as "links": a canonical tag both memories gain and did not share
        # acronym links count only when the two memories do not already share the tag that yields the acronym
        acr_tags = {m: set(kit.acr.canon(u.tags[m] + tl[m], x)) for m, x in zip(u.mids, u.texts)}
        acr_src = {m: {(c, t) for t in set(u.tags[m]) | set(tl[m]) for c in kit.acr.canon([t])}
                   for m in u.mids}
        col_tags = {m: set(kit.colloc.find(x)) - set(tl[m]) for m, x in zip(u.mids, u.texts)}
        om = OM.memories(d, "slot")
        lab_pairs = []
        for p in by_user[uid]:
            A = [u.index[m.mid] for m in OM.citing(om, p.side_a)]
            B = [u.index[m.mid] for m in OM.citing(om, p.side_b)]
            if A and B:
                lab_pairs.append((p, A, B))
        iu = np.triu_indices(n, 1)
        for name, G in list(Gs.items()) + [("acronym", None), ("collocation", None)]:
            if G is not None:
                Gn = G.copy()
                np.fill_diagonal(Gn, False)
                L = (M.astype(np.int32) @ Gn.astype(np.int32) @ M.T.astype(np.int32)) > 0     # some tag pair linked
                link = L | L.T
            else:
                extra = acr_tags if name == "acronym" else col_tags
                link = np.zeros((n, n), dtype=bool)
                ids = defaultdict(list)
                for i, m in enumerate(u.mids):
                    for t in extra[m]:
                        ids[t].append(i)
                for t, ii in ids.items():
                    for x in ii:
                        for y in ii:
                            if name == "acronym":
                                shared_src = {s for (c, s) in acr_src[u.mids[x]] if c == t} & \
                                             {s for (c, s) in acr_src[u.mids[y]] if c == t}
                                if shared_src:
                                    continue
                            link[x, y] = True
                np.fill_diagonal(link, False)
            st = stats[name]
            st["base"] += int(link[iu].sum())
            st["base_n"] += len(iu[0])
            for p, A, B in lab_pairs:
                hit = [(i, j) for i in A for j in B if i != j and link[i, j]]
                st["lab_n"] += 1
                if hit:
                    st["lab"] += 1
                    i, j = hit[0]
                    if G is not None:
                        ti = [vocab[x] for x in np.flatnonzero(M[i])]
                        tj = [vocab[x] for x in np.flatnonzero(M[j])]
                        why = [(x, y) for x in ti for y in tj if x != y and G[vix[x], vix[y]]][:4]
                    else:
                        extra = acr_tags if name == "acronym" else col_tags
                        why = sorted(extra[u.mids[i]] & extra[u.mids[j]])[:4]
                    if len(st["examples"]) < 40:
                        st["examples"].append({"qa_id": p.qa_id, "a": u.texts[i][:160], "b": u.texts[j][:160],
                                               "why": why})
    out = {}
    for name, st in sorted(stats.items()):
        lab = st["lab"] / st["lab_n"] if st["lab_n"] else 0.0
        base = st["base"] / st["base_n"] if st["base_n"] else 0.0
        out[name] = {"labelled_share": round(lab, 3), "labelled": st["lab"], "labelled_n": st["lab_n"],
                     "base_share": round(base, 4), "lift": round(lab / base, 2) if base else None,
                     "examples": st["examples"]}
        print(f"{name:24s} labelled {st['lab']:3d}/{st['lab_n']} ({lab:.3f})  base {base:.4f}  "
              f"lift {out[name]['lift']}")
    suffix = ("_acr2" if a.acr else "") + ("_defn" if a.defn else "")
    (ROOT / f"runs/lex/diag_{a.set}{suffix}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
