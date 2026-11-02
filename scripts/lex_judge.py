"""N1: does lexical knowledge help JUDGE "same thing"? AUC of each score between labelled memory pairs judged the
same thing and the rest, on three independent label sets:

* Stage 3's 103 judged links (Phase A, B0, B0.2; T1's precision proxy; 90 share a slot: within-slot discrimination),
* T1's 72 blind top-1 pairs (B1; same / related / unrelated),
* N1's 120 blind top-1 pairs (B1 + LongMemEval; same / related / unrelated).

    .venv/bin/python scripts/lex_judge.py [--acr runs/lex/acronyms.json] [--defn runs/lex/definitions.json]

Writes runs/lex/judge.json. Pseudo-tags (T1's "text") on the Stage 3 stores and B1, real tags on LongMemEval.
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
sys.path.insert(0, str(ROOT / "scripts"))

from tam.lex import data as LD, variants as VR  # noqa: E402
from tam.lex.match import gloss_text  # noqa: E402
from tam.lex.normalize import Acronyms, acronyms_from_wordnet  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402
from tam.tags import derive as D, evaluate as EV  # noqa: E402
import lex_blind as LB  # noqa: E402

SCORES = ["T", "E/base", "H/base", "E/wsd", "H/wsd", "E/lemma+first", "H/lemma+first", "E/lemma+colloc",
          "H/lemma+colloc", "E/lemma+acr", "H/lemma+acr", "S/lemma/gloss:usense@0.85", "H/lemma/gloss:usense@0.85",
          "S/base/tagemb@0.8", "H/base/tagemb@0.8"]
DEFN = ["S/lemma/defn:usense@0.85", "H/lemma/defn:usense@0.85"]


def bootstrap_auc(pos, neg, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    out = []
    for _ in range(n):
        p = pos[rng.integers(0, len(pos), len(pos))]
        q = neg[rng.integers(0, len(neg), len(neg))]
        out.append((p[:, None] > q[None, :]).mean() + 0.5 * (p[:, None] == q[None, :]).mean())
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--acr", default=None)
    ap.add_argument("--defn", default=None)
    a = ap.parse_args(argv)
    lex = Lexicon.load()
    from tam.models import Embedder
    emb = Embedder()
    table = acronyms_from_wordnet(lex, lex.upper)
    if a.acr:
        for k, v in json.loads(Path(a.acr).read_text()).items():
            table.setdefault(k.lower(), [])
            table[k.lower()] += [e.lower() for e in v if e.lower() not in table[k.lower()]]
    defn_vecs = None
    scores = list(SCORES)
    if a.defn:
        dd = json.loads(Path(a.defn).read_text())
        items = {t: f"{t}: {x}" for t, x in dd.items() if x}
        dv = emb.embed(list(items.values()))
        defn_vecs = {t: dv[i] for i, t in enumerate(items)}
        scores += DEFN

    # label sets: (source, store dir, user, a, b, same)
    rows = []
    for x in EV.load_judged_links(ROOT):
        rows.append(("stage3", x.store, x.user, x.a, x.b, x.same))
    k1 = json.loads((ROOT / "runs/tags/blind/key.json").read_text())
    l1 = json.loads((ROOT / "runs/tags/blind/labels.json").read_text())
    for pid, r in k1.items():
        rows.append(("t1_blind", "runs/typed/b1/sample", r["user"], r["a"], r["b"], l1[pid] == "same"))
    k2 = json.loads((ROOT / "runs/lex/blind/key.json").read_text())["pairs"]
    l2 = json.loads((ROOT / "runs/lex/blind/labels.json").read_text())
    for pid, r in k2.items():
        store = "runs/typed/b1/sample" if r["set"] == "b1" else "runs/typed/p2/stores"
        rows.append(("n1_blind", store, r["user"], r["a"], r["b"], l2[pid]["label"] == "same"))

    by_store = defaultdict(list)
    for i, r in enumerate(rows):
        by_store[(r[1], r[2])].append(i)
    vals = {s: [None] * len(rows) for s in scores}
    for (store, uid), idx in by_store.items():
        dump = json.loads((ROOT / store / uid.replace(":", "_") / "store.json").read_text())
        mems = LD.live(dump)
        tags = TG_tags(store, dump)
        tv = LD.embed_map(emb, {m["text"] for m in mems})
        u = VR.UserData(uid, [m["mid"] for m in mems], [m["text"] for m in mems], tags,
                        {m["mid"]: tv[m["text"]] for m in mems})
        lem = sorted({kit_lemma for kit_lemma in _lemmas(lex, tags)})
        syn = set()
        from tam.lex.match import SenseIndex
        from tam.lex.normalize import Collocations
        si = SenseIndex(lex, 3)
        for t in lem:
            syn.update(si.senses(t))
        C = Collocations(lex)
        for m in mems:
            for c in C.find(m["text"]):
                syn.update(si.senses(c))
        syn = sorted(syn)
        gv = emb.embed([gloss_text(lex, s) for s in syn])
        gvec = {s: gv[i] for i, s in enumerate(syn)}
        alltags = sorted({t for ts in tags.values() for t in ts})
        tag_vecs = LD.embed_map(emb, alltags)
        kit = VR.Kit(lex, gvec, tag_vecs, Acronyms(table, lex), defn_vecs)
        for s in scores:
            M = LB.config_matrix(s, u, kit)
            for i in idx:
                _, _, _, ma, mb, _ = rows[i]
                vals[s][i] = float(M[u.index[ma], u.index[mb]])
    out = {}
    for src in ("stage3", "t1_blind", "n1_blind", "all_blind"):
        sel = [i for i, r in enumerate(rows) if (r[0] == src or (src == "all_blind" and r[0] != "stage3"))]
        same = [rows[i][5] for i in sel]
        out[src] = {"n": len(sel), "same": int(sum(same))}
        for s in scores:
            pos = [vals[s][i] for i in sel if rows[i][5]]
            neg = [vals[s][i] for i in sel if not rows[i][5]]
            out[src][s] = {"auc": EV.auc(pos, neg), "ci": bootstrap_auc(pos, neg)}
        print(src, out[src]["n"], out[src]["same"], {s: out[src][s]["auc"] for s in scores})
    (ROOT / "runs/lex/judge.json").write_text(json.dumps(out, indent=1))
    return 0


def TG_tags(store: str, dump: dict) -> dict:
    if "p2" in store:
        return LD.base_tags("p2", dump)
    return D.user_tag_sets(dump, "text")


def _lemmas(lex, tags):
    from tam.lex.normalize import Normaliser
    N = Normaliser(lex)
    for ts in tags.values():
        for t in ts:
            yield N(t, "lemma")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
