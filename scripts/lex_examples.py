"""N1 examples: the Stage 3 identity failures and a few labelled pairs, ranked under the baselines and the lexical
variants (rank of B in A's neighbour list, ties by the seed-0 order of scripts/lex_eval.py), with the tags that
link them.

    .venv/bin/python scripts/lex_examples.py [--acr runs/lex/acronyms.json] [--defn runs/lex/definitions.json]

Writes runs/lex/examples.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tam.lex import data as LD, variants as VR  # noqa: E402
from tam.lex.match import gloss_text  # noqa: E402
from tam.lex.normalize import Acronyms, acronyms_from_wordnet  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402
from tam.tags import evaluate as EV  # noqa: E402
import lex_blind as LB  # noqa: E402

CASES = [
    ("b1", "beam_100k:conv-1", "mem0244", "mem0193", "never deployed vs deploying on Render.com (contradiction)"),
    ("b1", "beam_100k:conv-1", "mem0141", "mem0148", "dashboard API 300ms vs 250ms (update, same key)"),
    ("b1", "beam_100k:conv-6", "mem0150", "mem0142", "7 mentees vs the 5 women she mentored (labelled update)"),
    ("b1", "beam_100k:conv-11", "mem0136", "mem0146", "never implemented two-factor authentication vs will enable 2FA"),
    ("b1", "beam_100k:conv-11", "mem0106", "mem0138", "implemented two-factor authentication vs review the implementation of 2FA"),
    ("p2", "beam_100k:conv-1", "mem0169", "mem0134", "never deployed vs error deploying to Render.com (contradiction)"),
    ("p2", "beam_100k:conv-1", "mem0031", "mem0112", "homepage response time vs dashboard API response time (different things)"),
    ("p2", "beam_100k:conv-11", "mem0077", "mem0104", "implemented two-factor authentication vs review the implementation of 2FA"),
]
CONFIGS = ("T", "H/base", "H/wsd", "H/lemma+acr", "H/lemma+acr2", "H/lemma/rel:syn+hyp2:usense",
           "H/lemma/gloss:usense@0.85", "H/lemma/defn:usense@0.85", "H/base/tagemb@0.8")


def matrix(name, u, kit):
    if name.startswith("H/lemma/rel:"):
        from tam.lex.match import RelSpec
        spec = {"syn+hyp2": RelSpec(hyp_k=2)}[name.split(":")[1]]
        tl = VR.tag_lists(u, kit, "lemma")
        M = VR.matrices(u, kit, tl, {"r": ("rel", (spec, name.split(":")[2]))})["r"]
        return 0.5 * M + 0.5 * u.T
    if name == "H/lemma+acr2":
        return LB.config_matrix("H/lemma+acr", u, kit)
    return LB.config_matrix(name, u, kit)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--acr", default=None)
    ap.add_argument("--defn", default=None)
    a = ap.parse_args(argv)
    lex = Lexicon.load()
    from tam.models import Embedder
    emb = Embedder()
    lines = ["# N1 examples (rank of B in A's neighbour list / of A in B's)", ""]
    kits = {}
    for st, uid, ma, mb, what in CASES:
        if st not in kits:
            dumps = LD.load_dumps(st)
            syn, _ = LD.reachable_synsets(lex, [st], 3)
            syn = sorted(syn)
            gv = emb.embed([gloss_text(lex, s) for s in syn])
            gvec = {s: gv[i] for i, s in enumerate(syn)}
            table = acronyms_from_wordnet(lex, lex.upper)
            acr_ok = False
            if a.acr:
                for k, v in json.loads(Path(a.acr).read_text()).items():
                    table.setdefault(k.lower(), [])
                    table[k.lower()] += [e.lower() for e in v if e.lower() not in table[k.lower()]]
                acr_ok = True
            defn_vecs = None
            if a.defn:
                dd = json.loads(Path(a.defn).read_text())
                items = {t: f"{t}: {x}" for t, x in dd.items() if x}
                dv = emb.embed(list(items.values()))
                defn_vecs = {t: dv[i] for i, t in enumerate(items)}
            alltags = {t for d in dumps.values() for ts in LD.base_tags(st, d).values() for t in ts}
            tag_vecs = LD.embed_map(emb, alltags) if LD.uncached(emb, sorted(alltags)) == 0 else None
            kits[st] = (dumps, VR.Kit(lex, gvec, tag_vecs, Acronyms(table, lex), defn_vecs), acr_ok)
        dumps, kit, acr_ok = kits[st]
        mems = LD.live(dumps[uid])
        tv = LD.embed_map(emb, {m["text"] for m in mems})
        u = VR.UserData(uid, [m["mid"] for m in mems], [m["text"] for m in mems], LD.base_tags(st, dumps[uid]),
                        {m["mid"]: tv[m["text"]] for m in mems})
        i, j = u.index[ma], u.index[mb]
        tb = np.random.default_rng(LD.conv_no(uid)).permutation(len(u.mids))
        lines += [f"## {st} {uid}: {what}", "", f"* A: {u.texts[i]}  tags {u.tags[ma]}",
                  f"* B: {u.texts[j]}  tags {u.tags[mb]}", "", "| Score | rank of B from A | rank of A from B | value |",
                  "| --- | ---: | ---: | ---: |"]
        for name in CONFIGS:
            if name == "H/lemma+acr2" and not acr_ok:
                continue
            if "defn" in name and not kit.defn_vecs:
                continue
            if "tagemb" in name and not kit.tag_vecs:
                continue
            try:
                M = matrix(name, u, kit)
            except Exception as e:                                  # noqa: BLE001
                lines.append(f"| {name} | error {str(e)[:60]} | | |")
                continue
            ri, rj = EV.ranks(M, i, tb), EV.ranks(M, j, tb)
            lines.append(f"| {name} | {ri[j]:.0f} | {rj[i]:.0f} | {M[i, j]:.3f} |")
        lines.append("")
    (ROOT / "runs/lex/examples.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
