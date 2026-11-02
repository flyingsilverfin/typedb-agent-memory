"""N1: blind precision of top-1 neighbours under the best lexical variant against T1's H (and T for reference).

    .venv/bin/python scripts/lex_blind.py make [--sets b1,lme] [--n 40] [--seed 23] [--configs H/wsd]
    # an annotator writes runs/lex/blind/labels.json: {"L001": {"label": "same"|"related"|"unrelated", "reason": ...}}
    .venv/bin/python scripts/lex_blind.py score

For n seeded random memories per store set (spread over users), the top-1 neighbour under each score (ties by the
fixed random order of seed 0 in scripts/lex_eval.py). Items show the two memory texts and the dates they were said;
nothing about tags, scores or which score chose the pair; a pair chosen by several scores is shown once.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.lex import data as LD, variants as VR  # noqa: E402
from tam.lex.match import gloss_text  # noqa: E402
from tam.lex.normalize import Acronyms, acronyms_from_wordnet  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402
from tam.onto.metrics import wilson  # noqa: E402
from tam.tags import score as S  # noqa: E402

OUT = ROOT / "runs/lex/blind"
BASE = ("T", "H/base")


def config_matrix(name: str, u: VR.UserData, kit: VR.Kit) -> np.ndarray:
    """One configuration's n x n score by name (the subset of scripts/lex_eval.py names used here)."""
    if name == "T":
        return u.T
    form, rest = name.split("/", 1)
    parts = rest.split("/", 1)
    norm = parts[0]
    matcher = parts[1] if len(parts) > 1 else None
    colloc = "+colloc" in norm
    acr = "+acr" in norm
    n0 = norm.replace("+colloc", "").replace("+acr2", "").replace("+acr", "")
    tl = VR.tag_lists(u, kit, n0, colloc, acr)
    matchers = {}
    key = "E"
    if matcher:
        kind = matcher.split(":")[0].split("@")[0]
        if kind == "gloss" or kind == "defn":
            mode, tau = matcher.split(":")[1].split("@")
            matchers[f"{kind}:{mode}"] = (kind, (mode, (float(tau),)))
            key = f"{kind}:{mode}@{float(tau)}"
        elif kind == "tagemb":
            tau = float(matcher.split("@")[1])
            matchers["tagemb"] = ("tagemb", (tau,))
            key = f"tagemb@{tau}"
        else:
            raise ValueError(name)
    M = VR.matrices(u, kit, tl, matchers)[key]
    return M if form in ("E", "S") else 0.5 * M + 0.5 * u.T


def make(sets, n, seed, configs, acr_path, defn_path):
    lex = Lexicon.load()
    from tam.models import Embedder
    emb = Embedder()
    rng = random.Random(seed)
    scores = BASE + tuple(configs)
    pairs: dict[tuple, dict] = {}
    texts_of = {}
    for st in sets:
        dumps = LD.load_dumps(st)
        users = list(dumps)
        syn, _ = LD.reachable_synsets(lex, [st], 3)
        syn = sorted(syn)
        gv = emb.embed([gloss_text(lex, s) for s in syn])
        gvec = {s: gv[i] for i, s in enumerate(syn)}
        table = acronyms_from_wordnet(lex, lex.upper)
        if acr_path:
            for k, v in json.loads(Path(acr_path).read_text()).items():
                table.setdefault(k.lower(), [])
                table[k.lower()] += [e.lower() for e in v if e.lower() not in table[k.lower()]]
        defn_vecs = None
        if defn_path:
            dd = json.loads(Path(defn_path).read_text())
            items = {t: f"{t}: {x}" for t, x in dd.items() if x}
            dv = emb.embed(list(items.values()))
            defn_vecs = {t: dv[i] for i, t in enumerate(items)}
        alltags = {t for d in dumps.values() for ts in LD.base_tags(st, d).values() for t in ts}
        tag_vecs = LD.embed_map(emb, alltags) if LD.uncached(emb, sorted(alltags)) == 0 else None
        kit = VR.Kit(lex, gvec, tag_vecs, Acronyms(table, lex), defn_vecs)
        picks = []
        order = users[:]
        mems_of = {u: LD.live(dumps[u]) for u in users}
        while len(picks) < n:
            rng.shuffle(order)
            for u in order:
                if len(picks) >= n:
                    break
                picks.append((u, rng.randrange(len(mems_of[u]))))
        need = sorted({u for u, _ in picks}, key=LD.conv_no)
        tv = LD.embed_map(emb, {m["text"] for u in need for m in mems_of[u]})
        for u in need:
            mems = mems_of[u]
            ud = VR.UserData(u, [m["mid"] for m in mems], [m["text"] for m in mems], LD.base_tags(st, dumps[u]),
                             {m["mid"]: tv[m["text"]] for m in mems})
            mats = {name: config_matrix(name, ud, kit) for name in scores}
            tb = np.random.default_rng(LD.conv_no(u)).permutation(len(ud.mids))
            for (pu, i) in picks:
                if pu != u:
                    continue
                for name in scores:
                    nb = S.neighbours(mats[name], i, 1, tb)
                    if not nb:
                        continue
                    j = nb[0]
                    key = (st, u) + tuple(sorted((ud.mids[i], ud.mids[j])))
                    d = pairs.setdefault(key, {"set": st, "user": u, "a": ud.mids[i], "b": ud.mids[j],
                                               "chosen_by": []})
                    d["chosen_by"].append({"score": name, "query": ud.mids[i],
                                           "value": round(float(mats[name][i, j]), 3)})
            for m in mems:
                texts_of[(st, u, m["mid"])] = (m["text"], (m.get("stated") or [None])[0])
    items, key = [], {}
    rows = list(pairs.values())
    rng.shuffle(rows)
    for k, r in enumerate(rows):
        a = texts_of[(r["set"], r["user"], r["a"])]
        b = texts_of[(r["set"], r["user"], r["b"])]
        if rng.random() < 0.5:
            a, b = b, a
        pid = f"L{k + 1:03d}"
        items.append({"id": pid, "a": a[0], "a_said": a[1], "b": b[0], "b_said": b[1]})
        key[pid] = r
    OUT.mkdir(parents=True, exist_ok=True)
    # reuse labels of an earlier sample for identical items (the same two texts, either order)
    for prev in [p for p in (ROOT / "runs/lex").glob("blind*") if p.is_dir() and p != OUT]:
        if not (prev / "items.json").exists():
            continue
        pit = {x["id"]: x for x in json.loads((prev / "items.json").read_text())}
        for lf in ("labels.json", "labels_b.json"):
            if not (prev / lf).exists():
                continue
            table = {}
            for pid, v in json.loads((prev / lf).read_text()).items():
                x = pit[pid]
                table[(x["a"], x["b"])] = v
                table[(x["b"], x["a"])] = v
            got = {x["id"]: table[(x["a"], x["b"])] for x in items if (x["a"], x["b"]) in table}
            (OUT / lf.replace(".json", "_reused.json")).write_text(json.dumps(got, indent=1, ensure_ascii=False))
            print(f"{prev.name}/{lf}: {len(got)} of {len(items)} items reuse an earlier label")
    (OUT / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    (OUT / "key.json").write_text(json.dumps({"seed": seed, "n": n, "sets": sets, "scores": list(scores),
                                              "pairs": key}, indent=1))
    differ = defaultdict(int)
    for r in rows:
        ch = {c["score"] for c in r["chosen_by"]}
        for name in configs:
            if name in ch and "H/base" not in ch:
                differ[name] += 1
    print(f"{len(sets) * n} memories, {len(items)} distinct pairs -> {OUT / 'items.json'}; top-1 differs from H: "
          f"{dict(differ)}")


def score(labels_file="labels.json"):
    labels = json.loads((OUT / labels_file).read_text())
    lab = {k: (v["label"] if isinstance(v, dict) else v) for k, v in labels.items()}
    k = json.loads((OUT / "key.json").read_text())
    per: dict[str, Counter] = defaultdict(Counter)
    per_set: dict[tuple, Counter] = defaultdict(Counter)
    for pid, r in k["pairs"].items():
        if pid not in lab:
            continue
        for ch in r["chosen_by"]:
            per[ch["score"]][lab[pid]] += 1
            per_set[(ch["score"], r["set"])][lab[pid]] += 1
    out = {}
    for name in k["scores"]:
        c = per[name]
        n = sum(c.values())
        out[name] = {"n": n, **{x: c[x] for x in ("same", "related", "unrelated")},
                     "same_share": round(c["same"] / n, 3) if n else None, "same_wilson": wilson(c["same"], n),
                     "same_or_related_share": round((c["same"] + c["related"]) / n, 3) if n else None,
                     "by_set": {st: dict(per_set[(name, st)]) for st in k["sets"]}}
    out["_labels"] = dict(Counter(lab.values()))
    (OUT / labels_file.replace("labels", "scores")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--sets", default="b1,lme")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--configs", default="H/wsd")
    ap.add_argument("--acr", default=None)
    ap.add_argument("--defn", default=None)
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    global OUT
    if a.out:
        OUT = Path(a.out)
    if a.step == "make":
        make(a.sets.split(","), a.n, a.seed, a.configs.split(","), a.acr, a.defn)
    else:
        score(a.labels)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
