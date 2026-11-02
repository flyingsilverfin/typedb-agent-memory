"""N1 tables: pair recall / MRR per family of lexical variants, the honest odd / even cross-fitted selection, and
paired bootstraps against T1's H, from runs/lex/results_<set>*.json.

    .venv/bin/python scripts/lex_report.py [--files results_b1.json,results_p2.json,results_lme.json]

Writes runs/lex/report.md and runs/lex/report.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.lex import data as LD  # noqa: E402

LEX = ROOT / "runs/lex"
BASE = "H/base"
BASELINES = ("T", "K/slot+T", "E/base", "H/base", "S/base/tagemb@0.8", "H/base/tagemb@0.8", "H/base/tagemb@0.9")
POSTHOC = ("wsdn", "usensen")                 # added after seeing WSD pick verb senses: reported apart


def _pre(n: str) -> bool:
    return not any(p in n for p in POSTHOC)


FAMILIES = {
    "normalisation (H)": lambda n: n.startswith("H/") and "/" not in n[2:] and n != BASE,
    "normalisation (E)": lambda n: n.startswith("E/") and n != "E/base",
    "WordNet relations (H)": lambda n: n.startswith("H/lemma/rel:"),
    "WordNet relations (S)": lambda n: n.startswith("S/lemma/rel:"),
    "gloss embedding (H)": lambda n: n.startswith("H/lemma/gloss:"),
    "gloss embedding (S)": lambda n: n.startswith("S/lemma/gloss:"),
    "gloss + LLM definitions (H)": lambda n: n.startswith("H/lemma/defn:"),
    "LLM definitions for every tag (H)": lambda n: n.startswith("H/lemma/llmdef"),
    "all lexical (H)": lambda n: n.startswith("H/") and n != BASE and "tagemb" not in n,
    "all lexical (E, S, H)": lambda n: n[:2] in ("E/", "S/", "H/") and n not in BASELINES and "tagemb" not in n,
}
FAMILIES = {k: (lambda f: (lambda n: f(n) and _pre(n)))(f) for k, f in FAMILIES.items()}
FAMILIES["post-hoc: noun-first WSD (H)"] = lambda n: n in ("H/wsdn", "H/usensen")


def bootstrap(d: np.ndarray, n: int = 10_000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(axis=1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def pick(rec: dict, names: list[str], split: str) -> str:
    return max(sorted(names), key=lambda n: (rec[split][n]["any"]["mrr"], rec[split][n]["any"]["r@10"],
                                             rec[split][n]["any"]["r@1"]))


def crossfit(res: dict, names: list[str]) -> dict:
    """Choose on odd users, score even users; choose on even, score odd; pool the per-pair values."""
    rec, pp, rows = res["recall"], res["per_pair"], res["rows"]
    c_odd, c_even = pick(rec, names, "dev_odd"), pick(rec, names, "test_even")
    is_odd = np.array([LD.conv_no(m["user"]) % 2 == 1 for m in rows])
    out = {"chosen_on_odd": c_odd, "chosen_on_even": c_even}
    pooled = {}
    for k in ("rr", "hit@1", "hit@5", "hit@10"):
        a = np.array(pp[c_odd][k])
        b = np.array(pp[c_even][k])
        pooled[k] = np.where(is_odd, b, a)          # odd pairs scored by the config chosen on even users
    out["pooled"] = {"r@1": round(float(pooled["hit@1"].mean()), 3), "r@5": round(float(pooled["hit@5"].mean()), 3),
                     "r@10": round(float(pooled["hit@10"].mean()), 3), "mrr": round(float(pooled["rr"].mean()), 3)}
    out["test_even"] = rec["test_even"][c_odd]["any"]
    out["test_odd"] = rec["dev_odd"][c_even]["any"]
    for ref in ("H/base", "T"):
        if ref in pp:
            out[f"vs {ref}"] = {"mrr": bootstrap(pooled["rr"] - np.array(pp[ref]["rr"])),
                                "r@1": bootstrap(pooled["hit@1"] - np.array(pp[ref]["hit@1"]))}
    out["_pooled_rr"] = pooled["rr"].tolist()
    return out


def cluster_bootstrap(d: np.ndarray, clusters: list, n: int = 10_000, seed: int = 0) -> list:
    """Paired difference resampled by cluster (a BEAM question appears in b1 and p2: one cluster)."""
    ids = sorted(set(clusters))
    ix = {c: i for i, c in enumerate(ids)}
    cl = np.array([ix[c] for c in clusters])
    sums = np.bincount(cl, weights=d, minlength=len(ids))
    cnts = np.bincount(cl, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), (n, len(ids)))
    m = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


POOLED = ("H/wsd", "H/wsdn", "H/usensen", "H/porter", "H/lemma+first", "H/lemma+colloc+acr", "H/lemma+colloc+acr2", "H/lemma+acr2",
          "H/lemma/rel:syn:usense", "H/lemma/rel:syn+hyp2:cap3", "H/lemma/rel:allrel:usense",
          "H/lemma/gloss:usense@0.8", "H/lemma/gloss:first@0.75", "H/lemma/defn:usense@0.8",
          "H/lemma/defn:usense@0.85", "H/lemma/llmdef@0.8", "H/lemma/llmdef@0.85", "H/lemma/llmdef@0.9",
          "H/base/tagemb@0.8", "T")


def pooled_section(files: list[str], js: dict) -> list[str]:
    res = [json.loads((LEX / f).read_text()) for f in files if (LEX / f).exists()]
    if len(res) < 2:
        return []
    md = ["## Pooled over the store sets (BEAM b1 + p2 + LongMemEval KU; a BEAM question counts as one cluster)", "",
          "| Configuration | pairs | MRR | H MRR | − H MRR [95%, cluster bootstrap] | − H r@1 [95%] |",
          "| --- | ---: | ---: | ---: | --- | --- |"]
    out = {}
    for n in POOLED:
        have = [r for r in res if n in r["per_pair"]]
        if len(have) != len(res):
            continue
        rr = np.concatenate([np.array(r["per_pair"][n]["rr"]) for r in res])
        h1 = np.concatenate([np.array(r["per_pair"][n]["hit@1"]) for r in res])
        b = np.concatenate([np.array(r["per_pair"]["H/base"]["rr"]) for r in res])
        b1 = np.concatenate([np.array(r["per_pair"]["H/base"]["hit@1"]) for r in res])
        cl = [m["qa_id"] for r in res for m in r["rows"]]
        dm, d1 = cluster_bootstrap(rr - b, cl), cluster_bootstrap(h1 - b1, cl)
        out[n] = {"pairs": len(rr), "mrr": round(float(rr.mean()), 3), "H_mrr": round(float(b.mean()), 3),
                  "diff_mrr": dm, "diff_r@1": d1}
        md.append(f"| {n} | {len(rr)} | {rr.mean():.3f} | {b.mean():.3f} | {dm} | {d1} |")
    # cross-fitted selection pooled: each set's family "all lexical (H)" pooled values
    pooled_rr, base_rr, cl = [], [], []
    for r in res:
        names = [x for x in r["configs"] if FAMILIES["all lexical (H)"](x)]
        cf = crossfit(r, names)
        pooled_rr += cf["_pooled_rr"]
        base_rr += r["per_pair"]["H/base"]["rr"]
        cl += [m["qa_id"] for m in r["rows"]]
    d = np.array(pooled_rr) - np.array(base_rr)
    cb = cluster_bootstrap(d, cl)
    out["crossfit_all_lexical_H"] = {"mrr": round(float(np.mean(pooled_rr)), 3), "diff_mrr": cb}
    md.append(f"| cross-fitted best lexical H (per set, odd/even) | {len(d)} | {np.mean(pooled_rr):.3f} | "
              f"{np.mean(base_rr):.3f} | {cb} | |")
    md.append("")
    js["pooled"] = out
    return md


def fmt(r: dict) -> str:
    return f"{r['r@1']:.3f} | {r['r@5']:.3f} | {r['r@10']:.3f} | {r['mrr']:.3f}"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="results_b1.json,results_p2.json,results_lme.json")
    ap.add_argument("--out", default="report")
    a = ap.parse_args(argv)
    md, js = [], {}
    for fn in a.files.split(","):
        p = LEX / fn
        if not p.exists():
            continue
        res = json.loads(p.read_text())
        rec, pp = res["recall"], res["per_pair"]
        names = res["configs"]
        st = res["set"]
        key = fn.replace("results_", "").replace(".json", "")
        js[key] = {"pairs": res["pairs"], "covered": res["covered"], "families": {}, "baselines": {}}
        md.append(f"## {key}: {len(res['users'])} users, {res['pairs']} pairs ({res['covered']} covered)\n")
        md.append("| Score | r@1 | r@5 | r@10 | MRR | dev odd MRR | test even MRR | KU MRR | CR MRR |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

        def line(n, label=None):
            r = rec["all"][n]["any"]
            ku = rec["knowledge_update"][n]["any"]["mrr"] if rec["knowledge_update"][n]["any"]["n"] else None
            cr = rec["contradiction"][n]["any"]["mrr"] if rec["contradiction"][n]["any"]["n"] else None
            md.append(f"| {label or n} | {fmt(r)} | {rec['dev_odd'][n]['any']['mrr']:.3f} | "
                      f"{rec['test_even'][n]['any']['mrr']:.3f} | {'' if ku is None else f'{ku:.3f}'} | "
                      f"{'' if cr is None else f'{cr:.3f}'} |")
        for n in BASELINES:
            if n in rec["all"]:
                line(n)
                js[key]["baselines"][n] = rec["all"][n]["any"]
        md.append("")
        # every family: best in-sample, cross-fitted, bootstrap
        md.append("| Family | configs | best on all pairs (in-sample) | its MRR | cross-fitted r@1 / r@10 / MRR | "
                  "chosen on odd / on even | cross-fit − H MRR [95%] | cross-fit − H r@1 [95%] |")
        md.append("| --- | ---: | --- | ---: | --- | --- | --- | --- |")
        for fam, f in FAMILIES.items():
            ns = [n for n in names if f(n)]
            if not ns:
                continue
            best = pick(rec, ns, "all")
            cf = crossfit(res, ns)
            js[key]["families"][fam] = {"n": len(ns), "best_in_sample": best,
                                        "best_in_sample_scores": rec["all"][best]["any"],
                                        **{k: v for k, v in cf.items() if not k.startswith("_")}}
            pdx = cf["pooled"]
            md.append(f"| {fam} | {len(ns)} | {best} | {rec['all'][best]['any']['mrr']:.3f} | "
                      f"{pdx['r@1']:.3f} / {pdx['r@10']:.3f} / {pdx['mrr']:.3f} | {cf['chosen_on_odd']} / "
                      f"{cf['chosen_on_even']} | {cf.get('vs H/base', {}).get('mrr')} | "
                      f"{cf.get('vs H/base', {}).get('r@1')} |")
        md.append("")
        # selected single configurations vs H (in-sample bootstraps)
        md.append("| Configuration | r@1 | r@5 | r@10 | MRR | − H MRR [95%] | pairs better / worse (median rank) |")
        md.append("| --- | ---: | ---: | ---: | ---: | --- | --- |")
        sel = [n for n in ("H/fold", "H/porter", "H/snowball", "H/lemma", "H/lemma+colloc", "H/lemma+acr",
                           "H/lemma+acr2", "H/lemma+colloc+acr", "H/first", "H/wsd", "H/usense", "H/lemma+first",
                           "H/lemma+usense", "E/lemma+colloc",
                           "H/lemma/rel:syn:cap3", "H/lemma/rel:syn:usense", "H/lemma/rel:syn+hyp1:usense",
                           "H/lemma/rel:syn+hyp2:cap3", "H/lemma/rel:syn+hyp2:usense",
                           "H/lemma/rel:syn+mero:usense", "H/lemma/rel:syn+der:cap3", "H/lemma/rel:syn+der:usense",
                           "H/lemma/rel:allrel:cap3", "H/lemma/rel:allrel:usense",
                           "H/lemma/gloss:usense@0.8", "H/lemma/gloss:usense@0.85", "H/lemma/gloss:cap3@0.8",
                           "H/lemma/gloss:cap3@0.85", "H/lemma/gloss:first@0.8", "H/lemma/defn:usense@0.8",
                           "H/lemma/defn:usense@0.85", "H/base/tagemb@0.8") if n in rec["all"]]
        for n in sel:
            r = rec["all"][n]["any"]
            d = np.array(pp[n]["rr"]) - np.array(pp[BASE]["rr"])
            mr_n, mr_b = np.array(pp[n]["median_rank"]), np.array(pp[BASE]["median_rank"])
            better, worse = int((mr_n < mr_b).sum()), int((mr_n > mr_b).sum())
            md.append(f"| {n} | {fmt(r)} | {bootstrap(d)} | {better} / {worse} |")
        md.append("")
    md += pooled_section(a.files.split(","), js)
    (LEX / f"{a.out}.md").write_text("\n".join(md) + "\n")
    (LEX / f"{a.out}.json").write_text(json.dumps(js, indent=1, default=float))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
