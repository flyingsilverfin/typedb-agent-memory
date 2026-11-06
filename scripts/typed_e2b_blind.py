"""E2b (docs/E2B.md 1.6): the fresh blind round on the final variant's links that carry no E2 label.

    .venv/bin/python scripts/typed_e2b_blind.py make --stores runs/e2b/stores/<final> [--also <cf store>,<cf store>]
    # two annotator agents read runs/e2b/blind/{rubric,annotator_prompt}.md + pairs_<A|B>.md and write labels_<A|B>.json
    .venv/bin/python scripts/typed_e2b_blind.py score

Items: every link of the final variant's 27-user replay (supersession R, conflict, succession T) whose pair (user,
text of A, text of B) is not among E2's 104 labelled links (a sample of 100 stratified by tier and rule, seed 0, when
there are more), plus E2's 10 controls (N2 pairs on which both N2 annotators agreed). Rendering, rubric and scoring
are E2's (scripts/typed_e2_blind.py): two sentences with the dates said and an excerpt of each cited user message;
no keys, values, rules, tiers or variant; shuffled (seed 0) and renamed; each annotator sees all items in its own
order. A supersession and a succession are right when labelled update, a conflict when labelled contradiction;
stricter of two. The review files hold dataset text: runs/ only.

`--also`: the cross-fitted stores of the final variant's form (each fold's users replayed with the setting fitted on
the other fold). Their unlabelled supersessions and conflicts are added to the items (an addition to docs/E2B.md 1.6,
made before any fresh label was seen: those links are the held-out part of the bar and would otherwise drop out of the
pooled count). Each item records which stores it came from.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import typed_e2_blind as B2  # noqa: E402
from tam.bench import stores as ST  # noqa: E402

OUT = ROOT / "runs/e2b/blind"
SEED = 0
E1_STORES = ROOT / "runs/e2/stores/slot"
RIGHT = {"supersession": "update", "succession": "update", "conflict": "contradiction"}
PROMPT = """You are an annotator in a blind review. Read the rubric in {rubric} and then label every item in {pairs}.
Each item is two statements a memory system wrote about one user, with the dates they were said and an excerpt of
the user's own message each was taken from. Judge only from what is shown. Use exactly one of the six labels of the
rubric for every item and write a JSON object to {labels}: {{"E001": ["update", "short reason"], ...}}, one entry
per item, every item labelled. Do not look at any other file in the repository, do not look for the source of the
items, and do not try to guess which system or rule produced them.
"""


def labelled_pairs() -> set:
    """E2's 104 labelled links as (user, text of A, text of B), texts from E1's stores."""
    key = json.loads((ROOT / "runs/e2/blind/key.json").read_text())["items"]
    texts = {}
    for p in E1_STORES.glob("*/store.json"):
        d = json.loads(p.read_text())
        texts[d["user_id"]] = {m["mid"]: m["text"] for m in d["memories"]}
    return {(it["user"], texts[it["user"]][it["a"]], texts[it["user"]][it["b"]])
            for it in key.values() if it.get("stratum") == "link"}


def variant_links(src: Path) -> tuple[dict, list]:
    dumps = {}
    items = []
    for p in sorted(src.glob("*/store.json")):
        d = json.loads(p.read_text())
        dumps[d["user_id"]] = d
        by = {m["mid"]: m for m in d["memories"]}
        for s in d["supersessions"]:
            items.append(("supersession", d["user_id"], by[s["superseded"]], by[s["successor"]], s["rule"]))
        for s in d.get("successions", []):
            items.append(("succession", d["user_id"], by[s["predecessor"]], by[s["follower"]], s["rule"]))
        for c in d["conflicts"]:
            msgs = None  # order by said date below, once the messages are loaded
            items.append(("conflict", d["user_id"], by[c["a"]], by[c["b"]], c["rule"]))
    return dumps, items


def make(a) -> int:
    from norm_blind import excerpt
    src = Path(a.stores)
    src = src if src.is_absolute() else ROOT / src
    dumps, items = variant_links(src)
    sources: dict = {}
    extra = []
    for name in [s for s in (a.also or "").split(",") if s]:
        sp = Path(name)
        sp = sp if sp.is_absolute() else ROOT / sp
        d2, it2 = variant_links(sp)
        dumps.update({u: d for u, d in d2.items() if u not in dumps})
        extra.append((sp.name, d2, [i for i in it2 if i[0] in ("supersession", "conflict")]))
    msgs = ST.load_messages(dumps.keys())
    lab = labelled_pairs()

    def order_conflict(kind, u, x, y, rule):
        if kind == "conflict":
            x, y = sorted([x, y], key=lambda m: (B2._said(msgs[u], m), int(m["mid"][3:])))
        return (kind, u, x, y, rule)
    fixed = [order_conflict(*it) for it in items]
    for it in fixed:
        sources.setdefault((it[0], it[1], it[2]["text"], it[3]["text"]), set()).add(src.name)
    for sname, _, its in extra:
        for it in its:
            it = order_conflict(*it)
            k = (it[0], it[1], it[2]["text"], it[3]["text"])
            if k not in sources:
                fixed.append(it)
            sources.setdefault(k, set()).add(sname)
    fresh = [it for it in fixed if (it[1], it[2]["text"], it[3]["text"]) not in lab]
    known = [it for it in fixed if (it[1], it[2]["text"], it[3]["text"]) in lab]
    pop = Counter(it[0] for it in fresh)
    if len(fresh) > 100:                                  # stratified by tier and rule (docs/E2B.md 1.6), seed 0
        strata: dict = {}
        for it in sorted(fresh, key=lambda x: (x[1], x[2]["mid"], x[3]["mid"])):
            strata.setdefault((it[0], it[4]), []).append(it)
        quota = {k: max(1, round(100 * len(v) / len(fresh))) for k, v in strata.items()}
        fresh = []
        for k, v in sorted(strata.items()):
            random.Random(SEED).shuffle(v)
            fresh += v[:quota[k]]
    rng = random.Random(SEED)
    controls = B2.control_items()
    all_items = [("fresh_link",) + it for it in fresh]
    rng.shuffle(all_items)
    key, blocks = {}, {}
    for n, it in enumerate(all_items, 1):
        stratum, kind, u, x, y, rule = it
        iid = f"E{n:03d}"
        key[iid] = {"stratum": stratum, "kind": kind, "user": u, "a": x["mid"], "b": y["mid"], "rule": rule,
                    "dataset": u.split(":")[0],
                    "sources": sorted(sources[(kind, u, x["text"], y["text"])])}
        blocks[iid] = B2._render(iid, u, x, y, msgs[u], excerpt)
    n0 = len(all_items)
    for k, (cid, label, lines) in enumerate(controls, n0 + 1):
        iid = f"E{k:03d}"
        key[iid] = {"stratum": "control", "kind": "control", "known_label": label, "source": cid}
        blocks[iid] = [f"## {iid}"] + lines + [""]
    order = list(key)
    rng.shuffle(order)                                    # controls carry no positional signal
    remap = {old: f"E{i:03d}" for i, old in enumerate(order, 1)}
    key = {remap[k]: v for k, v in key.items()}
    blocks = {remap[k]: [f"## {remap[k]}"] + v[1:] for k, v in blocks.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rubric.md").write_text(B2.RUBRIC, encoding="utf-8")
    for ann, s in (("A", 1), ("B", 2)):
        lst = sorted(key)
        random.Random(s).shuffle(lst)
        lines = [f"# Blind pair review, annotator {ann}: {len(lst)} pairs", ""]
        for iid in lst:
            lines += blocks[iid]
        (OUT / f"pairs_{ann}.md").write_text("\n".join(lines), encoding="utf-8")
        (OUT / f"annotator_prompt_{ann}.md").write_text(PROMPT.format(
            rubric=str(OUT / "rubric.md"), pairs=str(OUT / f"pairs_{ann}.md"), labels=str(OUT / f"labels_{ann}.json")),
            encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps({
        "stores": str(src.relative_to(ROOT)), "seed": SEED,
        "population": {"links_total": len(fixed), "labelled_in_e2": len(known),
                       "unlabelled": dict(pop), "unlabelled_total": sum(pop.values()), "sampled": len(fresh)},
        "items": dict(sorted(key.items()))}, indent=1), encoding="utf-8")
    print(json.dumps({"links_total": len(fixed), "labelled_in_e2": len(known), "unlabelled": dict(pop),
                      "sampled": len(fresh), "controls": len(controls), "items": len(key)}))
    return 0


def score(a) -> int:
    kdata = json.loads((OUT / "key.json").read_text())
    key = kdata["items"]
    labs = {}
    for ann in ("A", "B"):
        raw = json.loads((OUT / f"labels_{ann}.json").read_text())
        labs[ann] = {k: (v if isinstance(v, str) else v[0]).strip().lower() for k, v in raw.items()}
        missing = [k for k in key if k not in labs[ann] or labs[ann][k] not in B2.LABELS]
        if missing:
            raise SystemExit(f"annotator {ann}: {len(missing)} items missing or with an unknown label: {missing[:5]}")
    ids = sorted(key)
    res = {"n_items": len(ids), "population": kdata["population"],
           "agreement": {"same_label": sum(labs["A"][k] == labs["B"][k] for k in ids),
                         "kappa": B2.kappa([labs["A"][k] for k in ids], [labs["B"][k] for k in ids])}}
    ctrl = [k for k in ids if key[k]["stratum"] == "control"]
    res["controls_matched"] = {ann: sum(labs[ann][k] == key[k]["known_label"] for k in ctrl) for ann in labs}
    res["controls_n"] = len(ctrl)

    def right(k, ann):
        return labs[ann][k] == RIGHT[key[k]["kind"]]

    def block(sel) -> dict:
        ks = [k for k in ids if sel(k)]
        if not ks:
            return {"n": 0}
        strict = sum(right(k, "A") and right(k, "B") for k in ks)
        out = {"n": len(ks), "right_stricter": strict, "precision_stricter": round(strict / len(ks), 3),
               "wilson95": B2.wilson(strict, len(ks))}
        for ann in ("A", "B"):
            out[f"precision_{ann}"] = round(sum(right(k, ann) for k in ks) / len(ks), 3)
        out["same_decision"] = sum(right(k, "A") == right(k, "B") for k in ks)
        out["kappa_label"] = B2.kappa([labs["A"][k] for k in ks], [labs["B"][k] for k in ks])
        out["labels_stricter"] = Counter(labs["A"][k] if not right(k, "A") else labs["B"][k] for k in ks).most_common()
        return out
    fresh = lambda k: key[k]["stratum"] == "fresh_link"  # noqa: E731
    res["fresh_all"] = block(fresh)
    res["fresh_headline"] = block(lambda k: fresh(k) and key[k]["kind"] in ("supersession", "conflict"))
    res["fresh_final_headline"] = block(lambda k: fresh(k) and key[k]["kind"] in ("supersession", "conflict")
                                        and "final" in key[k]["sources"])
    res["fresh_cf_headline"] = block(lambda k: fresh(k) and key[k]["kind"] in ("supersession", "conflict")
                                     and any(s.startswith("cf_") for s in key[k]["sources"]))
    for kind in ("supersession", "succession", "conflict"):
        res[f"fresh_{kind}"] = block(lambda k, kind=kind: fresh(k) and key[k]["kind"] == kind)
    res["fresh_by_rule"] = {r: block(lambda k, r=r: fresh(k) and key[k]["rule"] == r)
                            for r in sorted({key[k]["rule"] for k in ids if fresh(k)})}
    res["items"] = {k: dict(key[k], A=labs["A"][k], B=labs["B"][k]) for k in ids}
    (OUT / "scores.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("items", "fresh_by_rule")}, indent=1, default=str))
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--stores")
    ap.add_argument("--also", default="")
    a = ap.parse_args(argv)
    return {"make": make, "score": score}[a.step](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
