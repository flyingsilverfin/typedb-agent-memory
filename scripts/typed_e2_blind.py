"""E2 (docs/E2.md 1.6): update precision of the final variant's links by N2's blind pair rubric, two annotators.

    .venv/bin/python scripts/typed_e2_blind.py make --stores runs/e2/stores/<final> [--diag 30]
    # two annotator agents read runs/e2/blind/rubric.md + pairs_<A|B>.md and write labels_<A|B>.json, then:
    .venv/bin/python scripts/typed_e2_blind.py score

Items: every supersession and conflict of the store set (27 users), a diagnostic stratum of at most 30 family-level
would-be links (pairs in one family but different fine slots that the slot comparison would have linked: the N2 v2
classifier says update or contradiction, the kinds are compatible and the same-thing guard passes), and 10
controls: N2 pairs on which both of N2's annotators agreed. Rendering as N2 (scripts/norm_blind.py): the two
sentences with the dates said and an excerpt of the user message each cites; no keys, values, rules, link kinds or
system names; items shuffled (seed 0) and renamed E001...; each annotator sees all items in their own order.
A supersession is right when labelled update, a conflict when labelled contradiction; stricter of two: right only
when both annotators say so. Everything goes to runs/e2/blind/ (the review files hold dataset text: runs/ only).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tam.bench import stores as ST  # noqa: E402
from tam.typed.resolve import ms_to_datetime  # noqa: E402

OUT = ROOT / "runs/e2/blind"
SEED = 0
LABELS = ("update", "restatement", "addition", "contradiction", "different", "unclear")
RIGHT = {"supersession": "update", "conflict": "contradiction", "family_update": "update",
         "family_contradiction": "contradiction"}

RUBRIC = """# Blind pair review (rubric)

Each item is two statements a memory system wrote about one user: **A was said first, B later.** Under each
statement is an excerpt of the user's own message it was taken from, with the date it was said. Decide how B
relates to A, judging only from what is shown. Use exactly one label:

* **update**: A and B are about the same thing (the same object and the same property of it), and B's value
  replaces A's because something changed: a deadline moved, a count or amount rose or fell, the user switched from X
  to Y, stopped doing X, or did for the first time what A said they had never done.
* **restatement**: the same thing with the same value: B repeats A, or one says it more or less precisely (1.4 s and
  1400 ms; Python 3.11 and 3.11.2); nothing changed.
* **addition**: both hold at once: another instance or occurrence (a second order, another session, a new item of
  a list), or an extra detail that does not replace A.
* **contradiction**: the same thing, but the two cannot both be true and B does not present itself as a change
  (two different values for a fixed fact, or "has done X" and "has never done X" for the same period).
* **different**: A and B are about different things, even if they share words, a unit or a topic: two different
  budgets, trips, problems or documents; a target against a measured result; a plan against what happened.
* **unclear**: what is shown does not let you decide (for example an excerpt does not support its statement).

Be strict: "update" and "contradiction" need the same thing; when in doubt between update and different, look at
whether B's thing is exactly A's thing.

Write a JSON object to the labels file you are given: `{"E001": ["update", "short reason"], ...}`, one entry per
item, every item labelled.
"""


def _said(msgs: dict, m: dict) -> str:
    ts = [msgs[e]["ts"] for e in m.get("evidence", []) if e in msgs and msgs[e].get("ts") is not None]
    if ts:
        return ms_to_datetime(min(ts)).date().isoformat()
    return (m.get("recorded_at") or "?")[:10]


def _render(item: str, user: str, a: dict, b: dict, msgs: dict, excerpt) -> list[str]:
    out = [f"## {item}"]
    for tag, m in (("A (said first)", a), ("B (said later)", b)):
        out.append(f"**{tag}**, said {_said(msgs, m)}: {m['text']}")
        out.append(f"> user message: {excerpt(user, m)}")
    out.append("")
    return out


def family_would_be(d: dict, msgs: dict) -> list[dict]:
    """Pairs in one family and different fine slots that the slot comparison would have linked (diagnostic): for each
    memory B, the earlier memories of its family in other fine slots that were current when B was written (not yet
    superseded by a memory before B), newest first, compatible kinds; the first that tam/norm's v2 classifier calls an
    update, and the first it calls a contradiction, when the same-thing guard passes. Not modelled: memstore's merge
    pre-emption (an identical or equivalent memory of the slot stops any link), which only applies within a slot."""
    from tam.norm.relate import classify
    from tam.norm.values import facets
    from tam.typed import thing as TH
    from tam.typed.memstore import kinds_compatible
    subs = {s["sid"]: s for s in d.get("subjects", [])}
    mems = sorted(d["memories"], key=lambda m: int(m["mid"][3:]))
    user_name = d.get("user_name")

    def fin(m, i):
        said = _said(msgs, m)
        st = m.get("start") or {}
        return {"mid": m["mid"], "value": m["value"], "text": m["text"], "key": m["fact_key"], "slot": m["fact_key"],
                "stated": [said], "upos": i, "add_index": i, "tense": m["tense"],
                "neg": m["polarity"] == "negative", "card": m["card"], "kind": m["kind"],
                "start": {"label": st.get("label") or said, "precision": st.get("precision", "message"),
                          "source": "explicit" if st else "message"}}
    superseded_by = {s["superseded"]: int(s["successor"][3:]) for s in d.get("supersessions", [])}

    def resid(m):
        s = subs.get(m["subject_id"], {})
        return TH.residual(m["text"], s.get("name", ""), m["attribute"], m["value"], user_name)
    out = []
    for j, b in enumerate(mems):
        if not b.get("family"):
            continue
        bn = int(b["mid"][3:])
        cands = [(i, a) for i, a in enumerate(mems[:j]) if a.get("family") == b["family"]
                 and a["fact_key"] != b["fact_key"] and kinds_compatible(a["kind"], b["kind"])
                 and superseded_by.get(a["mid"], 10 ** 9) > bn]
        found = set()
        for i, a in sorted(cands, key=lambda x: -x[0]):
            r = classify(facets(fin(a, i)), facets(fin(b, j)), "v2")
            if r.label in ("update", "contradiction") and r.label not in found and TH.same_thing(resid(a), resid(b)):
                found.add(r.label)
                out.append({"a": a["mid"], "b": b["mid"], "kind": "family_" + r.label, "rule": r.rule})
    return out


def make(a) -> int:
    from norm_blind import excerpt
    src = Path(a.stores)
    src = src if src.is_absolute() else ROOT / src
    dumps = {json.loads(p.read_text())["user_id"]: json.loads(p.read_text()) for p in sorted(src.glob("*/store.json"))}
    msgs = ST.load_messages(dumps.keys())
    items = []
    diag = []
    for u, d in sorted(dumps.items()):
        by = {m["mid"]: m for m in d["memories"]}
        for s in d["supersessions"]:
            items.append(("supersession", u, by[s["superseded"]], by[s["successor"]], s["rule"]))
        for c in d["conflicts"]:
            x, y = sorted([by[c["a"]], by[c["b"]]], key=lambda m: (_said(msgs[u], m), int(m["mid"][3:])))
            items.append(("conflict", u, x, y, c["rule"]))
        for w in family_would_be(d, msgs[u]):
            diag.append((w["kind"], u, by[w["a"]], by[w["b"]], w["rule"]))
    rng = random.Random(SEED)
    pop_diag = len(diag)
    diag = sorted(diag, key=lambda x: (x[1], x[2]["mid"], x[3]["mid"]))
    rng.shuffle(diag)
    diag = diag[:a.diag]
    if len(items) > 150:                                # docs/E2.md 1.6: a sample of 100 stratified by kind and rule
        strata: dict = {}
        for it in sorted(items, key=lambda x: (x[1], x[2]["mid"], x[3]["mid"])):
            strata.setdefault((it[0], it[4]), []).append(it)
        quota = {k: max(1, round(100 * len(v) / len(items))) for k, v in strata.items()}
        items = []
        for k, v in sorted(strata.items()):
            random.Random(SEED).shuffle(v)
            items += v[:quota[k]]
    controls = control_items()
    all_items = [("link",) + it for it in items] + [("diagnostic",) + it for it in diag]
    rng.shuffle(all_items)
    key, blocks = {}, {}
    for n, it in enumerate(all_items, 1):
        stratum, kind, u, x, y, rule = it
        iid = f"E{n:03d}"
        key[iid] = {"stratum": stratum, "kind": kind, "user": u, "a": x["mid"], "b": y["mid"], "rule": rule,
                    "dataset": u.split(":")[0], "family": y.get("family"),
                    "same_fine_slot": x["fact_key"] == y["fact_key"]}
        blocks[iid] = _render(iid, u, x, y, msgs[u], excerpt)
    n0 = len(all_items)
    for k, (cid, label, lines) in enumerate(controls, n0 + 1):
        iid = f"E{k:03d}"
        key[iid] = {"stratum": "control", "kind": "control", "known_label": label, "source": cid}
        blocks[iid] = [f"## {iid}"] + lines + [""]
    ids = list(key)
    # controls were appended last: reshuffle every id's position once more so their place carries no signal
    order = ids[:]
    rng.shuffle(order)
    remap = {old: f"E{i:03d}" for i, old in enumerate(order, 1)}
    key = {remap[k]: v for k, v in key.items()}
    blocks = {remap[k]: [f"## {remap[k]}"] + v[1:] for k, v in blocks.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rubric.md").write_text(RUBRIC, encoding="utf-8")
    for ann, s in (("A", 1), ("B", 2)):
        lst = sorted(key)
        random.Random(s).shuffle(lst)
        lines = [f"# Blind pair review, annotator {ann}: {len(lst)} pairs", ""]
        for iid in lst:
            lines += blocks[iid]
        (OUT / f"pairs_{ann}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps({"stores": str(src.relative_to(ROOT)), "seed": SEED,
                                              "population": {"links": len(items), "diagnostic": pop_diag},
                                              "items": dict(sorted(key.items()))}, indent=1), encoding="utf-8")
    print(json.dumps({"links": Counter(i[0] for i in items), "diagnostic_population": pop_diag,
                      "diagnostic_sampled": len(diag), "controls": len(controls), "items": len(key)}, default=str))
    return 0


def control_items() -> list:
    """10 N2 pairs with agreed labels (shared pairs both annotators labelled alike): 4 update, 2 restatement,
    2 addition, 2 different; their N2 rendering, verbatim."""
    pool = []
    for rnd in ("blind", "blind2"):
        d = ROOT / "runs/norm" / rnd
        key = json.loads((d / "key.json").read_text())
        la = json.loads((d / "labels_A.json").read_text())
        lb = json.loads((d / "labels_B.json").read_text())
        lab = lambda x: x if isinstance(x, str) else x[0]  # noqa: E731
        text = (d / "pairs_A.md").read_text(encoding="utf-8")
        for pid in [p for p in key["assign"]["A"] if p in key["assign"]["B"]]:
            if lab(la[pid]) == lab(lb[pid]) and lab(la[pid]) in ("update", "restatement", "addition", "different"):
                m = re.search(r"^## " + re.escape(pid) + r"\n(.*?)(?=^## |\Z)", text, re.S | re.M)
                lines = [x for x in m.group(1).strip().split("\n") if x.strip()]
                pool.append((f"{rnd}:{pid}", lab(la[pid]), lines))
    rng = random.Random(SEED)
    pool.sort(key=lambda x: x[0])
    rng.shuffle(pool)
    want = {"update": 4, "restatement": 2, "addition": 2, "different": 2}
    out = []
    for c in pool:
        if want.get(c[1], 0) > 0:
            want[c[1]] -= 1
            out.append(c)
    return out


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def score(a) -> int:
    key = json.loads((OUT / "key.json").read_text())["items"]
    labs = {}
    for ann in ("A", "B"):
        raw = json.loads((OUT / f"labels_{ann}.json").read_text())
        labs[ann] = {k: (v if isinstance(v, str) else v[0]).strip().lower() for k, v in raw.items()}
        missing = [k for k in key if k not in labs[ann] or labs[ann][k] not in LABELS]
        if missing:
            raise SystemExit(f"annotator {ann}: {len(missing)} items missing or with an unknown label: {missing[:5]}")
    ids = sorted(key)
    res = {"n_items": len(ids), "agreement": {
        "same_label": sum(labs["A"][k] == labs["B"][k] for k in ids),
        "kappa": kappa([labs["A"][k] for k in ids], [labs["B"][k] for k in ids])}}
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
               "wilson95": wilson(strict, len(ks))}
        for ann in ("A", "B"):
            r = sum(right(k, ann) for k in ks)
            out[f"precision_{ann}"] = round(r / len(ks), 3)
        out["same_decision"] = sum(right(k, "A") == right(k, "B") for k in ks)
        out["kappa_label"] = kappa([labs["A"][k] for k in ks], [labs["B"][k] for k in ks])
        out["labels_stricter"] = Counter(
            labs["A"][k] if not right(k, "A") else labs["B"][k] for k in ks).most_common()
        out["labels_A"] = Counter(labs["A"][k] for k in ks).most_common()
        out["labels_B"] = Counter(labs["B"][k] for k in ks).most_common()
        return out
    link = lambda k: key[k]["stratum"] == "link"  # noqa: E731
    res["links_all"] = block(link)
    res["supersessions"] = block(lambda k: link(k) and key[k]["kind"] == "supersession")
    res["conflicts"] = block(lambda k: link(k) and key[k]["kind"] == "conflict")
    res["links_beam"] = block(lambda k: link(k) and key[k]["dataset"] == "beam_100k")
    res["links_lme"] = block(lambda k: link(k) and key[k]["dataset"] == "longmemeval_s")
    res["by_rule"] = {r: block(lambda k, r=r: link(k) and key[k]["rule"] == r)
                      for r in sorted({key[k]["rule"] for k in ids if link(k)})}
    res["diagnostic_family_links"] = block(lambda k: key[k]["stratum"] == "diagnostic")
    res["bar_update_precision_ge_60"] = res["links_all"]["precision_stricter"] >= 0.60
    res["items"] = {k: dict(key[k], A=labs["A"][k], B=labs["B"][k]) for k in ids}
    (OUT / "scores.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("items", "by_rule")}, indent=1, default=str))
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--stores")
    ap.add_argument("--diag", type=int, default=30)
    a = ap.parse_args(argv)
    return {"make": make, "score": score}[a.step](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
