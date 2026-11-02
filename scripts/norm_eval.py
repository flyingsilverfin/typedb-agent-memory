"""N2 step 4 (a, b): the relation classifier on the judged Stage 3 links and on BEAM 100K's labelled pairs.

    .venv/bin/python scripts/norm_eval.py [v2]       # -> runs/norm/eval.json (eval_v2.json), prints the tables

(a) Judged links (Phase A, B0, B0.2; each pair in the order said). For supersessions the current rule said
"update" on every one, so its precision is right / n; the classifier's "update" is scored against the verdict
(right = a real update) per source and per wrong-link tag. Conflicts: the classifier's "contradiction" against
the verdict. These labels are the ones the rules were written on: **in-sample**.
(b) BEAM labelled pairs on both store sets: knowledge_update pairs should come out update (or addition),
contradiction pairs contradiction. Three ways to pick the two memories: "question" (each side's memory nearest
the question), "sim" (the cross pair with the most similar sentences), "any" (some cross pair). Odd / even users
reported apart (rules were looked at on odd users' rows).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.norm.data import beam_pairs, judged_pairs, load_store, ordered, user_parity  # noqa: E402
from tam.norm.relate import classify  # noqa: E402
from tam.norm.values import facets  # noqa: E402

SAME_THING_WRONG = {"not-a-change", "same-fact", "other"}
VERSION = "v1"
OUT_OF_CONTRACT = {"different-things", "bad-extraction"}


def judged() -> dict:
    rows = []
    for p in judged_pairs():
        r = classify(facets(p.a), facets(p.b), VERSION)
        rows.append({"pid": p.pid, "source": p.source, "kind": p.kind, "verdict": p.verdict, "tag": p.tag,
                     "label": r.label, "rule": r.rule, "a": p.a["value"], "b": p.b["value"], "user": p.user})
    out = {}
    sup = [r for r in rows if r["kind"] == "supersession"]
    for src in ("phaseA", "b0", "b02", "all"):
        rs = [r for r in sup if src == "all" or r["source"] == src]
        right = [r for r in rs if r["verdict"] == "right"]
        pred = [r for r in rs if r["label"] == "update"]
        tp = [r for r in pred if r["verdict"] == "right"]
        same_wrong = [r for r in rs if r["tag"] in SAME_THING_WRONG]
        ooc = [r for r in rs if r["tag"] in OUT_OF_CONTRACT]
        st = [r for r in rs if r["tag"] not in OUT_OF_CONTRACT]
        st_pred = [r for r in st if r["label"] == "update"]
        out[src] = {"n": len(rs), "right": len(right),
                    "current_rule_precision": round(len(right) / len(rs), 3) if rs else None,
                    "predicted_update": len(pred), "true_update": len(tp),
                    "precision": round(len(tp) / len(pred), 3) if pred else None,
                    "recall": round(len(tp) / len(right), 3) if right else None,
                    "not_a_change_or_same_fact": len(same_wrong),
                    "of_which_called_update": sum(r["label"] == "update" for r in same_wrong),
                    "different_or_bad": len(ooc), "of_which_called_update_ooc": sum(r["label"] == "update" for r in ooc),
                    "same_thing_subset_precision": round(sum(r["verdict"] == "right" for r in st_pred) / len(st_pred), 3)
                    if st_pred else None, "same_thing_subset_n": len(st)}
    out["by_tag"] = Counter((r["tag"] or "right", r["label"]) for r in sup).most_common()
    con = [r for r in rows if r["kind"] == "conflict"]
    out["conflicts"] = {"n": len(con), "right": sum(r["verdict"] == "right" for r in con),
                        "called_contradiction": sum(r["label"] == "contradiction" for r in con),
                        "right_called_contradiction": sum(r["label"] == "contradiction" and r["verdict"] == "right"
                                                          for r in con),
                        "by_tag": Counter((r["tag"] or "right", r["label"]) for r in con).most_common()}
    ext = [r for r in rows if r["kind"] == "extension"]
    out["extensions"] = Counter((r["verdict"], r["label"]) for r in ext).most_common()
    out["rows"] = rows
    return out


def beam() -> dict:
    from tam.models import Embedder
    e = Embedder()
    out = {}
    for s in ("local", "p2"):
        for sel in ("question", "sim"):
            ps = beam_pairs(s, e, sel)
            res = defaultdict(Counter)
            anyres = defaultdict(Counter)
            rows = []
            for p in ps:
                par = user_parity(p.user)
                if not p.a:
                    res[(p.kind, par)]["not covered" if not p.extra["covered"] else "merged"] += 1
                    continue
                r = classify(facets(p.a), facets(p.b), VERSION)
                res[(p.kind, par)][r.label] += 1
                rows.append({"qa": p.pid, "kind": p.kind, "parity": par, "label": r.label, "rule": r.rule,
                             "a": p.a["value"], "b": p.b["value"]})
                if sel == "question":
                    d = load_store(p.store, p.user)
                    labs = set()
                    for x, y in p.extra.get("all_cross", []):
                        a, b = ordered(d["_by_mid"][x], d["_by_mid"][y])
                        labs.add(classify(facets(a), facets(b), VERSION).label)
                    want = {"update", "addition"} if p.kind == "knowledge_update" else {"contradiction"}
                    anyres[(p.kind, par)]["hit" if labs & want else "miss"] += 1
            key = f"{s}/{sel}"
            out[key] = {f"{k}/{par}": dict(v) for (k, par), v in sorted(res.items())}
            if anyres:
                out[f"{s}/any"] = {f"{k}/{par}": dict(v) for (k, par), v in sorted(anyres.items())}
            out[key + "/rows"] = rows
    return out


def summarise_beam(b: dict) -> list[str]:
    lines = []
    for key in sorted(k for k in b if not k.endswith("/rows")):
        tab = b[key]
        for kind, want in (("knowledge_update", ("update", "addition")), ("contradiction", ("contradiction",))):
            for par in ("odd", "even"):
                c = tab.get(f"{kind}/{par}", {})
                n = sum(c.values())
                hit = sum(c.get(w, 0) for w in want) if not key.endswith("/any") else c.get("hit", 0)
                cov = n - c.get("not covered", 0) - c.get("merged", 0)
                lines.append(f"{key:16} {kind:17} {par:4} {hit}/{n} (classified {cov}) {dict(c)}")
    return lines


def main() -> int:
    global VERSION
    if len(sys.argv) > 1:
        VERSION = sys.argv[1]
    j = judged()
    b = beam()
    (ROOT / "runs/norm").mkdir(parents=True, exist_ok=True)
    (ROOT / ("runs/norm/eval.json" if VERSION == "v1" else f"runs/norm/eval_{VERSION}.json")).write_text(json.dumps({"judged": j, "beam": b}, indent=1, default=str),
                                              encoding="utf-8")
    for src in ("phaseA", "b0", "b02", "all"):
        print(src, {k: v for k, v in j[src].items()})
    print("conflicts", j["conflicts"])
    print("extensions", j["extensions"])
    for line in summarise_beam(b):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
