"""N2 (c): a blind, stratified sample of same-slot memory pairs for annotator agents, and its scoring.

    .venv/bin/python scripts/norm_blind.py make      # freeze record, sample, review files, key
    .venv/bin/python scripts/norm_blind.py score     # after the annotators wrote labels_<a>.json
    .venv/bin/python scripts/norm_blind.py make2     # round 2 (v1 vs v2), fresh pairs -> runs/norm/blind2/
    .venv/bin/python scripts/norm_blind.py score2

Round 2 (after v2 was written from round 1's errors): fresh same-slot pairs (none of round 1's, same exclusions),
strata by (v1 says update, v2 says update): UU 40, UN 25, NN 25 per store set (v2's updates are a subset of v1's),
180 pairs, the same rubric and annotator set-up (100 each, 20 shared).

Pairs: consecutive memories of one slot variant (tam.norm.data.slot_pairs) of both store sets (local qwen3-30b
extraction of B1; gpt-4o-mini extraction of P2), excluding the three users whose judged links the rules were written
on (beam_100k:conv-1, conv-3, longmemeval_s:q368) and pairs whose normalised values are equal (both the classifier and
the current rule leave those alone). Strata per store set: U = the classifier says update; N = the classifier says
anything else (the current rule supersedes both, since the values differ). 60 + 60 per store set, seeded. The
annotators see the two sentences, when they were said, and an excerpt of the user message each cites; no keys, no
values, no classifier output. Two annotators, 140 pairs each: 120 of their own and 40 shared (agreement).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.norm.data import slot_pairs, user_parity  # noqa: E402
from tam.norm.relate import classify  # noqa: E402
from tam.norm.values import content_tokens, facets  # noqa: E402

OUT = ROOT / "runs/norm/blind"
EXCLUDE = {"beam_100k:conv-1", "beam_100k:conv-3", "longmemeval_s:q368"}
N_PER = 60
SHARED = 40


def freeze_record() -> dict:
    files = ["tam/norm/values.py", "tam/norm/relate.py"]
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16] for f in files}


_msgs: dict = {}


def message_text(user: str, mid: str) -> str:
    if user not in _msgs:
        from tam.onto.run import load_adds
        d = {}
        for a in load_adds(user):
            for m, i in zip(a["messages"], a["_message_ids"]):
                d[i] = m["content"]
        _msgs[user] = d
    base = mid.split("#")[0]
    return _msgs[user].get(mid) or _msgs[user].get(base) or ""


def excerpt(user: str, m: dict, width: int = 420) -> str:
    """The cited message nearest the memory (most shared words), cut to a window around the value or the
    densest stretch of the memory's words."""
    best, best_score = "", -1
    words = content_tokens(m["text"])
    for e in m.get("evidence", [])[:4]:
        t = message_text(user, e)
        sc = len(words & content_tokens(t))
        if sc > best_score:
            best, best_score = t, sc
    t = re.sub(r"```.*?```", " [code] ", best, flags=re.S)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) <= width:
        return t
    val = (m.get("value") or "").strip()
    pos = t.lower().find(val.lower()) if len(val) >= 2 else -1
    if pos < 0:
        toks = [w for w in re.findall(r"\w+", m["text"].lower()) if len(w) > 3]
        hits = [mm.start() for w in toks for mm in re.finditer(re.escape(w), t.lower())]
        pos = sorted(hits)[len(hits) // 2] if hits else 0
    a = max(0, pos - width // 2)
    b = min(len(t), a + width)
    return ("..." if a else "") + t[a:b] + ("..." if b < len(t) else "")


def make(seed: int = 0) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen = []
    pop = {}
    for s in ("local", "p2"):
        strata = defaultdict(list)
        for p in slot_pairs(s):
            if p.user in EXCLUDE or p.a["nvalue"] == p.b["nvalue"]:
                continue
            r = classify(facets(p.a), facets(p.b))
            st = "U" if r.label == "update" else "N"
            strata[st].append((p, r))
        pop[s] = {k: len(v) for k, v in strata.items()}
        for st in ("U", "N"):
            items = sorted(strata[st], key=lambda x: x[0].pid)
            rng.shuffle(items)
            chosen += [(s, st, p, r) for p, r in items[:N_PER]]
    rng.shuffle(chosen)
    key, rows = {}, []
    for i, (s, st, p, r) in enumerate(chosen, 1):
        pid = f"P{i:03d}"
        key[pid] = {"store_set": s, "stratum": st, "pair": p.pid, "user": p.user, "parity": user_parity(p.user),
                    "a": p.a["mid"], "b": p.b["mid"], "label": r.label, "rule": r.rule,
                    "baseline": "update"}
        rows.append((pid, p))
    # two annotators: 120 own + 40 shared each
    ids = [r[0] for r in rows]
    shared = ids[:SHARED]
    rest = ids[SHARED:]
    half = len(rest) // 2
    assign = {"A": shared + rest[:half], "B": shared + rest[half:]}
    by_id = dict(rows)
    for ann, lst in assign.items():
        lst = sorted(lst, key=lambda x: rng.random())
        lines = [f"# Blind pair review, annotator {ann}: {len(lst)} pairs", ""]
        for pid in lst:
            p = by_id[pid]
            lines.append(f"## {pid}")
            for tag, m in (("A (said first)", p.a), ("B (said later)", p.b)):
                lines.append(f"**{tag}**, said {(m.get('stated') or ['?'])[0]}: {m['text']}")
                lines.append(f"> user message: {excerpt(p.user, m)}")
            lines.append("")
        (OUT / f"pairs_{ann}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps({"freeze": freeze_record(), "population": pop, "assign": assign,
                                              "pairs": key}, indent=1), encoding="utf-8")
    print(json.dumps({"population": pop, "sampled": Counter((v["store_set"], v["stratum"]) for v in key.values()).most_common(),
                      "files": [str(OUT / f"pairs_{a}.md") for a in assign]}, default=str, indent=1))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (round((c - h) / d, 3), round((c + h) / d, 3))


def score() -> dict:
    key = json.loads((OUT / "key.json").read_text())
    labs = {}
    for ann in ("A", "B"):
        p = OUT / f"labels_{ann}.json"
        if p.exists():
            labs[ann] = {k: (v[0] if isinstance(v, list) else v["label"] if isinstance(v, dict) else v)
                         for k, v in json.loads(p.read_text()).items()}
    shared = [pid for pid in key["assign"]["A"] if pid in key["assign"]["B"]]
    agree = [pid for pid in shared if pid in labs.get("A", {}) and pid in labs.get("B", {})]
    agree_n = sum(labs["A"][p] == labs["B"][p] for p in agree)
    agree_upd = sum((labs["A"][p] == "update") == (labs["B"][p] == "update") for p in agree)
    # one label per pair: annotator A's on the shared pairs, the stricter of the two for "update" (both must say it)
    final = {}
    for pid in key["pairs"]:
        ls = [labs[a][pid] for a in labs if pid in labs[a]]
        if not ls:
            continue
        if len(ls) == 2 and ls[0] != ls[1]:
            final[pid] = ls[0] if ls[0] != "update" else ls[1]
        else:
            final[pid] = ls[0]
    rows = []
    for pid, k in key["pairs"].items():
        if pid in final:
            rows.append(dict(k, pid=pid, human=final[pid]))
    out = {"n_labelled": len(rows), "agreement": {"shared": len(agree), "same_label": agree_n,
                                                  "same_update_decision": agree_upd},
           "human_labels": Counter(r["human"] for r in rows).most_common()}
    by = defaultdict(list)
    for r in rows:
        by[(r["store_set"], r["stratum"])].append(r)
    strata = {}
    for (s, st), rs in sorted(by.items()):
        n = len(rs)
        upd = sum(r["human"] == "update" for r in rs)
        strata[f"{s}/{st}"] = {"n": n, "human_update": upd, "share_update": round(upd / n, 3) if n else None,
                               "ci": wilson(upd, n), "human_labels": Counter(r["human"] for r in rs).most_common()}
    out["strata"] = strata
    # population-weighted precision / recall of "update" for the classifier and for the current rule
    est = {}
    for s in ("local", "p2"):
        pu, pn = key["population"][s].get("U", 0), key["population"][s].get("N", 0)
        su, sn = strata.get(f"{s}/U"), strata.get(f"{s}/N")
        if not su or not sn:
            continue
        qu, qn = su["human_update"] / su["n"], sn["human_update"] / sn["n"]
        true_u, true_n = pu * qu, pn * qn
        est[s] = {"population_U": pu, "population_N": pn,
                  "classifier_precision": round(qu, 3), "classifier_false_supersession": round(1 - qu, 3),
                  "classifier_recall": round(true_u / (true_u + true_n), 3) if true_u + true_n else None,
                  "baseline_precision": round((true_u + true_n) / (pu + pn), 3),
                  "baseline_false_supersession": round(1 - (true_u + true_n) / (pu + pn), 3),
                  "supersessions_classifier": pu, "supersessions_baseline": pu + pn}
    out["estimates"] = est
    for par in ("odd", "even"):
        rs = [r for r in rows if r["parity"] == par and r["stratum"] == "U"]
        out[f"U_precision_{par}"] = {"n": len(rs), "human_update": sum(r["human"] == "update" for r in rs)}
    out["by_rule_U"] = Counter((r["rule"], r["human"]) for r in rows if r["stratum"] == "U").most_common()
    out["by_label_N"] = Counter((r["label"], r["human"]) for r in rows if r["stratum"] == "N").most_common()
    (OUT / "score.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))
    return out


OUT2 = ROOT / "runs/norm/blind2"
N2 = {"UU": 40, "UN": 25, "NN": 25}


def _final_labels(out: Path, key: dict) -> dict:
    labs = {}
    for ann in ("A", "B"):
        p = out / f"labels_{ann}.json"
        if p.exists():
            labs[ann] = {k: (v[0] if isinstance(v, list) else v) for k, v in json.loads(p.read_text()).items()}
    final = {}
    for pid in key["pairs"]:
        ls = [labs[a][pid] for a in labs if pid in labs[a]]
        if ls:
            final[pid] = (ls[0] if ls[0] != "update" else ls[1]) if len(ls) == 2 and ls[0] != ls[1] else ls[0]
    return labs, final


def make2(seed: int = 1) -> None:
    OUT2.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    k1 = json.loads((OUT / "key.json").read_text())
    used = {v["pair"] for v in k1["pairs"].values()}
    chosen, pop = [], {}
    for s in ("local", "p2"):
        strata = defaultdict(list)
        for p in slot_pairs(s):
            if p.user in EXCLUDE or p.a["nvalue"] == p.b["nvalue"]:
                continue
            fa, fb = facets(p.a), facets(p.b)
            r1, r2 = classify(fa, fb, "v1"), classify(fa, fb, "v2")
            st = ("U" if r1.label == "update" else "N") + ("U" if r2.label == "update" else "N")
            strata[st].append((p, r1, r2))
        pop[s] = {k: len(v) for k, v in strata.items()}
        for st, n in N2.items():
            items = sorted((x for x in strata[st] if x[0].pid not in used), key=lambda x: x[0].pid)
            rng.shuffle(items)
            chosen += [(s, st, p, r1, r2) for p, r1, r2 in items[:n]]
    rng.shuffle(chosen)
    key, rows = {}, []
    for i, (s, st, p, r1, r2) in enumerate(chosen, 1):
        pid = f"Q{i:03d}"
        key[pid] = {"store_set": s, "stratum": st, "pair": p.pid, "user": p.user, "parity": user_parity(p.user),
                    "a": p.a["mid"], "b": p.b["mid"], "v1": r1.label, "v1_rule": r1.rule, "v2": r2.label,
                    "v2_rule": r2.rule}
        rows.append((pid, p))
    ids = [r[0] for r in rows]
    shared, rest = ids[:20], ids[20:]
    half = len(rest) // 2
    assign = {"A": shared + rest[:half], "B": shared + rest[half:]}
    by_id = dict(rows)
    for ann, lst in assign.items():
        lst = sorted(lst, key=lambda x: rng.random())
        lines = [f"# Blind pair review, round 2, annotator {ann}: {len(lst)} pairs", ""]
        for pid in lst:
            p = by_id[pid]
            lines.append(f"## {pid}")
            for tag, m in (("A (said first)", p.a), ("B (said later)", p.b)):
                lines.append(f"**{tag}**, said {(m.get('stated') or ['?'])[0]}: {m['text']}")
                lines.append(f"> user message: {excerpt(p.user, m)}")
            lines.append("")
        (OUT2 / f"pairs_{ann}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT2 / "key.json").write_text(json.dumps({"freeze": freeze_record(), "population": pop, "assign": assign,
                                               "pairs": key}, indent=1), encoding="utf-8")
    print(json.dumps({"population": pop, "sampled": Counter((v["store_set"], v["stratum"])
                                                             for v in key.values()).most_common()}, default=str))


def score2() -> dict:
    key = json.loads((OUT2 / "key.json").read_text())
    labs, final = _final_labels(OUT2, key)
    shared = [p for p in key["assign"]["A"] if p in key["assign"]["B"]]
    agree = [p for p in shared if p in labs.get("A", {}) and p in labs.get("B", {})]
    out = {"n_labelled": len(final),
           "agreement": {"shared": len(agree), "same_label": sum(labs["A"][p] == labs["B"][p] for p in agree),
                         "same_update_decision": sum((labs["A"][p] == "update") == (labs["B"][p] == "update")
                                                     for p in agree)},
           "strata": {}, "estimates": {}}
    for s in ("local", "p2"):
        pop = key["population"][s]
        q, comp = {}, {}
        for st in N2:
            rs = [pid for pid, k in key["pairs"].items() if k["store_set"] == s and k["stratum"] == st and pid in final]
            upd = sum(final[p] == "update" for p in rs)
            q[st] = upd / len(rs) if rs else 0.0
            out["strata"][f"{s}/{st}"] = {"n": len(rs), "population": pop.get(st, 0), "human_update": upd,
                                          "ci": wilson(upd, len(rs)),
                                          "labels": Counter(final[p] for p in rs).most_common()}
            for lab, n in Counter(final[p] for p in rs).items():
                comp.setdefault(lab, {}).setdefault(st, 0.0)
                comp[lab][st] += pop.get(st, 0) * n / len(rs)
        nu = {st: pop.get(st, 0) * q[st] for st in N2}
        all_true = sum(nu.values()) + 0.0       # NN covers v1-not-update (UN is v1 update, v2 not)
        v1_n, v2_n = pop.get("UU", 0) + pop.get("UN", 0), pop.get("UU", 0)
        base_n = sum(pop.values())
        out["estimates"][s] = {
            "current_rule": {"supersessions": base_n, "precision": round(all_true / base_n, 3)},
            "v1": {"supersessions": v1_n, "precision": round((nu["UU"] + nu["UN"]) / v1_n, 3),
                   "recall": round((nu["UU"] + nu["UN"]) / all_true, 3) if all_true else None},
            "v2": {"supersessions": v2_n, "precision": round(nu["UU"] / v2_n, 3),
                   "recall": round(nu["UU"] / all_true, 3) if all_true else None},
            "composition": {lab: {"v1": round(d.get("UU", 0) + d.get("UN", 0)), "v2": round(d.get("UU", 0)),
                                  "current_rule": round(sum(d.values()))} for lab, d in comp.items()}}
        if "NU" in pop:
            out["estimates"][s]["note"] = f"{pop['NU']} pairs where v2 says update and v1 does not (not sampled)"
    out["by_rule"] = Counter((key["pairs"][p]["v2_rule"] if key["pairs"][p]["stratum"] == "UU"
                              else key["pairs"][p]["v1_rule"] + "->" + key["pairs"][p]["v2_rule"], final[p])
                             for p in final if key["pairs"][p]["stratum"] != "NN").most_common()
    (OUT2 / "score.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score", "make2", "score2"])
    a = ap.parse_args(argv)
    {"make": make, "score": score, "make2": make2, "score2": score2}[a.cmd]()


if __name__ == "__main__":
    main(sys.argv[1:])
