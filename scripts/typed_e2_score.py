"""E2: score the family variants on E0's frozen benchmark per fold, select by cross-fitting (docs/E2.md 1.5), and
report the cross-fitted and final numbers with user-level bootstrap intervals.

    .venv/bin/python scripts/typed_e2_score.py score --variants slot,name80,... [--quiet]  # per fold, B1 and P2 too
    .venv/bin/python scripts/typed_e2_score.py select       # reads selection-fold scores only -> runs/e2/selection.json
    .venv/bin/python scripts/typed_e2_score.py crossfit     # each fold with the variant chosen on the other
    .venv/bin/python scripts/typed_e2_score.py final        # final variant, E1, B1, P2 on all 20 users (+ LME users)
    .venv/bin/python scripts/typed_e2_score.py table        # runs/e2/e2_table.md, runs/e2/metrics.json

The metrics are tam/bench/score.py's (unchanged): score_store on a directory of symlinked user stores. For the
intervals the per-pair ranks and per-label rows are recomputed here with the same code path and checked against
score_store's aggregates (`rows_check` in each score file). No chat-model call; memory texts not yet embedded are
embedded once with the local embedder.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tam.bench import labels as L  # noqa: E402
from tam.bench import stores as ST  # noqa: E402

OUT = ROOT / "runs/e2"
SCORES = OUT / "scores"
SUBSETS = OUT / "subsets"
STORES = OUT / "stores"
ORDER = ["slot", "name80", "name72", "claim85", "name80c85", "head"]
BEAM = [f"beam_100k:conv-{i}" for i in range(1, 21)]
FOLDS = {"odd": [u for u in BEAM if int(u.rsplit("-", 1)[1]) % 2 == 1],
         "even": [u for u in BEAM if int(u.rsplit("-", 1)[1]) % 2 == 0]}
LME = ["longmemeval_s:q368", "longmemeval_s:q393", "longmemeval_s:q404", "longmemeval_s:q411",
       "longmemeval_s:q427", "longmemeval_s:q430", "longmemeval_s:q440"]
BASE_DIRS = {"b1": ROOT / "runs/typed/b1/sample", "p2": ROOT / "runs/typed/p2/stores",
             "e1": ROOT / "runs/e1/v5_final_all"}
PAIR_SCORES = ("K/slot", "T", "H/pseudo", "H/own")
SUBSET_KEYS = ("same_vs_not", "same_vs_not_excl_b1", "same_vs_not_excl_p2", "same_vs_not_excl_b1_p2")
BAR_PAIR = (0.55, 0.65)
N_BOOT, SEED = 2000, 0


def store_dir(name: str) -> Path:
    return BASE_DIRS.get(name) or STORES / name


def subset(src: Path | dict, name: str, users: list[str]) -> Path:
    """runs/e2/subsets/<name>/<user dir> -> the user's store (src: one directory, or user -> directory)."""
    d = SUBSETS / name
    d.mkdir(parents=True, exist_ok=True)
    for p in d.iterdir():
        if p.is_symlink():
            p.unlink()
    for u in users:
        s = (src[u] if isinstance(src, dict) else src) / ST.udir(u)
        if (s / "store.json").exists():
            (d / ST.udir(u)).symlink_to(s.resolve(), target_is_directory=True)
    return d


# ------------------------------------------------------------------------------------------------ per-row metrics
def rows(dumps: dict, vec, seeds: int = 10) -> dict:
    """Per-pair seed-averaged ranks and per-label same-slot rows, by the code path of tam/bench/score.py."""
    from tam.bench import score as SC
    from tam.tags import derive as D
    from tam.tags import evaluate as EV
    from tam.tags import score as S
    from tam.typed import tagged as TG
    rel = [p for p in L.load("relation_pairs")["pairs"] if p["user"] in dumps]
    by_user = defaultdict(list)
    for p in rel:
        by_user[p["user"]].append(p)
    has_tags = any(m.get("tags") for d in dumps.values() for m in d["memories"])
    prow = []
    for u in sorted(by_user, key=SC.user_no):
        d = dumps[u]
        mems = ST.live(d)
        n = len(mems)
        mats = {}
        if n:
            X = np.stack([vec[m["text"]] for m in mems])
            T = X @ X.T
            mats = {"K/slot": S.same_key([m["slot"] for m in mems]), "T": T}
            ps = D.user_tag_sets(d, "text")
            tl = [ps[m["mid"]] for m in mems]
            E = S.exact(S.UserTags(u, [m["mid"] for m in mems], tl, S.idf(tl)))
            mats["H/pseudo"] = 0.5 * E + 0.5 * T
            if has_tags:
                rt = TG.tag_sets(d, "real")
                tl = [rt[m["mid"]] for m in mems]
                E = S.exact(S.UserTags(u, [m["mid"] for m in mems], tl, S.idf(tl)))
                mats["H/own"] = 0.5 * E + 0.5 * T
        tbs = [np.random.default_rng(1000 * s + SC.user_no(u)).permutation(n) for s in range(seeds)]
        for p in by_user[u]:
            A, B = SC._citing(mems, p["side_a"]), SC._citing(mems, p["side_b"])
            covered = bool(A) and bool(B)
            r = {"id": p["id"], "user": u, "dataset": p["dataset"], "kind": p["kind"], "covered": covered}
            for name in PAIR_SCORES:
                if name not in mats and covered:
                    continue
                rs = [EV.pair_rank(mats[name], A, B, tb, {}) if covered else math.inf for tb in tbs]
                r[name] = {"r1": float(np.mean([x <= 1 for x in rs])),
                           "rr": float(np.mean([1.0 / x if math.isfinite(x) else 0.0 for x in rs]))}
            prow.append(r)
    srow = []
    for p in L.load("same_thing")["pairs"]:
        if p["label"] == "disputed" or p["user"] not in dumps:
            continue
        mems = ST.live(dumps[p["user"]])
        j = p["judgments"][0]
        ta = L.anchor_text(j["store"], p["user"], j["a_mid"])
        tb = L.anchor_text(j["store"], p["user"], j["b_mid"])
        X, Y = SC._citing(mems, p["a"]), SC._citing(mems, p["b"])
        if not X or not Y:
            continue
        x, cx = SC._align(mems, X, ta, vec)
        y, cy = SC._align(mems, Y, tb, vec)
        if x == y and len(Y) > 1:
            y, cy = SC._align(mems, [i for i in Y if i != x], tb, vec)
        stores = sorted({jj["store"] for jj in p["judgments"]})
        srow.append({"id": p["id"], "user": p["user"], "same": p["label"] == L.SAME,
                     "pred": x == y or mems[x]["slot"] == mems[y]["slot"],
                     "excl_b1": "b1" not in stores, "excl_p2": "p2" not in stores,
                     "neither": not {"b1", "p2"} & set(stores)})
    return {"pairs": prow, "same": srow}


def pair_agg(prow: list[dict], name: str, dataset: str = "beam_100k") -> dict:
    rs = [r for r in prow if r["dataset"] == dataset]
    if not rs:
        return {"n": 0}
    r1 = [r[name]["r1"] if r["covered"] and name in r else 0.0 for r in rs]
    rr = [r[name]["rr"] if r["covered"] and name in r else 0.0 for r in rs]
    return {"n": len(rs), "r@1": float(np.mean(r1)), "mrr": float(np.mean(rr))}


def pr(srow: list[dict]) -> dict:
    tp = sum(r["pred"] and r["same"] for r in srow)
    fp = sum(r["pred"] and not r["same"] for r in srow)
    fn = sum(not r["pred"] and r["same"] for r in srow)
    tn = sum(not r["pred"] and not r["same"] for r in srow)
    return {"n": len(srow), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "different_kept_apart": tn / (tn + fp) if tn + fp else None}


SUBSET_SEL = {"same_vs_not": lambda r: True, "same_vs_not_excl_b1": lambda r: r["excl_b1"],
              "same_vs_not_excl_p2": lambda r: r["excl_p2"], "same_vs_not_excl_b1_p2": lambda r: r["neither"]}


def bootstrap(R: dict, dumps_volume: dict, users: list[str], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """95% percentile intervals by resampling users with replacement."""
    rng = np.random.default_rng(seed)
    P = defaultdict(list)
    for r in R["pairs"]:
        P[r["user"]].append(r)
    Sm = defaultdict(list)
    for r in R["same"]:
        Sm[r["user"]].append(r)
    acc = defaultdict(list)
    us = [u for u in users]
    for _ in range(n_boot):
        pick = [us[i] for i in rng.integers(0, len(us), len(us))]
        prow = [r for u in pick for r in P[u]]
        srow = [r for u in pick for r in Sm[u]]
        for name in PAIR_SCORES:
            a = pair_agg(prow, name)
            if a["n"]:
                acc[f"{name} r@1"].append(a["r@1"])
                acc[f"{name} mrr"].append(a["mrr"])
        for k, f in SUBSET_SEL.items():
            x = pr([r for r in srow if f(r)])
            for m in ("precision", "recall", "different_kept_apart"):
                if x[m] is not None:
                    acc[f"{k} {m}"].append(x[m])
        mem = sum(dumps_volume[u]["memories"] for u in pick)
        adds = sum(dumps_volume[u]["adds"] for u in pick)
        if adds:
            acc["memories_per_add"].append(mem / adds)
    return {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
            for k, v in acc.items() if v}


def score_one(name: str, src, users: list[str], quiet: bool = False, boot: bool = True) -> dict:
    """score_store on a user subset + rows, a check of the rows against it, intervals."""
    from tam.bench import score as SC
    from tam.models import Embedder
    import typed_e1_score as E1S
    d = subset(src, name, users)
    dumps = ST.load_store_dir(d)
    if set(dumps) != set(users):                        # a missing store would be scored as fewer pairs, not misses
        raise SystemExit(f"{name}: stores missing for {sorted(set(users) - set(dumps))}")
    emb = Embedder()
    res = SC.score_store(d, emb, name=name)
    vec = SC.Vectors(emb)
    vec.need([m["text"] for x in dumps.values() for m in ST.live(x)])
    anchors = []
    for p in L.load("same_thing")["pairs"]:
        if p["user"] in dumps:
            j = p["judgments"][0]
            anchors += [L.anchor_text(j["store"], p["user"], j["a_mid"]),
                        L.anchor_text(j["store"], p["user"], j["b_mid"])]
    vec.need([a for a in anchors if a])
    R = rows(dumps, vec)
    check = {}
    beam = res["pairs"].get("beam_100k", {}).get("all", {})
    for nm in PAIR_SCORES:
        if beam.get(nm):
            a = pair_agg(R["pairs"], nm)
            check[nm] = abs(a["r@1"] - beam[nm]["r@1"]) < 6e-4 and abs(a["mrr"] - beam[nm]["mrr"]) < 6e-4  # 3 d.p.
    for k, f in SUBSET_SEL.items():
        x = pr([r for r in R["same"] if f(r)])
        y = res["slot_agreement"][k]
        check[k] = (x["n"] == y["n"] and all(
            (x[m] is None and y[m] is None) or (x[m] is not None and y[m] is not None and abs(x[m] - y[m]) < 6e-4)
            for m in ("precision", "recall", "different_kept_apart")))
    res["rows_check"] = check
    res["rows_check_ok"] = all(check.values())
    res["same_counts"] = {k: pr([r for r in R["same"] if f(r)]) for k, f in SUBSET_SEL.items()}
    vol = {}
    for u, x in dumps.items():
        vol[u] = {"memories": len(ST.live(x)), "adds": ST.adds_of(u),
                  "families": len({m.get("family") or m["slot"] for m in ST.live(x)}),
                  "fine_slots": len({m.get("fine_slot") or m["slot"] for m in ST.live(x)})}
    res["per_user_volume"] = vol
    res["families_per_user"] = round(float(np.mean([v["families"] for v in vol.values()])), 1) if vol else None
    res["fine_slots_per_user"] = round(float(np.mean([v["fine_slots"] for v in vol.values()])), 1) if vol else None
    srcdir = src if not isinstance(src, dict) else None
    res["tokens_per_add"] = E1S.tokens_per_add(srcdir, users) if srcdir else _tokens_mixed(src, users)
    beam_users = [u for u in users if u.startswith("beam_100k") and u in dumps]
    if boot and beam_users:
        res["ci95_beam"] = bootstrap(R, vol, beam_users)
    res["rows"] = R
    res["users"] = sorted(dumps)
    SCORES.mkdir(parents=True, exist_ok=True)
    (SCORES / f"{name}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    if not quiet:
        print(f"{name}: scored {len(dumps)} users; rows check {res['rows_check_ok']}", flush=True)
    return res


def _tokens_mixed(src: dict, users: list[str]) -> dict:
    import typed_e1_score as E1S
    parts = [E1S.tokens_per_add(src[u], [u]) for u in users]
    adds = sum(p["adds"] for p in parts)
    pt = sum((p["prompt_tokens_per_add"] or 0) * p["adds"] for p in parts)
    ct = sum((p["completion_tokens_per_add"] or 0) * p["adds"] for p in parts)
    return {"adds": adds, "calls": sum(p["calls"] for p in parts),
            "prompt_tokens_per_add": round(pt / adds, 1) if adds else None,
            "completion_tokens_per_add": round(ct / adds, 1) if adds else None}


# ------------------------------------------------------------------------------------------------ steps
def step_score(a) -> int:
    names = [v for v in a.variants.split(",") if v] if a.variants else ORDER
    for fold, users in FOLDS.items():
        for base in ("b1", "p2"):
            if not (SCORES / f"{base}_{fold}.json").exists():
                score_one(f"{base}_{fold}", store_dir(base), users, quiet=a.quiet, boot=False)
        for v in names:
            score_one(f"{v}_{fold}", store_dir(v), users, quiet=a.quiet, boot=False)
    return 0


def fold_view(r: dict) -> dict:
    """The selection-fold numbers the rule reads (rounded as the scorer reports them)."""
    po = r["pairs"]["beam_100k"]["all"].get("H/own") or {}
    sa = r["slot_agreement"]
    return {"H/own r@1": po.get("r@1"), "H/own mrr": po.get("mrr"),
            "recall_excl_b1": sa["same_vs_not_excl_b1"]["recall"], "recall_excl_p2": sa["same_vs_not_excl_p2"]["recall"],
            "kept_excl_b1": sa["same_vs_not_excl_b1"]["different_kept_apart"],
            "kept_excl_p2": sa["same_vs_not_excl_p2"]["different_kept_apart"],
            "families_per_user": r.get("families_per_user")}


def choose(fold: str, variants: list[str]) -> dict:
    """docs/E2.md 1.5 on one selection fold: bars met (0-2), then H/own MRR, mean fair recall, fewer families."""
    load = lambda n: json.loads((SCORES / f"{n}_{fold}.json").read_text())  # noqa: E731
    b1, p2 = fold_view(load("b1")), fold_view(load("p2"))
    keep_b = max(x for x in (b1["kept_excl_b1"], p2["kept_excl_b1"]) if x is not None)
    keep_p = max(x for x in (b1["kept_excl_p2"], p2["kept_excl_p2"]) if x is not None)
    table = []
    for v in variants:
        f = fold_view(load(v))
        pair_ok = (f["H/own r@1"] or 0) >= BAR_PAIR[0] and (f["H/own mrr"] or 0) >= BAR_PAIR[1]
        same_ok = (f["recall_excl_b1"] >= b1["recall_excl_b1"] and f["recall_excl_p2"] >= p2["recall_excl_p2"]
                   and f["kept_excl_b1"] >= keep_b and f["kept_excl_p2"] >= keep_p)
        key = (int(pair_ok) + int(same_ok), f["H/own mrr"] or 0.0,
               (f["recall_excl_b1"] + f["recall_excl_p2"]) / 2, -(f["families_per_user"] or 0), -ORDER.index(v))
        table.append({"variant": v, **f, "pair_bar": pair_ok, "same_bar": same_ok, "bars_met": key[0],
                      "key": list(key)})
    table.sort(key=lambda x: tuple(x["key"]), reverse=True)
    return {"fold": fold, "chosen": table[0]["variant"],
            "baselines": {"b1": b1, "p2": p2, "kept_better_excl_b1": keep_b, "kept_better_excl_p2": keep_p,
                          "recall_b1_excl_b1": b1["recall_excl_b1"], "recall_p2_excl_p2": p2["recall_excl_p2"]},
            "ranking": table}


def step_select(a) -> int:
    variants = [v for v in ORDER if (SCORES / f"{v}_odd.json").exists() and (SCORES / f"{v}_even.json").exists()]
    for v in variants:                                  # every fold file must cover exactly its fold's users
        for f, us in FOLDS.items():
            got = json.loads((SCORES / f"{v}_{f}.json").read_text())["users"]
            if sorted(got) != sorted(us):
                raise SystemExit(f"{v}_{f}: scored on {len(got)} users, not the fold's {len(us)}")
    sel = {"variants": variants, "not_scored": [v for v in ORDER if v not in variants], "rule": "docs/E2.md 1.5",
           "folds": {f: choose(f, variants) for f in FOLDS}}
    sel["report"] = {"odd": sel["folds"]["even"]["chosen"], "even": sel["folds"]["odd"]["chosen"]}
    if sel["folds"]["odd"]["chosen"] == sel["folds"]["even"]["chosen"]:
        sel["final"], sel["final_how"] = sel["folds"]["odd"]["chosen"], "both folds chose it"
    else:
        sel["final"], sel["final_how"] = None, "folds disagree: the rule on all 20 users decides (step final)"
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    for f in FOLDS:
        s = sel["folds"][f]
        print(f"selection fold {f}: chosen {s['chosen']}")
        for r in s["ranking"]:
            print(f"  {r['variant']:10s} bars {r['bars_met']}  H/own r@1 {r['H/own r@1']} MRR {r['H/own mrr']}  "
                  f"recall {r['recall_excl_b1']} / {r['recall_excl_p2']}  kept {r['kept_excl_b1']} / "
                  f"{r['kept_excl_p2']}  families/user {r['families_per_user']}")
        print(f"  baselines: B1 recall {s['baselines']['recall_b1_excl_b1']}, P2 recall "
              f"{s['baselines']['recall_p2_excl_p2']}, kept better {s['baselines']['kept_better_excl_b1']} / "
              f"{s['baselines']['kept_better_excl_p2']}")
    print(f"report odd with {sel['report']['odd']}, even with {sel['report']['even']}; final: {sel['final_how']}")
    return 0


def step_crossfit(a) -> int:
    sel = json.loads((OUT / "selection.json").read_text())
    src = {u: store_dir(sel["report"][f]) for f, us in FOLDS.items() for u in us}
    res = score_one("crossfit", src, BEAM)
    print(json.dumps({"rows_check_ok": res["rows_check_ok"], "report": sel["report"]}))
    return 0


def step_final(a) -> int:
    sel = json.loads((OUT / "selection.json").read_text())
    final = sel.get("final")
    if final is None:                                   # the folds disagree: the same rule on all 20 users
        for v in sel["variants"]:
            if not (SCORES / f"{v}_all.json").exists():
                score_one(f"{v}_all", store_dir(v), BEAM, boot=False)
        for base in ("b1", "p2"):
            if not (SCORES / f"{base}_all.json").exists():
                score_one(f"{base}_all", store_dir(base), BEAM, boot=False)
        c = choose("all", sel["variants"])
        final = c["chosen"]
        sel["final"], sel["final_all20"] = final, c
        (OUT / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    for name, src in (("final_20b", store_dir(final)), ("e1_20b", store_dir("slot")),
                      ("b1_20b", store_dir("b1")), ("p2_20b", store_dir("p2"))):
        score_one(name, src, BEAM)
    for name, src in (("final_lme", store_dir(final)), ("e1_lme", store_dir("slot")), ("p2_lme", store_dir("p2"))):
        score_one(name, src, LME, boot=False)
    print(f"final variant: {final}")
    return 0


# ------------------------------------------------------------------------------------------------ table
def _f3(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def _ci(r: dict, k: str) -> str:
    c = (r.get("ci95_beam") or {}).get(k)
    return f" [{c[0]:.3f}–{c[1]:.3f}]" if c else ""


def _pct(x: dict) -> str:
    if not x or x.get("rate") is None:
        return "–"
    lo, hi = x["ci95"]
    return f"{100 * x['rate']:.0f}% ({x['k']}/{x['n']}; {100 * lo:.0f}–{100 * hi:.0f})"


def _links(src: Path, users: list[str]) -> dict:
    sup = con = 0
    for u in users:
        p = src / ST.udir(u) / "store.json"
        if p.exists():
            d = json.loads(p.read_text())
            sup += len(d.get("supersessions", []))
            con += len(d.get("conflicts", []))
    return {"supersessions": sup, "conflicts": con}


def metrics_of(r: dict) -> dict:
    """The metrics-only view of a score file (no dataset text, no memory text)."""
    b = r["pairs"].get("beam_100k", {}).get("all", {})
    sa = r["slot_agreement"]
    out = {"users": r["volume"]["users"], "adds": r["volume"]["adds"], "memories": r["volume"]["memories"],
           "memories_per_add": r["volume"]["memories_per_add"], "families_per_user": r.get("families_per_user"),
           "fine_slots_per_user": r.get("fine_slots_per_user"), "kinds": r["volume"]["kinds"],
           "tokens_per_add": r.get("tokens_per_add"), "pairs_n": b.get("n"), "pairs_covered": b.get("covered"),
           "pairs": {k: {m: b[k][m] for m in ("r@1", "r@5", "r@10", "mrr")} for k in PAIR_SCORES if b.get(k)},
           "same_thing": {k: {m: sa[k][m] for m in ("n", "same", "same_slot", "precision", "recall",
                                                     "different_kept_apart")} for k in SUBSET_KEYS},
           "request_as_fact_reproduced": r["speech"]["request_as_fact_reproduced"],
           "assertion_kept": r["speech"]["assertion_kept"],
           "attribution_reproduced": r["attribution"]["attribution_reproduced"],
           "memories_with_assistant_only_tokens": r["attribution"]["memories_with_assistant_only_tokens"],
           "number_dropped_from_identity": r["numbers"]["number_dropped_from_identity"],
           "number_dropped_from_text": r["numbers"]["number_dropped_from_text"],
           "ci95": r.get("ci95_beam"), "rows_check_ok": r.get("rows_check_ok")}
    lme = r["pairs"].get("longmemeval_s", {}).get("all")
    if lme:
        out["lme_pairs"] = {"n": lme["n"], "covered": lme["covered"],
                            **{k: {m: lme[k][m] for m in ("r@1", "mrr")} for k in PAIR_SCORES if lme.get(k)}}
    return out


def step_table(a) -> int:
    sel = json.loads((OUT / "selection.json").read_text())
    names = [("B1 (local, v3)", "b1_20b", store_dir("b1")), ("P2 (gpt-4o-mini, v4)", "p2_20b", store_dir("p2")),
             ("E1 v5 (no family)", "e1_20b", store_dir("slot")),
             ("**E2 cross-fitted**", "crossfit", None), (f"E2 final = {sel['final']} (all 20)", "final_20b",
                                                         store_dir(sel["final"]))]
    R = {n: json.loads((SCORES / f"{n}.json").read_text()) for _, n, _ in names}
    links = {n: (_links(src, BEAM) if src else None) for _, n, src in names}
    cf_src = {u: store_dir(sel["report"][f]) for f, us in FOLDS.items() for u in us}
    sup = con = 0
    for u in BEAM:
        d = json.loads((cf_src[u] / ST.udir(u) / "store.json").read_text())
        sup += len(d["supersessions"])
        con += len(d["conflicts"])
    links["crossfit"] = {"supersessions": sup, "conflicts": con}
    L_ = ["| 20 BEAM 100K users (80 pairs) | " + " | ".join(h for h, _, _ in names) + " |",
          "| --- |" + " ---: |" * len(names)]

    def row(label, fn):
        cells = []
        for _, n, _ in names:
            try:
                cells.append(fn(R[n], n))
            except (KeyError, TypeError, IndexError):
                cells.append("–")
        L_.append(f"| {label} | " + " | ".join(cells) + " |")
    v = lambda r: r["volume"]  # noqa: E731
    row("memories; per Add [95%]", lambda r, n: f"{v(r)['memories']}; {v(r)['memories_per_add']}"
        + _ci(r, "memories_per_add"))
    row("identity groups (`slot`) per user; fine slots per user", lambda r, n: f"{v(r)['slots_per_user']}; "
        f"{r.get('fine_slots_per_user')}")
    row("prompt / completion tokens per Add", lambda r, n: f"{r['tokens_per_add']['prompt_tokens_per_add']} / "
        f"{r['tokens_per_add']['completion_tokens_per_add']}")
    row("pairs covered", lambda r, n: str(r["pairs"]["beam_100k"]["all"]["covered"]))
    for sc in ("K/slot", "T", "H/pseudo"):
        row(f"{sc} r@1 / MRR", lambda r, n, sc=sc: " / ".join(_f3(r["pairs"]["beam_100k"]["all"][sc][m])
                                                          for m in ("r@1", "mrr")))
    row("**H/own r@1** [95%]", lambda r, n: _f3(r["pairs"]["beam_100k"]["all"]["H/own"]["r@1"])
        + _ci(r, "H/own r@1"))
    row("**H/own MRR** [95%]", lambda r, n: _f3(r["pairs"]["beam_100k"]["all"]["H/own"]["mrr"])
        + _ci(r, "H/own mrr"))
    for k, lab in (("same_vs_not", "all labels"), ("same_vs_not_excl_b1", "labels not from B1 (fair vs B1)"),
                   ("same_vs_not_excl_p2", "labels not from P2 (fair vs P2)"),
                   ("same_vs_not_excl_b1_p2", "labels from neither (Stage 3 + O1)")):
        row(f"same thing, {lab}: precision / recall / kept apart (n)", lambda r, n, k=k: (
            f"{_f3(r['slot_agreement'][k]['precision'])} / {_f3(r['slot_agreement'][k]['recall'])} / "
            f"{_f3(r['slot_agreement'][k]['different_kept_apart'])} ({r['slot_agreement'][k]['n']})"))
        if k in ("same_vs_not_excl_b1", "same_vs_not_excl_p2"):
            row(f"... {lab}: 95% intervals (precision; recall; kept apart)", lambda r, n, k=k: "; ".join(
                _ci(r, f"{k} {m}").strip() or "–" for m in ("precision", "recall", "different_kept_apart")))
    row("request-as-fact reproduced (E0 c)", lambda r, n: _pct(r["speech"]["request_as_fact_reproduced"]))
    row("assertion kept (E0 c)", lambda r, n: _pct(r["speech"]["assertion_kept"]))
    row("attribution errors reproduced (E0 d)", lambda r, n: _pct(r["attribution"]["attribution_reproduced"]))
    row("memories with assistant-only tokens", lambda r, n: _pct(r["attribution"]["memories_with_assistant_only_tokens"]))
    row("**numbers dropped from identity**", lambda r, n: _pct(r["numbers"]["number_dropped_from_identity"]))
    row("numbers dropped from text", lambda r, n: _pct(r["numbers"]["number_dropped_from_text"]))
    row("supersessions; conflicts", lambda r, n: f"{links[n]['supersessions']}; {links[n]['conflicts']}"
        if links.get(n) else "–")
    table = "\n".join(L_)
    met = {}
    cf = R["crossfit"]
    o = cf["pairs"]["beam_100k"]["all"]["H/own"]
    met["pair"] = {"r@1": o["r@1"], "mrr": o["mrr"], "met": o["r@1"] >= BAR_PAIR[0] and o["mrr"] >= BAR_PAIR[1]}
    sb, sp = cf["slot_agreement"]["same_vs_not_excl_b1"], cf["slot_agreement"]["same_vs_not_excl_p2"]
    bb = R["b1_20b"]["slot_agreement"]["same_vs_not_excl_b1"]
    pp = R["p2_20b"]["slot_agreement"]["same_vs_not_excl_p2"]
    keep_b = max(R["b1_20b"]["slot_agreement"]["same_vs_not_excl_b1"]["different_kept_apart"],
                 R["p2_20b"]["slot_agreement"]["same_vs_not_excl_b1"]["different_kept_apart"])
    keep_p = max(R["b1_20b"]["slot_agreement"]["same_vs_not_excl_p2"]["different_kept_apart"],
                 R["p2_20b"]["slot_agreement"]["same_vs_not_excl_p2"]["different_kept_apart"])
    met["same_recall"] = {"excl_b1": sb["recall"], "b1": bb["recall"], "excl_p2": sp["recall"], "p2": pp["recall"],
                          "met": sb["recall"] >= bb["recall"] and sp["recall"] >= pp["recall"]}
    met["kept_apart"] = {"excl_b1": sb["different_kept_apart"], "better_b": keep_b,
                         "excl_p2": sp["different_kept_apart"], "better_p": keep_p,
                         "met": sb["different_kept_apart"] >= keep_b and sp["different_kept_apart"] >= keep_p}
    bl = OUT / "blind/scores.json"
    if bl.exists():
        b = json.loads(bl.read_text())
        met["update_precision"] = {"precision": b["links_all"]["precision_stricter"], "n": b["links_all"]["n"],
                                   "wilson95": b["links_all"]["wilson95"],
                                   "met": b["links_all"]["precision_stricter"] >= 0.60}
    metrics = {"selection": {k: sel[k] for k in ("report", "final", "final_how") if k in sel},
               "bars": met, "stores": {n: metrics_of(R[n]) for _, n, _ in names},
               "links": links}
    for n in ("final_lme", "e1_lme", "p2_lme"):
        p = SCORES / f"{n}.json"
        if p.exists():
            metrics["stores"][n] = metrics_of(json.loads(p.read_text()))
    for f in FOLDS:
        for v in sel["variants"]:
            p = SCORES / f"{v}_{f}.json"
            if p.exists():
                metrics.setdefault("folds", {}).setdefault(f, {})[v] = fold_view(json.loads(p.read_text()))
    if bl.exists():
        metrics["blind"] = {k: v for k, v in json.loads(bl.read_text()).items() if k != "items"}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n")
    (OUT / "e2_table.md").write_text(table + "\n")
    print(table)
    print(json.dumps(met, indent=1))
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["score", "select", "crossfit", "final", "table"])
    ap.add_argument("--variants")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    return {"score": step_score, "select": step_select, "crossfit": step_crossfit, "final": step_final,
            "table": step_table}[a.step](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
