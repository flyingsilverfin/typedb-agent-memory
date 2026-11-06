"""E2b: pair recall by E0's scorer, TypeDB parity of the timeline functions, and the metrics + table (docs/E2B.md).

    .venv/bin/python scripts/typed_e2b_report.py score      # E0's scorer on the stores -> runs/e2b/scores/*.json
    .venv/bin/python scripts/typed_e2b_report.py parity     # earlier_values / later_values / timeline_heads vs the dumps
    .venv/bin/python scripts/typed_e2b_report.py table      # runs/e2b/metrics.json and runs/e2b/e2b_table.md

Pair recall reuses scripts/typed_e2_score.py's `score_one` (E0's scorer, unchanged; per-pair ranks recomputed and
checked against the scorer's aggregates) with its output directories pointed at runs/e2b. No chat-model call; the
embedder stops the run past 500 uncached texts.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import typed_e2_score as E2S  # noqa: E402
import typed_e2b as RUN  # noqa: E402
import typed_e2b_fit as FIT  # noqa: E402
from tam.bench import stores as ST  # noqa: E402

OUT = ROOT / "runs/e2b"
STORES = OUT / "stores"
SCORES = OUT / "scores"
BEAM = E2S.BEAM
E1_STORES = ROOT / "runs/e2/stores/slot"
E2_BLIND = ROOT / "runs/e2/blind"
FORM_STORES = {"rules": "all_rules", "thing": "final", "change": "all_change", "specific": "all_specific"}


def wilson(k: int, n: int):
    return None if not n else [round(x, 3) for x in __import__("typed_e2_blind").wilson(k, n)]


# ------------------------------------------------------------------------------------------------ pair recall
def step_score(a) -> int:
    import tam.models
    tam.models.Embedder = RUN.CountingEmbedder          # score_one imports Embedder at call time
    E2S.SCORES, E2S.SUBSETS = SCORES, OUT / "subsets"
    names = {"e1_20b": STORES / "e1", "final_20b": STORES / "final", "all_rules_20b": STORES / "all_rules",
             "all_change_20b": STORES / "all_change", "all_specific_20b": STORES / "all_specific",
             "cf_thing_20b": {u: STORES / ("cf_thing_odd" if FIT.fold_of(u) == "odd" else "cf_thing_even")
                              for u in BEAM}}
    for name, src in names.items():
        E2S.score_one(name, src, BEAM)
    print(json.dumps({"uncached_embeddings": RUN.CountingEmbedder.misses}))
    return 0


# ------------------------------------------------------------------------------------------------ parity
def step_parity(a) -> int:
    """The TypeDB functions against the dumps, on the final variant's database (e2b_final)."""
    from tam.typedb import TypeDB
    from tam.typed.registry import sv
    from tam.typed import links as LK
    db = TypeDB()
    dumps = {json.loads(p.read_text())["user_id"]: json.loads(p.read_text()) for p in sorted((STORES / "final").glob("*/store.json"))}
    bad = Counter()
    n = Counter()
    for u, d in dumps.items():
        udir = u.replace(":", "_")
        full = lambda m: f"{udir}:{m}"  # noqa: E731
        pred, foll = {}, {}
        for s in d["successions"]:
            pred.setdefault(s["follower"], set()).add(s["predecessor"])
            foll.setdefault(s["predecessor"], set()).add(s["follower"])

        def closure(m, rel):
            seen, todo = set(), [m]
            while todo:
                x = todo.pop()
                for y in rel.get(x, ()):
                    if y not in seen:
                        seen.add(y)
                        todo.append(y)
            return seen
        involved = sorted(set(pred) | set(foll))
        rest = [m["mid"] for m in d["memories"] if m["mid"] not in involved][:5]
        for m in involved + rest:
            for fn, rel, q in (("earlier_values", pred, LK.Q_EARLIER), ("later_values", foll, LK.Q_LATER)):
                got = sorted(r["id"] for r in db.query(f"e2b_final", q, given_rows=[{"mid": sv(full(m))}]).rows)
                want = sorted(full(x) for x in closure(m, rel))
                n[fn] += 1
                bad[fn] += got != want
        # heads: current memories (not superseded) that no succession gives a follower
        sup = {s["superseded"] for s in d["supersessions"]}
        want_heads = sorted(full(m["mid"]) for m in d["memories"] if m["mid"] not in sup and m["mid"] not in foll)
        q = ("match $sp isa memory_space, has user_key == '%s'; let $m in timeline_heads($sp, 1990-01-01T00:00:00); "
             "$m has memory_id $id; select $id;" % u)
        got = sorted(r["id"] for r in db.query("e2b_final", q).rows)
        n["timeline_heads"] += 1
        bad["timeline_heads"] += got != want_heads
        q2 = ("match $sp isa memory_space, has user_key == '%s'; let $m in current_memories($sp, 1990-01-01T00:00:00); "
              "$m has memory_id $id; select $id;" % u)
        got2 = sorted(r["id"] for r in db.query("e2b_final", q2).rows)
        want_cur = sorted(full(m["mid"]) for m in d["memories"] if m["mid"] not in sup)
        n["current_memories"] += 1
        bad["current_memories"] += got2 != want_cur
    res = {"database": "e2b_final", "users": len(dumps), "checked": dict(n), "mismatches": dict(bad),
           "successions": sum(len(d["successions"]) for d in dumps.values())}
    (OUT / "parity_final.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    return 0 if not sum(bad.values()) else 1


# ------------------------------------------------------------------------------------------------ links
def e2_label_by_text() -> dict:
    """E2's 104 labels as {(user, text A, text B): {"kind", "rule", "right"}}."""
    key = json.loads((E2_BLIND / "key.json").read_text())["items"]
    lab = FIT.load_labels()
    la = {k: (v if isinstance(v, str) else v[0]).strip().lower()
          for k, v in json.loads((E2_BLIND / "labels_A.json").read_text()).items()}
    lb = {k: (v if isinstance(v, str) else v[0]).strip().lower()
          for k, v in json.loads((E2_BLIND / "labels_B.json").read_text()).items()}
    texts = {}
    for p in E1_STORES.glob("*/store.json"):
        d = json.loads(p.read_text())
        texts[d["user_id"]] = {m["mid"]: m["text"] for m in d["memories"]}
    out = {}
    for iid, it in key.items():
        if it.get("stratum") != "link":
            continue
        x = dict(lab[(it["user"], it["a"], it["b"])])
        want = FIT.RIGHT[it["kind"]]
        x["stricter"] = want if (la[iid] == want and lb[iid] == want) else (la[iid] if la[iid] != want else lb[iid])
        out[(it["user"], texts[it["user"]][it["a"]], texts[it["user"]][it["b"]])] = x
    return out


def store_links(src: Path, lab: dict) -> dict:
    """R / conflict / T links of a store with their E2 labels (by text pair): counts, rule table, link set."""
    out = {"R": [], "T": [], "C": []}
    for p in sorted(src.glob("*/store.json")):
        d = json.loads(p.read_text())
        u = d["user_id"]
        by = {m["mid"]: m for m in d["memories"]}
        for tier, rows, ka, kb in (("R", d["supersessions"], "superseded", "successor"),
                                   ("T", d.get("successions", []), "predecessor", "follower"),
                                   ("C", d["conflicts"], "a", "b")):
            for s in rows:
                ta, tb = by[s[ka]]["text"], by[s[kb]]["text"]
                if tier == "C":
                    ta, tb = (ta, tb) if (u, ta, tb) in lab else (tb, ta)
                x = lab.get((u, ta, tb))
                out[tier].append({"user": u, "a": s[ka], "b": s[kb], "rule": s["rule"], "ta": ta, "tb": tb,
                                  "label": None if x is None else x["right"], "dataset": u.split(":")[0],
                                  "stricter": None if x is None else x["stricter"]})
    return out


def tally(rows: list[dict]) -> dict:
    r = sum(1 for x in rows if x["label"] is True)
    w = sum(1 for x in rows if x["label"] is False)
    unl = sum(1 for x in rows if x["label"] is None)
    comp = Counter(x["stricter"] for x in rows if x["label"] is False)
    return {"n": len(rows), "right": r, "wrong": w, "unlabelled": unl,
            "precision_labelled": round(r / (r + w), 3) if r + w else None, "wilson95": wilson(r, r + w),
            "wrong_labels": dict(comp.most_common())}


def pair_row(name: str) -> dict:
    p = SCORES / f"{name}.json"
    if not p.exists():
        return {}
    s = json.loads(p.read_text())
    pr = s["pairs"]["beam_100k"]["all"]["H/own"]
    ci = s.get("ci95_beam", {})
    mem = sum(v["memories"] for v in s["per_user_volume"].values())
    return {"covered": s["pairs"]["beam_100k"]["all"].get("covered"), "r1": pr["r@1"], "mrr": pr["mrr"], "ci_r1": ci.get("H/own r@1"),
            "ci_mrr": ci.get("H/own mrr"), "memories": mem, "rows_check_ok": s.get("rows_check_ok")}


def verdict_precision(p: float, n: int) -> str:
    if p >= 0.60 and n >= 20:
        return "met"
    if p >= 0.60:
        return "met, thin"
    return "not met"


def step_table(a) -> int:
    fit = json.loads((OUT / "fit.json").read_text())
    lab = e2_label_by_text()
    e1l = store_links(STORES / "e1", lab)
    e1_right_pairs = {(x["user"], x["ta"], x["tb"]) for x in e1l["R"] if x["label"] is True}
    e1_wrong_pairs = {(x["user"], x["ta"], x["tb"]) for x in e1l["R"] if x["label"] is False}
    metrics = {"prereg": json.loads((OUT / "prereg.json").read_text()), "fit_check": fit["check"],
               "e1_links": {"R": tally(e1l["R"]), "C": tally(e1l["C"]), "all": tally(e1l["R"] + e1l["C"])}}
    # per store: links, labels, which of E1's right / wrong supersessions retire (R), survive as R or T
    stores = {}
    for name in ("e1", "final", "all_rules", "all_change", "all_specific", "cf_thing_odd", "cf_thing_even"):
        src = STORES / name
        if not src.exists():
            continue
        L = store_links(src, lab)
        R = {(x["user"], x["ta"], x["tb"]) for x in L["R"]}
        T = {(x["user"], x["ta"], x["tb"]) for x in L["T"]}
        stores[name] = {"R": tally(L["R"]), "T": tally(L["T"]), "C": tally(L["C"]),
                        "e1_right_retire": len(e1_right_pairs & R), "e1_right_as_R_or_T": len(e1_right_pairs & (R | T)),
                        "e1_wrong_still_retire": len(e1_wrong_pairs & R),
                        "R_by_rule": {r: tally([x for x in L["R"] if x["rule"] == r]) for r in sorted({x["rule"] for x in L["R"]})}}
    metrics["stores"] = stores
    metrics["pair"] = {n: pair_row(n) for n in ("e1_20b", "final_20b", "cf_thing_20b", "all_rules_20b", "all_change_20b",
                                               "all_specific_20b")}
    # memory sets against E1's (20 BEAM users)
    same = {}
    for name in ("final", "all_rules", "all_change", "all_specific", "cf_thing_odd", "cf_thing_even"):
        src = STORES / name
        if not src.exists():
            continue
        diff = []
        for p in sorted(src.glob("*/store.json")):
            d = json.loads(p.read_text())
            r = json.loads((STORES / "e1" / p.parent.name / "store.json").read_text())
            f = lambda m: (m["mid"], m["text"], tuple(m["evidence"]), m["slot"], m["kind"], m["value"])  # noqa: E731
            if [f(m) for m in d["memories"]] != [f(m) for m in r["memories"]]:
                diff.append(d["user_id"])
        same[name] = {"users_with_other_memories": diff}
    metrics["memory_sets_vs_e1"] = same
    # cross-fitted numbers per form (E1 trajectory, docs/E2B.md 1.4) and the final variant's pooled bar
    cf = {}
    for form, r in fit["forms"].items():
        c = r["crossfit"]
        R_n = c["r_right"] + c["r_wrong"]
        cf[form] = {"settings_by_design_fold": {k: r["design"][k]["label"] for k in ("odd", "even")},
                    "heldout_R": c, "precision_R": round(c["r_right"] / R_n, 3) if R_n else None,
                    "wilson95_R": wilson(c["r_right"], R_n),
                    "headline_with_conflicts": {"right": c["r_right"] + 3, "n": R_n + 5,
                                                "precision": round((c["r_right"] + 3) / (R_n + 5), 3),
                                                "wilson95": wilson(c["r_right"] + 3, R_n + 5)},
                    "cluster_bootstrap95_R": cluster_boot(r["crossfit_r_links"]),
                    "T_precision": round(c["t_right"] / (c["t_right"] + c["t_wrong"]), 3)
                    if c["t_right"] + c["t_wrong"] else None,
                    "e1_right_kept_as_R": c["r_right"], "e1_wrong_still_retire": c["r_wrong"],
                    "all_fit_in_sample": {"setting": r["all"]["label"], "stats": r["all"]["stats_in_sample"]}}
    metrics["crossfit_by_form"] = cf
    metrics["selection"] = {"chosen_by_design_fold": fit["chosen_by_design_fold"], "final": fit["final"]["label"],
                            "how": fit["final"]["how"], "selection_crossfit": fit["selection_crossfit"]}
    bp = OUT / "blind" / "scores.json"
    if bp.exists():
        fresh = json.loads(bp.read_text())
        a_ = fit["final_crossfit"]["heldout"]
        a_n, a_r = a_["r_right"] + a_["r_wrong"], a_["r_right"]
        b_n, b_r = e1l["C"] and len(e1l["C"]), sum(1 for x in e1l["C"] if x["label"] is True)
        c_ = fresh["fresh_headline"]
        n = a_n + b_n + (c_["n"] or 0)
        r = a_r + b_r + (c_["right_stricter"] if c_["n"] else 0)
        pooled = {"part_a_heldout_labelled_R": {"right": a_r, "n": a_n}, "part_b_conflicts": {"right": b_r, "n": b_n},
                  "part_c_fresh": {"right": c_.get("right_stricter", 0), "n": c_["n"]},
                  "pooled": {"right": r, "n": n, "precision": round(r / n, 3), "wilson95": wilson(r, n)},
                  "verdict": verdict_precision(r / n, n)}
        metrics["bar_update_precision"] = pooled
        metrics["fresh_round"] = {k: v for k, v in fresh.items() if k not in ("items",)}
    pr = metrics["pair"]
    if pr.get("final_20b"):
        f = pr["final_20b"]
        metrics["bar_pair"] = {"r1": f["r1"], "mrr": f["mrr"], "e1_r1": pr["e1_20b"]["r1"], "e1_mrr": pr["e1_20b"]["mrr"],
                               "met_r1": f["r1"] >= 0.475, "met_mrr": f["mrr"] >= 0.60}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n")
    (OUT / "e2b_table.md").write_text(markdown(metrics, fit), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("bar_update_precision", "bar_pair") if k in metrics}, indent=1,
                     default=float))
    return 0


def ci3(x):
    return "" if not x else f" [{x[0]:.3f}-{x[1]:.3f}]"


def cluster_boot(links: list, n_boot: int = 2000, seed: int = 0):
    """User-level cluster bootstrap 95% interval of the share of right links (descriptive; links cluster in users)."""
    import random
    by: dict = {}
    for u, _, _, ok in links:
        by.setdefault(u, [0, 0])
        by[u][0] += bool(ok)
        by[u][1] += 1
    users = sorted(by)
    if not users:
        return None
    rng = random.Random(seed)
    ps = []
    for _ in range(n_boot):
        pick = [users[rng.randrange(len(users))] for _ in users]
        n = sum(by[u][1] for u in pick)
        if n:
            ps.append(sum(by[u][0] for u in pick) / n)
    ps.sort()
    return {"users": len(users), "lo": round(ps[int(0.025 * len(ps))], 3), "hi": round(ps[int(0.975 * len(ps))], 3)}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def ci(x):
    return "" if not x else f" [{100 * x[0]:.0f}-{100 * x[1]:.0f}]"


def markdown(m: dict, fit: dict) -> str:
    """runs/e2b/e2b_table.md: the numbers behind docs/E2B.md (metrics only; no dataset text)."""
    E1R = m["e1_links"]["R"]
    pair = m["pair"]
    out = ["# E2b tables (metrics only; generated by scripts/typed_e2b_report.py table)", ""]
    out += ["## 1. Variants against E1, cross-fitted (each fold scored with the setting fitted on the other fold)", "",
            "E1's candidate table (99 supersessions, 5 conflicts, 27 users); right = both annotators of E2's round; "
            "R = retired by a supersession, T = demoted to a succession (both memories stay current).", "",
            "| Variant | setting fitted on odd / on even | R (held-out) | R right | precision of R | R + 5 conflicts | "
            "E1's right supersessions still retired (of 35) | E1's wrong ones still retired (of 64) | T links | T right |",
            "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |",
            f"| **E1** (retire every candidate) | - | {E1R['n']} | {E1R['right']} | {pct(E1R['precision_labelled'])}"
            f"{ci(E1R['wilson95'])} | {m['e1_links']['all']['right']}/{m['e1_links']['all']['n']} = "
            f"{pct(m['e1_links']['all']['precision_labelled'])}{ci(m['e1_links']['all']['wilson95'])} | 35 | 64 | 0 | 0 |"]
    names = {"rules": "V1 `rules`", "thing": "V2 `thing`", "change": "V3 `change`", "specific": "V4 `specific`"}
    for f, v in m["crossfit_by_form"].items():
        c = v["heldout_R"]
        h = v["headline_with_conflicts"]
        tn = c["t_right"] + c["t_wrong"]
        out.append(f"| {names[f]} | {v['settings_by_design_fold']['odd']} / {v['settings_by_design_fold']['even']} | "
                   f"{c['r_right'] + c['r_wrong']} | {c['r_right']} | {pct(v['precision_R'])}{ci(v['wilson95_R'])} | "
                   f"{h['right']}/{h['n']} = {pct(h['precision'])}{ci(h['wilson95'])} | {c['r_right']} | "
                   f"{c['r_wrong']} | {tn} | {c['t_right']} |")
    out += ["", "User-level cluster bootstrap (2,000 resamples, seed 0; descriptive) of the held-out precision of R: " + "; ".join(
        f"{names[f]} " + ("n/a" if not v['cluster_bootstrap95_R'] else
                          f"{v['cluster_bootstrap95_R']['lo']:.2f}-{v['cluster_bootstrap95_R']['hi']:.2f} "
                          f"({v['cluster_bootstrap95_R']['users']} users)") for f, v in m["crossfit_by_form"].items()) + ".", ""]
    out += [f"Unlabelled held-out R links (no E2 label): " + ", ".join(
        f"{names[f]} {v['heldout_R']['r_unl']}" for f, v in m["crossfit_by_form"].items()) + ".", "",
        f"Choice among forms on a design fold (docs/E2B.md 1.4): odd chose `{fit['chosen_by_design_fold']['odd']}`, "
        f"even chose `{fit['chosen_by_design_fold']['even']}`; the cross-fitted result of that choice is "
        f"{fit['selection_crossfit']['r_right']} right / {fit['selection_crossfit']['r_wrong']} wrong retired. The folds "
        f"disagreed, so the final variant is the rule on all labelled links: `{fit['final']['label']}` (in-sample).", ""]
    out += ["## 2. Each form's setting fitted on all 104 labels (IN-SAMPLE for the labelled links), replayed on 27 users", "",
            "| Store | setting | R | R right | R wrong | R unlabelled | precision of R (labelled) | T | T right | T wrong | "
            "E1's right still retired / kept as R or T | E1's wrong still retired | pair H/own r@1 [CI] | MRR [CI] | memories (20 BEAM) |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |"]
    lab = {"e1": ("E1", "e1_20b"), "final": ("V2 `thing` (final variant)", "final_20b"),
           "all_rules": ("V1 `rules`", "all_rules_20b"), "all_change": ("V3 `change`", "all_change_20b"),
           "all_specific": ("V4 `specific`", "all_specific_20b")}
    setting = {"e1": "-", "final": fit["final"]["label"], "all_rules": fit["forms"]["rules"]["all"]["label"],
               "all_change": fit["forms"]["change"]["all"]["label"], "all_specific": fit["forms"]["specific"]["all"]["label"]}
    for s, (nm, pk) in lab.items():
        v = m["stores"][s]
        p = pair[pk]
        out.append(f"| {nm} | {setting[s]} | {v['R']['n']} | {v['R']['right']} | {v['R']['wrong']} | {v['R']['unlabelled']} | "
                   f"{pct(v['R']['precision_labelled'])}{ci(v['R']['wilson95'])} | {v['T']['n']} | {v['T']['right']} | "
                   f"{v['T']['wrong']} | {v['e1_right_retire']} / {v['e1_right_as_R_or_T']} | {v['e1_wrong_still_retire']} | "
                   f"{p['r1']:.3f}{ci3(p['ci_r1'])} | {p['mrr']:.3f}{ci3(p['ci_mrr'])} | {p['memories']} |")
    cp = pair["cf_thing_20b"]
    out += ["", f"Cross-fitted store of the final form (odd users with the setting fitted on even, even users with the one "
            f"fitted on odd): H/own r@1 {cp['r1']:.3f}{ci3(cp['ci_r1'])}, MRR {cp['mrr']:.3f}{ci3(cp['ci_mrr'])}, "
            f"{cp['memories']} memories. Memory sets equal to E1's in every store: "
            + str(all(not v["users_with_other_memories"] for v in m["memory_sets_vs_e1"].values())) + ".", ""]
    out += ["## 3. Why the demoted links are not a clean timeline: what E2's annotators called the T links "
            "(labelled ones, stricter of two, wrong ones only)", ""]
    for s in ("final", "all_change", "all_specific", "all_rules"):
        v = m["stores"][s]["T"]
        out.append(f"* {lab[s][0]}: {v['right']} update of {v['right'] + v['wrong']} labelled T links; wrong ones: "
                   + (", ".join(f"{k} {n}" for k, n in v["wrong_labels"].items()) or "none"))
    out += [""]
    if "bar_update_precision" in m:
        b = m["bar_update_precision"]
        fr = m["fresh_round"]
        out += ["## 4. Bars", "",
                "| Bar | Measure | Result | Verdict |", "| --- | --- | --- | --- |",
                f"| update precision >= 60% | pooled links no rule was tuned on: held-out labelled R of the final form "
                f"{b['part_a_heldout_labelled_R']['right']}/{b['part_a_heldout_labelled_R']['n']}, E1's conflicts "
                f"{b['part_b_conflicts']['right']}/{b['part_b_conflicts']['n']}, fresh round "
                f"{b['part_c_fresh']['right']}/{b['part_c_fresh']['n']} | {b['pooled']['right']}/{b['pooled']['n']} = "
                f"{pct(b['pooled']['precision'])}{ci(b['pooled']['wilson95'])} | **{b['verdict']}** |"]
        bp = m["bar_pair"]
        out += [f"| pair H/own r@1 >= 0.475 and MRR >= 0.60 | final variant, 20 BEAM users, 80 pairs | "
                f"{bp['r1']:.3f} / {bp['mrr']:.3f} (E1 {bp['e1_r1']:.3f} / {bp['e1_mrr']:.3f}) | "
                f"**{'met' if bp['met_r1'] and bp['met_mrr'] else 'not met'}** |",
                f"| links kept (no threshold) | E1's 35 right supersessions: final variant retires "
                f"{m['stores']['final']['e1_right_retire']} in-sample, {m['crossfit_by_form']['thing']['e1_right_kept_as_R']} "
                f"cross-fitted; all 35 survive as R or T | reported | - |", ""]
        out += ["## 5. Fresh blind round", "",
                f"{fr['n_items']} items ({fr['population']['unlabelled_total']} unlabelled links + {fr['controls_n']} controls); "
                f"labels equal on {fr['agreement']['same_label']}/{fr['n_items']} (kappa {fr['agreement']['kappa']}); "
                f"controls matched A {fr['controls_matched']['A']}/{fr['controls_n']}, B {fr['controls_matched']['B']}/{fr['controls_n']}. "
                f"Links right (stricter of two): {fr['fresh_all'].get('right_stricter', 0)}/{fr['fresh_all']['n']}; labels of the wrong ones: "
                + ", ".join(f"{k} {n}" for k, n in fr['fresh_all'].get('labels_stricter', [])) + ".", ""]
    return "\n".join(out) + "\n"


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["score", "parity", "table"])
    a = ap.parse_args(argv)
    return {"score": step_score, "parity": step_parity, "table": step_table}[a.step](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
