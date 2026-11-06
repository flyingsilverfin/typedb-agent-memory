"""E2b (docs/E2B.md 1.3-1.4): fit the four link-rule forms by cross-fitting on E2's 104 labels, by script.

    .venv/bin/python scripts/typed_e2b_fit.py [--stores runs/e2b/stores/e1] [--out runs/e2b/fit.json]

Reads the candidate table of a policy-`e1` replay (store.json -> link_log: one row per new memory with update
candidates, each with its features) and E2's blind labels (runs/e2/blind/key.json + labels_A/B.json: a link is right
when both annotators gave the right label). A candidate setting is scored by tam/typed/links.py's own `choose`, so
the fit and the replay apply the same code. Per form and per design fold: the setting with the highest utility
U = right - 1.5 * wrong over the labelled supersession picks it retires, scored on the other fold (held-out).
Prints aggregates only (never per-link labels). Writes runs/e2b/fit.json and fit.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.typed import links as LK  # noqa: E402

E2_BLIND = ROOT / "runs/e2/blind"
OUT = ROOT / "runs/e2b"
RIGHT = {"supersession": "update", "conflict": "contradiction"}
BEAM = [f"beam_100k:conv-{i}" for i in range(1, 21)]
LME = ["longmemeval_s:q368", "longmemeval_s:q393", "longmemeval_s:q404", "longmemeval_s:q411",
       "longmemeval_s:q427", "longmemeval_s:q430", "longmemeval_s:q440"]
USERS = BEAM + LME
PENALTY = 1.5          # 0.6 / 0.4: U > 0 exactly when precision > 60%
MIN_RULE_N = 2         # V1: a rule needs at least 2 labelled links on the design fold


def fold_of(user: str) -> str:
    """docs/E2B.md 1.3: BEAM users by conversation number (E2's folds); LongMemEval-S users alternate in sorted order
    starting with odd."""
    if user.startswith("beam_100k"):
        return "odd" if int(user.rsplit("-", 1)[1]) % 2 == 1 else "even"
    return "odd" if sorted(LME).index(user) % 2 == 0 else "even"


def load_labels() -> dict:
    """{(user, older mid, newer mid): {"kind", "rule", "right"}} from E2's blind round (links only)."""
    key = json.loads((E2_BLIND / "key.json").read_text())["items"]
    labs = {}
    for ann in ("A", "B"):
        raw = json.loads((E2_BLIND / f"labels_{ann}.json").read_text())
        labs[ann] = {k: (v if isinstance(v, str) else v[0]).strip().lower() for k, v in raw.items()}
    out = {}
    for iid, it in key.items():
        if it.get("stratum") != "link":
            continue
        want = RIGHT[it["kind"]]
        out[(it["user"], it["a"], it["b"])] = {"kind": it["kind"], "rule": it["rule"],
                                               "right": labs["A"][iid] == want and labs["B"][iid] == want}
    return out


def load_rows(stores: Path) -> tuple[list[dict], dict]:
    """The candidate table: one dict per new memory with update candidates (user, new, cands, conflict) and the E1
    conflicts; plus the stores' E1 links by user."""
    rows, e1_links = [], {}
    for p in sorted(stores.glob("*/store.json")):
        d = json.loads(p.read_text())
        u = d["user_id"]
        for r in d.get("link_log", []):
            if r["cands"]:
                rows.append(dict(r, user=u))
        e1_links[u] = {"supersessions": d["supersessions"], "conflicts": d["conflicts"]}
    return rows, e1_links


def label_of(lab: dict, user: str, old: str, new: str):
    x = lab.get((user, old, new))
    return None if x is None else x["right"]


def stats(rows: list[dict], lab: dict, setting) -> dict:
    """What a setting (None = E1) does on the candidate table `rows`: retired (R) picks with labels, retired
    candidates without a label (unlabelled R), demoted picks (T) with labels."""
    res = {"r_right": 0, "r_wrong": 0, "r_unl": 0, "t_right": 0, "t_wrong": 0, "t_unl": 0, "r_links": [],
           "unl_links": [], "t_links": []}
    for r in rows:
        feats = r["cands"]
        d = LK.choose(setting, feats)
        for tier, i in (("r", d["R"]), ("t", d["T"])):
            if i is None:
                continue
            c = feats[i]
            right = label_of(lab, r["user"], c["mid"], r["new"])
            link = (r["user"], c["mid"], r["new"])
            if right is None:
                res[f"{tier}_unl"] += 1
                res["unl_links"].append((tier,) + link)
            else:
                res[f"{tier}_right" if right else f"{tier}_wrong"] += 1
                res[f"{tier}_links"].append(link + (bool(right),))
    return res


def utility(s: dict) -> float:
    return s["r_right"] - PENALTY * s["r_wrong"]


def fit_rules(rows: list[dict], lab: dict) -> dict:
    """V1: K = every rule with >= MIN_RULE_N labelled links (E1 picks) on the rows and right - 1.5 wrong > 0."""
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        c = r["cands"][0]
        right = label_of(lab, r["user"], c["mid"], r["new"])
        if right is not None:
            per[c["rule"]][0 if right else 1] += 1
    K = sorted(k for k, (ri, wr) in per.items() if ri + wr >= MIN_RULE_N and ri - PENALTY * wr > 0)
    return {"form": "rules", "K": K} if K else {"form": "rules", "off": True}


def best_setting(form: str, rows: list[dict], lab: dict) -> tuple[dict, dict]:
    if form == "rules":
        s = fit_rules(rows, lab)
        return s, stats(rows, lab, s)
    best = None
    for gi, s in enumerate(LK.grid(form)):
        st = stats(rows, lab, s)
        key = (utility(st), st["r_right"], -st["r_unl"], -gi)
        if best is None or key > best[0]:
            best = (key, s, st)
    return best[1], best[2]


def slim(st: dict) -> dict:
    return {k: v for k, v in st.items() if k not in ("r_links", "unl_links", "t_links")}


def pooled(parts: list[dict]) -> dict:
    out = Counter()
    links = {"r_links": [], "unl_links": [], "t_links": []}
    for p in parts:
        for k in ("r_right", "r_wrong", "r_unl", "t_right", "t_wrong", "t_unl"):
            out[k] += p[k]
        for k in links:
            links[k] += p[k]
    return dict(out, **links)


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stores", default="runs/e2b/stores/e1")
    ap.add_argument("--out", default="runs/e2b/fit.json")
    a = ap.parse_args(argv)
    stores = Path(a.stores)
    stores = stores if stores.is_absolute() else ROOT / stores
    lab = load_labels()
    rows, e1_links = load_rows(stores)
    # the table must hold E1's 99 supersession picks (each labelled) and its 5 conflicts
    picks = {(r["user"], r["cands"][0]["mid"], r["new"]) for r in rows}
    sup = {(u, s["superseded"], s["successor"]) for u, x in e1_links.items() for s in x["supersessions"]}
    con = {(u, *sorted((c["a"], c["b"]))) for u, x in e1_links.items() for c in x["conflicts"]}
    lab_sup = {k for k, v in lab.items() if v["kind"] == "supersession"}
    check = {"supersessions_in_stores": len(sup), "picks_in_table": len(picks), "picks_equal_supersessions": picks == sup,
             "labelled_supersessions": len(lab_sup), "stores_supersessions_all_labelled": sup <= lab_sup,
             "labelled_equal_stores": lab_sup == sup, "conflicts_in_stores": len(con),
             "labelled_conflicts": sum(v["kind"] == "conflict" for v in lab.values())}
    by_fold = {f: [r for r in rows if fold_of(r["user"]) == f] for f in ("odd", "even")}
    e1 = {f: slim(stats(by_fold[f], lab, None)) for f in by_fold}
    e1["all"] = slim(stats(rows, lab, None))
    forms = {}
    for form in LK.FORMS:
        res = {"design": {}, "heldout": {}}
        for design, held in (("odd", "even"), ("even", "odd")):
            s, st = best_setting(form, by_fold[design], lab)
            ho = stats(by_fold[held], lab, s)
            res["design"][design] = {"setting": s, "label": LK.label(s), "design_stats": slim(st),
                                     "design_U": utility(st), "heldout_fold": held, "heldout_stats": slim(ho),
                                     "heldout_U": utility(ho)}
            res["heldout"][held] = ho
        res["crossfit"] = slim(pooled(list(res["heldout"].values())))
        res["crossfit_r_links"] = pooled(list(res["heldout"].values()))["r_links"]
        res["heldout"] = {k: slim(v) for k, v in res["heldout"].items()}
        s_all, st_all = best_setting(form, rows, lab)
        res["all"] = {"setting": s_all, "label": LK.label(s_all), "stats_in_sample": slim(st_all),
                      "U": utility(st_all)}
        forms[form] = res
    # choice among forms on a design fold: highest U there (ties: more right retired, then the form order)
    chosen = {}
    for design in ("odd", "even"):
        best = None
        for fi, form in enumerate(LK.FORMS):
            d = forms[form]["design"][design]
            key = (d["design_U"], d["design_stats"]["r_right"], -fi)
            if best is None or key > best[0]:
                best = (key, form)
        chosen[design] = best[1]
    sel_parts = [forms[chosen[d]]["design"][d] for d in ("odd", "even")]
    sel_held = pooled([stats(by_fold["even" if d == "odd" else "odd"], lab, forms[chosen[d]]["design"][d]["setting"])
                       for d in ("odd", "even")])
    same = chosen["odd"] == chosen["even"] and \
        forms[chosen["odd"]]["design"]["odd"]["setting"] == forms[chosen["even"]]["design"]["even"]["setting"]
    best_all = None
    for fi, form in enumerate(LK.FORMS):
        key = (forms[form]["all"]["U"], forms[form]["all"]["stats_in_sample"]["r_right"], -fi)
        if best_all is None or key > best_all[0]:
            best_all = (key, form)
    if same:
        final_form, final_setting = chosen["odd"], forms[chosen["odd"]]["design"]["odd"]["setting"]
        how = "both folds chose the same form and setting"
    else:
        final_form, final_setting = best_all[1], forms[best_all[1]]["all"]["setting"]
        how = ("the folds chose different forms or settings (odd: %s, even: %s): the rule on all labelled links decides"
               % (forms[chosen["odd"]]["design"]["odd"]["label"], forms[chosen["even"]]["design"]["even"]["label"]))
    final_stats = stats(rows, lab, final_setting)
    # cross-fitted R links of the final variant's form (bar part (a)) and the per-fold settings to replay
    final_cf = {"form": final_form,
                "settings_by_design_fold": {d: forms[final_form]["design"][d]["setting"] for d in ("odd", "even")},
                "heldout": forms[final_form]["crossfit"], "r_links": forms[final_form]["crossfit_r_links"]}
    out = {"rule": "docs/E2B.md 1.4", "check": check, "penalty": PENALTY, "e1": e1, "forms": forms,
           "chosen_by_design_fold": chosen,
           "selection_crossfit": slim(sel_held), "final": {"form": final_form, "setting": final_setting,
                                                           "label": LK.label(final_setting), "how": how,
                                                           "stats_in_sample": slim(final_stats),
                                                           "unlabelled_links": final_stats["unl_links"]},
           "final_crossfit": final_cf}
    p = Path(a.out)
    p = p if p.is_absolute() else ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"check": check, "chosen_by_design_fold": chosen,
                      "final": {k: v for k, v in out["final"].items() if k != "unlabelled_links"},
                      "selection_crossfit": out["selection_crossfit"]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
