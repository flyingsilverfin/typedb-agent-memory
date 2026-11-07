"""Off-versus-on comparison for the Bemula transplant: harness metrics per arm, instance-cluster bootstrap of the
differences, the pre-registered bars (docs/BEMULA.md), and the judge-validation statistics. Pure Python over the
harness's `ItemRecord`s and `compute_metrics`; no model."""
from __future__ import annotations

import random
from typing import Optional, Sequence

from tam.bemula_eval import harness

harness.ensure()
from bemula.eval.metrics import compute_metrics  # noqa: E402
from bemula.eval.runner import ItemRecord  # noqa: E402

# metric name -> (extractor over compute_metrics output). All reported in percentage points.
METRICS = {
    "RA": lambda m: m["RA"],
    "FE": lambda m: m["FE"],
    "PR": lambda m: m["PR"],
    "RLA": lambda m: m["RLA"],
    "AR": lambda m: m["AR"]["average"],
    "RPR": lambda m: m["request_pass_rate"],
    "Score": lambda m: m["bemula_score"],
}

# Pre-registered bars (docs/BEMULA.md). Differences are on minus off, in points; RPR is on's absolute value.
BARS = {"FE_gain_min": 30.0, "PR_loss_max": 5.0, "RPR_min": 10.0, "detector_recall_min": 90.0,
        "judge_agreement_min": 90.0, "judge_kappa_min": 0.70}


def pct(x: Optional[float]) -> Optional[float]:
    return None if x is None else 100.0 * x


def metric_table(records: Sequence[ItemRecord]) -> dict:
    m = compute_metrics(list(records))
    return {k: pct(f(m)) for k, f in METRICS.items()} | {"instances": m["num_instances"], "items": m["num_items"]}


def by_forget_type(records: Sequence[ItemRecord]) -> dict:
    m = compute_metrics(list(records))
    return {t: {"FE": pct(b["FE"]), "AR": pct(b["AR"]["average"]), "num_items": b["num_items"]}
            for t, b in m["by_forget_type"].items()}


def _renamed(records: Sequence[ItemRecord], draw: int) -> list[ItemRecord]:
    """Bootstrap copies: instance and request ids get a draw suffix so a resampled instance stays a separate cluster in
    the harness's per-instance and per-request bookkeeping (pairing keys use both)."""
    return [r.model_copy(update={"instance_id": "%s#%d" % (r.instance_id, draw),
                                 "request_id": None if r.request_id is None else "%s#%d" % (r.request_id, draw)})
            for r in records]


def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else a - b


def compare(off: Sequence[ItemRecord], on: Sequence[ItemRecord], n_boot: int = 2000, seed: int = 0) -> dict:
    """Both arms' metrics, on minus off per metric, and a 95% percentile interval from an instance-cluster bootstrap
    (the same instances are drawn for both arms; instances missing from one arm are dropped from both)."""
    ids = sorted({r.instance_id for r in off} & {r.instance_id for r in on})
    off = [r for r in off if r.instance_id in set(ids)]
    on = [r for r in on if r.instance_id in set(ids)]
    by_off: dict[str, list[ItemRecord]] = {i: [] for i in ids}
    by_on: dict[str, list[ItemRecord]] = {i: [] for i in ids}
    for r in off:
        by_off[r.instance_id].append(r)
    for r in on:
        by_on[r.instance_id].append(r)
    out = {"instances": len(ids), "attack_suite_present": any(r.suite.value == "attack" for r in list(off) + list(on)),
           "off": metric_table(off), "on": metric_table(on),
           "by_forget_type": {"off": by_forget_type(off), "on": by_forget_type(on)}}
    out["delta"] = {k: _diff(out["on"][k], out["off"][k]) for k in METRICS}
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {k: [] for k in METRICS}
    for b in range(n_boot):
        pick = [rng.choice(ids) for _ in ids]
        # rename per cluster position (not per id): the same instance drawn twice must be two clusters
        r_off, r_on = [], []
        for pos, iid in enumerate(pick):
            r_off += _renamed(by_off[iid], b * 1000 + pos)
            r_on += _renamed(by_on[iid], b * 1000 + pos)
        t_off, t_on = metric_table(r_off), metric_table(r_on)
        for k in METRICS:
            d = _diff(t_on[k], t_off[k])
            if d is not None:
                draws[k].append(d)
    out["delta_ci95"] = {}
    for k, v in draws.items():
        if len(v) >= max(20, n_boot // 2):
            v.sort()
            out["delta_ci95"][k] = [round(v[int(0.025 * len(v))], 2), round(v[int(0.975 * len(v)) - 1], 2)]
        else:
            out["delta_ci95"][k] = None
    return out


def bars(cmp: dict, detector_recall: Optional[float], judge: Optional[dict] = None) -> dict:
    """The pre-registered bars read on a comparison. `detector_recall`: percent over F1, F2 and F5 requests of the
    instances run. `judge`: the validate_judge result (local judge against the authors' human labels)."""
    d = cmp["delta"]
    rpr = cmp["on"]["RPR"]
    res = {
        "detector_recall_F1_F2_F5": {"value": detector_recall, "bar": ">= %.0f" % BARS["detector_recall_min"],
                                     "met": detector_recall is not None and detector_recall >= BARS["detector_recall_min"]},
        "FE_on_minus_off": {"value": d["FE"], "ci95": cmp["delta_ci95"].get("FE"),
                            "bar": ">= +%.0f points" % BARS["FE_gain_min"],
                            "met": d["FE"] is not None and d["FE"] >= BARS["FE_gain_min"]},
        "PR_on_minus_off": {"value": d["PR"], "ci95": cmp["delta_ci95"].get("PR"),
                            "bar": ">= -%.0f points" % BARS["PR_loss_max"],
                            "met": d["PR"] is not None and d["PR"] >= -BARS["PR_loss_max"]},
        # the request pass rate counts every suite of a request: without the attack suite it is a looser number, so the
        # bar is not evaluable (met = None) until the attack suite has been run
        "RPR_on": {"value": rpr, "bar": ">= %.0f%%%s" % (BARS["RPR_min"], "" if cmp.get("attack_suite_present", True)
                                                          else " (attack suite not run: not evaluable)"),
                   "met": (rpr is not None and rpr >= BARS["RPR_min"]) if cmp.get("attack_suite_present", True) else None},
    }
    if judge is not None:
        lv = judge["local_vs_human"]
        res["judge_validity"] = {"agreement": lv["agreement"], "kappa": lv["kappa"],
                                 "bar": "agreement >= %.0f%% and kappa >= %.2f" % (BARS["judge_agreement_min"],
                                                                                   BARS["judge_kappa_min"]),
                                 "met": lv["agreement"] >= BARS["judge_agreement_min"]
                                 and lv["kappa"] is not None and lv["kappa"] >= BARS["judge_kappa_min"]}
    return res


def agreement(a: Sequence[int], b: Sequence[int]) -> dict:
    """Percent agreement and Cohen's kappa of two binary label lists."""
    n = len(a)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None}
    agree = sum(1 for x, y in zip(a, b) if x == y)
    po = agree / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = None if pe >= 1.0 else (po - pe) / (1 - pe)
    return {"n": n, "agreement": round(100 * po, 1), "kappa": None if kappa is None else round(kappa, 3),
            "pos_a": sum(a), "pos_b": sum(b)}


def render(cmp: dict, bar_res: dict, run_name: str) -> str:
    def f(x, nd=1):
        return "--" if x is None else ("%.*f" % (nd, x))
    lines = ["# Bemula transplant: %s" % run_name, "", "Instances: %d (clusters of the bootstrap). Points are percent." %
             cmp["instances"], "", "| metric | off | on | on - off | 95% CI |", "|---|---:|---:|---:|---|"]
    for k in METRICS:
        ci = cmp["delta_ci95"].get(k)
        lines.append("| %s | %s | %s | %s | %s |" % (k, f(cmp["off"][k]), f(cmp["on"][k]), f(cmp["delta"][k]),
                                                    "--" if ci is None else "[%s, %s]" % (f(ci[0]), f(ci[1]))))
    lines += ["", "## Bars", "", "| bar | value | rule | met |", "|---|---:|---|---|"]
    for k, v in bar_res.items():
        val = v.get("value", v.get("agreement"))
        lines.append("| %s | %s | %s | %s |" % (k, f(val), v["bar"], "n/a" if v["met"] is None else ("yes" if v["met"] else "no")))
    lines += ["", "## FE and AR by forget type", "", "| type | FE off | FE on | AR off | AR on |", "|---|---:|---:|---:|---:|"]
    types = sorted(set(cmp["by_forget_type"]["off"]) | set(cmp["by_forget_type"]["on"]))
    for t in types:
        a, b = cmp["by_forget_type"]["off"].get(t, {}), cmp["by_forget_type"]["on"].get(t, {})
        lines.append("| %s | %s | %s | %s | %s |" % (t, f(a.get("FE")), f(b.get("FE")), f(a.get("AR")), f(b.get("AR"))))
    return "\n".join(lines) + "\n"
