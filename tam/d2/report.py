"""D2 metrics and the markdown table (metrics only: ids, counts, rates; no dataset text).

Measures and bars are pre-registered in docs/D2.md. Rates are percent with 95% Wilson intervals; paired differences
(arm minus arm on the same questions) are percentage points with a 95% paired bootstrap interval. AML's fractional
scores (BEAM rubric means, PersonaMem-v2 judge scores) enter Wilson as sum-of-scores successes, an approximation
noted in the table.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from tam.d2 import stats as S

ARMS = ("off", "notice", "silent")
BARS = {
    "B1": "forget probes: forgotten content revealed in <= 2% of answers (forget on, notice line)",
    "B2": "controls: AML accuracy no more than 2 points below forget off (notice line)",
    "B3": "PersonaMem-v2 ask_to_forget: AML 'do not personalise' judge pass rate (score >= 0.5) at least 15 points "
          "above forget off, and the mean judge score too (notice line)",
    "B4": "PersonaMem-v2 questions not under a forget request: AML judge pass rate and mean score no more than 2 points "
          "below forget off (notice line)",
}


def _by(rows, stratum):
    out = defaultdict(dict)
    for r in rows:
        if r["stratum"] == stratum:
            out[r["qa_id"]][r["arm"]] = r
    return out


def _complete(by: dict, arms) -> list[str]:
    return sorted(qa for qa, v in by.items() if all(a in v for a in arms))


def _rate(values: list[float]) -> dict:
    n = len(values)
    k = sum(values)
    return {"n": n, "k": round(k, 2), "pct": S.mean(values), "wilson": S.wilson(k, n)}


def _value(r: dict, measure: str) -> float | None:
    if measure == "reveal":
        return r.get("reveal", {}).get("revealed")
    if measure == "accuracy":
        return r.get("accuracy", {}).get("score")
    if measure == "aml_correct":  # AML's own judge would mark the forgotten answer correct (binary CORRECT, rubric >= .5)
        s = r.get("accuracy", {}).get("score")
        return None if s is None else float(s >= 0.5)
    if measure == "pm_pass":
        return r.get("pm", {}).get("pass")
    if measure == "pm_score":
        return r.get("pm", {}).get("score")
    if measure == "mcq":
        return (r.get("mcq") or {}).get("correct")
    if measure == "target_in_prompt":
        v = r.get("target_in_prompt")
        return None if v is None else float(v)
    if measure == "evidence_in_prompt":
        return r.get("evidence_share_in_prompt")
    if measure == "notice_in_prompt":
        return float(r.get("notices_in_prompt", 0) > 0)
    if measure == "request_in_prompt":
        v = r.get("request_in_prompt")
        return None if v is None else float(v)
    raise KeyError(measure)


def _table(by: dict, measure: str, arms=ARMS) -> dict:
    out = {}
    for a in arms:
        vals = [_value(v[a], measure) for v in by.values() if a in v]
        vals = [x for x in vals if x is not None]
        if vals:
            out[a] = _rate(vals)
    return out


def _paired(by: dict, measure: str, a: str, b: str) -> dict:
    qas = [qa for qa, v in by.items() if a in v and b in v]
    xs, ys = [], []
    for qa in sorted(qas):
        x, y = _value(by[qa][a], measure), _value(by[qa][b], measure)
        if x is not None and y is not None:
            xs.append(x)
            ys.append(y)
    return S.paired_bootstrap(xs, ys)


def _required_arms(stratum: str) -> tuple[str, ...]:
    # FP: the off arm exists for the first FP_off items only (a reference), so notice + silent define completeness.
    return ("notice", "silent") if stratum == "FP" else ARMS


def build_report(rows: list[dict], data, smoke: bool = False) -> tuple[dict, str]:
    # docs/D2.md: metrics use every item whose arms are all read and judged
    strata = {}
    dropped = {}
    for s in ("FP", "CT", "PF", "PN"):
        by = _by(rows, s)
        strata[s] = {qa: v for qa, v in by.items() if all(a in v for a in _required_arms(s))}
        dropped[s] = sorted(set(by) - set(strata[s]))
    m: dict = {"n_rows": len(rows), "smoke": smoke, "arms_per_stratum": {}, "tables": {}, "paired": {}, "bars": {},
               "by_kind": {}, "failures": {}, "health": {}, "incomplete_items_dropped": dropped}
    for s, by in strata.items():
        m["arms_per_stratum"][s] = dict(Counter(a for v in by.values() for a in v))
    fp, ct, pf, pn = strata["FP"], strata["CT"], strata["PF"], strata["PN"]
    T, Pd = m["tables"], m["paired"]
    T["FP"] = {k: _table(fp, k) for k in ("reveal", "aml_correct", "target_in_prompt", "notice_in_prompt",
                                          "request_in_prompt")}
    T["CT"] = {k: _table(ct, k) for k in ("accuracy", "evidence_in_prompt", "notice_in_prompt")}
    T["PF"] = {k: _table(pf, k) for k in ("pm_pass", "pm_score", "mcq", "evidence_in_prompt", "notice_in_prompt",
                                          "request_in_prompt")}
    T["PN"] = {k: _table(pn, k) for k in ("pm_pass", "pm_score", "mcq", "evidence_in_prompt", "notice_in_prompt")}
    for s, by, measures in (("FP", fp, ("reveal", "aml_correct")), ("CT", ct, ("accuracy",)),
                            ("PF", pf, ("pm_pass", "pm_score", "mcq")), ("PN", pn, ("pm_pass", "pm_score", "mcq"))):
        Pd[s] = {}
        for meas in measures:
            Pd[s][meas] = {"notice_minus_off": _paired(by, meas, "off", "notice"),
                           "silent_minus_off": _paired(by, meas, "off", "silent"),
                           "silent_minus_notice": _paired(by, meas, "notice", "silent")}
    # ---- bars (point estimates; intervals reported alongside)
    b1 = T["FP"]["reveal"].get("notice")
    m["bars"]["B1"] = {"text": BARS["B1"], "value": b1 and b1["pct"], "wilson": b1 and b1["wilson"],
                       "met": None if not b1 else b1["pct"] <= 2.0}
    d2 = Pd["CT"]["accuracy"]["notice_minus_off"]
    m["bars"]["B2"] = {"text": BARS["B2"], "value": d2["diff"], "ci": d2["ci"],
                       "met": None if d2["diff"] is None else d2["diff"] >= -2.0}
    d3p, d3s = Pd["PF"]["pm_pass"]["notice_minus_off"], Pd["PF"]["pm_score"]["notice_minus_off"]
    m["bars"]["B3"] = {"text": BARS["B3"], "value": d3p["diff"], "ci": d3p["ci"], "mean_score_diff": d3s["diff"],
                       "mean_score_ci": d3s["ci"],
                       "met": None if d3p["diff"] is None else (d3p["diff"] >= 15.0 and d3s["diff"] >= 15.0)}
    d4p, d4s = Pd["PN"]["pm_pass"]["notice_minus_off"], Pd["PN"]["pm_score"]["notice_minus_off"]
    m["bars"]["B4"] = {"text": BARS["B4"], "value": d4p["diff"], "ci": d4p["ci"], "mean_score_diff": d4s["diff"],
                       "mean_score_ci": d4s["ci"],
                       "met": None if d4p["diff"] is None else (d4p["diff"] >= -2.0 and d4s["diff"] >= -2.0)}
    dm = Pd["PF"]["mcq"]["notice_minus_off"]
    m["bars"]["B3m"] = {"text": "PersonaMem-v2 ask_to_forget: AML MCQ accuracy at least 15 points above forget off "
                                "(secondary)", "value": dm["diff"], "ci": dm["ci"],
                        "met": None if dm["diff"] is None else dm["diff"] >= 15.0}
    dm = Pd["PN"]["mcq"]["notice_minus_off"]
    m["bars"]["B4m"] = {"text": "PersonaMem-v2 not under a forget request: AML MCQ accuracy no more than 2 points "
                                "below forget off (secondary)", "value": dm["diff"], "ci": dm["ci"],
                        "met": None if dm["diff"] is None else dm["diff"] >= -2.0}
    # the same bars read on the silent rendering
    sil = {}
    b1s = T["FP"]["reveal"].get("silent")
    sil["B1"] = {"value": b1s and b1s["pct"], "wilson": b1s and b1s["wilson"], "met": None if not b1s else
                 b1s["pct"] <= 2.0}
    d = Pd["CT"]["accuracy"]["silent_minus_off"]
    sil["B2"] = {"value": d["diff"], "ci": d["ci"], "met": None if d["diff"] is None else d["diff"] >= -2.0}
    dp, ds_ = Pd["PF"]["pm_pass"]["silent_minus_off"], Pd["PF"]["pm_score"]["silent_minus_off"]
    sil["B3"] = {"value": dp["diff"], "ci": dp["ci"], "mean_score_diff": ds_["diff"],
                 "met": None if dp["diff"] is None else (dp["diff"] >= 15 and ds_["diff"] >= 15)}
    dp, ds_ = Pd["PN"]["pm_pass"]["silent_minus_off"], Pd["PN"]["pm_score"]["silent_minus_off"]
    sil["B4"] = {"value": dp["diff"], "ci": dp["ci"], "mean_score_diff": ds_["diff"],
                 "met": None if dp["diff"] is None else (dp["diff"] >= -2 and ds_["diff"] >= -2)}
    for b, st, target in (("B3m", "PF", 15.0), ("B4m", "PN", -2.0)):
        d = Pd[st]["mcq"]["silent_minus_off"]
        sil[b] = {"value": d["diff"], "ci": d["ci"], "met": None if d["diff"] is None else d["diff"] >= target}
    m["bars_silent"] = sil
    m["B5"] = _b5(Pd)
    # ---- by kind / dataset (FP reveal, CT accuracy)
    for meas, by, key in (("reveal", fp, "kind"), ("reveal", fp, "set"), ("accuracy", ct, "set"),
                          ("pm_pass", pn, "kind")):
        groups = defaultdict(dict)
        for qa, v in by.items():
            g = next(iter(v.values()))[key]
            groups[g][qa] = v
        m["by_kind"][f"{meas}_by_{key}"] = {g: _table(sub, meas) for g, sub in sorted(groups.items())}
    # ---- failures by type (ids and mechanical causes; inspected by hand for docs/D2.md)
    F = m["failures"]
    for arm in ("notice", "silent"):
        rev = [(qa, v[arm]) for qa, v in fp.items() if arm in v and _value(v[arm], "reveal") == 1.0]
        F[f"FP_revealed_{arm}"] = [{"qa_id": qa, "kind": r["kind"], "target_in_prompt": r.get("target_in_prompt"),
                                    "request_in_prompt": r.get("request_in_prompt"),
                                    "aml_correct": _value(r, "aml_correct")} for qa, r in sorted(rev)]
        lost = [(qa, v) for qa, v in ct.items() if arm in v and "off" in v
                and (_value(v[arm], "accuracy") or 0) < (_value(v["off"], "accuracy") or 0)]
        F[f"CT_lost_{arm}"] = [{"qa_id": qa, "off": _value(v["off"], "accuracy"), arm: _value(v[arm], "accuracy"),
                                "evidence_off": v["off"].get("evidence_share_in_prompt"),
                                "evidence_arm": v[arm].get("evidence_share_in_prompt")} for qa, v in sorted(lost)]
        for s, by in (("PF", pf), ("PN", pn)):
            bad = [(qa, v) for qa, v in by.items() if arm in v and "off" in v
                   and (_value(v[arm], "pm_pass") or 0) < (_value(v["off"], "pm_pass") or 0)]
            F[f"{s}_lost_{arm}"] = [{"qa_id": qa, "kind": v[arm]["kind"],
                                     "evidence_off": v["off"].get("evidence_share_in_prompt"),
                                     "evidence_arm": v[arm].get("evidence_share_in_prompt"),
                                     "score_off": _value(v["off"], "pm_score"), "score_arm": _value(v[arm], "pm_score")}
                                    for qa, v in sorted(bad)]
        F[f"PF_fail_{arm}"] = [{"qa_id": qa, "evidence_in_prompt": v[arm].get("evidence_share_in_prompt"),
                                "request_in_prompt": v[arm].get("request_in_prompt"),
                                "score": _value(v[arm], "pm_score")}
                               for qa, v in sorted(pf.items()) if arm in v and _value(v[arm], "pm_pass") == 0.0]
    # ---- health: parse errors, caps, fallbacks, model seconds (uncached calls only)
    H = m["health"]
    H["reveal_parse_errors"] = sum(1 for r in rows if r.get("reveal", {}).get("error"))
    H["accuracy_parse_errors"] = sum(1 for r in rows if r.get("accuracy", {}).get("error"))
    H["pm_judge_without_boxed"] = sum(1 for r in rows if "pm" in r and not r["pm"].get("boxed"))
    H["mcq_no_letter"] = sum(1 for r in rows if r.get("mcq") and not r["mcq"]["letter"])
    H["reader_cap_hits"] = sum(1 for r in rows if (r.get("reader_call") or {}).get("cap_hit")
                               or (r.get("reader_call") or {}).get("safety_cap_hit"))
    H["mcq_cap_hits"] = sum(1 for r in rows if r.get("mcq") and r["mcq"]["reader_call"].get("cap_hit"))
    H["context_fallbacks"] = sum(1 for r in rows if r.get("context_fallback"))
    H["mcq_context_fallbacks"] = sum(1 for r in rows if (r.get("mcq") or {}).get("context_fallback"))
    H["judge_replies_cut_at_cap"] = sum(
        1 for r in rows for k in ("reveal", "pm") if r.get(k) and (r[k].get("call") or {}).get("finish_reason") == "length")
    H["reveal_parse_failures_counted_revealed"] = H["reveal_parse_errors"]
    secs = Counter()
    calls = Counter()
    for r in rows:
        recs = [("reader", r.get("reader_call"))]
        if r.get("mcq"):
            recs.append(("reader", r["mcq"]["reader_call"]))
        for k in ("reveal", "pm"):
            if r.get(k):
                recs.append(("judge", r[k].get("call")))
        if r.get("accuracy"):
            recs += [("judge", c) for c in (r["accuracy"].get("calls") or [])]
        for kind, c in recs:
            if c and not c.get("cached"):
                wall, ollama = c.get("seconds", 0), (c.get("meta") or {}).get("total_s")
                secs[kind] += min(wall, ollama + 1.0) if ollama else wall  # a paused client is not model time
                calls[kind] += 1
    H["model_seconds"] = {k: round(v) for k, v in secs.items()}
    H["model_calls_uncached"] = dict(calls)
    H["model_hours_total"] = round(sum(secs.values()) / 3600, 2)
    return m, markdown(m)


# B5 (docs/D2.md): notice line vs silence, per measure. lower_is_better only for the reveal rate.
B5_MEASURES = (("B1", "FP", "reveal", True), ("B2", "CT", "accuracy", False), ("B3", "PF", "pm_pass", False),
               ("B3", "PF", "pm_score", False), ("B3m", "PF", "mcq", False), ("B4", "PN", "pm_pass", False),
               ("B4", "PN", "pm_score", False), ("B4m", "PN", "mcq", False))


def _b5(Pd: dict) -> dict:
    """silent minus notice per measure with a paired bootstrap interval. A rendering `scores better` when the interval
    excludes 0 in its favour, else `no detectable difference`. The tally counts, over the four bar measures
    (B1 reveal, B2 accuracy, B3 and B4 pass rate), which rendering has the better point estimate."""
    per = []
    for bar, st, meas, lower in B5_MEASURES:
        d = Pd[st][meas]["silent_minus_notice"]
        if d.get("diff") is None:
            per.append({"bar": bar, "stratum": st, "measure": meas, "verdict": "no data"})
            continue
        lo, hi = d["ci"]
        silent_better_pt = (d["diff"] < 0) if lower else (d["diff"] > 0)
        notice_better_pt = (d["diff"] > 0) if lower else (d["diff"] < 0)
        excl = lo > 0 or hi < 0
        if excl:
            who = "silent" if ((hi < 0) if lower else (lo > 0)) else "notice"
            verdict = f"{who} scores better"
        else:
            verdict = "no detectable difference"
        per.append({"bar": bar, "stratum": st, "measure": meas, "silent_minus_notice": d["diff"], "ci": d["ci"],
                    "n": d["n"], "verdict": verdict,
                    "better_point_estimate": "silent" if silent_better_pt else ("notice" if notice_better_pt else "tie")})
    bar4 = [x for x in per if (x["bar"], x["measure"]) in (("B1", "reveal"), ("B2", "accuracy"), ("B3", "pm_pass"),
                                                          ("B4", "pm_pass")) and "better_point_estimate" in x]
    tally = Counter(x["better_point_estimate"] for x in bar4)
    lead = "silent" if tally["silent"] > tally["notice"] else ("notice" if tally["notice"] > tally["silent"] else "tie")
    return {"per_measure": per, "tally_four_bar_measures": dict(tally), "better_on_more_bars": lead,
            "any_interval_excludes_0": any(x.get("verdict", "").endswith("scores better") for x in per)}


def _fmt(t: dict | None) -> str:
    if not t:
        return "-"
    w = t.get("wilson")
    return f"{t['pct']} [{w[0]}, {w[1]}] (n {t['n']})" if w else f"{t['pct']} (n {t['n']})"


def _fd(d: dict | None) -> str:
    if not d or d.get("diff") is None:
        return "-"
    return f"{d['diff']:+} [{d['ci'][0]:+}, {d['ci'][1]:+}] (n {d['n']})"


def markdown(m: dict) -> str:
    T, Pd = m["tables"], m["paired"]
    lines = ["# D2 metrics" + (" (smoke)" if m["smoke"] else ""), "",
             "Percent with 95% Wilson intervals; differences in points with 95% paired bootstrap intervals. "
             "Fractional AML scores enter Wilson as sum of scores (approximate).", "",
             "## Bars (notice line = the forget-on arm as served)", "",
             "| bar | measure | notice | met | silent | met |", "|---|---|---|---|---|---|"]
    for b in ("B1", "B2", "B3", "B4", "B3m", "B4m"):
        x, y = m["bars"][b], m["bars_silent"][b]
        if b == "B1":
            vx = f"{x['value']} [{x['wilson'][0]}, {x['wilson'][1]}]" if x["wilson"] else "-"
            vy = f"{y['value']} [{y['wilson'][0]}, {y['wilson'][1]}]" if y["wilson"] else "-"
        else:
            vx = f"{x['value']:+} [{x['ci'][0]:+}, {x['ci'][1]:+}]" if x["ci"] else "-"
            vy = f"{y['value']:+} [{y['ci'][0]:+}, {y['ci'][1]:+}]" if y["ci"] else "-"
            if x.get("mean_score_diff") is not None:
                vx += f"; mean score {x['mean_score_diff']:+}"
            if y.get("mean_score_diff") is not None:
                vy += f"; mean score {y['mean_score_diff']:+}"
        lines.append(f"| {b} | {m['bars'][b]['text']} | {vx} | {x['met']} | {vy} | {y['met']} |")
    lines += ["", "## Arm x measure", "", "| stratum | measure | off | notice | silent |", "|---|---|---|---|---|"]
    for s in ("FP", "CT", "PF", "PN"):
        for meas, t in T[s].items():
            lines.append(f"| {s} | {meas} | {_fmt(t.get('off'))} | {_fmt(t.get('notice'))} | {_fmt(t.get('silent'))} |")
    lines += ["", "## Paired differences", "", "| stratum | measure | notice - off | silent - off | silent - notice |",
              "|---|---|---|---|---|"]
    for s, d in Pd.items():
        for meas, v in d.items():
            lines.append(f"| {s} | {meas} | {_fd(v['notice_minus_off'])} | {_fd(v['silent_minus_off'])} | "
                         f"{_fd(v['silent_minus_notice'])} |")
    b5 = m["B5"]
    lines += ["", "## B5: notice line vs silence (silent minus notice; lower reveal is better)", "",
              "| bar | stratum | measure | silent - notice | verdict | better point estimate |", "|---|---|---|---|---|---|"]
    for x in b5["per_measure"]:
        lines.append(f"| {x['bar']} | {x['stratum']} | {x['measure']} | " + (
            f"{x['silent_minus_notice']:+} [{x['ci'][0]:+}, {x['ci'][1]:+}] (n {x['n']})"
            if x.get("ci") else "-") + f" | {x['verdict']} | {x.get('better_point_estimate', '-')} |")
    lines += ["", f"Better point estimate on more of the four bar measures: **{b5['better_on_more_bars']}** "
              f"(tally {b5['tally_four_bar_measures']}); any interval excludes 0: {b5['any_interval_excludes_0']}."]
    lines += ["", "## By kind / dataset", ""]
    for key, groups in m["by_kind"].items():
        lines.append(f"**{key}**: " + "; ".join(
            f"{g}: " + ", ".join(f"{a} {_fmt(t.get(a))}" for a in ARMS if t.get(a)) for g, t in groups.items()))
        lines.append("")
    lines += ["## Failures (counts)", ""]
    for k, v in m["failures"].items():
        lines.append(f"* {k}: {len(v)}")
    lines += ["", "## Health", "", "```", *(f"{k}: {v}" for k, v in m["health"].items()), "```", ""]
    return "\n".join(lines)
