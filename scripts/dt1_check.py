#!/usr/bin/env python
"""DT1 zero-model checks: gold format, timezone exposure, resolver agreement with gold, and gold-date presence in the
32k Search output before and after the rule-based annotation. No model call, no server, no dataset text in the output.

    .venv/bin/python scripts/dt1_check.py            -> runs/dt1/zero_model.json, runs/dt1/zero_model.md

Search output: the offline twin of the service at its default (fit assembly, vectors only, 32,768-token budget),
dumped by scripts/compare_arms.py --dump-items (docs/STAGE2.md "Served parity" shows the twin reproduces the service's
item ids and content). Annotation = tam.dt1.resolver.annotate_item applied to every returned item.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.dt1 import dates as D  # noqa: E402
from tam.dt1 import resolver as R  # noqa: E402
from tam.tier0v2 import TokenCounter  # noqa: E402

OUT = ROOT / "runs" / "dt1"
PREP = ROOT / "data" / "prepared"
DUMPS = {
    "locomo_refined": ROOT / "runs/arms/t1items/items/A2_fitw0@32768_locomo_refined.jsonl",
    "longmemeval_s": ROOT / "runs/arms/longmemeval_s_full/items/A2_fitw0@32768_longmemeval_s.jsonl",
    "beam_100k": ROOT / "runs/arms/t1items/items/A2_fitw0@32768_beam_100k.jsonl",
}
SEED = 20261107
RELATIVE_KINDS = {"yesterday", "tomorrow", "last_night", "day_before_yesterday", "day_after_tomorrow", "last_weekday",
                  "last_weekend", "this_weekend", "last_week", "next_week", "last_month", "next_month", "last_year",
                  "next_year", "last_month_name", "last_season", "vague_ago", "n_days_ago", "n_weeks_ago",
                  "n_months_ago", "n_years_ago"}   # every rule except "completion" (year for a bare month-day)
BUDGET = 32_768
FRAMING = 4
PREFIX = re.compile(r"^\[(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})\] ", re.M)


def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def base(mid: str) -> str:
    return mid.split("#", 1)[0]


def shift_item(content: str, hours: int) -> str:
    """Rewrite every "[YYYY-MM-DD HH:MM] " prefix as if the platform had read the source time at UTC+8 (hours=-8)."""
    def sub(m):
        dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))
        dt += timedelta(hours=hours)
        return dt.strftime("[%Y-%m-%d %H:%M] ")
    return PREFIX.sub(sub, content)


def load_questions(ds: str) -> list[dict]:
    return list(read_jsonl(PREP / ds / "questions.jsonl"))


def load_messages(ds: str) -> dict[str, tuple[int, str]]:
    """base message id -> (timestamp ms, content) of the first part (enough for the resolver check)."""
    out = {}
    for a in read_jsonl(PREP / ds / "adds.jsonl"):
        for mid, m in zip(a["_message_ids"], a["messages"]):
            out.setdefault(base(mid), (m.get("timestamp"), m["content"]))
    return out


def load_sessions(ds: str) -> list[tuple[str, int]]:
    seen = {}
    for a in read_jsonl(PREP / ds / "adds.jsonl"):
        ts = a["messages"][0].get("timestamp")
        if ts is not None:
            seen.setdefault((a["user_id"], a["session_id"]), ts)
    return [(k[0], v) for k, v in seen.items()]


def utc(ts_ms: int) -> datetime:
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)


# ------------------------------------------------------------------------------------------------ gold format
def gold_survey(ds: str, qs: list[dict]) -> dict:
    tq = [q for q in qs if q.get("governance") == "temporal"]
    kinds = Counter(D.gold_summary_kind(D.parse_gold(q["answer"])) for q in tq)
    n_abs = sum(1 for q in tq if D.date_gold(D.parse_gold(q["answer"])))
    n_rel_only = sum(1 for q in tq if (lambda a: any(x.kind == "anchored" for x in a) and not D.date_gold(a))(D.parse_gold(q["answer"])))
    n_rel_any = sum(1 for q in tq if any(x.kind == "anchored" for x in D.parse_gold(q["answer"])))
    n_list = sum(1 for q in tq if isinstance(q["answer"], list))
    n_multi = sum(1 for q in tq if isinstance(q["answer"], list) and len(q["answer"]) > 1)
    return {"temporal_questions": len(tq), "answer_is_list": n_list, "answer_has_alternatives": n_multi,
            "with_absolute_date_alternative": n_abs, "with_relative_anchored_alternative": n_rel_any,
            "relative_anchored_only_no_absolute": n_rel_only, "by_kind": dict(sorted(kinds.items()))}


# ------------------------------------------------------------------------------------------------ timezone
def tz_exposure(ds: str) -> dict:
    sess = load_sessions(ds)
    hours = Counter()
    low = 0
    midnight = 0
    for _, ts in sess:
        h = utc(ts)
        hours[h.hour] += 1
        if h.hour < 8:
            low += 1
        if h.hour == 0 and h.minute == 0:
            midnight += 1
    n = len(sess)
    return {"sessions": n, "sessions_before_08_wall_clock": low, "share_before_08": round(low / n, 4),
            "sessions_exactly_midnight": midnight, "share_midnight": round(midnight / n, 4),
            "hour_histogram": {str(h): hours[h] for h in sorted(hours)}}


# ------------------------------------------------------------------------------------------------ resolver vs gold
def res_matches(r: R.Resolution, alt: D.GoldAlt) -> str | None:
    """'exact' when the resolution is the gold alternative, 'contains' when the gold day lies inside a wider resolution."""
    if alt.kind == "day":
        d = alt.days[0]
        if r.precision == "day" and r.date_from == d:
            return "exact"
        if r.precision in ("week",) and r.date_from <= d <= r.date_to:
            return "contains"
        if r.precision == "month" and (r.date_from.year, r.date_from.month) == (d.year, d.month):
            return "contains"
    elif alt.kind == "range":
        a, b = alt.days
        if r.precision in ("week",) and (r.date_from, r.date_to) == (a, b):
            return "exact"
        if r.precision in ("week", "day", "month") and r.date_from <= a and b <= r.date_to:
            return "contains"
    elif alt.kind == "md":
        for md in alt.md:
            if r.precision == "day" and (r.date_from.month, r.date_from.day) == md:
                return "exact"
    elif alt.kind == "month":
        if r.precision == "month" and (r.date_from.year, r.date_from.month) == alt.month:
            return "exact"
        if r.precision in ("day", "week") and (r.date_from.year, r.date_from.month) == alt.month:
            return "contains"
    elif alt.kind == "year":
        if r.precision == "year" and r.date_from.year == alt.year:
            return "exact"
        if r.precision == "season" and r.date_from.year == alt.year:
            return "exact"
        if r.precision in ("day", "week", "month") and r.date_from.year == alt.year:
            return "contains"
    return None


def resolver_vs_gold(ds: str, qs: list[dict], msgs: dict, shift_hours: int = 0, kinds: set | None = None) -> dict:
    """For temporal questions with an absolute gold: do the resolutions of their evidence messages agree with it?"""
    out = Counter()
    by_kind = defaultdict(Counter)
    low_hour = Counter()
    for q in qs:
        if q.get("governance") != "temporal":
            continue
        alts = D.date_gold(D.parse_gold(q["answer"]))
        if not alts:
            continue
        out["date_gold_questions"] += 1
        rs = []
        hours_low = False
        for e in q.get("evidence") or []:
            m = msgs.get(base(e))
            if not m or m[0] is None:
                continue
            dt = utc(m[0]) + timedelta(hours=shift_hours)
            if utc(m[0]).hour < 8:
                hours_low = True
            _, found = R.annotate(m[1], dt.date(), kinds=kinds)
            rs.extend(found)
        if not q.get("evidence"):
            out["no_evidence"] += 1
            continue
        if not rs:
            out["no_resolution_in_evidence"] += 1
            by_kind["none"][D.gold_summary_kind(D.parse_gold(q["answer"]))] += 1
            if hours_low:
                low_hour["no_resolution"] += 1
            continue
        best = None
        for r in rs:
            for a in alts:
                mt = res_matches(r, a)
                if mt == "exact":
                    best = "exact"
                elif mt == "contains" and best != "exact":
                    best = "contains"
        out["resolution_" + (best or "conflict")] += 1
        by_kind[best or "conflict"][D.gold_summary_kind(D.parse_gold(q["answer"]))] += 1
        if hours_low:
            low_hour[best or "conflict"] += 1
    n = out["date_gold_questions"]
    res = out["resolution_exact"] + out["resolution_contains"] + out["resolution_conflict"]
    out2 = dict(out)
    out2["share_with_resolution"] = round(res / n, 4) if n else None
    out2["precision_exact"] = round(out["resolution_exact"] / res, 4) if res else None
    out2["precision_exact_or_contains"] = round((out["resolution_exact"] + out["resolution_contains"]) / res, 4) if res else None
    out2["evidence_session_before_08"] = dict(low_hour)
    out2["by_outcome_and_gold_kind"] = {k: dict(v) for k, v in by_kind.items()}
    return out2



REL_WORDS = re.compile(r"\b(ago|before|after|following|week|weekend|few|last|next|since|yesterday)\b", re.IGNORECASE)


def relative_gold_risk(ds: str, qs: list[dict], msgs: dict) -> dict:
    """Where the judge's "do not convert relative <-> absolute" rule bites: temporal golds written only in a relative
    form, and whether their evidence messages would get an absolute annotation."""
    out = Counter()
    by_cat_abs = defaultdict(Counter)
    for q in qs:
        alts = D.parse_gold(q["answer"])
        has_abs = bool(D.date_gold(alts))
        by_cat_abs[q["category"]]["total"] += 1
        by_cat_abs[q["category"]]["absolute_date_alternative"] += int(has_abs)
        if q.get("governance") != "temporal":
            continue
        out["temporal"] += 1
        if has_abs:
            continue
        rel = any(a.kind == "anchored" for a in alts) or any(REL_WORDS.search(a.text) for a in alts)
        # durations and entities are "other"; only golds that are relative TIME expressions count as risk
        if any(a.kind == "anchored" for a in alts) or any(re.search(r"\b(ago|before|after)\b", a.text, re.I) for a in alts):
            out["relative_only_gold"] += 1
            annotated = 0
            for e in q.get("evidence") or []:
                m = msgs.get(base(e))
                if m and m[0] is not None:
                    _, found = R.annotate(m[1], utc(m[0]).date(), kinds=RELATIVE_KINDS)
                    annotated += bool(found)
            out["relative_only_gold_with_annotated_evidence"] += int(annotated > 0)
    out = dict(out)
    out["share_relative_only"] = round(out.get("relative_only_gold", 0) / max(out.get("temporal", 1), 1), 4)
    out["by_category_absolute_date_alternative"] = {k: dict(v) for k, v in sorted(by_cat_abs.items())}
    return out


# ------------------------------------------------------------------------------------------------ presence
def list_text(items: list[dict], contents: list[str] | None = None, only_ev: set | None = None) -> str:
    cs = contents if contents is not None else [it["content"] for it in items]
    if only_ev is None:
        return "\n".join(cs)
    return "\n".join(c for it, c in zip(items, cs) if only_ev & {base(m) for m in it["message_ids"]})


def presence_run(ds: str, qs_t: list[dict], tok: TokenCounter, shift_hours: int = 0, kinds: set | None = None) -> tuple[list[dict], dict]:
    qmap = {q["qa_id"]: q for q in qs_t}
    rows = []
    stats = {"lists": 0, "annotated_lists": 0, "items": 0, "annotated_items": 0, "annotations": 0,
             "kinds": Counter(), "token_overhead": [], "plain_tokens": [], "over_budget_after": 0, "over_budget_before": 0}
    for rec in read_jsonl(DUMPS[ds]):
        q = qmap.get(rec["qa_id"])
        if q is None:
            continue
        items = rec["items"]
        plain = [shift_item(it["content"], shift_hours) if shift_hours else it["content"] for it in items]
        annotated, nres = [], []
        for c in plain:
            a, rs = R.annotate_item(c, kinds=kinds)
            annotated.append(a)
            nres.append(rs)
            for r in rs:
                stats["kinds"][r.kind] += 1
        stats["lists"] += 1
        stats["items"] += len(items)
        stats["annotated_items"] += sum(1 for rs in nres if rs)
        stats["annotations"] += sum(len(rs) for rs in nres)
        if any(nres):
            stats["annotated_lists"] += 1
        tp = sum(tok(c) + FRAMING for c in plain)
        ta = sum(tok(c) + FRAMING for c in annotated)
        stats["token_overhead"].append(ta - tp)
        stats["plain_tokens"].append(tp)
        stats["over_budget_before"] += tp > BUDGET
        stats["over_budget_after"] += ta > BUDGET
        alts = D.parse_gold(q["answer"])
        row = {"qa_id": q["qa_id"], "user_id": q["user_id"], "category": q["category"],
               "gold_kind": D.gold_summary_kind(alts)}
        ev = {base(e) for e in (q.get("evidence") or [])}
        for tag, texts in (("plain", plain), ("annotated", annotated)):
            td_any = D.text_dates(list_text(items, texts))
            row[tag + "_any"] = {k: D.gold_present(alts, td_any, (k,) if k != "abs" else D.ABSOLUTE) for k in ("abs", "day", "range", "md", "month", "year")}
            row[tag + "_any_anchored"] = None
            anch = [a for a in alts if a.kind == "anchored"]
            if anch:
                row[tag + "_any_anchored"] = any(all(d in td_any.days for d in a.days) for a in anch)
            if ev:
                td_ev = D.text_dates(list_text(items, texts, ev))
                row[tag + "_ev"] = {"abs": D.gold_present(alts, td_ev, D.ABSOLUTE)}
            else:
                row[tag + "_ev"] = {"abs": None}
        rows.append(row)
    return rows, stats


def boot_ci(per_user: dict[str, list[float]], n_boot: int = 4000, seed: int = SEED) -> tuple[float, float]:
    users = sorted(per_user)
    rng = np.random.default_rng(seed)
    vals = [np.array(per_user[u]) for u in users]
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(users), size=len(users))
        allv = np.concatenate([vals[i] for i in pick])
        means.append(allv.mean())
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def summarise_presence(rows: list[dict], where: str = "any", key: str = "abs") -> dict:
    """Presence of an absolute gold date before and after, over questions that have one."""
    sel = [r for r in rows if r["plain_" + where][key] is not None] if where == "any" else \
        [r for r in rows if r["plain_ev"]["abs"] is not None]
    if where == "ev":
        b = [1.0 if r["plain_ev"]["abs"] else 0.0 for r in sel]
        a = [1.0 if r["annotated_ev"]["abs"] else 0.0 for r in sel]
    else:
        b = [1.0 if r["plain_any"][key] else 0.0 for r in sel]
        a = [1.0 if r["annotated_any"][key] else 0.0 for r in sel]
    n = len(sel)
    if not n:
        return {"n": 0}
    per_user = defaultdict(list)
    for r, x, y in zip(sel, b, a):
        per_user[r["user_id"]].append(y - x)
    lo, hi = boot_ci(per_user)
    return {"n": n, "before": round(100 * sum(b) / n, 2), "after": round(100 * sum(a) / n, 2),
            "gain_points": round(100 * (sum(a) - sum(b)) / n, 2), "gain_ci95_user_clustered": [round(100 * lo, 2), round(100 * hi, 2)],
            "became_present": int(sum(1 for x, y in zip(b, a) if y > x)), "became_absent": int(sum(1 for x, y in zip(b, a) if y < x))}


def pooled(rows_by_ds: dict[str, list[dict]], where: str = "any", key: str = "abs") -> dict:
    allr = [dict(r) for rs in rows_by_ds.values() for r in rs]
    # user ids are unique across datasets (they carry the dataset prefix)
    return summarise_presence(allr, where, key)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = TokenCounter()
    res: dict = {"seed": SEED, "budget": BUDGET, "dumps": {k: str(v.relative_to(ROOT)) for k, v in DUMPS.items()}}
    rows_by_ds, rows_shift, rows_all_by_ds = {}, {}, {}
    res["with_completion_rule"] = {}
    res["gold_format"], res["timezone"], res["resolver_vs_gold"], res["presence"], res["annotation_stats"] = {}, {}, {}, {}, {}
    for ds in DUMPS:
        qs = load_questions(ds)
        res["gold_format"][ds] = gold_survey(ds, qs)
        msgs = load_messages(ds)
        res["gold_format"][ds]["judge_relative_vs_absolute_risk"] = relative_gold_risk(ds, qs, msgs)
        tz = tz_exposure(ds)
        res["timezone"][ds] = {"exposure": tz,
                               "resolver_vs_gold_as_sent": resolver_vs_gold(ds, qs, msgs, 0, RELATIVE_KINDS),
                               "resolver_vs_gold_if_platform_read_utc_plus_8": resolver_vs_gold(ds, qs, msgs, -8, RELATIVE_KINDS)}
        res["resolver_vs_gold"][ds] = res["timezone"][ds]["resolver_vs_gold_as_sent"]
        tq = [q for q in qs if q.get("governance") == "temporal"]
        rows, st = presence_run(ds, tq, tok, 0, RELATIVE_KINDS)
        rows_by_ds[ds] = rows
        rows_all, st_all = presence_run(ds, tq, tok, 0, None)
        rows_all_by_ds[ds] = rows_all
        res["with_completion_rule"][ds] = {"any_text_abs": summarise_presence(rows_all, "any", "abs"),
                                           "evidence_items_only": summarise_presence(rows_all, "ev"),
                                           "annotations": st_all["annotations"], "kinds_completion": st_all["kinds"].get("completion", 0),
                                           "token_overhead_mean": round(float(np.mean(st_all["token_overhead"])), 1)}
        rows_s, st_s = presence_run(ds, tq, tok, -8, RELATIVE_KINDS)
        rows_shift[ds] = rows_s
        def fin(s):
            o = dict(s)
            o["kinds"] = dict(s["kinds"])
            to = np.array(s["token_overhead"])
            pt = np.array(s["plain_tokens"])
            o["token_overhead_mean"] = round(float(to.mean()), 1)
            o["token_overhead_p95"] = round(float(np.quantile(to, 0.95)), 1)
            o["plain_tokens_mean"] = round(float(pt.mean()), 1)
            del o["token_overhead"], o["plain_tokens"]
            return o
        res["annotation_stats"][ds] = fin(st)
        pres = {"any_text": {k: summarise_presence(rows, "any", k) for k in ("abs", "day", "range", "md", "month", "year")},
                "evidence_items_only": summarise_presence(rows, "ev"),
                "by_gold_kind": {}}
        kinds = sorted({r["gold_kind"] for r in rows})
        for k in kinds:
            sub = [r for r in rows if r["gold_kind"] == k]
            pres["by_gold_kind"][k] = summarise_presence(sub, "any", "abs")
        anch = [r for r in rows if r["plain_any_anchored"] is not None]
        if anch:
            pres["anchored_alternative_anchor_date_present"] = {
                "n": len(anch), "before": round(100 * sum(1 for r in anch if r["plain_any_anchored"]) / len(anch), 2),
                "after": round(100 * sum(1 for r in anch if r["annotated_any_anchored"]) / len(anch), 2)}
        res["presence"][ds] = pres
        # shift scenario
        res["timezone"][ds]["presence_if_platform_read_utc_plus_8"] = {
            "any_text_abs": summarise_presence(rows_s, "any", "abs"), "evidence_items_only": summarise_presence(rows_s, "ev")}
        res["timezone"][ds]["annotation_stats_if_utc_plus_8"] = fin(st_s)
        print(ds, "done", file=sys.stderr, flush=True)
    res["presence_pooled"] = {"any_text_abs": pooled(rows_by_ds, "any", "abs"), "evidence_items_only": pooled(rows_by_ds, "ev"),
                              }
    res["presence_pooled_with_completion_rule"] = {"any_text_abs": pooled(rows_all_by_ds, "any", "abs"), "evidence_items_only": pooled(rows_all_by_ds, "ev")}
    res["presence_pooled_if_utc_plus_8"] = {"any_text_abs": pooled(rows_shift, "any", "abs"),
                                            "evidence_items_only": pooled(rows_shift, "ev")}
    gain = res["presence_pooled"]["any_text_abs"]["gain_points"]
    res["kill_rule"] = {"rule": "stop if pooled gold-date presence gain (any retrieved text, absolute date golds) < +10 points",
                        "pooled_gain_points": gain, "killed": bool(gain < 10.0)}
    (OUT / "zero_model.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "zero_model_rows.json").write_text(json.dumps({ds: [{k: v for k, v in r.items()} for r in rs] for ds, rs in rows_by_ds.items()}) + "\n")
    print(json.dumps(res["presence_pooled"], indent=1))
    print(json.dumps(res["kill_rule"], indent=1))


if __name__ == "__main__":
    main()
