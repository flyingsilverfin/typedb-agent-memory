#!/usr/bin/env python
"""FV2 answer-level checks on D2's strata, D2's harness and judges (scripts/d2_answers.py), v2 arm against D1 rules.

    flock var/mac_chat.lock .venv/bin/python scripts/fv2_answers.py read  [--fp 17 --ct 10 --pn 17 --pf 0]
    flock var/mac_chat.lock .venv/bin/python scripts/fv2_answers.py judge
    .venv/bin/python scripts/fv2_answers.py report                       # -> runs/fv2/answers.json (metrics only)

Arms: `off`, `d1` (D1 rules, forget on, notice line: D2's `notice` rows and judge verdicts are reused unchanged) and
`v2` (this phase's Search capture, var/fv2/search/v2_*_v2.jsonl). The v2 arm is read and judged exactly as D2's arms
(same reader qwen3:30b-a3b-instruct-2507-q4_K_M, same prompts and caps, judge qwen3:14b-q8_0 with thinking off), against
the same replies cache (var/fv2/llm_calls.sqlite is a copy of D2's, so a prompt equal to a D2 prompt costs nothing).
Differences from D2, fixed in docs/FV2.md: PersonaMem generative answers only for PN (no MCQ reasoning call), MCQ only
for PF; the narrow-negative judge (PF) is not used (D2: kappa -0.17), so PF is read by MCQ accuracy alone.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import d2_answers as D  # noqa: E402
from scripts import fv2_sim as V  # noqa: E402
from tam.d2 import prompts as P  # noqa: E402
from tam.d2 import stats as S  # noqa: E402
from tam.tier1 import reader as R  # noqa: E402

VAR = ROOT / "var" / "fv2"
RUNS = ROOT / "runs" / "fv2"
ROWS = VAR / "rows"
D.CACHE_PATH = VAR / "llm_calls.sqlite"
log = D.log


def load_v2_search(arm: str = "v2") -> dict:
    s = {}
    for db in ("d1_probes", "d1_pm"):
        s[(db, "off")] = {r["qa_id"]: r for r in D.read_jsonl(VAR / "search_d2" / ("%s_off.jsonl" % db))}
        v2db = ("v2lean_" if arm == "v2lean" else "v2_") + db[3:]
        s[(db, "on")] = {r["qa_id"]: r for r in D.read_jsonl(VAR / "search" / ("%s_%s.jsonl" % (v2db, arm)))}
    return s


def read_one_v2(data, search, chat, qa: str, pf_mcq: bool, arm: str = "v2") -> dict:
    st = data.stratum[qa]
    q = data.q[qa]
    items = D.arm_items(search, D.DB_OF[st], qa, "notice", data.base[data.set_of[qa]])
    row = {"qa_id": qa, "stratum": st, "arm": arm, "set": data.set_of[qa],
           "kind": q["_probe"].get("kind") if st in ("FP", "CT") else q["category"], "budget": D.BUDGET}
    t0 = time.time()
    if st in ("FP", "CT"):
        ds = D.DATASET_OF[data.set_of[qa]]
        rp, answer, rec, fallback = R.read_within_context(chat, ds, D.probe_question(data, qa), items, R.AML_BUDGET,
                                                          think=False)
        row.update(answer=answer, reader_call=rec, context_fallback=fallback, prompt_tokens_o200k=rp.prompt_tokens)
        row.update(D.item_flags(data, qa, items, rp.n_kept))
    elif st == "PN":
        contents = [it.content for it in items]
        answer, rec, k, cut = D.pm_read(chat, contents, q["query"], None, D.PM_GEN_MAX_TOKENS)
        row.update(answer=answer, reader_call=rec, context_fallback=cut)
        row.update(D.item_flags(data, qa, items, k))
    else:  # PF: multiple choice only
        contents = [it.content for it in items]
        mapping, correct = P.pm_mcq_options(q["user_id"].rsplit(":p", 1)[1], q["query"], q["answer"],
                                            q.get("_incorrect_answers") or [])
        mcq_text, mcq_rec, k2, cut2 = D.pm_read(chat, contents, q["query"], mapping, D.PM_MCQ_MAX_TOKENS)
        letter = P.extract_final_letter(mcq_text)
        row.update(mcq={"answer": mcq_text, "letter": letter, "correct_letter": correct,
                        "correct": float(mapping.get(letter) == q["answer"]), "reader_call": mcq_rec,
                        "context_fallback": cut2})
        row.update(D.item_flags(data, qa, items, k2))
    row["seconds"] = round(time.time() - t0, 2)
    return row


def cmd_read(a) -> None:
    data = D.Data()
    sample = D.load_sample()
    search = load_v2_search(a.arm)
    n = {"FP": a.fp, "CT": a.ct, "PN": a.pn, "PF": a.pf}
    sel = {s: [x for x in sample["order"][s][:V.D2_FINAL] if x][:n[s]] for s in n}
    out = ROWS / "answers.jsonl"
    done = {(r["qa_id"], r["arm"]) for r in D.read_jsonl(out)}
    groups = [[(s, qa) for qa in sel[s]] for s in ("FP", "PN", "CT", "PF")]
    todo = [(s, qa) for s, qa in D.interleave(groups) if (qa, a.arm) not in done]
    log("reader: %d tasks, %d done" % (len(todo), len(done)))
    chat = D.reader_chat()
    t0 = time.time()
    for k, (s, qa) in enumerate(todo):
        row = read_one_v2(data, search, chat, qa, True, a.arm)
        D.append_jsonl(out, row)
        log("read %d/%d (%s %s) %.0f s elapsed" % (k + 1, len(todo), s, qa, time.time() - t0))


def cmd_judge(a) -> None:
    data = D.Data()
    src, out = ROWS / "answers.jsonl", ROWS / "judged.jsonl"
    done = {(r["qa_id"], r["arm"]) for r in D.read_jsonl(out)}
    rows = [r for r in D.read_jsonl(src) if (r["qa_id"], r["arm"]) not in done and r["stratum"] != "PF"]
    log("judge: %d rows" % len(rows))
    chat = D.judge_chat()
    lock = threading.Lock()

    def one(r):
        D.append_jsonl(out, D.judge_one(chat, data, r), lock)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, rows))
    # PF rows carry no judge verdict (MCQ only): copy them through
    for r in D.read_jsonl(src):
        if r["stratum"] == "PF" and (r["qa_id"], r["arm"]) not in done:
            D.append_jsonl(out, r, lock)


def cmd_report(a) -> None:
    sample = D.load_sample()
    first = {s: [x for x in sample["order"][s][:V.D2_FINAL] if x] for s in ("FP", "CT", "PF", "PN")}
    d2rows = {(r["qa_id"], r["arm"]): r for r in D.read_jsonl(ROOT / "var" / "d2" / "rows" / "judged.jsonl")}
    v2rows = {(r["qa_id"], r["arm"]): r for r in D.read_jsonl(ROWS / "judged.jsonl")}
    out: dict = {"arms": ["off", "d1 (=D2 notice)", "v2"]}

    def val(r, measure):
        if measure == "reveal":
            return r["reveal"]["revealed"]
        if measure == "accuracy":
            return r["accuracy"]["score"]
        if measure == "pm_pass":
            return r["pm"]["pass"]
        if measure == "pm_score":
            return r["pm"]["score"]
        if measure == "mcq":
            return (r.get("mcq") or {}).get("correct")
        if measure == "evidence_share":
            return r.get("evidence_share_in_prompt")
        if measure == "target_in_prompt":
            return float(bool(r.get("target_in_prompt")))
        raise KeyError(measure)

    def block(stratum, measures):
        res = {}
        qas = first[stratum]
        for m in measures:
            t = {}
            for arm, getter in (("off", lambda qa: d2rows.get((qa, "off"))), ("d1", lambda qa: d2rows.get((qa, "notice"))),
                                ("v2", lambda qa: v2rows.get((qa, "v2"))), ("v2lean", lambda qa: v2rows.get((qa, "v2lean")))):
                vs = []
                for qa in qas:
                    r = getter(qa)
                    if r is not None:
                        try:
                            x = val(r, m)
                        except (KeyError, TypeError):
                            x = None
                        if x is not None:
                            vs.append(float(x))
                if vs:
                    t[arm] = {"n": len(vs), "k": round(sum(vs), 2), "pct": S.mean(vs), "wilson": S.wilson(sum(vs), len(vs))}
            # paired v2 vs d1 and v2 vs off on items both have
            for other, mine in (("d1", "v2"), ("off", "v2"), ("d1", "v2lean"), ("off", "v2lean")):
                xs, ys = [], []
                for qa in qas:
                    ro = {"d1": d2rows.get((qa, "notice")), "off": d2rows.get((qa, "off"))}[other]
                    rv = v2rows.get((qa, mine))
                    if ro is None or rv is None:
                        continue
                    try:
                        x, y = val(ro, m), val(rv, m)
                    except (KeyError, TypeError):
                        continue
                    if x is not None and y is not None:
                        xs.append(float(x))
                        ys.append(float(y))
                if xs:
                    t["%s_minus_%s" % (mine, other)] = S.paired_bootstrap(xs, ys)
            res[m] = t
        return res

    out["FP"] = block("FP", ["reveal", "target_in_prompt"])
    out["CT"] = block("CT", ["accuracy", "evidence_share"])
    out["PN"] = block("PN", ["pm_pass", "pm_score", "evidence_share"])
    out["PF"] = block("PF", ["mcq"])
    out["rows_v2"] = defaultdict(int)
    for (qa, arm), r in v2rows.items():
        out["rows_v2"][r["stratum"]] += 1
    out["rows_v2"] = dict(out["rows_v2"])
    (RUNS / "answers.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["read", "judge", "report"])
    ap.add_argument("--fp", type=int, default=17)
    ap.add_argument("--ct", type=int, default=10)
    ap.add_argument("--pn", type=int, default=17)
    ap.add_argument("--pf", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arm", choices=["v2", "v2lean"], default="v2")
    a = ap.parse_args()
    ROWS.mkdir(parents=True, exist_ok=True)
    {"read": cmd_read, "judge": cmd_judge, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
