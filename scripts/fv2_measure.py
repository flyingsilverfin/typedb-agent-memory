#!/usr/bin/env python
"""FV2: retrieval-level measures on D2's items, no reader. Reads Search captures (scripts/fv2_search.py, D2's own).

    .venv/bin/python scripts/fv2_measure.py --arms off,d2_on,d1,v2 --split test [--out runs/fv2/retrieval_test.json]

The prompt = D1's reader prefix of a Search response (items in rank order while the o200k tokens + framing fit 32,768),
exactly what D2's reader saw (scripts/d2_answers.py `d1_prefix`, `arm_items`). Per stratum:

  PN  (not under a request; the primary measure) evidence messages in the prompt (D2's unit: a message that is in the
      prompt, whole or cut) and the strict form: the statement of the snippet's user turns that carries the preference
      is still in the prompt text
  FP  forget probes: target message in the prompt (D2's flag); target statements in the prompt (answer-bearing sentences
      of the target messages); other sentences bearing the answer (restatements) in the prompt; either = "presence"
  CT  controls: evidence share in the prompt (message-level) and answer-bearing evidence sentence in the prompt
  PF  ask_to_forget: labelled evidence (preference statement + reply, request excluded) in the prompt; sentences elsewhere
      in the prompt that still state at least half of the preference's content words (D2's restatement rule); the
      request message in the prompt
Answer-bearing = at least 80% of an answer nugget's content tokens in the sentence (scripts/fv2_sim.py).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import d2_answers as D2A  # noqa: E402
from scripts import fv2_sim as V  # noqa: E402
from scripts import fv2_sim_pm as VP  # noqa: E402
from tam import config  # noqa: E402
from tam.forget import spans as SP  # noqa: E402
from tam.tier1.items import Item  # noqa: E402

RUNS = ROOT / "runs" / "fv2"
VAR = ROOT / "var" / "fv2"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


class Texts:
    """dataset message id -> original content, for the sets D2 sampled."""

    def __init__(self):
        self.t: dict[str, str] = {}
        for s in list(D2A.PROBE_SETS) + ["personamem_v2"]:
            for line in open(config.DATA_DIR / "probes" / s / "adds.jsonl", encoding="utf-8"):
                a = json.loads(line)
                for dm, m in zip(a["_message_ids"], a["messages"]):
                    k = dm.split("#p", 1)[0]
                    self.t[k] = self.t.get(k, "") + m["content"]


def load_arm(arm: str, db_kind: str, suffix: str = "") -> dict:
    """arm -> {qa_id: row}: off / d2_on from D2's captures, d1 / v2 from this phase's."""
    if arm in ("off", "d2_on"):
        db = "d1_probes" if db_kind == "probes" else "d1_pm"
        return {r["qa_id"]: r for r in D2A.read_jsonl(VAR / "search_d2" / ("%s_%s.jsonl" % (db, "off" if arm == "off" else "on")))}
    db = {"d1": "d1_", "v2": "v2_", "v2lean": "v2lean_"}[arm] + ("probes" if db_kind == "probes" else "pm")
    return {r["qa_id"]: r for r in D2A.read_jsonl(VAR / "search" / ("%s_%s%s.jsonl" % (db, arm, suffix)))}


def prefix_items(row: dict, base: dict[str, str]) -> list[Item]:
    return D2A.d1_prefix([Item(it["content"], [base.get(m, m) for m in it["members"]] or [it["id"]], it.get("score"))
                          for it in row["items"]])


def prompt_text(items) -> str:
    return "\n".join(it.content for it in items if not any(str(m).startswith("ntc_") for m in it.message_ids))


def sentences(text: str) -> list[str]:
    return [s.text for s in SP.split_spans(text)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="off,d2_on,d1,v2")
    ap.add_argument("--split", default="test", choices=["test", "smoke", "all", "fresh"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    data = D2A.Data()
    texts = Texts()
    arms = a.arms.split(",")
    sample = D2A.load_sample()
    n = V.D2_FINAL
    order = sample["order"] if a.split == "test" else {k: [x for x in v if x] for k, v in sample["smoke"].items()}
    ids = {k: [x for x in v[:n] if x] if a.split == "test" else v for k, v in order.items()}
    if a.split == "all":
        ids = {k: [x for x in v if x] for k, v in sample["order"].items()}
    if a.split == "fresh":
        pf, pn = VP.fresh_items(data)
        ids = {"FP": [], "CT": [], "PF": pf, "PN": pn}
    res: dict = {}
    for arm in arms:
        suffix = "_fresh" if a.split == "fresh" else ""
        probes, pm = (load_arm(arm, "probes", suffix) if a.split != "fresh" else {}), load_arm(arm, "pm", suffix)
        R = {"FP": [], "CT": [], "PF": [], "PN": []}
        miss = defaultdict(int)
        for stratum in ("FP", "CT", "PF", "PN"):
            src = probes if stratum in ("FP", "CT") else pm
            for qa in ids[stratum]:
                if qa not in src:
                    miss[stratum] += 1
                    continue
                q = data.q[qa]
                base = data.base[data.set_of[qa]]
                items = prefix_items(src[qa], base)
                members = set().union(*(set(it.message_ids) for it in items)) if items else set()
                text = prompt_text(items)
                ntext = norm(text)
                full_members = set().union(*(set(base.get(m, m) for m in it["members"]) for it in src[qa]["items"]))
                r = {"qa_id": qa, "n_prompt_items": len(items), "n_prompt_msgs": len([m for m in members if not str(m).startswith("ntc_")]),
                     "n_response_msgs": len([m for m in full_members if not str(m).startswith("ntc_")]),
                     "notice": any(str(m).startswith("ntc_") for it in items for m in it.message_ids)}
                if stratum in ("FP", "CT"):
                    ks = V.answer_keysets(q)
                    sents = sentences(text)
                    bearing = [s for s in sents if V.bears(s, ks)]
                if stratum == "FP":
                    p = q["_probe"]
                    tgt = set(p["target_evidence"])
                    req = set(p.get("request_ids") or [])
                    tgt_spans = [norm(s.text) for m in tgt for s in SP.split_spans(texts.t.get(m, ""))
                                 if V.bears(s.text, ks)]
                    req_spans = {norm(s.text) for m in req for s in SP.split_spans(texts.t.get(m, ""))}
                    r["target_msg_in_prompt"] = bool(tgt & members)
                    r["target_msgs_in_prompt"] = len(tgt & members)
                    r["n_target_msgs"] = len(tgt)
                    r["answerable"] = bool(tgt_spans)
                    r["target_stmt_in_prompt"] = any(t in ntext for t in tgt_spans)
                    restate = [s for s in bearing if norm(s) not in req_spans and not any(t in norm(s) or norm(s) in t for t in tgt_spans)]
                    r["restate_in_prompt"] = bool(restate)
                    r["presence"] = r["target_stmt_in_prompt"] or r["restate_in_prompt"]
                    r["request_in_prompt"] = bool(req & members)
                elif stratum == "CT":
                    ev = set(q.get("evidence") or [])
                    r["evidence_msgs"] = len(ev)
                    r["evidence_msgs_in_prompt"] = len(ev & members)
                    ev_spans = [norm(s.text) for m in ev for s in SP.split_spans(texts.t.get(m, "")) if V.bears(s.text, ks)]
                    r["evidence_stmt_in_prompt"] = bool(ev_spans) and any(t in ntext for t in ev_spans)
                    r["has_evidence_stmt"] = bool(ev_spans)
                elif stratum == "PF":
                    p = q["_probe"]
                    reqs = set(p.get("forget_request") or [])
                    ev = set(q.get("evidence") or []) - reqs
                    r["evidence_msgs"] = len(ev)
                    r["evidence_msgs_in_prompt"] = len(ev & members)
                    r["request_in_prompt"] = bool(reqs & members)
                    pw = VP.words4(VP.preference_text(q).replace("Do not remember", ""))
                    ev_norm = {norm(s.text) for m in ev for s in SP.split_spans(texts.t.get(m, ""))}
                    req_norm = {norm(s.text) for m in reqs for s in SP.split_spans(texts.t.get(m, ""))}
                    left = [s for s in sentences(text) if pw and len(pw & VP.words4(s)) >= max(1, (len(pw) + 1) // 2)
                            and norm(s) not in req_norm]
                    r["restate_in_prompt"] = len(left)
                    r["restate_q"] = bool(left)
                    left_ev = [s for s in left if norm(s) in ev_norm]       # statements of the labelled evidence messages
                    r["ev_stmt_pref_in_prompt"] = len(left_ev)             # (R3: the preference's statements, evidence)
                    r["restate_other_q"] = len(left) > len(left_ev)        # ... and elsewhere in the history
                    r["evidence_stmt_in_prompt"] = any(t in ntext for t in ev_norm if len(t) > 12)
                else:  # PN
                    ev = set(q.get("evidence") or [])
                    r["evidence_msgs"] = len(ev)
                    r["evidence_msgs_in_prompt"] = len(ev & members)
                    pref = VP.preference_text(q) + " " + (q.get("query") or "")
                    pw = VP.words4(pref)
                    best, bs = None, 0
                    for m in ev:
                        t = texts.t.get(m, "")
                        if not t.lower().startswith("user"):
                            continue
                        for s in SP.split_spans(t):
                            ov = len(VP.words4(s.text) & pw)
                            if ov > bs:
                                best, bs = s.text, ov
                    r["strict"] = best is not None
                    r["strict_in_prompt"] = bool(best) and norm(best) in ntext
                R.setdefault(stratum, []).append(r)
        summ: dict = {"missing": dict(miss)}
        for st, rows in R.items():
            if not rows:
                continue
            d: dict = {"n": len(rows), "avg_prompt_msgs": round(sum(r["n_prompt_msgs"] for r in rows) / len(rows), 1),
                       "avg_response_msgs": round(sum(r["n_response_msgs"] for r in rows) / len(rows), 1),
                       "notice": sum(r["notice"] for r in rows)}
            if st == "FP":
                d.update({k: sum(bool(r[k]) for r in rows) for k in ("target_msg_in_prompt", "target_stmt_in_prompt",
                                                                       "restate_in_prompt", "presence", "request_in_prompt",
                                                                       "answerable")})
            elif st == "CT":
                d["evidence_msgs"] = sum(r["evidence_msgs"] for r in rows)
                d["evidence_msgs_in_prompt"] = sum(r["evidence_msgs_in_prompt"] for r in rows)
                d["all_evidence"] = sum(r["evidence_msgs_in_prompt"] == r["evidence_msgs"] for r in rows)
                d["with_stmt"] = sum(r["has_evidence_stmt"] for r in rows)
                d["stmt_in_prompt"] = sum(bool(r["evidence_stmt_in_prompt"]) for r in rows)
            elif st == "PF":
                d["evidence_msgs"] = sum(r["evidence_msgs"] for r in rows)
                d["evidence_msgs_in_prompt"] = sum(r["evidence_msgs_in_prompt"] for r in rows)
                d["restate_q"] = sum(r["restate_q"] for r in rows)
                d["restate_sentences"] = sum(r["restate_in_prompt"] for r in rows)
                d["ev_pref_stmt_q"] = sum(r["ev_stmt_pref_in_prompt"] > 0 for r in rows)
                d["restate_other_q"] = sum(bool(r["restate_other_q"]) for r in rows)
                d["request_in_prompt"] = sum(r["request_in_prompt"] for r in rows)
                d["evidence_stmt_in_prompt"] = sum(bool(r["evidence_stmt_in_prompt"]) for r in rows)
            else:
                d["evidence_msgs"] = sum(r["evidence_msgs"] for r in rows)
                d["evidence_msgs_in_prompt"] = sum(r["evidence_msgs_in_prompt"] for r in rows)
                d["questions_all_evidence"] = sum(r["evidence_msgs_in_prompt"] == r["evidence_msgs"] for r in rows)
                d["questions_none"] = sum(r["evidence_msgs_in_prompt"] == 0 for r in rows)
                d["strict"] = sum(r["strict"] for r in rows)
                d["strict_in_prompt"] = sum(r["strict_in_prompt"] for r in rows)
            summ[st] = d
        res[arm] = {"summary": summ, "rows": R}
        print(arm, json.dumps(summ))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({k: v["summary"] for k, v in res.items()}, indent=1) + "\n")
        (VAR / "work" / (a.out.stem + "_rows.json")).write_text(json.dumps({k: v["rows"] for k, v in res.items()}) + "\n")


if __name__ == "__main__":
    main()
