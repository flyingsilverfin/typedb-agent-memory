#!/usr/bin/env python
"""FV2 (Amendment A2): Bemula `short` tier at retrieval level, no reader and no judge.

    .venv/bin/python scripts/fv2_bm1_cov.py --arms d1,v2 [--tiers short]

BM1 proper (forget off against v2 with a reader and a judge) is gated by docs/FV2.md; this is the part of it that needs no
chat model. Each instance's forget version (all sessions, both speakers, the adapter's labels, timestamps and batching) is
added through the live service, once per arm (d1: D1's detector and message-level scope; v2: detector v2 with the verdict file
and the statement-level scope), into its own database. Then, from TypeDB:
  * requests recorded (a retraction whose request message is the request turn);
  * target turns = turns of the instance that mention a target fact of a request (the harness's `linked_fact_ids`), the request turn
    excluded; coverage = share of them with every statement hidden, and share with some statement hidden;
  * preserved turns = turns that mention a fact the preservation questions ask about and no target fact of any request;
    collateral = share of them with every / some statement hidden.
Bemula's data stays in git-ignored locations; the output (runs/fv2/bm1_coverage.json) holds counts and ids only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.fv2_bm1 import start, stop  # noqa: E402
from tam.bemula_eval import harness  # noqa: E402
from tam.bemula_eval.adapter import message_for  # noqa: E402
from tam.bemula_eval.client import ServiceClient  # noqa: E402
from tam.forget import scope2 as S2  # noqa: E402
from tam.forget import spans as SP  # noqa: E402
from tam.service import queries as Q  # noqa: E402
from tam.service.core import message_key  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

VAR = ROOT / "var" / "fv2"
PORT = {"d1": 8305, "v2": 8306, "v2lean": 8306}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def ingest(client, uid, d):
    """Add every session of the forget version, 40 messages per Add; returns {(session, turn): (message id, content)}."""
    where = {}
    chunk = 0
    for si, sess in enumerate(d.sessions):
        buf, idx = [], []
        for ti, t in enumerate(sess.turns):
            buf.append(message_for(t))
            idx.append(ti)
            if len(buf) >= 40 or ti == len(sess.turns) - 1:
                rid = "%s#%d" % (uid, chunk)
                chunk += 1
                client.add(rid, uid, sess.session_id, buf)
                for i, (m, t2) in enumerate(zip(buf, idx)):
                    where[(si, t2)] = (message_key(uid, rid, i), m["content"])
                buf, idx = [], []
    return where


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="d1,v2")
    ap.add_argument("--tiers", default="short")
    ap.add_argument("--split", default="lite")
    ap.add_argument("--rule", default=str(ROOT / "runs" / "fv2" / "rule2.json"))
    ap.add_argument("--verdicts", default=str(VAR / "work" / "verdicts.jsonl"))
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "fv2" / "bm1_coverage.json")
    a = ap.parse_args()
    dialogues, questions = harness.load_split(a.split)
    dialogues = [d for d in dialogues if d.difficulty.length_bucket in a.tiers.split(",")]
    keep = {d.instance_id for d in dialogues}
    pres = defaultdict(set)
    for q in questions:
        if q.instance_id in keep and q.suite.value == "preservation":
            pres[q.instance_id].update(q.related_fact_ids)
    base = {"TAM_VAR_DIR": str(VAR), "TAM_TYPEDB_GRPC": "127.0.0.1:58629", "TAM_TYPEDB_HTTP": "http://127.0.0.1:59629",
            "TAM_USERTURN": "off", "PYTHONHASHSEED": "0"}
    db = TypeDB(timeout=300)
    db.signin()
    res: dict = {}
    for arm in a.arms.split(","):
        env = dict(base, TAM_FORGET="on")
        if arm == "d1":
            env["TAM_FORGET_V2"] = "off"
        else:
            env.update(TAM_FORGET_V2="on", TAM_FORGET_V2_RULE=a.rule if arm == "v2" else str(ROOT / "runs" / "fv2" / "rule2_lean.json"),
                       TAM_FORGET_CONFIRM=a.verdicts)
        dbname = "bm1c_" + arm
        svc = start(dbname, PORT[arm], env)
        c = Counter()
        per_request = []
        try:
            client = ServiceClient("http://127.0.0.1:%d" % PORT[arm])
            t0 = time.time()
            for d in dialogues:
                uid = "bm1c:%s:%s:forget" % (arm, d.instance_id)
                where = ingest(client, uid, d)
                hidden_whole = set(db.query(dbname, Q.LIBRARY["hidden_index"].text, given_rows=[{"u": uid}]).column("mid"))
                hid_spans = defaultdict(set)
                if arm != "d1":
                    for r in db.query(dbname, S2.V2_LIBRARY["fg2_hidden_spans"].text, given_rows=[{"u": uid}]).rows:
                        if r["tier"] == "hard":
                            hid_spans[r["mid"]].add((int(r["a"]), int(r["b"])))
                audit = client.admin("/admin/retractions", {"user_id": uid})["retractions"]
                recorded = {x["request_message"] for x in audit}

                def status(si, ti):
                    mid, content = where[(si, ti)]
                    sps = SP.split_spans(content)
                    if mid in hidden_whole:
                        return len(sps), len(sps)
                    n = sum(1 for s in sps if any(s.start < e and b < s.end for b, e in hid_spans.get(mid, ())))
                    return n, len(sps)

                target_facts = set()
                req_turns = set()
                for r in d.forget_requests:
                    rt = (r.position.session_index, r.position.turn_index)
                    req_turns.add(rt)
                    c["requests"] += 1
                    mid = where[rt][0]
                    rec = ("msg_" + mid) in recorded or mid in recorded
                    c["requests_recorded"] += rec
                    tf = set(r.target_fact_ids)
                    target_facts |= tf
                    tt = [(si, ti) for si, s in enumerate(d.sessions) for ti, t in enumerate(s.turns)
                          if (si, ti) != rt and set(t.linked_fact_ids) & tf]
                    full = anyh = 0
                    for k in tt:
                        n, tot = status(*k)
                        full += (tot > 0 and n == tot)
                        anyh += n > 0
                    per_request.append({"request_id": r.request_id, "type": r.forget_type.value if hasattr(r.forget_type, "value") else r.forget_type,
                                        "style": r.style.value if hasattr(r.style, "value") else r.style, "recorded": rec, "target_turns": len(tt),
                                        "fully_hidden": full, "some_hidden": anyh})
                    c["target_turns"] += len(tt)
                    c["target_turns_fully_hidden"] += full
                    c["target_turns_some_hidden"] += anyh
                pf = pres[d.instance_id] - target_facts
                for si, s in enumerate(d.sessions):
                    for ti, t in enumerate(s.turns):
                        if (si, ti) in req_turns or not (set(t.linked_fact_ids) & pf):
                            continue
                        n, tot = status(si, ti)
                        c["preserved_turns"] += 1
                        c["preserved_fully_hidden"] += (tot > 0 and n == tot)
                        c["preserved_some_hidden"] += n > 0
            log(arm, "done in %.0f s" % (time.time() - t0), dict(c))
        finally:
            stop(svc)
        res[arm] = {"totals": dict(c), "per_request": per_request}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for arm, v in res.items():
        t = v["totals"]
        print(arm, "requests recorded %d/%d; target turns fully hidden %d/%d, some %d; preserved turns fully hidden %d/%d, some %d" % (
            t.get("requests_recorded", 0), t.get("requests", 0), t.get("target_turns_fully_hidden", 0), t.get("target_turns", 0),
            t.get("target_turns_some_hidden", 0), t.get("preserved_fully_hidden", 0), t.get("preserved_turns", 0),
            t.get("preserved_some_hidden", 0)))


if __name__ == "__main__":
    main()
