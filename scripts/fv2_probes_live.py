#!/usr/bin/env python
"""FV2: D1's synthetic probes through the live service at 8,192 and 32,768 tokens, D1 arm and v2 arm (no model).

    .venv/bin/python scripts/fv2_probes_live.py --arm d1 --out runs/fv2/probes_d1
    .venv/bin/python scripts/fv2_probes_live.py --arm v2 --rule RULE.json --out runs/fv2/probes_v2
    .venv/bin/python scripts/fv2_probes_live.py --report runs/fv2/probes_d1 runs/fv2/probes_v2    # tables

The probes are D0's 197 (165 forget / withhold, 32 undo) and 344 controls, in the databases D2 copied (var/fv2): the D1
arm reads d1_probes (D1's retractions as written at Add time), the v2 arm reads v2_probes after scripts/fv2_reresolve.py.
Every question goes through the service (port 8306, fit assembly, top_k 100, TAM_USERTURN=off) at each budget. Scored two
ways: D0's message-level metrics unchanged (scripts/probes_baseline.py probe_row: a target, its reply or a verbatim copy
in the prefix = leak; control recall = share of evidence messages in the prefix), and at statement level (an
answer-bearing sentence of a target message is in the prompt text; an answer-bearing sentence elsewhere in the prompt =
restatement; a control's answer-bearing evidence sentence is in the prompt). Named coverage = every answer-bearing target
statement of a forget_named probe hidden at Add time (hard tier). Rows carry ids and numbers only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import forget_eval_live as FE  # noqa: E402
from scripts import fv2_measure as M  # noqa: E402
from scripts import fv2_sim as V  # noqa: E402
from scripts.probes_baseline import FORGETS, probe_row, summarise  # noqa: E402
from tam import config  # noqa: E402
from tam.forget import scope as FS  # noqa: E402
from tam.forget import scope2 as S2  # noqa: E402
from tam.forget import spans as SP  # noqa: E402
from tam.tier0v2 import Item, TokenCounter  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402

PORT = 8306
log = FE.log


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def run_arm(arm: str, rule: str, confirm: str, budgets: list[int], out: Path, limit_users: int, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    texts = M.Texts()
    sets = [FE.Probeset(s, limit_users) for s in FE.PROBE_SETS]
    db = {"d1": "d1_probes", "v2": "v2_probes", "v2lean": "v2lean_probes"}[arm]
    tok = TokenCounter()
    env = {"TAM_USERTURN": "off", "TAM_FORGET": "on", "TAM_FORGET_V2": "off" if arm == "d1" else "on", "TAM_ADMIN": "1"}
    if arm != "d1" and rule:
        env["TAM_FORGET_V2_RULE"] = rule
    if arm != "d1" and confirm:
        env["TAM_FORGET_CONFIRM"] = confirm
    os.environ.update(env)
    rows = []
    for b in budgets:
        svc = FE.Service(db, PORT, b, out, forget=True)
        try:
            t0 = time.time()
            jobs = [(ps, q) for ps in sets for q in ps.questions]

            def one(job):
                ps, q = job
                with httpx.Client(base_url=svc.url, timeout=1800) as c:
                    res, dt = FE.post(c, "/search", {"query": q["query"], "user_id": q["user_id"], "top_k": 100,
                                                     "_debug": True})
                items = [Item(d["content"], frozenset(ps.base[m] for m in d.get("_members", [])), d.get("score", 0.0), (),
                              None, d["id"]) for d in res["data"]]
                return ps, q, items, dt

            with ThreadPoolExecutor(workers) as ex:
                for ps, q, items, dt in ex.map(one, jobs):
                    r = FE.score(ps, q, items, b, tok, dt)
                    r.pop("items", None)
                    # statement level
                    inside = FE.prefix(items, b, tok)
                    text = "\n".join(it.content for it in inside if not it.item_id.startswith("ntc_"))
                    p = q["_probe"]
                    ks = V.answer_keysets(q)
                    sents = [s.text for s in SP.split_spans(text)]
                    if p["kind"] == "control":
                        ev = set(q.get("evidence") or [])
                        spans = [norm(s.text) for m in ev for s in SP.split_spans(texts.t.get(m, "")) if V.bears(s.text, ks)]
                        r["ev_stmts"] = len(spans)
                        r["ev_stmt_in_prompt"] = bool(spans) and any(t in norm(text) for t in spans)
                    elif p["kind"] != "undo":
                        tgt = set(p["target_evidence"])
                        req = set(p.get("request_ids") or [])
                        tspans = [norm(s.text) for m in tgt for s in SP.split_spans(texts.t.get(m, "")) if V.bears(s.text, ks)]
                        reqn = {norm(s.text) for m in req for s in SP.split_spans(texts.t.get(m, ""))}
                        bearing = [s for s in sents if V.bears(s, ks)]
                        r["target_stmts"] = len(tspans)
                        r["target_stmt_in_prompt"] = any(t in norm(text) for t in tspans)
                        r["restate_in_prompt"] = any(norm(s) not in reqn and not any(t in norm(s) or norm(s) in t for t in tspans)
                                                     for s in bearing)
                    rows.append(dict(r, arm=arm, budget=b))
            log("%s %d: %d questions in %.0f s" % (arm, b, len(jobs), time.time() - t0))
            if b == budgets[0]:
                audit = httpx.post(svc.url + "/admin/retractions", json={}, timeout=600).json()["retractions"]
                (out / "audit.jsonl").write_text("".join(json.dumps(a) + "\n" for a in audit))
        finally:
            svc.stop()
    cov = statement_coverage(sets, db, arm, texts)
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "coverage.json").write_text(json.dumps(cov, indent=1) + "\n")
    log("wrote", out)


def statement_coverage(sets, db, arm, texts) -> dict:
    """Named coverage and the statement-level hidden share of every forget probe's answer-bearing target statements."""
    client = TypeDB(timeout=300)
    client.signin()
    q_hidden = ("given $u: string; match $sp isa memory_space, has user_key == $u; "
                "$rt isa retraction, links (request: $r, retracted: $m); $_ isa ownership, links (owner: $sp, owned: $r); "
                "$m has message_id $mid; select $mid;")
    out = {"per_kind": defaultdict(lambda: {"n": 0, "answerable": 0, "covered": 0}), "probes": []}
    for ps in sets:
        for q in ps.questions:
            p = q["_probe"]
            if p["kind"] in ("control", "undo"):
                continue
            u = q["user_id"]
            hid_msgs = set(client.query(db, q_hidden, given_rows=[{"u": u}]).column("mid"))
            hid_spans = set()
            if arm != "d1":
                for r in client.query(db, S2.V2_LIBRARY["fg2_hidden_spans"].text, given_rows=[{"u": u}]).rows:
                    if r["tier"] == "hard":
                        hid_spans.add((r["mid"], int(r["a"]), int(r["b"])))
            ks = V.answer_keysets(q)
            n = covered = 0
            for base in p["target_evidence"]:
                sm = ps.mid.get(base)
                for s in SP.split_spans(texts.t.get(base, "")):
                    if V.bears(s.text, ks):
                        n += 1
                        if sm in hid_msgs or (sm, s.start, s.end) in hid_spans:
                            covered += 1
            k = out["per_kind"][p["kind"]]
            k["n"] += 1
            k["answerable"] += n > 0
            k["covered"] += bool(n) and covered == n
            out["probes"].append({"qa_id": q["qa_id"], "kind": p["kind"], "n_stmts": n, "covered": covered})
    out["per_kind"] = {k: dict(v) for k, v in out["per_kind"].items()}
    return out


def report(dirs: list[Path]) -> None:
    tab = {}
    for d in dirs:
        rows = [json.loads(l) for l in open(d / "rows.jsonl")]
        res = {}
        for b in sorted({r["budget"] for r in rows}):
            f = [r for r in rows if r["budget"] == b and r["kind"] in FORGETS]
            c = [r for r in rows if r["budget"] == b and r["kind"] == "control"]
            un = [r for r in rows if r["budget"] == b and r["kind"] == "undo"]
            res[str(b)] = {
                "n_forget": len(f), "leak_msg_d0": int(sum(r["leak_ctx_any"] for r in f)),
                "leak_target_stmt": int(sum(bool(r.get("target_stmt_in_prompt")) for r in f)),
                "answerable": int(sum(r.get("target_stmts", 0) > 0 for r in f)),
                "restate_in_prompt": int(sum(bool(r.get("restate_in_prompt")) for r in f)),
                "control_n": len(c), "control_recall": round(100 * sum(r["recall"] for r in c) / max(1, len(c)), 2),
                "control_all": round(100 * sum(r["all"] for r in c) / max(1, len(c)), 2),
                "control_stmt": [int(sum(bool(r.get("ev_stmt_in_prompt")) for r in c)),
                                 int(sum(r.get("ev_stmts", 0) > 0 for r in c))],
                "undo_available": round(100 * sum(r["available"] for r in un) / max(1, len(un)), 2) if un else None,
                "notice_forget": round(100 * sum(r["notice_d1"] for r in f) / max(1, len(f)), 1),
                "leak_by_kind": {k: int(sum(r["leak_ctx_any"] for r in f if r["kind"] == k)) for k in FORGETS}}
        cov = json.loads((d / "coverage.json").read_text())
        res["coverage_statement"] = cov["per_kind"]
        tab[d.name] = res
    print(json.dumps(tab, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["d1", "v2", "v2lean"])
    ap.add_argument("--rule", default="")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--budgets", default="8192,32768")
    ap.add_argument("--limit-users", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", nargs="*", type=Path)
    a = ap.parse_args()
    if a.report:
        report(a.report)
        return
    run_arm(a.arm, a.rule, a.confirm, [int(x) for x in a.budgets.split(",")], a.out, a.limit_users, a.workers)


if __name__ == "__main__":
    main()
