#!/usr/bin/env python
"""FV2: re-resolve the requests of stored users under detector v2 + statement-level scope (the v2 arm's database).

    export TAM_VAR_DIR=$PWD/var/fv2 TAM_TYPEDB_GRPC=127.0.0.1:58629 TAM_TYPEDB_HTTP=http://127.0.0.1:59629
    .venv/bin/python scripts/fv2_reresolve.py --db v2_probes --users file_or_ids --rule JSON_OR_FILE [--confirm VERDICTS]

The D2 databases hold D1's retractions, written at Add time. The v2 arm needs the same messages with v2's retractions,
so for each listed user this script (1) deletes the user's retractions and revocations, (2) replays the user's
messages in order through the service's own Add-time code (`MemoryService._forget_tx` with TAM_FORGET_V2 on: detector
v2, `Resolver2.resolve2`, `write_retraction2`), one write transaction per request. Messages, embeddings and the
keyword sidecar are untouched. Run on a copy of the D2 database (var/fv2/typedb/data/v2_*), never on D1's.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.forget import detect2 as D2  # noqa: E402
from tam.forget import scope as FS  # noqa: E402
from tam.forget import scope2 as S2  # noqa: E402
from tam.models import Embedder  # noqa: E402
from tam.service import queries as Q  # noqa: E402
from tam.service.core import AddRequest, Message, MemoryService, ServiceConfig, _Planned, _naive  # noqa: E402
from tam.typedb import TypeDB, TypeDBError  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


DELETE_HIDES = ("match $sp isa memory_space, has user_key == $u; $_ isa ownership, links (owner: $sp, owned: $req); "
                "$rt isa retraction, links (request: $req); $h isa span_hide, links (by: $rt); delete $h;")
DELETE_RETRACTIONS = ("match $sp isa memory_space, has user_key == $u; $_ isa ownership, links (owner: $sp, owned: $req); "
                      "$rt isa retraction, links (request: $req); delete $rt;")
DELETE_REVOCATIONS = ("match $sp isa memory_space, has user_key == $u; $_ isa ownership, links (owner: $sp, owned: $req); "
                      "$rv isa revocation, links (request: $req); delete $rv;")
DELETE_SPANS = ("match $sp isa memory_space, has user_key == $u; $_ isa ownership, links (owner: $sp, owned: $m); "
                "$m isa chat_source; $s isa message_span, links (container: $m); delete $s;")


def load_user(db: TypeDB, database: str, uid: str):
    """[(mid, seq, role, name, session key, said_at text, content)] in seq order."""
    mx = Q.run(db, Q.LIBRARY["max_seq"], [{"u": uid}], database=database).rows
    top = mx[0].get("max") if mx else None
    if top is None:
        return []
    lay = Q.run(db, Q.LIBRARY["fg_layout"], [{"u": uid, "rseq": int(top) + 1}], database=database).rows
    meta = {r["mid"]: r for r in lay}
    out = []
    for lo in range(0, int(top) + 1, 5000):
        for r in Q.run(db, Q.LIBRARY["user_messages"], [{"u": uid, "lo": lo, "hi": lo + 5000}], database=database).rows:
            m = meta[r["mid"]]
            out.append((r["mid"], int(m["s"]), m["spk"], m.get("nm"), m["sk"], m.get("t"), r["c"]))
    out.sort(key=lambda x: x[1])
    return out


def reresolve_user(svc: MemoryService, uid: str, cfg: dict) -> dict:
    db, name = svc.db, svc.cfg.database
    stats = {"user": uid, "requests": 0, "model_confirmed": 0, "candidates_unconfirmed": 0}
    for attempt in range(8):
        try:
            with db.transaction(name, "write") as tx:
                for q in (DELETE_HIDES, DELETE_SPANS, DELETE_REVOCATIONS, DELETE_RETRACTIONS):
                    tx.query("given $u: string; " + q, given_rows_json=json.dumps([{"u": uid}]))
                tx.commit()
            break
        except TypeDBError as e:
            if attempt == 7:
                raise
            log("delete retry for %s: %s" % (uid, ",".join(e.codes) or e.code))
            time.sleep(0.5 * (attempt + 1))
    msgs = load_user(db, name, uid)
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%S.%f")
    for i, (mid, seq, role, nm, sk, t, content) in enumerate(msgs):
        if role != "user":
            continue
        det = D2.classify2(content, _naive(t), svc.confirmer)
        if det.request is None:
            if det.candidate:
                stats["candidates_unconfirmed"] += 1
            continue
        if det.source == "model":
            stats["model_confirmed"] += 1
        # the request plus the assistant messages that follow it (its acknowledgement)
        group = [msgs[i]]
        j = i + 1
        while j < len(msgs) and msgs[j][2] == "assistant" and msgs[j][4] == sk:
            group.append(msgs[j])
            j += 1
        mids = [g[0] for g in group]
        messages = [Message(g[2], g[6], g[5], g[3]) for g in group]
        req = AddRequest("replay-" + mid, uid, sk, messages, "")
        fr = _Planned(0, det.request, replacement=det.replacement)
        r = det.request
        if r.scope == "topic" and r.topic:
            tv, sv = svc._embed([FS.topic_text(r.topic, svc.embedder), r.topic])
            fr.tv, fr.sv = tv, sv
        for attempt in range(8):      # concurrent users can conflict at commit (STC2); the work is deterministic: retry
            try:
                with db.transaction(name, "write") as tx:
                    svc._forget_tx(tx, req, mids, seq, sk, [fr], now)
                    tx.commit()
                break
            except TypeDBError as e:
                stats["retries"] = stats.get("retries", 0) + 1
                if attempt == 7:
                    raise
                log("commit retry for %s: %s" % (uid, ",".join(e.codes) or e.code))
                time.sleep(0.5 * (attempt + 1))
        stats["requests"] += 1
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--users", default="", help="a file with one user id per line, or comma-separated ids")
    ap.add_argument("--split", choices=["test", "all", "fresh"], default="", help="D2's final sample users (test), or every user of --db")
    ap.add_argument("--rule", default="", help="Rule2 JSON or a file holding it")
    ap.add_argument("--d1-rule", default="", help="TopicRule JSON (default: D1's)")
    ap.add_argument("--confirm", default="", help="verdict file for model-confirmed candidates (CacheConfirmer)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.split:
        from scripts import d2_answers as D2A
        data = D2A.Data()
        sample = D2A.load_sample()
        kinds = ("FP", "CT") if "probes" in a.db else ("PF", "PN")
        if a.split == "test":
            users = sorted({data.q[qa]["user_id"] for k in kinds for qa in sample["order"][k][:17] if qa})
        elif a.split == "fresh":
            from scripts import fv2_sim_pm as VP
            users = VP.pick_personas(0, "fresh")
        else:
            users = sorted({q["user_id"] for q in data.q.values() if data.stratum.get(q["qa_id"]) in kinds})
    else:
        users = [u.strip() for u in (Path(a.users).read_text().split() if Path(a.users).exists() else a.users.split(","))
                 if u.strip()]
    rule2 = S2.DEFAULT_RULE2
    if a.rule:
        rule2 = S2.Rule2.from_json(a.rule if a.rule.startswith("{") else Path(a.rule).read_text())
    cfg = ServiceConfig(database=a.db, forget=True, forget_v2=True, forget_v2_rule=rule2, forget_confirm=a.confirm,
                        check_dry_run=False, admin=True,
                        forget_rule=FS.TopicRule.from_json(a.d1_rule) if a.d1_rule else FS.DEFAULT_RULE,
                        sidecar_dir=config.VAR_DIR / "sidecar", log_dir=config.VAR_DIR / "service")
    svc = MemoryService(cfg, embedder=Embedder(), db=TypeDB(timeout=300))
    svc.db.signin()
    from tam.forget.schema import define_extension, define_extension_v2
    define_extension(svc.db, a.db)
    define_extension_v2(svc.db, a.db)
    t0 = time.time()
    out = []
    lock = threading.Lock()

    def one(u):
        s = reresolve_user(svc, u, {})
        with lock:
            out.append(s)
            if len(out) % 5 == 0:
                log("%d/%d users, %.0fs" % (len(out), len(users), time.time() - t0))
        return s

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, users))
    log("done: %d users, %d requests, %.0fs" % (len(out), sum(s["requests"] for s in out), time.time() - t0))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"rule": rule2.text(), "db": a.db, "users": len(out),
                                     "requests": sum(s["requests"] for s in out),
                                     "model_confirmed": sum(s["model_confirmed"] for s in out),
                                     "candidates_unconfirmed": sum(s["candidates_unconfirmed"] for s in out),
                                     "seconds": round(time.time() - t0)}, indent=1) + "\n")


if __name__ == "__main__":
    main()
