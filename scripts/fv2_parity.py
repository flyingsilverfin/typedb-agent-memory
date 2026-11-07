#!/usr/bin/env python
"""FV2: the simulator (which fitted Rule2) against the live service on the same users (development users only).

    .venv/bin/python scripts/fv2_parity.py --db v2_probes --users FILE --rule runs/fv2/rule2.json

Reads the statements a user's retractions hide in TypeDB (fg2_hidden_spans: hard tier, plus messages hidden whole) after
scripts/fv2_reresolve.py, and the same set from scripts/fv2_sim.py's decision code; prints the counts and the differences.
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import d2_answers as D2A  # noqa: E402
from scripts import forget_sim as FSIM  # noqa: E402
from scripts import fv2_sim as V  # noqa: E402
from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.forget import scope as FS  # noqa: E402
from tam.forget import scope2 as S2  # noqa: E402
from tam.forget import spans as SP  # noqa: E402
from tam.models import Embedder  # noqa: E402
from tam.service import queries as Q  # noqa: E402
from tam.typedb import TypeDB  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--users", required=True)
    ap.add_argument("--rule", required=True)
    a = ap.parse_args()
    users = Path(a.users).read_text().split()
    rule2 = S2.Rule2.from_json(Path(a.rule).read_text())
    data = D2A.Data()
    base = {}
    for s in data.base.values():
        base.update(s)                       # service message id -> dataset base id
    db = TypeDB(timeout=300)
    db.signin()
    hidden_msgs_q = ("given $u: string; match $sp isa memory_space, has user_key == $u; "
                     "$rt isa retraction, links (request: $r, retracted: $m); $_ isa ownership, links (owner: $sp, owned: $r); "
                     "$m has message_id $mid; select $mid;")
    live: dict[str, set] = {}
    for u in users:
        got = set()
        for r in db.query(a.db, S2.V2_LIBRARY["fg2_hidden_spans"].text, given_rows=[{"u": u}]).rows:
            if r["tier"] == "hard":
                got.add((base.get(r["mid"], r["mid"]), int(r["a"]), int(r["b"])))
        whole = {base.get(m, m) for m in db.query(a.db, hidden_msgs_q, given_rows=[{"u": u}]).column("mid")}
        live[u] = (got, whole)
    emb = GuardedEmbedder(Embedder(), 10**7)
    sent = V.SentEmbed()
    sets = FSIM.load_sets(V.SETS, emb)
    tot = {"live_spans": 0, "sim_spans": 0, "only_live": 0, "only_sim": 0, "live_whole": 0, "sim_whole": 0, "whole_diff": 0}
    for name, d, us, qv in sets:
        for uid, u in us.items():
            if uid not in live:
                continue
            FSIM.resolve_user(u, FS.DEFAULT_RULE)
            sim, sim_whole = set(), set()
            for rq in u.reqs:
                if rq.request.action == "restore":
                    continue
                layout = FS.Layout(u.fmsg[:rq.upos])
                res = FS.resolve(rq.request, layout, speaker=rq.speaker, name=rq.name, session=rq.session,
                                 exclude=set(rq.exclude), rule=FS.DEFAULT_RULE, cos=rq.cos, hits=rq.hits,
                                 time_mids=rq.time_mids, copies=u.copies, near=None)
                infos, r2, ack, whole = V.request_infos(u, rq, res, rule2, sent)
                rs = V.resolve_v2(u, rq, res, infos, r2, ack, whole, rule2, embed=sent)
                for h in rs.hides:
                    if h.tier == "hard":
                        sim.add((u.msgs[u.ix[h.mid]].base, h.start, h.end))
                for m in rs.hard_msgs:
                    sim_whole.add(u.msgs[u.ix[m]].base)
            got, whole = live[uid]
            # live "hard" spans exclude messages hidden whole by a message link: compare span sets after adding those
            sim_all = sim | {(b, s.start, s.end) for b in sim_whole for s in SP.split_spans(
                next(m.content for m in u.msgs if m.base == b))}
            live_all = got | {(b, s.start, s.end) for b in whole for s in SP.split_spans(
                next(m.content for m in u.msgs if m.base == b))}
            tot["live_spans"] += len(live_all)
            tot["sim_spans"] += len(sim_all)
            tot["only_live"] += len(live_all - sim_all)
            tot["only_sim"] += len(sim_all - live_all)
            tot["live_whole"] += len(whole)
            tot["sim_whole"] += len(sim_whole)
            tot["whole_diff"] += len(whole ^ sim_whole)
            print(uid, "live", len(live_all), "sim", len(sim_all), "only live", len(live_all - sim_all), "only sim", len(sim_all - live_all))
    print(json.dumps(tot))


if __name__ == "__main__":
    main()
