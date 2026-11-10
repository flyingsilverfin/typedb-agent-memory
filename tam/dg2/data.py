"""Load DG1 temporal questions, S0 retrieved ids, messages and per-user last-message clocks (copied from scripts/dg1_compute.py)."""
import json, ast
from tam.dt1.resolver import anchor_date, date_only_shifted
R = "/home/user/typedb-agent-memory/"
DSS = ["locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"]


def load():
    T = [r for r in json.load(open(R + "var/dg1/temporal_questions.json")) if r["cls"] in ("duration", "ordering")]
    Q, S0 = {}, {}
    for ds in DSS:
        for l in open(f"{R}data/prepared/{ds}/questions.jsonl"):
            q = json.loads(l); Q[q["qa_id"]] = q
        for l in open(f"{R}var/dr1/work/answers/{ds}_S0.jsonl"):
            a = json.loads(l); S0[a["qa_id"]] = a
    need, users = set(), set()
    for r in T:
        q = Q[r["qa_id"]]; need.update(q["evidence"]); users.add(q["user_id"])
        if r["qa_id"] in S0: need.update(S0[r["qa_id"]]["kept_message_ids"])
    MSG, LAST = {}, {}
    for ds in DSS:
        for l in open(f"{R}data/prepared/{ds}/adds.jsonl"):
            a = json.loads(l); u = a["user_id"]
            ids = a.get("_message_ids") or []
            if isinstance(ids, str): ids = ast.literal_eval(ids)
            sh = date_only_shifted([m["timestamp"] for m in a["messages"]])
            for i, m in enumerate(a["messages"]):
                if m["role"] == "user" and u in users: LAST[u] = max(LAST.get(u, 0), m["timestamp"])
                if i < len(ids) and ids[i] in need:
                    MSG[ids[i]] = dict(text=m["content"], day=anchor_date(m["timestamp"], shifted=sh), user=u)
    return T, Q, S0, MSG, {u: anchor_date(t) for u, t in LAST.items()}
