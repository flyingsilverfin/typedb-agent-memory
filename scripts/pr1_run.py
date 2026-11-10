"""PR1 answer arms. Items: K5/K10/K20 = first k of S0's list; T8192 = S0's list, reader budget 8192; SEL = selected items in
rank order (fallback top 5); SELT = SEL rendered as a timeline. Cap 10,800 s total model compute (selection included).
    flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/pr1_run.py SEL SELT K10 K5 K20 T8192"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night3 import common as N
from tam.pr1 import lib as P
from tam.ub1 import common as UC

CAP = 10800.0
VAR, RUNS = ROOT / "var/pr1", ROOT / "runs/pr1"
qs = {q["qa_id"]: q for q in UC.load_questions()}
s0 = P.s0_items()
sel = {}
if (VAR / "selection.jsonl").exists():
    for l in open(VAR / "selection.jsonl"):
        r = json.loads(l); sel[r["qa_id"]] = r["ids"]


def items_for(arm):
    out = {}
    for qid in qs:
        its = s0[qid]
        if arm.startswith("K"):
            out[qid] = its[:int(arm[1:])]
        elif arm == "T8192":
            out[qid] = its
        else:
            chosen = P.selected(its, sel[qid])
            out[qid] = chosen if arm == "SEL" else P.timeline(chosen)
    return out


for arm in sys.argv[1:]:
    b = dict(N.BUDGET)
    if arm == "T8192":
        b = {k: 8192 for k in b}
    r = N.run_arm("pr1", arm, qs, items_for(arm), b, var=VAR, runs=RUNS, cache_path=VAR / "llm_calls.sqlite", cap_s=CAP)
    if r["stopped"]:
        break
