"""SM1 runner (one task, one thinking mode, one phase). Resumable; work-second caps carry across restarts (runs/sm1/compute.json).
Run ONLY under the Mac lock, in the background, pid recorded, e.g.
  flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/sm1_run.py pr1 --phase pilot --think on
Exit codes: 0 done, 4 power-guard gate closed (nothing was called), 5 cap reached, 6 model missing.
    tasks: linkj linkr pr1 vf1 dg"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.sm1 import lib, link as L, tasks as T
from tam.tier1.items import Item
from tam.tier1.backends import ModelNotAvailable
from datetime import date

VAR, RUNS = lib.VAR, lib.RUNS
ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("--phase", choices=["pilot", "p1", "p2"], required=True)
ap.add_argument("--think", choices=["on", "off"], required=True)
ap.add_argument("--n", type=int, default=None, help="max items this invocation (pilot default 10)")
a = ap.parse_args()
think = a.think == "on"
cfg = json.loads((RUNS / "config.json").read_text())
orders = json.loads((RUNS / "orders.json").read_text())
cap = cfg["caps"][a.phase][a.task]
name = f"{a.phase}_{a.task}_{a.think}"
tag = lib.Strong(name, a.phase, think, cap)
rows_path = VAR / "rows" / f"{name}.jsonl"
have = lib.jsonl_load(rows_path)
if a.phase == "p2":   # post-freeze extension (docs/SM1.md section 3b): continue after the Phase 1 rows of the same task
    have.update(lib.jsonl_load(VAR / "rows" / f"p1_{a.task}_{a.think}.jsonl"))
MAXTOK = {"linkj": (6000, 300), "linkr": (6000, 300), "pr1": (8000, 400), "vf1": (4000, 16), "dg": (6000, 900)}[a.task]
mt = MAXTOK[0] if think else MAXTOK[1]
dgmt = (4000, 200)[0 if think else 1]


def slim(rec):
    return {k: rec[k] for k in ("work_s", "prompt_tokens", "completion_tokens", "tok_s", "prefill_tok_s", "think_chars", "finish", "cached")}


def do_linkj(it):
    r = tag.ask(it["id"], L.judge_messages(it["block"]), max_tokens=mt)
    return {"label": L.parse_label(r["text"]), "raw": r["text"][-300:], "calls": [slim(r)]}


def do_linkr(row):
    ranks, calls = {}, []
    for q in row["queries"]:
        r = tag.ask(row["id"] + "|" + q["q_mid"], L.rank_messages(q), max_tokens=mt)
        ranks[q["q_mid"]] = L.parse_ranking(r["text"], len(q["pool"])); calls.append(slim(r))
    return {"rankings": ranks, "calls": calls}


def do_pr1(it):
    items = [Item(**i) for i in it["items"]]
    from tam.pr1 import lib as P
    r = tag.ask(it["id"], P.sel_messages(it["query"], items), max_tokens=mt)
    ids = T.pr1_ids(r["text"], min(P.TOP_N, len(items)))
    return {"ids": ids, "parsed": ids is not None, "raw": r["text"][-200:], "calls": [slim(r)]}


def do_vf1(it):
    from tam.vf1 import lib as V
    items = [Item(**i) for i in it["items"]]
    r = tag.ask(it["id"], V.cls_messages(it["query"], items), max_tokens=mt)
    return {"verdict": T.vf1_verdict(r["text"]), "raw": r["text"][-60:], "calls": [slim(r)]}


def do_dg(it):
    msgs = [dict(m, day=date.fromisoformat(m["day"])) for m in it["msgs"]]
    from tam.dg1.events import unit_of
    unit = unit_of(it["query"], str(it["gold"]))
    last = date.fromisoformat(it["last_day"]) if it["last_day"] else None
    r1 = tag.ask(it["id"] + "|match", T.dg_match_messages(it["query"], msgs), max_tokens=mt)
    sc = T.dg_score(r1["text"], msgs, it["query"], it["gold"], unit, last)
    r2 = tag.ask(it["id"] + "|direct", T.dg_direct_messages(it["query"], msgs, unit), max_tokens=dgmt)
    return {"unit": unit, "match": sc, "match_raw": r1["text"][-300:], "direct": T.dg_direct_score(r2["text"], it["gold"]),
            "direct_raw": r2["text"][-100:], "calls": [slim(r1), slim(r2)]}


H = {"linkj": do_linkj, "linkr": do_linkr, "pr1": do_pr1, "vf1": do_vf1, "dg": do_dg}[a.task]
INP = {"linkj": "link_judge.json", "linkr": "link_pools.json", "pr1": "pr1.json", "vf1": "vf1.json", "dg": "dg.json"}[a.task]
inp = json.loads((VAR / "inputs" / INP).read_text())
if a.task == "linkr":
    inp = {r["id"]: r for r in (inp if a.phase != "pilot" else json.loads((VAR / "inputs/link_pools_lme.json").read_text()))}
ids = orders[a.task]["pilot" if a.phase == "pilot" else "score"] if a.task != "linkr" or a.phase != "pilot" else list(inp)
nmax = a.n if a.n is not None else (10 if a.phase == "pilot" else None)
if a.task == "linkj" and a.phase == "pilot":
    inp = {k: dict(v, id=k) for k, v in inp.items()}
elif a.task == "linkj":
    inp = {k: dict(v, id=k) for k, v in inp.items()}
try:
    why = lib.require_gate()
    print("gate:", why, flush=True)
    tag.chat.backend.digest()
except lib.GateClosed as e:
    print("GATE CLOSED:", e, "- no model call made", flush=True); sys.exit(4)
except ModelNotAvailable as e:
    print("MODEL MISSING:", e, flush=True); sys.exit(6)
done = 0
for i in ids:
    if i in have:
        continue
    if nmax is not None and done >= nmax:
        break
    t0 = time.time()
    try:
        out = H(inp[i])
    except lib.CapReached:
        print("cap reached for", name, "work_s", tag.ledger.task(name), flush=True); sys.exit(5)
    except lib.GateClosed as e:
        print("GATE CLOSED mid-run:", e, flush=True); sys.exit(4)
    out.update({"id": i, "think": think, "phase": a.phase, "wall_s": round(time.time() - t0, 1)})
    lib.jsonl_append(rows_path, out); done += 1
    print(time.strftime("%H:%M:%S"), name, i, "work_total_s", round(tag.ledger.task(name)), flush=True)
print("done", name, done, flush=True)
