"""SM1 model-free preparation: builds the input rows (dataset text) under var/sm1/inputs and ids-only sample files under
runs/sm1. No chat model, no embedding call (aborts if a text is not in the embedding cache).
    .venv/bin/python scripts/sm1_prepare.py [link]"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.models import Embedder
from tam.lex.data import uncached
from tam.bench import stores as ST
from tam.sm1 import link as L
from tam.sm1.lib import VAR, RUNS

(VAR / "inputs").mkdir(parents=True, exist_ok=True); RUNS.mkdir(exist_ok=True)

def link():
    emb = Embedder()
    pairs = L.beam_pairs()
    dumps = ST.load_store_dir(L.E1_STORES, users={p["user"] for p in pairs})
    miss = uncached(emb, [m["text"] for d in dumps.values() for m in ST.live(d)])
    if miss:
        sys.exit("%d memory texts are not in the embedding cache; stop" % miss)
    rows = L.build_pools(emb)
    json.dump(rows, open(VAR / "inputs/link_pools.json", "w"))
    cov = [r for r in rows if r["covered"]]
    inpool = [r for r in cov if any(q["a_in_pool"] for q in r["queries"])]
    cos = L.summarise([L.pair_rank(r, None) if r["covered"] else float("inf") for r in rows])
    out = {"pairs": len(rows), "covered": len(cov), "a_in_pool_ceiling": len(inpool), "cosine_same_pool": cos,
           "queries": sum(len(r["queries"]) for r in rows), "pairs_ids": [r["id"] for r in rows]}
    json.dump(out, open(RUNS / "link_pools_summary.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k != "pairs_ids"})
    blocks = L.parse_pairs_md(L.E2B / "pairs_A.md")
    tr = L.blind_truth()
    json.dump({k: {"block": blocks[k], **tr[k]} for k in tr}, open(VAR / "inputs/link_judge.json", "w"))
    from collections import Counter
    links = [k for k, v in tr.items() if v["stratum"] == "link"]
    print("links", len(links), "strict right", sum(tr[k]["strict_right"] for k in links), Counter(v["stratum"] for v in tr.values()))

def link_lme():  # pilot-only pools: LongMemEval-S knowledge-update pairs of the users that have an E1 store
    import random
    emb = Embedder()
    pairs = [p for p in L.beam_pairs("longmemeval_s") if (L.E1_STORES / ST.udir(p["user"])).exists()]
    dumps = ST.load_store_dir(L.E1_STORES, users={p["user"] for p in pairs})
    if uncached(emb, [m["text"] for d in dumps.values() for m in ST.live(d)]):
        print("LME memory texts not all cached: pilot for LINK-R will use BEAM-free fallback (none)"); json.dump([], open(VAR / "inputs/link_pools_lme.json", "w")); return
    rows = [r for r in L.build_pools(emb, "longmemeval_s") if r["covered"]]
    json.dump(rows, open(VAR / "inputs/link_pools_lme.json", "w")); print("lme pilot pools", len(rows))


def tasks():
    """PR1, VF1, DG inputs and ids-only orders (seeded). Pilot items are disjoint from scoring items."""
    import random
    from tam.night3.common import question
    from tam.ub1 import common as UC
    from tam.pr1 import lib as P
    from tam.vf1 import data as VD
    from tam.sm1.lib import SEED
    rng = random.Random(SEED)
    qs = UC.load_questions()
    dr1 = {q["qa_id"] for q in qs}
    out_orders = {}
    # PR1: answerable questions with gold evidence; items = S0 top 30 clipped as PR1 did
    s0 = P.s0_items()
    sc = [q for q in qs if not q["_abst"]]
    rng.shuffle(sc)
    rows = {q["qa_id"]: {"id": q["qa_id"], "dataset": q["_dataset"], "user": q["user_id"], "query": q["query"], "evidence": q["_evidence"],
                         "items": [i.as_dict() for i in s0[q["qa_id"]]]} for q in sc}
    dt3 = {json.loads(l)["qa_id"]: json.loads(l) for l in open(ROOT / "var/dt3/items/S0.jsonl")}
    samp = json.load(open(ROOT / "runs/vf1/sample.json"))
    used = {p["qa_id"] for p in samp["abstention"] + samp["controls"]}
    free = [k for k in dt3 if k not in dr1 and k not in used]
    rng.shuffle(free)
    pil = []
    for k in free:
        ds = k.split(":")[0]
        q = question(ds, k)
        ev = UC.as_list(q.get("evidence"))
        if not ev or ds == "locomo_refined" and len(pil) >= 3:
            continue
        pil.append(k)
        rows[k] = {"id": k, "dataset": ds, "user": q["user_id"], "query": q["query"], "evidence": ev,
                   "items": dt3[k]["items"]}
        if len(pil) == 10:
            break
    json.dump(rows, open(VAR / "inputs/pr1.json", "w"))
    out_orders["pr1"] = {"score": [q["qa_id"] for q in sc], "pilot": pil}
    # VF1: 66 sampled questions (26 abstention, 40 controls); pilot = other DT3 questions
    pop = [dict(p, kind="abstention") for p in samp["abstention"]] + [dict(p, kind="control") for p in samp["controls"]]
    rng.shuffle(pop)
    vrows = {}
    for p in pop:
        q = question(p["dataset"], p["qa_id"])
        vrows[p["qa_id"]] = {"id": p["qa_id"], "kind": p["kind"], "dataset": p["dataset"], "user": p["user"], "query": q["query"],
                             "items": [i.as_dict() for i in VD.s0_items(p["qa_id"], p["src"])]}
    vpil = pil[:10]
    for k in vpil:
        vrows[k] = {"id": k, "kind": "pilot", "dataset": k.split(":")[0], "user": rows[k]["user"], "query": rows[k]["query"], "items": rows[k]["items"]}
    json.dump(vrows, open(VAR / "inputs/vf1.json", "w"))
    out_orders["vf1"] = {"score": [p["qa_id"] for p in pop], "pilot": vpil}
    # DG: 182 duration questions with gold evidence messages; pilot = ordering questions
    from tam.dg2 import data as DD
    T, Q, S0, MSG, LAST = DD.load()
    dur = [r for r in T if r["cls"] == "duration"]
    rng.shuffle(dur)
    orde = [r for r in T if r["cls"] == "ordering" and all(e in MSG for e in Q[r["qa_id"]]["evidence"]) and len(Q[r["qa_id"]]["evidence"]) >= 2]
    rng.shuffle(orde)
    drows = {}
    for r in dur + orde[:10]:
        q = Q[r["qa_id"]]
        ev = [dict(id=e, text=MSG[e]["text"], day=MSG[e]["day"].isoformat()) for e in q["evidence"] if e in MSG]
        ev.sort(key=lambda m: (m["day"], m["id"]))
        drows[r["qa_id"]] = {"id": r["qa_id"], "cls": r["cls"], "ds": r["ds"], "user": q["user_id"], "query": r["query"], "gold": r["answer"],
                             "msgs": ev, "last_day": LAST[q["user_id"]].isoformat() if q["user_id"] in LAST else None,
                             "n_ev_total": len(q["evidence"])}
    json.dump(drows, open(VAR / "inputs/dg.json", "w"), default=str)
    out_orders["dg"] = {"score": [r["qa_id"] for r in dur], "pilot": [r["qa_id"] for r in orde[:10]]}
    # link ids
    tr = L.blind_truth()
    lk = [k for k, v in tr.items() if v["stratum"] in ("link", "control")]
    rng.shuffle(lk)
    dg_ = [k for k, v in tr.items() if v["stratum"] == "diagnostic"]
    rng.shuffle(dg_)
    out_orders["linkj"] = {"score": lk, "pilot": dg_[:10]}
    rows_r = json.load(open(VAR / "inputs/link_pools.json"))
    ids = [r["id"] for r in rows_r if r["covered"]]
    rng.shuffle(ids)
    out_orders["linkr"] = {"score": ids, "pilot": []}
    json.dump(out_orders, open(RUNS / "orders.json", "w"), indent=1)
    print({k: {kk: len(vv) for kk, vv in v.items()} for k, v in out_orders.items()})
    # overlap check
    for k, v in out_orders.items():
        assert not (set(v["score"]) & set(v["pilot"])), k


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["link"]):
        globals()[t]()
