"""EV1 build (no chat model).  .venv/bin/python scripts/ev1_build.py events|items|blind
 events: merge extractor outputs -> var/ev1/events_{S,L}.jsonl tables, counts and S-vs-L agreement -> runs/ev1/events_meta.json
 items : S1 lists + EV-S / EV-L arms (top 15 events by cosine to the question) -> var/ev1/items/*.jsonl, runs/ev1/items_meta.json
 blind : 60-event samples per extractor, shuffled, labels in a separate key -> var/ev1/blind/"""
import json, random, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from tam.ev1 import lib as E
from tam.night4 import common as C
from tam.ub1 import common as UC
V, RUNS = ROOT / "var/ev1", ROOT / "runs/ev1"
TOPK = 15
men = {}
for l in open(V / "mentions.jsonl"):
    m = json.loads(l); men[m["id"]] = m
def load_S():
    idx = json.load(open(V / "batches/index.json")); out = {}
    for b, ids in enumerate(idx):
        d = E.parse_events(open(V / "sonnet" / ("b%02d.json" % b)).read())
        for k, i in enumerate(ids, 1):
            out[i] = d.get(k, "")
    return out
def load_L():
    return {json.loads(l)["id"]: json.loads(l)["event"] for l in open(V / "events_L.jsonl")}
def table(ev):
    rows = []
    for i, e in ev.items():
        e = (e or "").strip()
        if not e or e.lower().strip(". ") == "none":
            continue
        m = men[i]
        rows.append({"id": i, "event": e, "first": m["first"], "last": m["last"], "mid": m["mid"], "user": m["user"], "mdate": UC.dt(m["ts"]).strftime("%Y-%m-%d"), "dataset": m["dataset"]})
    return rows
mode = sys.argv[1]
if mode == "events":
    S, L = load_S(), load_L()
    emb = C.embedder()
    meta = {"mentions": len(men)}
    for name, ev in (("S", S), ("L", L)):
        t = table(ev)
        with open(V / ("events_%s.jsonl" % name), "w") as f:
            for r in t: f.write(json.dumps(r, ensure_ascii=True) + "\n")
        meta[name] = {"events": len(t), "none_or_empty": len(men) - len(t), "by_dataset": {ds: sum(1 for r in t if r["dataset"] == ds) for ds in ("locomo_refined", "longmemeval_s", "beam_100k")}}
    ids = [i for i in men if S.get(i) and L.get(i)]
    both = [i for i in ids if S[i].lower().strip(". ") != "none" and L[i].lower().strip(". ") != "none"]
    sn = {i for i in men if not S.get(i) or S[i].lower().strip(". ") == "none"}; ln = {i for i in men if not L.get(i) or L[i].lower().strip(". ") == "none"}
    va = emb.embed([S[i] for i in both]); vb = emb.embed([L[i] for i in both])
    cos = (va * vb).sum(1)
    meta["agreement"] = {"none_agree_share": round(len(men) and (len(sn & ln) + len(set(men) - sn - ln)) / len(men), 4), "both_event": len(both), "S_only_event": len(ln - sn), "L_only_event": len(sn - ln),
                         "both_none": len(sn & ln), "cos_mean": round(float(cos.mean()), 4), "share_cos_ge_0.8": round(float((cos >= 0.8).mean()), 4), "share_cos_ge_0.7": round(float((cos >= 0.7).mean()), 4)}
    (RUNS / "events_meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))
elif mode == "items":
    sample = json.load(open(RUNS / "sample.json"))["questions"]
    qs = {}
    for s in sample:
        for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
            if f'"{s["qa_id"]}"' in line[:200]:
                q = json.loads(line); q["_dataset"] = s["dataset"]; qs[q["qa_id"]] = q; break
    import dr1_items as DI
    s1 = {k: v for k, v in C.s1_dr1().items() if k in qs}
    caps = {json.loads(l)["key"]: json.loads(l) for l in open(ROOT / "var/night4/cap_ev1.jsonl")}
    mps = {}
    for qid, r in caps.items():
        ds = qs[qid]["_dataset"]
        mps.setdefault(ds, DI.Mapper(ds, {q["user_id"] for q in qs.values() if q["_dataset"] == ds}))
        s1[qid] = [C.Item(**i) for i in DI.to_items(mps[ds], r)]
    emb = C.embedder()
    arms = {"S1": {q: s1[q] for q in qs}}
    meta = {}
    for name in ("S", "L"):
        tb = [json.loads(l) for l in open(V / ("events_%s.jsonl" % name))]
        vec = emb.embed([r["event"] for r in tb]) if tb else np.zeros((0, 1024))
        byu = {}
        for i, r in enumerate(tb): byu.setdefault(r["user"], []).append(i)
        arm, nev = {}, []
        for q, d in qs.items():
            ix = byu.get(d["user_id"], [])
            if not ix:
                arm[q] = s1[q]; nev.append(0); continue
            qv = emb.embed_queries([d["query"]])[0]
            sc = vec[ix] @ qv
            top = [ix[j] for j in np.argsort(-sc)[:TOPK]]
            blk = E.render_block([tb[j] for j in top])
            arm[q] = [blk] + list(s1[q]); nev.append(len(top))
        arms["EV" + name] = arm
        meta[name] = {"questions_with_block": sum(1 for n in nev if n), "mean_events_in_block": round(float(np.mean([n for n in nev if n])), 1) if any(nev) else 0}
    (V / "items").mkdir(exist_ok=True)
    for a, d in arms.items():
        with open(V / "items" / (a + ".jsonl"), "w") as f:
            for q, its in d.items(): f.write(json.dumps({"qa_id": q, "items": [i.as_dict() for i in its]}, ensure_ascii=True) + "\n")
    (RUNS / "items_meta.json").write_text(json.dumps(meta, indent=1)); print(meta)
else:
    rng = random.Random(20261110)
    tabs = {n: [json.loads(l) for l in open(V / ("events_%s.jsonl" % n))] for n in ("S", "L")}
    items = []
    for n, t in tabs.items():
        for r in rng.sample(t, 60): items.append((n, r))
    rng.shuffle(items)
    (V / "blind").mkdir(exist_ok=True)
    lines = []
    for k, (n, r) in enumerate(items, 1):
        m = men[r["id"]]
        lines.append("%d. phrase: \"%s\" = %s | sentence: %s | proposed event: %s" % (k, m["phrase"], m["first"] if m["first"] == m["last"] else m["first"] + ".." + m["last"], m["sent"], r["event"]))
    (V / "blind/items.txt").write_text("For each numbered item, judge the proposed event phrase against the sentence. Labels: good (correctly says what happened/was planned at that date), partial (right topic but wrong or missing key detail), wrong (not what happened at that date, or invented). Reply JSON only, written to the output file: {\"labels\": {\"1\": \"good\", ...}} for every number.\n\n" + "\n".join(lines))
    (V / "blind/key.json").write_text(json.dumps([n for n, _ in items])); print(len(items))
