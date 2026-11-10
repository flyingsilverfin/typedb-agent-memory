"""DT3 items from the served captures (var/dt3/captures/{s0,dates}_<B>/<dataset>.jsonl): arms S0, DATES, DG.
DG = the DATES list with annotations stripped and re-rendered by DT1 + grammar fallback (tam/dt3/render.py).
    . var/night3/env.sh; .venv/bin/python scripts/dt3_items.py     -> var/dt3/items/<arm>.jsonl, runs/dt3/items_meta.json"""
import json, re, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import dr1_items as DI
from tam.dt3.render import annotate_item_fallback
ANN = re.compile(r" \[= [^\]]*\]")
sample = json.load(open(ROOT / "runs/dt3/sample.json"))
by = defaultdict(list)
for q in sample["questions"]:
    by[q["dataset"]].append(q)
(ROOT / "var/dt3/items").mkdir(parents=True, exist_ok=True)
files = {a: open(ROOT / "var/dt3/items" / (a + ".jsonl"), "w") for a in ("S0", "DATES", "DG")}
meta = defaultdict(lambda: defaultdict(int))
for ds, lst in by.items():
    mp = DI.Mapper(ds, {q["user"] for q in lst})
    B = sample["budget"][ds]
    cap = {}
    for cfg in ("s0", "dates"):
        cap[cfg] = {}
        for l in open(ROOT / f"var/dt3/captures/{cfg}_{B}/all.jsonl"):
            x = json.loads(l); cap[cfg][x["key"]] = x
    for q in lst:
        qid = q["qa_id"]
        r0, r1 = cap["s0"][qid], cap["dates"][qid]
        if not (r0["ok"] and r1["ok"]):
            meta[ds]["missing"] += 1; continue
        s0 = DI.to_items(mp, r0)
        da = DI.to_items(mp, r1)
        dg, g_added, dt1n = [], 0, 0
        for it in da:
            raw = ANN.sub("", it["content"])
            new, n1, n2 = annotate_item_fallback(raw)
            dg.append(dict(it, content=new)); g_added += n2; dt1n += n1
        for a, its in (("S0", s0), ("DATES", da), ("DG", dg)):
            files[a].write(json.dumps({"qa_id": qid, "items": its}, ensure_ascii=True) + "\n")
        m = meta[ds]
        m["n"] += 1
        m["dates_differs_from_s0"] += int([i["content"] for i in da] != [i["content"] for i in s0])
        m["dg_differs_from_dates"] += int([i["content"] for i in dg] != [i["content"] for i in da])
        m["grammar_added_phrases"] += g_added
        m["dt1_phrases_in_dg"] += dt1n
        m["dates_tokens_vs_s0"] += DI.list_tokens(da) - DI.list_tokens(s0)
for f in files.values():
    f.close()
(ROOT / "runs/dt3/items_meta.json").write_text(json.dumps({k: dict(v) for k, v in meta.items()}, indent=1))
print(json.dumps({k: dict(v) for k, v in meta.items()}, indent=1))
