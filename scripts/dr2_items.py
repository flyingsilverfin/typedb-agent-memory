"""DR2: the reader's input for every arm from the HTTP Search captures (var/dr2/cap/<cfg><budget>.jsonl). No model.
  OLD   TAM_DATES=0, version groups off (DR1's S0: user-turn prior only)         captured at the reader budget (24000 LoCoMo, 12000 others)
  DATES TAM_DATES=1 (the default)                                                 same budgets
  BEST  TAM_DATES=1 TAM_VERSION_GROUPS=gated                                      same budgets
  DATES_BIG, BEST_BIG: the same two at the shipped 30,000 (non-LoCoMo; the local reader's context is 32,768 Qwen tokens)
  A1    InvMem's code (scripts/dr2_a1.py), var/dr2/items/A1.jsonl (not rewritten here)
Items files hold dataset text and stay in var/; runs/dr2/items_meta.json holds counts only."""
import json, sys, time, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import dr1_items as DI
OUT, ITEMS, CAP = ROOT / "runs/dr2", ROOT / "var/dr2/items", ROOT / "var/dr2/cap"
B = {"locomo_refined": 24000, "longmemeval_s": 12000, "beam_100k": 12000, "beam_1m": 12000}
sample = json.load(open(OUT / "sample.json"))["questions"]
by_ds = collections.defaultdict(list)
for q in sample: by_ds[q["dataset"]].append(q)
ITEMS.mkdir(parents=True, exist_ok=True)
def cap(name):
    p = CAP / (name + ".jsonl")
    return {d["key"]: d for d in map(json.loads, open(p))} if p.exists() else {}
files = {a: open(ITEMS / (a + ".jsonl"), "w") for a in ("OLD", "DATES", "BEST", "DATES_BIG", "BEST_BIG")}
st = collections.defaultdict(lambda: collections.defaultdict(int)); per_q = {}
for ds, lst in by_ds.items():
    mp = DI.Mapper(ds, {q["user_id"] for q in lst})
    k = B[ds] // 1000
    caps = {"OLD": cap("old%d" % k), "DATES": cap("dat%d" % k), "BEST": cap("best%d" % k)}
    if ds != "locomo_refined": caps.update({"DATES_BIG": cap("dat30"), "BEST_BIG": cap("best30")})
    for q in lst:
        qid = q["qa_id"]; row = {}
        for arm, c in caps.items():
            r = c.get(qid)
            if r is None or not r["ok"]:
                st[arm]["missing"] += 1; continue
            items = DI.to_items(mp, r); row[arm] = items
            files[arm].write(json.dumps({"qa_id": qid, "items": items}, ensure_ascii=True) + "\n")
            nb = sum(1 for d in r["response"]["data"] if d["id"].startswith("vg_"))
            st[arm]["n"] += 1; st[arm]["tokens"] += DI.list_tokens(items); st[arm]["items"] += len(items); st[arm]["with_block"] += int(nb > 0); st[arm]["blocks"] += nb
        if "OLD" in row:
            oc = [i["content"] for i in row["OLD"]]
            for arm in ("DATES", "BEST"):
                if arm in row: st[arm]["identical_to_OLD"] += int([i["content"] for i in row[arm]] == oc)
        if "DATES" in row and "BEST" in row:
            st["BEST"]["identical_to_DATES"] += int([i["content"] for i in row["BEST"]] == [i["content"] for i in row["DATES"]])
        per_q[qid] = {a: DI.list_tokens(v) for a, v in row.items()}
for f in files.values(): f.close()
meta = {"arms": {a: dict(v) for a, v in st.items()}, "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
(OUT / "items_meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))
