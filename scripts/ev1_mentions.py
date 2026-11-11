"""EV1 step 1 (no model): date mentions of the scoped users' messages -> var/ev1/mentions.jsonl, counts -> runs/ev1/mentions_meta.json."""
import json, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.ev1 import lib as E
sample = json.load(open(ROOT / "runs/ev1/sample.json"))
users = set(sample["users"])
(ROOT / "var/ev1").mkdir(parents=True, exist_ok=True)
allm, meta = [], {}
for ds in ("locomo_refined", "longmemeval_s", "beam_100k"):
    ms = E.mentions_for(ds, {u for u in users if u.startswith(ds + ":")})
    allm += ms
    meta[ds] = {"users": len({m["user"] for m in ms}), "mentions": len(ms), "messages": len({m["mid"] for m in ms}),
                "grains": dict(collections.Counter(m["expr"].split("(")[0] for m in ms).most_common(8))}
with open(ROOT / "var/ev1/mentions.jsonl", "w") as f:
    for m in allm:
        f.write(json.dumps(m, ensure_ascii=True) + "\n")
meta["total_mentions"] = len(allm)
(ROOT / "runs/ev1/mentions_meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta))
