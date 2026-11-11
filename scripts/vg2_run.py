"""VG2 reader+judge runs. Stage main: S1, VG, VGG at VG1's budgets (LoCoMo 24000, others 12000), cap 13,000 s work (stalls excluded), sample order.
Stage big: S1_BIG, VG_BIG at the service's shipped 30,000 budget on the first 40 targets + first 20 non-LoCoMo controls of the order, cap 4,000 s.
  flock /home/user/typedb-agent-memory/var/mac_chat.lock .venv/bin/python scripts/vg2_run.py main|big"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tam.night4 import common as C
from tam.night5 import common as K
CAPS = {"main": 13000.0, "big": 4000.0}
BIG = 30000
VAR, RUNS = ROOT / "var/vg2", ROOT / "runs/vg2"
sample = json.load(open(RUNS / "sample.json"))["questions"]
qs = {}
for s in sample:
    for line in open(ROOT / "data/prepared" / s["dataset"] / "questions.jsonl"):
        if f'"{s["qa_id"]}"' in line[:200]:
            q = json.loads(line); q["_dataset"] = s["dataset"]; qs[q["qa_id"]] = q; break
base = {a: C.load_items_file(VAR / (a + ".jsonl")) for a in ("S1", "VG", "VGG")}
stage = sys.argv[1]
if stage == "main":
    arms, items, order = ["S1", "VG", "VGG"], base, [s["qa_id"] for s in sample]
    bo = lambda a, ds: C.BUDGET[ds]  # noqa: E731
    tag = "main"
else:
    tg = [s["qa_id"] for s in sample if s["role"] == "target"][:40]
    ct = [s["qa_id"] for s in sample if s["role"] == "control" and s["dataset"] != "locomo_refined"][:20]
    keep = set(tg) | set(ct)
    order = [s["qa_id"] for s in sample if s["qa_id"] in keep]
    arms = ["S1_BIG", "VG_BIG"]
    items = {"S1_BIG": base["S1"], "VG_BIG": base["VG"]}
    bo = lambda a, ds: BIG  # noqa: E731
    tag = "big"
base_arm = arms[0]
ch, un = K.changed_split(arms, qs, items, order, bo, base=base_arm)
(RUNS / ("changed_%s.json" % tag)).write_text(json.dumps({"order": order, "changed": ch, "unchanged": un}))
K.log("vg2", tag, "changed", len(ch), "unchanged", len(un))
cp = RUNS / ("compute_%s.json" % tag)
# one compute file per stage (runner reads runs/<x>/compute.json): point it by a stage-specific dir
import tam.night5.common as KK
rdir = RUNS / tag; rdir.mkdir(exist_ok=True)
print(K.run_multi("vg2", arms, qs, items, bo, ch, var=VAR / tag, runs=rdir, cap_s=CAPS[tag], chunk=2))
