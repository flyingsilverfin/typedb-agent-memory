"""DR2 Part A: served-vs-offline parity of TAM_VERSION_GROUPS on VG2's 248 questions, and Search latency flags on vs off.
  . var/dr2/env.sh; .venv/bin/python scripts/dr2_parity.py capture <name> <port> [out_suffix]   -> var/dr2/parity/cap_<name><suffix>.jsonl
  .venv/bin/python scripts/dr2_parity.py compare                                                 -> runs/dr2/parity.json
Offline reference: var/vg2/cap.jsonl (the served S1 lists of VG2, flags off), var/vg2/{VG,VGG}.jsonl (tam/vg2 arms).
Classes per question: identical (served list == offline arm), tie_order (same blocks, different order of blocks or lines),
by_design (blocks equal and the rest is a proper prefix of S1: the service drops tail items whole to keep the budget / top_k),
otherwise (anything else; the target is 0). Texts are compared in memory and never written."""
import asyncio, json, os, re, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "var/dr2/parity"; RUNS = ROOT / "runs/dr2"
BUDGET, FRAMING = 30000, 0


async def capture(name, port, suffix):
    from tam.replay.client import AMLClient
    OUT.mkdir(parents=True, exist_ok=True)
    sample = json.load(open(ROOT / "runs/vg2/sample.json"))["questions"]
    qs = {}
    want = {s["qa_id"]: s for s in sample}
    for ds in {s["dataset"] for s in sample}:
        for line in open(ROOT / "data/prepared" / ds / "questions.jsonl"):
            q = json.loads(line)
            if q["qa_id"] in want: qs[q["qa_id"]] = q
    path = OUT / ("cap_%s%s.jsonl" % (name, suffix))
    done = {json.loads(l)["key"] for l in open(path)} if path.exists() else set()
    async with AMLClient("http://127.0.0.1:%s" % port, token=os.environ.get("TAM_SERVICE_TOKEN")) as c:
        assert await c.health() == 200
        with open(path, "a") as f:
            for qid in want:
                if qid in done: continue
                q = qs[qid]
                r = await c.search({"query": q["query"], "user_id": q["user_id"], "top_k": 100, "options": q.get("options")}, key=qid)
                f.write(json.dumps({"key": qid, "ok": r.ok, "ms": round(r.latency * 1000, 1), "response": r.body if r.ok else None}, ensure_ascii=True) + "\n"); f.flush()


def load(p):
    return {(d.get("key") or d.get("qa_id")): d for d in map(json.loads, open(p))}


def norm(t):
    return t.replace(" (latest)", "")


def classify(served, s1, blocks_ref):
    """served: list of item dicts; s1: offline served-S1 list; blocks_ref: offline block contents (arm items before S1's)."""
    sb = [x for x in served if x["id"].startswith("vg_")]
    rest = [x for x in served if not x["id"].startswith("vg_")]
    first = served[:len(sb)]
    if any(not x["id"].startswith("vg_") for x in first): return "otherwise", "block not first"
    sc = [x["content"] for x in sb]
    if sc == blocks_ref: bl = "equal"
    elif sorted(sc) == sorted(blocks_ref): bl = "tie"
    elif sorted(sorted(map(norm, c.split("\n"))) for c in sc) == sorted(sorted(map(norm, c.split("\n"))) for c in blocks_ref): bl = "tie"
    else: return "otherwise", "blocks differ (%d served, %d offline)" % (len(sc), len(blocks_ref))
    s1c = [x["content"] for x in s1]; rc = [x["content"] for x in rest]
    if rc == s1c: return ("identical" if bl == "equal" else "tie_order"), ""
    if rc == s1c[:len(rc)]: return ("by_design" if bl == "equal" else "tie_order"), "tail dropped %d" % (len(s1c) - len(rc))
    return "otherwise", "rest differs from S1"


def compare():
    ref = load(ROOT / "var/vg2/cap.jsonl")
    out = {"flag_off_identical": None, "arms": {}}
    off = load(OUT / "cap_off.jsonl")
    same = sum(1 for k in ref if k in off and off[k]["ok"] and [(x["id"], x["content"], x["score"], x.get("created_at")) for x in off[k]["response"]["data"]]
               == [(x["id"], x["content"], x["score"], x.get("created_at")) for x in ref[k]["response"]["data"]])
    out["flag_off_identical"] = {"n": len(ref), "identical_to_vg2_capture": same}
    for name, arm in (("on", "VG"), ("gated", "VGG")):
        cap = load(OUT / ("cap_%s.jsonl" % name))
        offline = {d["qa_id"]: d["items"] for d in map(json.loads, open(ROOT / "var/vg2" / (arm + ".jsonl")))}
        s1 = {d["qa_id"]: d["items"] for d in map(json.loads, open(ROOT / "var/vg2/S1.jsonl"))}
        cls, other, nblocks, drops = {}, [], 0, []
        for qid, r in cap.items():
            if not r["ok"]:
                cls[qid] = "otherwise"; other.append((qid, "search failed")); continue
            nb = len(offline[qid]) - len(s1[qid])
            ref_blocks = [i["content"] for i in offline[qid][:nb]]
            c, why = classify(r["response"]["data"], ref[qid]["response"]["data"], ref_blocks)
            cls[qid] = c
            nblocks += sum(1 for x in r["response"]["data"] if x["id"].startswith("vg_"))
            if c == "otherwise": other.append((qid, why))
            if why.startswith("tail dropped"): drops.append(int(why.split()[-1]))
        tally = {k: sum(1 for v in cls.values() if v == k) for k in ("identical", "tie_order", "by_design", "otherwise")}
        out["arms"][name] = {"offline_arm": arm, "n": len(cls), **tally, "blocks_served": nblocks, "questions_with_block": sum(1 for q in cap if any(x["id"].startswith("vg_") for x in cap[q]["response"]["data"])),
                             "tail_items_dropped_mean": round(float(np.mean(drops)), 2) if drops else 0, "otherwise_cases": other[:20]}
    # latency
    lat = {}
    for f in sorted(OUT.glob("cap_*.jsonl")):
        ms = [d["ms"] for d in map(json.loads, open(f)) if d["ok"]]
        if ms: lat[f.stem[4:]] = {"n": len(ms), "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1), "p99_ms": round(float(np.percentile(ms, 99)), 1), "mean_ms": round(float(np.mean(ms)), 1)}
    out["latency_http"] = lat
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "parity.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "capture": asyncio.run(capture(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else ""))
    else: compare()
