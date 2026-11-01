"""Stage 3 B1: the typed layer (v3c timelines) on all of BEAM 100K, paired against A2 fitw0 at 8,192 tokens.

    nohup .venv/bin/python scripts/typed_b1.py all > runs/typed/b1/b1.log 2>&1 &     # resumable: rerun to continue
    .venv/bin/python scripts/typed_b1.py report                                        # paired comparison only

Steps (each skips what is already done, so a rerun continues where the last one stopped):

1. extract  prompt-v3 extraction (config v3c) over all 20 users, two Adds in flight; conv-1 and conv-3 reuse the
            B0.2 replies; an Add without a user message gets no call. Failed calls are retried on the next pass.
2. items    A2 fitw0 @8192 items for all 400 questions: the Stage 2 dump (355 questions with evidence) plus the
            45 without evidence, built with the same arm code (a sample of dumped questions is rebuilt as a check).
3. lines    the same items with the top 10 v3c timeline lines prepended (date order for event-ordering
            questions; the lines take budget from the end of the list).
4. tier1    scripts/tier1.py on both arms, all 400 questions, phased (all readers, then all judges).
5. report   paired bootstrap (10,000 resamples, seed 0) overall, on the governance subset (knowledge_update,
            contradiction, temporal: the target), on the other questions (no harm), and per ability.

Pre-registered success: governance gain with a 95% interval above 0, and the no-harm interval's lower end not
below -2 points. Long unattended run: the power guard may SIGSTOP every process for hours; nothing here kills or
restarts on a pause, and model calls simply resume.
"""
from __future__ import annotations

import os

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":   # the arm code's BM25 order (Stage 2)
    import sys as _sys
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(_sys.executable, [_sys.executable] + _sys.argv)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402

DS = "beam_100k"
OUT = ROOT / "runs/typed/b1"
SAMPLE = OUT / "sample"
ITEMS = OUT / "items"
BASE_ITEMS = ITEMS / f"A2fitw0_{DS}.jsonl"
TYPED_ITEMS = ITEMS / f"A2fitw0v3c_{DS}.jsonl"
DUMP = ROOT / "runs/arms/t1items/items/A2_fitw0@8192_beam_100k.jsonl"
REUSE = ROOT / "runs/typed/b02/v3c"
BUDGET = 8192
GOV = ("knowledge_update", "contradiction", "temporal")


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)


def questions() -> list[dict]:
    return [json.loads(l) for l in open(config.DATA_DIR / "prepared" / DS / "questions.jsonl", encoding="utf-8")]


def users() -> list[str]:
    seen = []
    for q in questions():
        if q["user_id"] not in seen:
            seen.append(q["user_id"])
    return seen


# ------------------------------------------------------------------------------------------------ 1. extract
def extraction_complete(u: str) -> bool:
    from scripts.typed_sample import load_adds
    p = SAMPLE / u.replace(":", "_") / "extractions.jsonl"
    if not p.exists() or not (SAMPLE / u.replace(":", "_") / "store.json").exists():
        return False
    done = {r["add_index"] for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())
            if not r.get("error")}
    return len(done) >= len(load_adds(u))


def extract() -> None:
    from scripts.typed_sample import load_adds
    SAMPLE.mkdir(parents=True, exist_ok=True)
    for u in ("beam_100k:conv-1", "beam_100k:conv-3"):
        src = REUSE / u.replace(":", "_") / "extractions.jsonl"
        dst = SAMPLE / u.replace(":", "_") / "extractions.jsonl"
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
            log(f"extract: reusing the B0.2 replies for {u}")
    for attempt in range(1, 6):
        todo = [u for u in users() if not extraction_complete(u)]
        if not todo:
            log("extract: all 20 users complete")
            return
        todo.sort(key=lambda u: -len(load_adds(u)))           # longest first, so the two streams finish together
        log(f"extract: pass {attempt}, {len(todo)} users to do")
        cmd = [sys.executable, str(ROOT / "scripts/typed_sample.py"), "--users", ",".join(todo), "--config", "v3c",
               "--threads", "2", "--max-calls", "2000", "--skip-no-user", "--out", str(SAMPLE)]
        subprocess.run(cmd, cwd=ROOT)
    left = [u for u in users() if not extraction_complete(u)]
    if left:
        raise SystemExit(f"extract: still incomplete after 5 passes: {left}")


# ------------------------------------------------------------------------------------------------ 2. items
def items() -> None:
    from tam.tier1.items import normalise_items, write_items
    if BASE_ITEMS.exists():
        log(f"items: {BASE_ITEMS.name} exists")
        return
    ITEMS.mkdir(parents=True, exist_ok=True)
    qs = questions()
    dumped = {}
    for line in open(DUMP, encoding="utf-8"):
        rec = json.loads(line)
        dumped[rec["qa_id"]] = normalise_items(rec)
    missing = [q for q in qs if q["qa_id"] not in dumped]
    check = [q for q in qs if q["qa_id"] in dumped][::40][:10]
    log(f"items: {len(dumped)} questions from the Stage 2 dump, {len(missing)} to build, {len(check)} rebuilt as a check")
    from tam.arms.backbone import A2Arm, BackboneIndex, parse_variant
    from tam.arms.data import load
    from tam.arms.embed import GuardedEmbedder
    from tam.models import Embedder
    from tam.tier0v2 import FRAMING_TOKENS, TokenCounter
    data = load(DS)
    emb = GuardedEmbedder(Embedder(), max_uncached=200)
    vecs = emb.embed([m.content for m in data.msgs])
    qtexts = list(dict.fromkeys(q["query"] for q in missing + check))
    qvecs = dict(zip(qtexts, emb.embed_queries(qtexts)))
    ix = BackboneIndex(data, vecs, lambda t: qvecs[t], tmp_dir=OUT / "tmp", recall_n=200, bm25_n=200)
    try:
        arm = A2Arm(ix, **parse_variant("fitw0"), tok=TokenCounter(), framing=FRAMING_TOKENS)
        built = {q["qa_id"]: arm.search(q["user_id"], q["query"], None, top_k=100, budget=BUDGET)
                 for q in missing + check}
    finally:
        ix.close()
    same = sum(1 for q in check if [i.content for i in built[q["qa_id"]]] == [i.content for i in dumped[q["qa_id"]]])
    log(f"items: rebuilt {same} of {len(check)} dumped questions identically")
    if same != len(check):
        raise SystemExit("items: the rebuilt arm differs from the Stage 2 dump; not mixing them")
    from tam.tier1.items import Item
    out = {}
    for q in qs:
        its = dumped.get(q["qa_id"])
        if its is None:
            its = [Item(i.content, sorted(i.message_ids), i.score) for i in built[q["qa_id"]]]
        out[q["qa_id"]] = its
    write_items(BASE_ITEMS, out, "A2fitw0", DS)
    log(f"items: wrote {len(out)} questions to {BASE_ITEMS}")


# ------------------------------------------------------------------------------------------------ 3. lines
def lines() -> None:
    from scripts.typed_smoke import positions
    from tam.models import Embedder
    from tam.tier1.items import load_items, write_items
    from tam.typed.render import StoreView, is_ordering, prepend, timeline_lines
    if TYPED_ITEMS.exists():
        log(f"lines: {TYPED_ITEMS.name} exists")
        return
    base = load_items(BASE_ITEMS)
    stores = {u: json.loads((SAMPLE / u.replace(":", "_") / "store.json").read_text()) for u in users()}
    emb = Embedder()
    qs = questions()
    qvecs = dict(zip([q["qa_id"] for q in qs], emb.embed_queries([q["query"] for q in qs])))
    out, log_rows = {}, []
    for u in users():
        view = StoreView(stores[u])
        ms = [m for m in view.dump["memories"] if m["mid"] not in view.retracted]
        vecs = dict(zip([m["mid"] for m in ms], emb.embed([m["text"] for m in ms])))
        for q in (q for q in qs if q["user_id"] == u):
            order = "date" if is_ordering(q["query"]) else "score"
            ls = timeline_lines(view, qvecs[q["qa_id"]], vecs, n=10, order=order, pos=positions(u))
            out[q["qa_id"]] = prepend(ls, base[q["qa_id"]], budget=BUDGET, suppressed=view.suppressed())
            log_rows.append({"qa_id": q["qa_id"], "order": order, "lines": [l.content for l in ls],
                             "base_items": len(base[q["qa_id"]]), "typed_items": len(out[q["qa_id"]])})
    write_items(TYPED_ITEMS, out, "A2fitw0v3c", DS)
    (OUT / "lines.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in log_rows))
    log(f"lines: wrote {len(out)} questions to {TYPED_ITEMS}")


# ------------------------------------------------------------------------------------------------ 4. tier1
def tier1() -> None:
    qa = ",".join(q["qa_id"] for q in questions())
    for arm, path in (("A2fitw0", BASE_ITEMS), ("A2fitw0v3c", TYPED_ITEMS)):
        out = OUT / f"t1_{arm}"
        done = out / f"{DS}_{arm}_{BUDGET}.summary.json"
        if done.exists():
            log(f"tier1: {arm} complete")
            continue
        log(f"tier1: {arm} on 400 questions")
        cmd = [sys.executable, str(ROOT / "scripts/tier1.py"), "--dataset", DS, "--items", str(path), "--arm", arm,
               "--budgets", str(BUDGET), "--qa-ids", qa, "--concurrency", "2", "--out", str(out)]
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0 or not done.exists():
            raise SystemExit(f"tier1: {arm} did not finish (exit {r.returncode}); rerun to resume")


# ------------------------------------------------------------------------------------------------ 5. report
def report() -> dict:
    import numpy as np
    from tam.tier1.compare import bootstrap_ci, load_run
    x = load_run(OUT / "t1_A2fitw0v3c" / f"{DS}_A2fitw0v3c_{BUDGET}.jsonl")
    y = load_run(OUT / "t1_A2fitw0" / f"{DS}_A2fitw0_{BUDGET}.jsonl")
    qs = {q["qa_id"]: q for q in questions()}
    common = sorted(set(x) & set(y))

    def block(ids):
        if not ids:
            return None
        sx = np.array([x[k]["score"] for k in ids], dtype=float)
        sy = np.array([y[k]["score"] for k in ids], dtype=float)
        d = sx - sy
        lo, hi = bootstrap_ci(d, 10_000, 0)
        return {"n": len(ids), "base": round(100 * sy.mean(), 2), "typed": round(100 * sx.mean(), 2),
                "diff": round(100 * d.mean(), 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
                "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "same": int((d == 0).sum())}

    gov = [k for k in common if qs[k].get("governance") in GOV]
    rest = [k for k in common if qs[k].get("governance") not in GOV]
    res = {"n": len(common), "errors": {"typed": sum(1 for k in common if x[k].get("error")),
                                        "base": sum(1 for k in common if y[k].get("error"))},
           "overall": block(common), "governance": block(gov), "no_harm": block(rest),
           "by_governance": {g: block([k for k in common if qs[k].get("governance") == g]) for g in GOV},
           "by_ability": {c: block([k for k in common if qs[k]["category"] == c])
                          for c in sorted({qs[k]["category"] for k in common})},
           "context": {"typed_kept": float(np.mean([x[k]["n_kept"] for k in common])),
                       "base_kept": float(np.mean([y[k]["n_kept"] for k in common])),
                       "typed_evidence": float(np.nanmean([x[k]["evidence_in_context"] if x[k].get(
                           "evidence_in_context") is not None else np.nan for k in common])),
                       "base_evidence": float(np.nanmean([y[k]["evidence_in_context"] if y[k].get(
                           "evidence_in_context") is not None else np.nan for k in common]))}}
    g, h = res["governance"], res["no_harm"]
    res["preregistered"] = {"governance_gain_ci_above_0": bool(g and g["ci95"][0] > 0),
                            "no_harm_ci_low_not_below_-2": bool(h and h["ci95"][0] >= -2)}
    res["success"] = all(res["preregistered"].values())
    (OUT / "report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["all", "extract", "items", "lines", "tier1", "report"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"extract": extract, "items": items, "lines": lines, "tier1": tier1, "report": report}
    for name in (["extract", "items", "lines", "tier1", "report"] if a.step == "all" else [a.step]):
        t = time.time()
        log(f"== {name}")
        steps[name]()
        log(f"== {name} done in {(time.time() - t) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
