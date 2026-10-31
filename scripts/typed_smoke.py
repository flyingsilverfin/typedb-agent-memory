"""Stage 3 Phase A answer-level smoke: A2 fitw0 items vs the same items with current-state lines prepended.

    .venv/bin/python scripts/typed_smoke.py build [--sample runs/typed/sample] [--out runs/typed/smoke]
    .venv/bin/python scripts/typed_smoke.py run      # Tier 1 at 8,192 for both arms (scripts/tier1.py)
    .venv/bin/python scripts/typed_smoke.py report   # per-question outcomes -> <out>/report.md

`build` takes the governance questions (knowledge_update, contradiction, temporal) of every user with a typed
store in --sample, their A2 fitw0 @8192 items from the Stage 2 dumps, ranks the user's current memories by cosine
to each question (memory texts embedded with the cached embedder), and writes two item files per dataset:
`A2fitw0_<ds>.jsonl` (unchanged) and `A2fitw0typed_<ds>.jsonl` (top-N lines first, arm items trimmed from the end
to the same budget). A plumbing and qualitative check, not a result.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.tier1.items import Item, normalise_items, write_items  # noqa: E402
from tam.typed.render import StoreView, current_state_lines, is_ordering, prepend, timeline_lines  # noqa: E402

ITEMS = {
    "beam_100k": ROOT / "runs/arms/t1items/items/A2_fitw0@8192_beam_100k.jsonl",
    "longmemeval_s": ROOT / "runs/arms/longmemeval_s_full/items/A2_fitw0@8192_longmemeval_s.jsonl",
}
GOV = ("knowledge_update", "contradiction", "temporal")


def load_items_for(path: Path, qa_ids: set) -> dict[str, list[Item]]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            head = line[:300]
            if not any(q in head for q in qa_ids):
                continue
            rec = json.loads(line)
            if rec["qa_id"] in qa_ids:
                out[rec["qa_id"]] = normalise_items(rec)
    return out


_POS: dict = {}


def positions(user_id: str) -> dict:
    """message id -> (date, position in the user's stream), to order timeline values by their latest mention."""
    if user_id not in _POS:
        from scripts.typed_sample import load_adds
        from tam.typed.resolve import ms_to_datetime
        out, upos = {}, 0
        for add in load_adds(user_id):
            for m, mid in zip(add["messages"], add["_message_ids"]):
                out[mid] = (ms_to_datetime(m.get("timestamp")).date().isoformat(), upos)
                upos += 1
        _POS[user_id] = out
    return _POS[user_id]


def build(a) -> None:
    from tam.models import Embedder
    sample, out = Path(a.sample), Path(a.out)
    (out / "items").mkdir(parents=True, exist_ok=True)
    stores = {}
    for p in sorted(sample.glob("*/store.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        stores[d["user_id"]] = d
    emb = Embedder()
    by_ds: dict[str, list[dict]] = {}
    for ds in ITEMS:
        qs = [json.loads(l) for l in open(config.DATA_DIR / "prepared" / ds / "questions.jsonl", encoding="utf-8")]
        by_ds[ds] = [q for q in qs if q["user_id"] in stores and q.get("governance") in GOV]
    lines_log = []
    for ds, qs in by_ds.items():
        if not qs:
            continue
        base = load_items_for(ITEMS[ds], {q["qa_id"] for q in qs})
        typed = {}
        qvecs = emb.embed_queries([q["query"] for q in qs])
        for q, qv in zip(qs, qvecs):
            view = StoreView(stores[q["user_id"]])
            order = a.ordering if is_ordering(q["query"]) else "score"
            if a.render == "timeline":
                ms = [m for m in view.dump["memories"] if m["mid"] not in view.retracted]
                vecs = dict(zip([m["mid"] for m in ms], emb.embed([m["text"] for m in ms])))
                lines = timeline_lines(view, qv, vecs, n=a.n_lines, order=order, pos=positions(q["user_id"]))
            else:
                cur = view.current()
                vecs = dict(zip([m["mid"] for m in cur], emb.embed([m["text"] for m in cur])))
                lines = current_state_lines(view, qv, vecs, n=a.n_lines, order=order,
                                            conflict_style=a.conflict_style)
            typed[q["qa_id"]] = prepend(lines, base[q["qa_id"]], budget=a.budget, suppressed=view.suppressed())
            lines_log.append({"qa_id": q["qa_id"], "governance": q["governance"], "query": q["query"], "order": order,
                              "gold": q["answer"], "lines": [l.content for l in lines],
                              "scores": [round(l.score, 3) for l in lines],
                              "base_items": len(base[q["qa_id"]]), "typed_items": len(typed[q["qa_id"]])})
        write_items(out / "items" / f"A2fitw0_{ds}.jsonl", {q["qa_id"]: base[q["qa_id"]] for q in qs}, "A2fitw0", ds)
        write_items(out / "items" / f"A2fitw0typed_{ds}.jsonl", typed, "A2fitw0typed", ds)
        print(f"{ds}: {len(qs)} questions")
    (out / "lines.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines_log),
                                     encoding="utf-8")


def run(a) -> None:
    out = Path(a.out)
    for ds in ITEMS:
        for arm in ("A2fitw0", "A2fitw0typed"):
            path = out / "items" / f"{arm}_{ds}.jsonl"
            if not path.exists():
                continue
            qa_ids = [json.loads(l)["qa_id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            cmd = [sys.executable, str(ROOT / "scripts/tier1.py"), "--dataset", ds, "--items", str(path), "--arm", arm,
                   "--budgets", str(a.budget), "--qa-ids", ",".join(qa_ids), "--concurrency", "1",
                   "--out", str(out / f"t1_{ds}_{arm}")]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT)


def report(a) -> None:
    out = Path(a.out)
    lines = {r["qa_id"]: r for r in (json.loads(l) for l in (out / "lines.jsonl").read_text().splitlines())}
    rows = []
    for ds in ITEMS:
        res = {}
        for arm in ("A2fitw0", "A2fitw0typed"):
            for f in (out / f"t1_{ds}_{arm}").glob(f"{ds}_{arm}_{a.budget}.jsonl"):
                for l in f.read_text().splitlines():
                    r = json.loads(l)
                    res.setdefault(r["qa_id"], {})[arm] = r
        for qa, d in res.items():
            if "A2fitw0" in d and "A2fitw0typed" in d:
                rows.append((qa, d["A2fitw0"], d["A2fitw0typed"]))
    md = ["| question | tag | gold | A2 fitw0 | + typed lines | answer without / with lines |", "|---|---|---|---:|---:|---|"]
    tot = [0.0, 0.0]
    for qa, b, t in sorted(rows):
        tot[0] += b["score"] or 0
        tot[1] += t["score"] or 0
        gold = str(b["gold"])[:90].replace("|", "/").replace("\n", " ")
        ans = (str(b["answer"])[:140] + " // " + str(t["answer"])[:140]).replace("|", "/").replace("\n", " ")
        md.append(f"| {qa} — {b['question'][:80]} | {b.get('governance')} | {gold} | {b['score']:.2f} | "
                  f"{t['score']:.2f} | {ans} |")
    n = len(rows)
    md.append(f"\nn = {n}; mean score {100 * tot[0] / max(n, 1):.1f} without lines, {100 * tot[1] / max(n, 1):.1f} "
              f"with lines.")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "run", "report"])
    ap.add_argument("--sample", default=str(ROOT / "runs/typed/sample"))
    ap.add_argument("--out", default=str(ROOT / "runs/typed/smoke"))
    ap.add_argument("--n-lines", type=int, default=10)
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--render", choices=["lines", "timeline"], default="lines",
                    help="current-state lines (Phase A to B0.2) or per-slot timelines (v3c)")
    ap.add_argument("--conflict-style", choices=["said-both", "versus"], default="said-both",
                    help="how a conflict line is worded (B0.2: said-both; Phase A and B0: versus)")
    ap.add_argument("--ordering", choices=["score", "date", "omit"], default="score",
                    help="lines for event-ordering questions: cosine order (Phase A), date order or none (B0: date)")
    a = ap.parse_args(argv)
    {"build": build, "run": run, "report": report}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
