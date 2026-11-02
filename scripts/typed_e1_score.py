"""E1: score extraction stores on the frozen E0 benchmark (tam/bench, unchanged) for a set of users, and tabulate.

    .venv/bin/python scripts/typed_e1_score.py score --stores runs/typed/b1/sample --name b1_3u \
        --users beam_100k:conv-1,beam_100k:conv-3,longmemeval_s:q368
    .venv/bin/python scripts/typed_e1_score.py score --stores runs/e1/v5 --name v5_3u --users ...
    .venv/bin/python scripts/typed_e1_score.py table b1_3u p2_3u v5_3u          # -> runs/e1/scores/table_<names>.md

A user subset is a directory of symlinks under runs/e1/subsets/<name>/ (the scorer reads every user of a store
directory); scores go to runs/e1/scores/<name>.json (tam/bench/score.py's output, the same as scripts/bench_score.py
writes under runs/bench/, which E1 does not touch). No chat-model call; memory texts not yet embedded are embedded
once with the local embedder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.bench import stores as ST  # noqa: E402

OUT = ROOT / "runs/e1/scores"
SUBSETS = ROOT / "runs/e1/subsets"


def subset(stores: Path, name: str, users: list[str]) -> Path:
    d = SUBSETS / name
    d.mkdir(parents=True, exist_ok=True)
    for p in d.iterdir():
        if p.is_symlink():
            p.unlink()
    for u in users:
        src = stores / ST.udir(u)
        if (src / "store.json").exists():
            (d / ST.udir(u)).symlink_to(src.resolve(), target_is_directory=True)
    return d


def tokens_per_add(store_dir: Path, users: list[str]) -> dict:
    pt = ct = calls = 0
    adds = 0
    for u in users:
        p = store_dir / ST.udir(u) / "extractions.jsonl"
        if not p.exists():
            continue
        adds += ST.adds_of(u)
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("prompt_tokens"):
                calls += 1
                pt += int(r["prompt_tokens"])
                ct += int(r.get("completion_tokens") or 0)
    return {"adds": adds, "calls": calls, "prompt_tokens_per_add": round(pt / adds, 1) if adds else None,
            "completion_tokens_per_add": round(ct / adds, 1) if adds else None}


def score(a) -> int:
    from tam.bench import score as SC
    from tam.models import Embedder
    stores = Path(a.stores)
    if not stores.is_absolute():
        stores = ROOT / stores
    users = [u.strip() for u in a.users.split(",")] if a.users else sorted(
        ST.user_of_dir(p.parent.name) for p in stores.glob("*/store.json"))
    d = subset(stores, a.name, users)
    res = SC.score_store(d, Embedder(), name=a.name, seeds=a.seeds)
    res["tokens_per_add"] = tokens_per_add(stores, users)
    res["users"] = sorted(ST.load_store_dir(d).keys())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.name}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(table([a.name]))
    return 0


def f3(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def pct(r: dict) -> str:
    if not r or r.get("rate") is None:
        return "–"
    lo, hi = r["ci95"]
    return f"{100 * r['rate']:.0f}% ({r['k']}/{r['n']}; {100 * lo:.0f}–{100 * hi:.0f})"


def table(names: list[str]) -> str:
    R = {n: json.loads((OUT / f"{n}.json").read_text()) for n in names}
    L = ["| Metric | " + " | ".join(names) + " |", "| --- |" + " ---: |" * len(names)]

    def row(label, fn):
        cells = []
        for n in names:
            try:
                cells.append(fn(R[n]))
            except (KeyError, TypeError, IndexError):
                cells.append("–")
        L.append(f"| {label} | " + " | ".join(cells) + " |")

    v = lambda r: r["volume"]  # noqa: E731
    row("users; Adds; memories", lambda r: f"{v(r)['users']}; {v(r)['adds']}; {v(r)['memories']}")
    row("memories per Add; slots per user", lambda r: f"{v(r)['memories_per_add']}; {v(r)['slots_per_user']}")
    row("calls; prompt / completion tokens per call", lambda r: f"{v(r)['calls']}; {v(r)['prompt_tokens_per_call']}"
        f" / {v(r)['completion_tokens_per_call']}")
    row("prompt / completion tokens per Add", lambda r: f"{r['tokens_per_add']['prompt_tokens_per_add']} / "
        f"{r['tokens_per_add']['completion_tokens_per_add']}")
    row("kinds", lambda r: ", ".join(f"{k} {n}" for k, n in v(r)["kinds"].items()))
    for ds, dn in (("beam_100k", "BEAM pairs"), ("longmemeval_s", "LME pairs")):
        row(f"{dn}: n / covered", lambda r, ds=ds: f"{r['pairs'][ds]['all']['n']} / {r['pairs'][ds]['all']['covered']}")
        for sc in ("K/slot", "T", "H/pseudo", "H/own"):
            row(f"{dn} {sc}: r@1 / MRR", lambda r, sc=sc, ds=ds: " / ".join(
                f3(r["pairs"][ds]["all"][sc][m]) for m in ("r@1", "mrr")))
    sa = lambda r, k: r["slot_agreement"][k]  # noqa: E731
    row("slot agreement: labels / covered / align cos median", lambda r: f"{sa(r, 'labels_for_these_users')} / "
        f"{sa(r, 'covered')} / {sa(r, 'align_cosine_median')}")
    for k, lab in (("same_vs_not", "all labels"), ("same_vs_not_excl_b1", "labels not from B1"),
                   ("same_vs_not_excl_p2", "labels not from P2"),
                   ("same_vs_not_excl_b1_p2", "labels from neither (Stage 3, O1)"),
                   ("same_vs_not_aligned_0.8", "aligned at >= 0.80")):
        row(f"slots, {lab}: precision / recall / **kept apart** (n)", lambda r, k=k: (
            f"{f3(sa(r, k)['precision'])} / {f3(sa(r, k)['recall'])} / {f3(sa(r, k)['different_kept_apart'])} "
            f"({sa(r, k)['n']})"))
    row("request-as-fact reproduced", lambda r: pct(r["speech"]["request_as_fact_reproduced"]))
    row("assertion kept", lambda r: pct(r["speech"]["assertion_kept"]))
    row("memories with non-assertion evidence (heuristic)",
        lambda r: pct(r["speech"]["memories_with_non_assertion_evidence_heuristic"]))
    row("attribution errors reproduced", lambda r: pct(r["attribution"]["attribution_reproduced"]))
    row("memories citing an assistant message", lambda r: pct(r["attribution"]["memories_citing_assistant_message"]))
    row("memories with assistant-only tokens", lambda r: pct(r["attribution"]["memories_with_assistant_only_tokens"]))
    row("numbers dropped from identity", lambda r: pct(r["numbers"]["number_dropped_from_identity"]))
    row("numbers dropped from text", lambda r: pct(r["numbers"]["number_dropped_from_text"]))
    return "\n".join(L)


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["score", "table"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--stores")
    ap.add_argument("--name")
    ap.add_argument("--users")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args(argv)
    if a.step == "score":
        return score(a)
    t = table(a.names)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("table_" + "_".join(a.names) + ".md")).write_text(t + "\n")
    print(t)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
