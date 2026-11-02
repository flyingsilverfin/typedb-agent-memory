"""E0: score an extraction store against the frozen extraction benchmark (bench/extraction/).

    .venv/bin/python scripts/bench_score.py --stores runs/typed/b1/sample --name b1      # -> runs/bench/b1/scores.json
    .venv/bin/python scripts/bench_score.py --stores runs/typed/p2/stores --name p2
    .venv/bin/python scripts/bench_score.py report b1 p2                                    # -> runs/bench/baselines.md

No chat-model call. Embeddings come from the cached local embedder (memory texts and the anchors); `--offline`
refuses to run when any text is not cached (a new extractor's texts need the local embedder once).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "runs/bench"


def run(a) -> int:
    from tam.bench import score as SC
    from tam.models import Embedder
    emb = Embedder()
    if a.offline:
        from tam.bench import stores as ST
        from tam.lex.data import uncached
        dumps = ST.load_store_dir(a.stores, prefix=a.prefix)
        miss = uncached(emb, [m["text"] for d in dumps.values() for m in ST.live(d)])
        if miss:
            print(f"{miss} memory texts are not in the embedding cache; run without --offline", file=sys.stderr)
            return 2
    res = SC.score_store(a.stores, emb, name=a.name, prefix=a.prefix, seeds=a.seeds, tau=a.tau)
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(summary(res), indent=1))
    return 0


def summary(res: dict) -> dict:
    s = {"name": res["name"], "volume": {k: res["volume"][k] for k in ("users", "adds", "memories",
                                                                         "memories_per_add", "calls",
                                                                         "prompt_tokens_per_call",
                                                                         "completion_tokens_per_call")}}
    for ds, p in res["pairs"].items():
        s[ds] = {k: {m: p["all"][k][m] for m in ("r@1", "r@5", "r@10", "mrr")} for k in p["all"]
                 if isinstance(p["all"][k], dict)}
        s[ds]["covered"] = p["all"]["covered"]
    sa = res["slot_agreement"]
    s["slot_agreement"] = {k: sa[k] for k in ("covered", "same_vs_not", "same_vs_different", "same_vs_not_foreign")}
    s["speech"] = {k: v for k, v in res["speech"].items() if k != "rows"}
    s["attribution"] = res["attribution"]
    s["numbers"] = {k: v for k, v in res["numbers"].items() if k != "examples"}
    return s


def f3(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def pct(r: dict) -> str:
    if not r or r.get("rate") is None:
        return "–"
    lo, hi = r["ci95"]
    return f"{100 * r['rate']:.0f}% ({r['k']}/{r['n']}; {100 * lo:.0f}–{100 * hi:.0f})"


def report(names: list[str]) -> int:
    R = {n: json.loads((OUT / n / "scores.json").read_text()) for n in names}
    L = ["| Metric | " + " | ".join(names) + " |", "| --- |" + " ---: |" * len(names)]

    def row(label, fn):
        cells = []
        for n in names:
            try:
                cells.append(fn(R[n]))
            except (KeyError, TypeError):
                cells.append("–")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    for ds, dn in (("beam_100k", "BEAM 100K (80 pairs)"), ("longmemeval_s", "LongMemEval-S KU (70 pairs)")):
        row(f"**{dn}**: covered", lambda r: str(r["pairs"][ds]["all"]["covered"]))
        for sc in ("K/slot", "T", "K/slot+T", "H/pseudo", "H/own"):
            row(f"{dn} {sc}: r@1 / r@5 / r@10 / MRR", lambda r, sc=sc: " / ".join(
                f3(r["pairs"][ds]["all"][sc][m]) for m in ("r@1", "r@5", "r@10", "mrr")))
        row(f"{dn} H/own KU MRR / CR MRR", lambda r: f3(r["pairs"][ds]["knowledge_update"]["H/own"]["mrr"]) + " / "
            + f3((r["pairs"][ds]["contradiction"].get("H/own") or {}).get("mrr")))
    sa = lambda r, k: r["slot_agreement"][k]  # noqa: E731
    row("**Slot agreement** (same_thing): covered / labels", lambda r: f"{sa(r, 'covered')} / "
        f"{sa(r, 'labels_for_these_users')}")
    for k, lab in (("same_vs_not", "same vs not-same"), ("same_vs_different", "same vs different"),
                   ("same_vs_not_foreign", "same vs not-same, labels judged on other stores"),
                   ("same_vs_not_excl_b1", "same vs not-same, labels not from B1's store"),
                   ("same_vs_not_excl_p2", "same vs not-same, labels not from P2's store"),
                   ("same_vs_not_excl_b1_p2", "same vs not-same, labels from neither (Stage 3, O1)")):
        row(f"{lab}: same-slot precision / recall / different kept apart (n)", lambda r, k=k: (
            f"{f3(sa(r, k)['precision'])} / {f3(sa(r, k)['recall'])} / {f3(sa(r, k)['different_kept_apart'])} "
            f"({sa(r, k)['n']})"))
    row("**Request-as-fact reproduced** (non-assertion messages)",
        lambda r: pct(r["speech"]["request_as_fact_reproduced"]))
    row("non-assertion message cited by any memory", lambda r: pct(r["speech"]["non_assertion_message_cited_at_all"]))
    row("**Assertion kept** (correct-memory messages)", lambda r: pct(r["speech"]["assertion_kept"]))
    row("memories whose user evidence is non-assertion only (heuristic)",
        lambda r: pct(r["speech"]["memories_with_non_assertion_evidence_heuristic"]))
    row("**Attribution errors reproduced**", lambda r: pct(r["attribution"]["attribution_reproduced"]))
    row("memories citing an assistant message", lambda r: pct(r["attribution"]["memories_citing_assistant_message"]))
    row("memories with a number / name only an assistant turn has",
        lambda r: pct(r["attribution"]["memories_with_assistant_only_tokens"]))
    row("**Numbers dropped** from subject / slot / tags", lambda r: pct(r["numbers"]["number_dropped_from_identity"]))
    row("numbers dropped from the text too", lambda r: pct(r["numbers"]["number_dropped_from_text"]))
    v = lambda r, k: r["volume"][k]  # noqa: E731
    row("users / Adds / memories", lambda r: f"{v(r, 'users')} / {v(r, 'adds')} / {v(r, 'memories')}")
    row("memories per Add / per user; slots per user", lambda r: f"{v(r, 'memories_per_add')} / "
        f"{v(r, 'memories_per_user')}; {v(r, 'slots_per_user')}")
    row("calls; prompt / completion tokens per call", lambda r: f"{v(r, 'calls')}; {v(r, 'prompt_tokens_per_call')} / "
        f"{v(r, 'completion_tokens_per_call')}")
    text = "\n".join(L) + "\n"
    (OUT / "baselines.md").write_text(text)
    print(text)
    return 0


def main(argv) -> int:
    if argv and argv[0] == "report":
        return report(argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prefix", default=None, help="only users whose id starts with this (e.g. beam_100k)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tau", type=float, default=0.80)
    ap.add_argument("--offline", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
