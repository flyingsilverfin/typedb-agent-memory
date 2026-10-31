"""Stage 3 Phase A precision check: sample typed memories and print them with their source messages.

    .venv/bin/python scripts/typed_review.py [--sample runs/typed/sample] [--n 50] [--seed 0] > review.md

Writes <sample>/review_sample.json (the sampled memory ids, for the labels file) and prints, for each sampled
memory, every field the extractor and resolver produced next to the evidence messages' text; then every
supersession and conflict the resolver created, with both sides' evidence. The sample is stratified: the n
memories are split evenly across users, and within a user across kinds (fact, preference, event) in proportion
to their counts, at least two per kind present.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.typed_sample import load_adds  # noqa: E402

USER_CAP, ASSISTANT_CAP = 3000, 700


def messages_of(user_id: str) -> dict[str, dict]:
    out = {}
    for a in load_adds(user_id):
        for m, mid in zip(a["messages"], a["_message_ids"]):
            out[mid] = m
    return out


def show_msg(mid: str, msgs: dict) -> str:
    m = msgs.get(mid)
    if m is None:
        return f"    - {mid}: (missing)"
    cap = ASSISTANT_CAP if m.get("role") == "assistant" else USER_CAP
    text = m["content"].replace("\n", " ")
    if len(text) > cap:
        text = text[:cap] + " ...[cut]"
    return f"    - {mid}: {text}"


def show_mem(m: dict, msgs: dict, ev_limit: int = 3) -> list[str]:
    st = m["start"]
    lines = [f"  {m['mid']} [{m['kind']}, tense {m['tense']}, card {m['card']}{', neg' if m['neg'] else ''}, "
             f"{'CURRENT' if m.get('current') else 'not current'}]",
             f"    text: {m['text']}",
             f"    key: {m['key']} | value: {m['value']}",
             f"    start: {st['label']} ({st['precision']}, {st['source']}) | expr: {m['time_expression']!r} | "
             f"valid_to: {m['valid_to']} ({m['valid_to_kind']}) | stated: {', '.join(m['stated'])}",
             f"    evidence ({len(m['evidence'])}):"]
    lines += [show_msg(e, msgs) for e in m["evidence"][:ev_limit]]
    if len(m["evidence"]) > ev_limit:
        lines.append(f"    - ... {len(m['evidence']) - ev_limit} more")
    return lines


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(ROOT / "runs/typed/sample"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    stores = [json.loads(p.read_text()) for p in sorted(Path(a.sample).glob("*/store.json"))]
    per_user = [a.n // len(stores) + (1 if i < a.n % len(stores) else 0) for i in range(len(stores))]
    picked = []
    out = []
    for d, k in zip(stores, per_user):
        by_kind: dict[str, list] = {}
        for m in d["memories"]:
            by_kind.setdefault(m["kind"], []).append(m)
        total = sum(len(v) for v in by_kind.values())
        alloc = {kind: max(2, round(k * len(v) / total)) for kind, v in by_kind.items()}
        while sum(alloc.values()) > k:
            big = max(alloc, key=lambda x: alloc[x])
            alloc[big] -= 1
        while sum(alloc.values()) < k:
            big = max(by_kind, key=lambda x: len(by_kind[x]) - alloc[x])
            alloc[big] += 1
        mine = []
        for kind, v in sorted(by_kind.items()):
            for m in rng.sample(v, min(alloc[kind], len(v))):
                mine.append(m["mid"])
        # a kind with fewer memories than its allocation leaves a gap: top up from the largest kind
        top_up = random.Random(a.seed + 1)
        while len(mine) < k:
            big = max(by_kind, key=lambda x: len(by_kind[x]))
            rest = [m for m in by_kind[big] if m["mid"] not in mine]
            if not rest:
                break
            mine.append(top_up.choice(rest)["mid"])
        picked += [(d["user_id"], mid) for mid in mine]
    (Path(a.sample) / "review_sample.json").write_text(json.dumps(picked, indent=0))
    for d in stores:
        msgs = messages_of(d["user_id"])
        mem = {m["mid"]: m for m in d["memories"]}
        out.append(f"\n# {d['user_id']} ({len(mem)} memories, {sum(1 for m in mem.values() if m.get('current'))} "
                   f"current, {len(d['supersessions'])} supersessions, {len(d['conflicts'])} conflicts, "
                   f"{len(d['retractions'])} retractions)\n")
        out.append("## Sampled memories\n")
        for u, mid in picked:
            if u == d["user_id"]:
                out += show_mem(mem[mid], msgs)
                out.append("")
        out.append("## Supersessions\n")
        for s in d["supersessions"]:
            out.append(f"* {s['superseded']} -> {s['successor']}{' (void)' if s.get('void') else ''}")
            out += show_mem(mem[s["superseded"]], msgs, 2) + show_mem(mem[s["successor"]], msgs, 2)
            out.append("")
        out.append("## Conflicts\n")
        for c in d["conflicts"]:
            out.append(f"* {c['a']} <-> {c['b']}")
            out += show_mem(mem[c["a"]], msgs, 2) + show_mem(mem[c["b"]], msgs, 2)
            out.append("")
        out.append("## Retractions\n")
        for r in d["retractions"]:
            out.append(f"* {r['reason']}: request {r['request']} targets {r['targets']} memories {r['memories']} "
                       f"suppressed {r['messages']}")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
