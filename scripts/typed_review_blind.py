"""Stage 3 B0: a blind review set mixing two versions of the typed stores.

    .venv/bin/python scripts/typed_review_blind.py --new runs/typed/b0/sample --old runs/typed/sample \
        --out runs/typed/b0 [--n 50] [--old-memories 20] [--old-links 15] [--seed 0]

Memories: a fresh stratified sample of n memories from the --new stores (same stratification as
scripts/typed_review.py) plus --old-memories drawn from the already labelled --old sample
(<old>/labels_memories.json) as blind controls. Links: every supersession, conflict and extension in the --new
stores plus --old-links drawn from <old>/labels_links.json. Items are shuffled and renamed (M01.., L01..), memory
ids are not shown, and nothing says which version produced an item. Writes <out>/review_blind.md for the
annotators and <out>/blind/key.json (item -> version, user, memory ids) for scoring.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.typed_review import messages_of, show_msg  # noqa: E402


def stores_of(d: Path) -> dict:
    out = {}
    for p in sorted(d.glob("*/store.json")):
        s = json.loads(p.read_text())
        out[s["user_id"]] = s
    return out


def sample_memories(stores: dict, n: int, rng: random.Random, seed: int) -> list:
    users = sorted(stores)
    per_user = [n // len(users) + (1 if i < n % len(users) else 0) for i in range(len(users))]
    picked = []
    for u, k in zip(users, per_user):
        by_kind: dict = {}
        for m in stores[u]["memories"]:
            by_kind.setdefault(m["kind"], []).append(m)
        total = sum(len(v) for v in by_kind.values())
        alloc = {kind: min(len(v), max(2, round(k * len(v) / total))) for kind, v in by_kind.items()}
        while sum(alloc.values()) > k:
            alloc[max(alloc, key=lambda x: alloc[x])] -= 1
        while sum(alloc.values()) < k and any(alloc[x] < len(by_kind[x]) for x in by_kind):
            alloc[max(by_kind, key=lambda x: len(by_kind[x]) - alloc[x])] += 1
        for kind, v in sorted(by_kind.items()):
            for m in rng.sample(v, alloc[kind]):
                picked.append((u, m["mid"]))
    return picked


def mem_block(m: dict, msgs: dict, ev_limit: int = 3) -> list:
    st = m["start"]
    lines = [f"    [{m['kind']}, tense {m['tense']}, card {m['card']}{', neg' if m['neg'] else ''}, "
             f"{'CURRENT' if m.get('current') else 'not current'}]",
             f"    text: {m['text']}",
             f"    key: {m['key'].split('#')[0]} | value: {m['value']}",
             f"    start: {st['label']} ({st['precision']}, {st['source']}) | expr: {m['time_expression']!r} | "
             f"valid_to: {m['valid_to']} ({m['valid_to_kind']}) | stated: {', '.join(m['stated'])}",
             f"    evidence ({len(m['evidence'])}):"]
    lines += ["  " + show_msg(e, msgs) for e in m["evidence"][:ev_limit]]
    if len(m["evidence"]) > ev_limit:
        lines.append(f"      - ... {len(m['evidence']) - ev_limit} more")
    return lines


def links_of(store: dict) -> list:
    out = [("supersession", s["superseded"], s["successor"]) for s in store["supersessions"] if not s.get("void")]
    out += [("conflict", c["a"], c["b"]) for c in store["conflicts"]]
    out += [("extension", e["base"], e["addition"]) for e in store.get("extensions", [])]
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(ROOT / "runs/typed/b0/sample"))
    ap.add_argument("--old", default=str(ROOT / "runs/typed/sample"))
    ap.add_argument("--out", default=str(ROOT / "runs/typed/b0"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--old-memories", type=int, default=20)
    ap.add_argument("--old-links", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    new, old = stores_of(Path(a.new)), stores_of(Path(a.old))
    mems = [("new", u, mid) for u, mid in sample_memories(new, a.n, rng, a.seed)]
    old_labels = json.loads((Path(a.old) / "labels_memories.json").read_text())
    mems += [("old", x["user"], x["mid"]) for x in rng.sample(old_labels, a.old_memories)]
    rng.shuffle(mems)
    links = [("new", u, *l) for u in sorted(new) for l in links_of(new[u])]
    old_links = json.loads((Path(a.old) / "labels_links.json").read_text())
    for x in rng.sample(old_links, a.old_links):
        kind = "conflict" if "<->" in x["link"] else "supersession"
        p, q = [t.strip() for t in x["link"].replace("<->", "->").split("->")]
        links.append(("old", x["user"], kind, p, q))
    rng.shuffle(links)
    msgs = {u: messages_of(u) for u in sorted(set(new) | set(old))}
    mem_index = {("new", u): {m["mid"]: m for m in s["memories"]} for u, s in new.items()}
    mem_index.update({("old", u): {m["mid"]: m for m in s["memories"]} for u, s in old.items()})
    key, out = {"memories": {}, "links": {}}, ["# Blind review set", ""]
    out.append("## Memories\n")
    for i, (ver, u, mid) in enumerate(mems, 1):
        item = f"M{i:02d}"
        key["memories"][item] = {"version": ver, "user": u, "mid": mid}
        out.append(f"### {item} ({u})")
        out += mem_block(mem_index[(ver, u)][mid], msgs[u])
        out.append("")
    out.append("## Links\n")
    for i, (ver, u, kind, p, q) in enumerate(links, 1):
        item = f"L{i:02d}"
        key["links"][item] = {"version": ver, "user": u, "kind": kind, "a": p, "b": q}
        arrow = {"supersession": "A was replaced by B", "conflict": "A and B contradict (both kept)",
                 "extension": "B adds detail to A (both kept)"}[kind]
        out.append(f"### {item} ({u}) {kind}: {arrow}")
        out.append("  A:")
        out += mem_block(mem_index[(ver, u)][p], msgs[u], 2)
        out.append("  B:")
        out += mem_block(mem_index[(ver, u)][q], msgs[u], 2)
        out.append("")
    outdir = Path(a.out)
    (outdir / "blind").mkdir(parents=True, exist_ok=True)
    (outdir / "blind" / "key.json").write_text(json.dumps(key, indent=1))
    (outdir / "review_blind.md").write_text("\n".join(out))
    print(f"{len(mems)} memories ({a.old_memories} controls), {len(links)} links ({a.old_links} controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
