"""Stage 3 B0: were the statement pairs behind the BEAM contradiction questions linked as conflicts?

    .venv/bin/python scripts/typed_pairs.py runs/typed/sample runs/typed/b0/sample

For each contradiction question of a user with a store, the two statements are the question's evidence messages
plus, where the evidence lists only one side, the message holding the other side (found by hand from the gold
answer and listed in EXTRA). A pair counts as linked when a conflict joins a memory citing one side to a memory
citing the other (or, when both sides are one message, two memories citing it).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402

# Sides the dataset's evidence omits, read off the gold answers (the never-claim of conv-1 q1 is in b2:m114:
# "Flask-Login, which I've never actually integrated into this project").
EXTRA = {"beam_100k:conv-1:contradiction_resolution:1": ["beam_100k:conv-1:b2:m114"]}


def base(mid: str) -> str:
    return mid.split("#")[0]


def main(argv):
    qs = [json.loads(l) for l in open(config.DATA_DIR / "prepared/beam_100k/questions.jsonl")]
    for d in argv:
        print(f"== {d}")
        for p in sorted(Path(d).glob("beam_100k_*/store.json")):
            st = json.loads(p.read_text())
            mem = {m["mid"]: m for m in st["memories"]}
            for q in qs:
                if q["user_id"] != st["user_id"] or q["governance"] != "contradiction":
                    continue
                sides = sorted(set(q["evidence"]) | set(EXTRA.get(q["qa_id"], [])))
                cites = {s: {mid for mid, m in mem.items() if s in {base(e) for e in m["evidence"]}} for s in sides}
                linked = []
                for c in st["conflicts"]:
                    a, b = c["a"], c["b"]
                    sa = {s for s in sides if a in cites[s]}
                    sb = {s for s in sides if b in cites[s]}
                    if sa and sb and (sa != sb or len(sides) == 1):
                        linked.append(f"{mem[a]['value']!r} <-> {mem[b]['value']!r}")
                n_mem = {s.split(":")[-2] + ":" + s.split(":")[-1]: len(v) for s, v in cites.items()}
                print(f"  {q['qa_id']}: {'LINKED ' + '; '.join(linked) if linked else 'not linked'} "
                      f"(memories citing each side: {n_mem})")
                near = set().union(*cites.values())
                for c in st["conflicts"]:
                    if (c["a"] in near or c["b"] in near) and not any(
                            mem[c['a']]['value'] in l and mem[c['b']]['value'] in l for l in linked):
                        print(f"      conflict touching a side: {mem[c['a']]['text'][:70]!r} <-> "
                              f"{mem[c['b']]['text'][:70]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
