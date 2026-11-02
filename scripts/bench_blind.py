"""E0: the fixed blind precision check for any extractor (tam/bench/protocol.py).

    .venv/bin/python scripts/bench_blind.py freeze                       # once: bench/extraction/protocol.json
    .venv/bin/python scripts/bench_blind.py make --stores <dir> --name <n>   # runs/bench/<n>/blind/review_blind.md
    # two annotator agents label it (bench/extraction/annotator_prompt.md) -> labels_a.json, labels_b.json
    .venv/bin/python scripts/bench_blind.py score --name <n>             # runs/bench/<n>/blind/scores.json

The review file holds dataset text and stays under runs/ (never committed). No model call here.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.bench import protocol as PR  # noqa: E402

BENCH = ROOT / "bench/extraction"
OUT = ROOT / "runs/bench"


def freeze() -> int:
    from tam.lex.data import lme_ku_users
    rng = random.Random(0)
    beam = [f"beam_100k:conv-{i}" for i in range(1, 21)]
    lme = lme_ku_users()
    users = sorted(rng.sample(beam, 6)) + sorted(rng.sample(lme, 6))
    key = json.loads((ROOT / "runs/typed/p2/blind/key.json").read_text())["memories"]
    la = json.loads((ROOT / "runs/typed/p2/blind/labels_blind_a.json").read_text())["memories"]
    lb = json.loads((ROOT / "runs/typed/p2/blind/labels_blind_b.json").read_text())["memories"]
    agreed = sorted(k for k in key if key[k]["version"] == "p2" and la[k][0] == lb[k][0])
    want = {"correct": 4, "partly": 3, "wrong": 3}
    controls = []
    for lab, n in want.items():
        pool = [k for k in agreed if la[k][0] == lab]
        for k in rng.sample(pool, min(n, len(pool))):
            controls.append({"store": "p2", "user": key[k]["user"], "mid": key[k]["mid"], "label": lab,
                             "source": f"p2-blind {k}"})
    P = {"frozen": "2026-11-02", "seed": PR.SEED, "per_user": PR.PER_USER, "users": users, "controls": controls,
         "rules": ["users fixed (seed 0: 6 of the 20 BEAM 100K users, 6 of the 78 LongMemEval-S knowledge-update "
                   "users)", "5 memories per user, stratified by kind, seed 0", "10 controls with agreed P2 labels",
                   "shuffled with seed 0, renamed M01..; extractor, tags and ids hidden",
                   "two annotators, the rubric and prompt in bench/extraction/; the stricter label counts",
                   "gate (NEXT_PLAN E1): wrong <= 10% (stricter of two) on the new memories"]}
    (BENCH / "protocol.json").write_text(json.dumps(P, indent=1) + "\n")
    print(json.dumps(P, indent=1))
    return 0


def make(a) -> int:
    rubric = (BENCH / "rubric.md").read_text()
    key = PR.make(a.stores, OUT / a.name / "blind", rubric)
    print(f"{len(key['memories'])} items; missing users: {key['missing_users']}")
    return 0


def score(a) -> int:
    d = OUT / a.name / "blind"
    key = json.loads((d / "key.json").read_text())
    ann = {p.stem.split("_", 1)[1]: json.loads(p.read_text())["memories"] for p in sorted(d.glob("labels_*.json"))}
    res = PR.score(key, ann)
    (d / "scores.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["freeze", "make", "score"])
    ap.add_argument("--stores")
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    if a.step == "freeze":
        return freeze()
    return make(a) if a.step == "make" else score(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
