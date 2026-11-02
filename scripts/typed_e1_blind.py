"""E1: blind precision checks with E0's rubric, annotator prompt and controls (tam/bench/protocol.py, unchanged).

    # 3-user stage: v5 memories mixed with B1 and P2 memories of the same users, plus E0's 10 controls, so all three
    # extractors are labelled in one round under the same strictness
    .venv/bin/python scripts/typed_e1_blind.py make --name v5_3u \
        --set new=runs/e1/v5:beam_100k:conv-1,beam_100k:conv-3,longmemeval_s:q368:20 \
        --set b1=runs/typed/b1/sample:beam_100k:conv-1,beam_100k:conv-3:6 \
        --set p2=runs/typed/p2/stores:beam_100k:conv-1,beam_100k:conv-3,longmemeval_s:q368:6
    # full run: E0's frozen protocol (12 users x 5 + 10 controls)
    .venv/bin/python scripts/typed_e1_blind.py protocol --stores runs/e1/v5_all --name v5_all
    # two annotator agents write labels_a.json / labels_b.json next to review_blind.md, then:
    .venv/bin/python scripts/typed_e1_blind.py score --name v5_3u

Everything goes to runs/e1/blind/<name>/ (review_blind.md holds dataset text: runs/, never committed). Items are
shuffled with seed 0 and renamed M01..; the annotators never see the extractor, ids or tags. Per memory the stricter
label of the two counts; the report gives correct / partly / wrong / trivial per version with Wilson intervals.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.bench import protocol as PR  # noqa: E402
from tam.bench import stores as ST  # noqa: E402

BENCH = ROOT / "bench/extraction"
OUT = ROOT / "runs/e1/blind"


def parse_set(spec: str) -> tuple[str, Path, list[str], int]:
    """'label=dir:user1,user2:k' (user ids contain ':', so split the dir at the first ':' and k at the last)."""
    label, rest = spec.split("=", 1)
    d, rest = rest.split(":", 1)
    users, k = rest.rsplit(":", 1)
    return label, ROOT / d if not Path(d).is_absolute() else Path(d), [u for u in users.split(",") if u], int(k)


def write_review(name: str, items: list[tuple], rubric: str) -> dict:
    """items: (version, user, memory dict, extra key fields)."""
    rng = random.Random(PR.SEED)
    rng.shuffle(items)
    msgs = ST.load_messages({it[1] for it in items})
    key = {"seed": PR.SEED, "memories": {}}
    out = ["# Blind review set (E0 rubric)", "", rubric.strip(), "", "## Memories", ""]
    for i, (version, u, m, extra) in enumerate(items, 1):
        item = f"M{i:02d}"
        key["memories"][item] = {"version": version, "user": u, "mid": m["mid"], **extra}
        out.append(f"### {item}")
        out += PR.mem_block(m, msgs[u])
        out.append("")
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "key.json").write_text(json.dumps(key, indent=1))
    (d / "review_blind.md").write_text("\n".join(out) + "\n")
    print(f"{len(items)} items -> {d / 'review_blind.md'}: {dict(Counter(it[0] for it in items))}")
    return key


def controls() -> list[tuple]:
    P = PR.protocol()
    out = []
    for c in P["controls"]:
        m = ST.named_memory(c["store"], c["user"], c["mid"])
        out.append(("control", c["user"], m, {"store": c["store"], "earlier_label": c["label"]}))
    return out


def make(a) -> int:
    rng = random.Random(PR.SEED)
    items = []
    for spec in a.set:
        label, d, users, k = parse_set(spec)
        dumps = ST.load_store_dir(d, users=users)
        for u in users:
            if u not in dumps:
                print(f"missing {u} in {d}", file=sys.stderr)
                continue
            for m in PR.sample_user(ST.live(dumps[u]), k, rng):
                items.append((label, u, m, {"store": str(d.relative_to(ROOT))}))
    items += controls()
    write_review(a.name, items, (BENCH / "rubric.md").read_text())
    return 0


def protocol(a) -> int:
    """E0's frozen protocol: the 12 users, 5 memories each (seed 0), the 10 controls."""
    key = PR.make(a.stores, OUT / a.name, (BENCH / "rubric.md").read_text())
    print(f"{len(key['memories'])} items; missing users: {key['missing_users']}")
    return 0


def score(a) -> int:
    d = OUT / a.name
    key = json.loads((d / "key.json").read_text())["memories"]
    ann = {p.stem.split("_", 1)[1]: json.loads(p.read_text())["memories"] for p in sorted(d.glob("labels_*.json"))}
    versions = sorted({v["version"] for v in key.values()})
    res: dict = {"annotators": sorted(ann)}
    for name, lab in ann.items():
        res[name] = {v: PR._counts(sorted(k for k in key if key[k]["version"] == v), lab) for v in versions}
        ctrl = [k for k in key if key[k]["version"] == "control"]
        res[name]["controls_agree"] = sum(1 for k in ctrl if lab[k][0] == key[k]["earlier_label"])
    if len(ann) >= 2:
        ls = list(ann.values())
        strict = {k: [max((l[k][0] for l in ls), key=PR.RANK.get), sorted({t for l in ls for t in l[k][1]}),
                      any(l[k][2] for l in ls)] for k in key}
        res["agreement"] = {"label": sum(1 for k in key if len({l[k][0] for l in ls}) == 1), "n": len(key),
                            "per_version": {v: [sum(1 for k in key if key[k]["version"] == v
                                                    and len({l[k][0] for l in ls}) == 1),
                                                sum(1 for k in key if key[k]["version"] == v)] for v in versions}}
        res["stricter"] = {v: PR._counts(sorted(k for k in key if key[k]["version"] == v), strict) for v in versions}
        ctrl = [k for k in key if key[k]["version"] == "control"]
        res["stricter"]["controls_agree"] = sum(1 for k in ctrl if strict[k][0] == key[k]["earlier_label"])
        w = res["stricter"].get("new", {}).get("wrong_share")
        res["gate_wrong_le_10pct"] = None if w is None else w <= 0.10
        res["items"] = {k: {"version": key[k]["version"], "user": key[k]["user"], "mid": key[k]["mid"],
                            "labels": {n: ann[n][k] for n in ann}, "stricter": strict[k]} for k in sorted(key)}
    (d / "scores.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=1))
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["make", "protocol", "score"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--stores")
    a = ap.parse_args(argv)
    return {"make": make, "protocol": protocol, "score": score}[a.step](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
