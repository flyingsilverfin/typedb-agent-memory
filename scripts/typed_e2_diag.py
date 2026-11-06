"""E2 post-hoc diagnostics (after selection; not used for any choice): where the same-thing errors of a store set sit
in the hierarchy subject > family > fine slot, on E0's fair label subsets of the 20 BEAM users.

    .venv/bin/python scripts/typed_e2_diag.py --variants slot,claim85,name72   # -> runs/e2/diag_grain.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tam.bench import labels as L  # noqa: E402
from tam.bench import stores as ST  # noqa: E402


def grain(dumps: dict, vec) -> list[dict]:
    from tam.bench import score as SC
    out = []
    for p in L.load("same_thing")["pairs"]:
        if p["label"] == "disputed" or p["user"] not in dumps:
            continue
        mems = ST.live(dumps[p["user"]])
        j = p["judgments"][0]
        ta = L.anchor_text(j["store"], p["user"], j["a_mid"])
        tb = L.anchor_text(j["store"], p["user"], j["b_mid"])
        X, Y = SC._citing(mems, p["a"]), SC._citing(mems, p["b"])
        if not X or not Y:
            continue
        x, _ = SC._align(mems, X, ta, vec)
        y, _ = SC._align(mems, Y, tb, vec)
        if x == y and len(Y) > 1:
            y, _ = SC._align(mems, [i for i in Y if i != x], tb, vec)
        a, b = mems[x], mems[y]
        stores = {jj["store"] for jj in p["judgments"]}
        lvl = ("one memory" if x == y else "fine slot" if a.get("fine_slot", a["slot"]) == b.get("fine_slot", b["slot"])
               else "family" if a["slot"] == b["slot"] else "subject" if a["subject_id"] == b["subject_id"]
               else "different subjects")
        s0 = [m["subject_id"].endswith(":s0000") for m in (a, b)]
        out.append({"same": p["label"] == L.SAME, "level": lvl, "excl_b1": "b1" not in stores,
                    "excl_p2": "p2" not in stores, "user_subject": "both" if all(s0) else "one" if any(s0) else "none"})
    return out


def main(argv) -> int:
    from tam.bench import score as SC
    from tam.models import Embedder
    import typed_e2_score as S
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="slot,claim85,name72")
    a = ap.parse_args(argv)
    res = {}
    emb = Embedder()
    for v in a.variants.split(","):
        d = S.subset(S.store_dir(v), f"diag_{v}", S.BEAM)
        dumps = ST.load_store_dir(d)
        vec = SC.Vectors(emb)
        vec.need([m["text"] for x in dumps.values() for m in ST.live(x)])
        anchors = []
        for p in L.load("same_thing")["pairs"]:
            if p["user"] in dumps:
                j = p["judgments"][0]
                anchors += [L.anchor_text(j["store"], p["user"], j["a_mid"]), L.anchor_text(j["store"], p["user"], j["b_mid"])]
        vec.need([t for t in anchors if t])
        rows = grain(dumps, vec)
        res[v] = {}
        for sub in ("excl_b1", "excl_p2"):
            rs = [r for r in rows if r[sub]]
            res[v][sub] = {"same": dict(Counter(r["level"] for r in rs if r["same"])),
                           "not_same": dict(Counter(r["level"] for r in rs if not r["same"])),
                           "same_user_subject": dict(Counter(r["user_subject"] for r in rs if r["same"]))}
    (ROOT / "runs/e2/diag_grain.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
