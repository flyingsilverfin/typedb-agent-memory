"""Stage 3 B0: calibrate the resolver's "same thing?" threshold on the judged Phase A links.

    .venv/bin/python scripts/typed_calibrate.py [--sample runs/typed/sample] [--labels labels_links.json]

For every judged link (old -> new supersession, or conflict) the cosine between the two memories' texts (document
embeddings from the cached embedder) is computed. A link is "the same thing" unless it was judged
`different-things` or `bad-extraction`. For each threshold the script prints how well cosine >= threshold
separates same from different (precision, recall), and what the surviving links would look like: right links kept
(recall of right) and the share of kept links that are right (supersession precision). Writes
<sample>/calibration.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DIFFERENT = {"different-things", "bad-extraction"}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(ROOT / "runs/typed/sample"))
    ap.add_argument("--labels", default="labels_links.json")
    a = ap.parse_args(argv)
    from tam.models import Embedder
    sample = Path(a.sample)
    links = json.loads((sample / a.labels).read_text())
    stores = {}
    for x in links:
        u = x["user"]
        if u not in stores:
            d = json.loads((sample / u.replace(":", "_") / "store.json").read_text())
            stores[u] = {m["mid"]: m for m in d["memories"]}
    pairs = []
    for x in links:
        old, new = [s.strip() for s in x["link"].replace("<->", "->").split("->")]
        pairs.append((stores[x["user"]][old]["text"], stores[x["user"]][new]["text"]))
    emb = Embedder()
    va = emb.embed([p[0] for p in pairs])
    vb = emb.embed([p[1] for p in pairs])
    cos = (va * vb).sum(axis=1)
    rows = []
    for x, c in zip(links, cos):
        same = x["tag"] not in DIFFERENT
        rows.append({"user": x["user"], "link": x["link"], "verdict": x["verdict"], "tag": x["tag"],
                     "same_thing": same, "cosine": round(float(c), 4)})
    n_right = sum(r["verdict"] == "right" for r in rows)
    n_same = sum(r["same_thing"] for r in rows)
    curve = []
    for t in np.round(np.arange(0.40, 0.951, 0.025), 3):
        kept = [r for r in rows if r["cosine"] >= t]
        tp = sum(r["same_thing"] for r in kept)
        right = sum(r["verdict"] == "right" for r in kept)
        curve.append({"threshold": float(t), "kept": len(kept),
                      "same_precision": round(tp / len(kept), 3) if kept else None,
                      "same_recall": round(tp / n_same, 3),
                      "right_kept": right, "right_recall": round(right / n_right, 3),
                      "link_precision": round(right / len(kept), 3) if kept else None})
    out = {"n_links": len(rows), "n_right": n_right, "n_same_thing": n_same, "rows": rows, "curve": curve}
    (sample / "calibration.json").write_text(json.dumps(out, indent=1))
    for r in sorted(rows, key=lambda r: -r["cosine"]):
        print(f"{r['cosine']:.3f} {r['verdict']:5s} {r['tag'] or '-':16s} {r['user']} {r['link']}")
    print("\nthreshold kept same_P same_R right_kept right_R link_P")
    for c in curve:
        print(f"{c['threshold']:.3f} {c['kept']:4d} {c['same_precision']} {c['same_recall']} {c['right_kept']:3d} "
              f"{c['right_recall']} {c['link_precision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
