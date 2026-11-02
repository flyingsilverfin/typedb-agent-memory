#!/usr/bin/env python
"""D1: warm the shared embedding cache with a probe set's message texts (so the live replay embeds nothing new).

    .venv/bin/python scripts/forget_embed_warm.py data/probes/personamem_v2/adds.jsonl [--batch 512]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.arms.embed import GuardedEmbedder  # noqa: E402
from tam.models import Embedder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("adds", type=Path)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()
    texts = []
    with open(args.adds) as f:
        for line in f:
            texts.extend(m["content"] for m in json.loads(line)["messages"])
    texts = list(dict.fromkeys(texts))
    emb = Embedder()
    g = GuardedEmbedder(emb, 10 ** 9)
    print("%d distinct texts, embedding the missing ones" % len(texts), flush=True)
    t0 = time.time()
    for i in range(0, len(texts), args.batch):
        part = texts[i:i + args.batch]
        n = g.missing(part)
        if n:
            emb.embed(part)
        print("%d/%d (%d new in batch) %.0f s" % (i + len(part), len(texts), n, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
