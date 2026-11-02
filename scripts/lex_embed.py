"""N1: embed WordNet glosses ("head lemma: gloss") for the synsets reachable from the store sets' tags, and the tag
strings themselves (T1's S baseline), through the cached Embedder (qwen3-embedding:0.6b, documents).

    .venv/bin/python scripts/lex_embed.py --sets b1,p2 [--max-senses 3] [--tags] [--dry]

Reachable = the first `max-senses` synsets (all parts of speech) of every tag's WordNet lemma and of every WordNet
noun collocation found in the memory texts, plus the acronym table's expansions. Writes runs/lex/embed_<sets>.json
(counts; how many texts were new).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.lex import data as LD  # noqa: E402
from tam.lex.match import gloss_text  # noqa: E402
from tam.lex.wordnet import Lexicon  # noqa: E402


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="b1,p2")
    ap.add_argument("--max-senses", type=int, default=3)
    ap.add_argument("--tags", action="store_true", help="also embed the tag strings (T1's S baseline)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--lemmas", action="store_true", help="also embed the lemma-normalised tag strings")
    ap.add_argument("--defn", default=None, help="also embed 'tag: definition' texts of this JSON")
    a = ap.parse_args(argv)
    sets = a.sets.split(",")
    lex = Lexicon.load()
    syn, tags = LD.reachable_synsets(lex, sets, a.max_senses)
    texts = sorted({gloss_text(lex, s) for s in syn})
    from tam.models import Embedder
    emb = Embedder()
    rep = {"sets": sets, "max_senses": a.max_senses, "synsets": len(syn), "gloss_texts": len(texts),
           "gloss_new": LD.uncached(emb, texts), "tags": len(tags),
           "tags_new": LD.uncached(emb, sorted(tags)) if a.tags else None}
    print(rep, flush=True)
    if a.dry:
        return 0
    t0 = time.time()
    emb.embed(texts, progress=True)
    if a.tags:
        emb.embed(sorted(tags), progress=True)
    if a.lemmas:
        from tam.lex.normalize import Normaliser
        N = Normaliser(lex)
        lem = sorted({N(t, "lemma") for t in tags})
        rep["lemmas"], rep["lemmas_new"] = len(lem), LD.uncached(emb, lem)
        emb.embed(lem, progress=True)
    if a.defn:
        dd = json.loads(Path(a.defn).read_text())
        items = sorted({f"{t}: {x}" for t, x in dd.items() if x})
        rep["definitions"], rep["definitions_new"] = len(items), LD.uncached(emb, items)
        emb.embed(items, progress=True)
    rep["seconds"] = round(time.time() - t0, 1)
    out = ROOT / f"runs/lex/embed_{'_'.join(sets)}.json"
    out.write_text(json.dumps(rep, indent=1))
    print(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
