"""DR2 arm A1 (same recipe as DR1): InvMem's own code with our embedder, exact recipe, for the sampled questions (docs/DR1.md).

    . var/dr2/env.sh
    .venv/bin/python scripts/dr2_a1.py embed     # embed every 320-token chunk of the sampled users that the cache lacks
    .venv/bin/python scripts/dr2_a1.py search    # InvMem store per dataset (exact chunk vectors from the cache, no fallback),
                                                 # one search per sampled question, top_k 100 -> var/dr2/items/A1.jsonl

Same code path as scripts/compare_arms.py (tam/arms/invmem.py A1Arm, InvMem commit 31ab7bf, its api.py defaults); the only
swap is the embedder. Only the users of the sample (and of the five pilot questions) are loaded. Items files hold dataset
text and stay in var/; runs/dr2/a1_meta.json holds counts only.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam import config  # noqa: E402
from tam.arms.data import build  # noqa: E402
from tam.arms.invmem import A1Arm, import_invmem  # noqa: E402
from tam.models import Embedder, EmbeddingCache  # noqa: E402

OUT = ROOT / "runs" / "dr2"
ITEMS = config.VAR_DIR / "items"
TMP = config.VAR_DIR / "a1tmp"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class CacheOnlyEmbedder(Embedder):
    """The shared cache only: a text that is not cached raises instead of reaching the Mac (the `embed` step filled it)."""

    def _call(self, texts):
        from tam.models import ModelError
        raise ModelError("%d text(s) not in the embedding cache" % len(texts))


def sample_users() -> dict[str, set]:
    s = json.loads((OUT / "sample.json").read_text())
    users = defaultdict(set)
    for q in s["questions"] + s["pilot"]:
        users[q["dataset"]].add(q["user_id"])
    return users


def adds_of(ds: str, users: set):
    with open(config.DATA_DIR / "prepared" / ds / "adds.jsonl") as f:
        for line in f:
            a = json.loads(line)
            if a["user_id"] in users:
                yield a


def cmd_embed() -> int:
    ms = import_invmem()
    emb = Embedder()
    ck, ov = 320, 40
    todo: list[str] = []
    seen: set = set()
    t0 = time.time()
    for ds, us in sample_users().items():
        for a in adds_of(ds, us):
            for m in a["messages"]:
                for c in ms.split_memory_text(m["content"], ck, ov) + [m["content"]]:
                    if c not in seen:
                        seen.add(c)
                        todo.append(c)
    keys = [EmbeddingCache.key(emb.model, emb.dims, t) for t in todo]
    have = emb._cache.get_many(keys)
    miss = [t for t, k in zip(todo, keys) if k not in have]
    log("distinct texts %d, cached %d, to embed %d (%.1f min at 21/s)" % (len(todo), len(have), len(miss),
                                                                       len(miss) / 21 / 60))
    done = 0
    for i in range(0, len(miss), 640):
        emb.embed(miss[i:i + 640])
        done += len(miss[i:i + 640])
        log("  embedded %d/%d (%.0f/s)" % (done, len(miss), done / max(time.time() - t0, 1e-6)))
    (OUT / "a1_embed.json").write_text(json.dumps({
        "distinct_texts": len(todo), "cached_before": len(have), "embedded": len(miss),
        "seconds": round(time.time() - t0, 1), "texts_per_s": round(len(miss) / max(time.time() - t0, 1e-6), 1),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    return 0


def cmd_search() -> int:
    sample = json.loads((OUT / "sample.json").read_text())
    qids = {q["qa_id"] for q in sample["questions"] + sample["pilot"]}
    emb = CacheOnlyEmbedder()
    ITEMS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    meta = {}
    out = open(ITEMS / "A1.jsonl", "w")
    for ds, us in sample_users().items():
        t0 = time.time()
        manifest = json.loads((config.DATA_DIR / "prepared" / ds / "manifest.json").read_text())
        data = build(ds, adds_of(ds, us), [], manifest)
        allq = [json.loads(l) for l in open(config.DATA_DIR / "prepared" / ds / "questions.jsonl")]
        qs = [q for q in allq if q["qa_id"] in qids]
        data.questions = qs
        vecs = emb.embed([m.content for m in data.msgs])
        doc_vecs: dict = {}
        for m, v in zip(data.msgs, vecs):
            doc_vecs.setdefault(m.content, v)
        uq = list(dict.fromkeys(q["query"] for q in qs))
        qvecs = dict(zip(uq, emb.embed_queries(uq)))
        a1 = A1Arm(data, emb, doc_vecs, qvecs, tmp_dir=TMP, missing="embed")
        log("%s: A1 store %d rows (%d messages), %d fallbacks, %.1f s" % (ds, a1.chunks, len(data.msgs),
                                                                         a1.emb.fallbacks, time.time() - t0))
        n_items, n_tok = [], []
        try:
            for q in qs:
                items = a1.search(q["user_id"], q["query"], None, 100)
                out.write(json.dumps({"qa_id": q["qa_id"], "items": [
                    {"content": it.content, "message_ids": sorted(it.message_ids), "score": it.score}
                    for it in items]}, ensure_ascii=True) + "\n")
                n_items.append(len(items))
        finally:
            a1.close()
        meta[ds] = {"users": len(us), "messages": len(data.msgs), "rows": a1.chunks, "questions": len(qs),
                    "parent_vector_fallbacks": a1.emb.fallbacks, "chunk_vectors_from_cache": a1.emb.embedded_docs,
                    "mean_items": round(sum(n_items) / max(1, len(n_items)), 1), "seconds": round(time.time() - t0, 1)}
        log(ds, meta[ds])
    out.close()
    (OUT / "a1_meta.json").write_text(json.dumps({"commit": "31ab7bf", "missing_policy": "embed (exact recipe: every chunk embedded by dr2_a1.py embed; the search step uses the cache only)",
                                                  "datasets": meta}, indent=1))
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("embed", "search"):
        print(__doc__)
        return 2
    return cmd_embed() if sys.argv[1] == "embed" else cmd_search()


if __name__ == "__main__":
    sys.exit(main())
