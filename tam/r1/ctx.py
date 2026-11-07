"""R1 context: one prepared dataset (every user), cached vectors, the vectors-only (`fitw0`) backbone.

Embeddings come only from the shared cache. The guard refuses to embed anything (`max_uncached` 0 by default), so a
run can never start an embedding job on the Mac. The number of cache misses is logged.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np

from tam import config
from tam.arms.backbone import A2Arm, BackboneIndex, parse_variant
from tam.arms.data import load
from tam.arms.embed import GuardedEmbedder
from tam.tier0v2 import FRAMING_TOKENS, TokenCounter

R1_VAR = Path(os.environ.get("TAM_R1_VAR", config.REPO_ROOT / "var" / "r1"))
R1_RUNS = config.RUNS_DIR / "r1"


class NoKeywords:
    """R1 ranks by vectors only (fitw0), so the BM25 sidecar is never built or called."""

    def search(self, *a, **k):
        raise AssertionError("R1 never uses the keyword channel")

    def close(self) -> None:
        pass


def fold_of(uid: str) -> int:
    """Two folds by user: the parity of the trailing number of the user id (as scripts/graph_eval.py)."""
    return int(re.findall(r"(\d+)$", uid)[0]) % 2


class R1Context:
    def __init__(self, dataset: str, max_uncached: int = 0, log=print):
        self.dataset = dataset
        t0 = time.time()
        data = load(dataset)
        self.data = data
        self.questions = [q for q in data.questions if q["evidence"]]
        texts = [m.content for m in data.msgs]
        uq = list(dict.fromkeys(q["query"] for q in self.questions))
        digest = hashlib.sha256(("\x00".join(texts) + "\x01" + "\x00".join(uq)).encode()).hexdigest()
        cache = R1_VAR / "vec" / ("%s.npz" % dataset)
        self.uncached = 0
        vecs = qvecs = None
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            if str(z["digest"]) == digest:
                vecs, qvecs = z["vecs"], z["qvecs"]
        if vecs is None:
            from tam.models import Embedder
            emb = GuardedEmbedder(Embedder(), max_uncached)
            miss_d = emb.missing(texts)
            miss_q = emb.missing([emb.query_text(q) for q in uq])
            self.uncached = miss_d + miss_q
            log("  [%s] embedding-cache misses: %d message texts, %d query texts" % (dataset, miss_d, miss_q))
            vecs = emb.embed(texts)
            qvecs = emb.embed_queries(uq)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, vecs=vecs, qvecs=qvecs, digest=np.array(digest))
        self._qv = dict(zip(uq, qvecs))
        log("  [%s] %d messages, %d users, %d questions with evidence, vectors ready %.0f s" % (
            dataset, len(data.msgs), len(data.by_user), len(self.questions), time.time() - t0))
        tmp = R1_VAR / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        self.ix = BackboneIndex(data, vecs, self.qvec, tmp_dir=tmp, recall_n=200, bm25_n=200,
                                keyword_index=NoKeywords())
        self.vecs = vecs
        self.row = {id(m): i for i, m in enumerate(data.msgs)}
        self.tok = TokenCounter()
        self.a2 = A2Arm(self.ix, **parse_variant("fitw0"), tok=self.tok, framing=FRAMING_TOKENS)

    def qvec(self, text: str) -> np.ndarray:
        v = self._qv.get(text)
        if v is None:
            raise KeyError("query vector not in the cache-backed table (R1 never embeds): %r" % text[:60])
        return v

    def vec_of(self, m) -> np.ndarray:
        return self.vecs[self.row[id(m)]]

    def close(self) -> None:
        pass
