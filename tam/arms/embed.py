"""The shared embedder, guarded so a harness run never starts a large uncached embedding job by accident.

The real `tam.models.Embedder` caches by (model, dims, text) in var/cache/embeddings.sqlite. The Mac's embedding
server is shared with other long jobs, so every embed call first counts the texts missing from the cache and
refuses when the run's total would pass `max_uncached`. Stub embedders (tests) have no cache and are never guarded.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from tam.models import EmbeddingCache


class EmbeddingBudgetExceeded(RuntimeError):
    pass


class GuardedEmbedder:
    def __init__(self, inner, max_uncached: int = 50):
        self.inner = inner
        self.max_uncached = max_uncached
        self.uncached_used = 0

    @property
    def model(self) -> str:
        return getattr(self.inner, "model", "unknown")

    @property
    def query_task(self):
        return getattr(self.inner, "query_task", None)

    def query_text(self, q: str) -> str:
        """The text the embedder sees for a query (the instruction format of tam.models.Embedder)."""
        task = self.query_task
        return f"Instruct: {task}\nQuery:{q}" if task is not None else q

    def missing(self, texts: Sequence[str]) -> int:
        cache = getattr(self.inner, "_cache", None)
        if cache is None:
            return 0
        model, dims = self.inner.model, self.inner.dims
        keys = list({EmbeddingCache.key(model, dims, t) for t in texts})
        return len(keys) - len(cache.get_many(keys))

    def _charge(self, texts: Sequence[str]) -> None:
        n = self.missing(texts)
        if n and self.uncached_used + n > self.max_uncached:
            raise EmbeddingBudgetExceeded(
                "%d of %d texts are not in the embedding cache (run total would be %d > --max-uncached %d); "
                "embed them first or raise the limit" % (n, len(texts), self.uncached_used + n, self.max_uncached))
        self.uncached_used += n

    def embed(self, texts: Sequence[str], progress: bool = False) -> np.ndarray:
        texts = list(texts)
        self._charge(texts)
        return np.asarray(self.inner.embed(texts, progress=progress) if progress else self.inner.embed(texts),
                          dtype=np.float32)

    def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        queries = list(queries)
        self._charge([self.query_text(q) for q in queries])
        return np.asarray(self.inner.embed_queries(queries), dtype=np.float32)
