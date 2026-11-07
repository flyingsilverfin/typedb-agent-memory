#!/usr/bin/env python
"""S0: run the memory service (scripts/run_service.py) with a cache-only embedder.

Every text must already be in the embedding cache (var/cache/embeddings.sqlite, TAM_CACHE_DIR). A miss is logged to
TAM_VAR_DIR/s0_cache_misses.log (the text's sha256 prefix and length, never the text) and raised, so the Add or
Search fails loudly; nothing is ever sent to a model server.

    TAM_VAR_DIR=... TAM_TYPEDB_HTTP=... .venv/bin/python scripts/s0_service.py --port 8304 --admin --db s0 ...

Takes run_service.py's arguments. The service (and TAM_USERTURN, TAM_ANSWER_BUDGET, ...) is configured by the
environment as usual.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_service  # noqa: E402
from tam import config  # noqa: E402
from tam.models import Embedder, ModelError  # noqa: E402

MISS_LOG = Path(config.VAR_DIR) / "s0_cache_misses.log"


class CacheOnlyEmbedder(Embedder):
    """tam.models.Embedder whose server call is replaced by a logged refusal."""

    def __post_init__(self):
        super().__post_init__()
        self.misses = 0

    def _call(self, texts: list[str]):
        self.misses += len(texts)
        MISS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(MISS_LOG, "a") as f:
            for t in texts:
                f.write("%s miss sha256=%s chars=%d\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                         hashlib.sha256(t.encode()).hexdigest()[:16], len(t)))
        raise ModelError("%d text(s) are not in the embedding cache (S0 runs cache-only)" % len(texts))


def main() -> int:
    run_service.make_embedder = lambda kind: CacheOnlyEmbedder(base_url="http://127.0.0.1:9/v1")
    return run_service.main()


if __name__ == "__main__":
    sys.exit(main())
