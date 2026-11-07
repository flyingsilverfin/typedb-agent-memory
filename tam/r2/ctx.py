"""R2 context: the R1 context (one prepared dataset, cached vectors, the vectors-only backbone) plus, when asked, the
BM25 hits of every question from the service's own FTS5 sidecar class, built on the CPU.

Embeddings come only from the shared cache (R1Context refuses to embed). The BM25 index is a SQLite file under
var/r2/kw/ (rebuilt when the dataset's messages change); the hits of all questions are computed once in the parent
process and read from a dict by the workers, so no SQLite connection crosses a fork.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from tam import config
from tam.r1.ctx import R1Context, fold_of  # noqa: F401  (fold_of re-exported)
from tam.service.keywords import KeywordIndex

R2_VAR = Path(os.environ.get("TAM_R2_VAR", config.REPO_ROOT / "var" / "r2"))
R2_RUNS = config.RUNS_DIR / "r2"


class R2Context(R1Context):
    def __init__(self, dataset: str, bm25_depth: int = 0, log=print):
        super().__init__(dataset, max_uncached=0, log=log)
        self.bm25: dict = {}          # (user id, query) -> [(message id, bm25 score)], best first, bm25_depth long
        self.bm25_depth = bm25_depth
        if bm25_depth:
            self._build_bm25(bm25_depth, log)

    def _build_bm25(self, depth: int, log) -> None:
        t0 = time.time()
        d = R2_VAR / "kw"
        d.mkdir(parents=True, exist_ok=True)
        path = d / ("%s.sqlite" % self.dataset)
        h = hashlib.sha256()
        for m in self.data.msgs:
            h.update(m.user_id.encode()); h.update(b"\x00"); h.update(m.mid.encode()); h.update(b"\x00")
            h.update(m.content.encode()); h.update(b"\x01")
        digest = h.hexdigest()
        stamp = Path(str(path) + ".digest")
        fresh = path.exists() and stamp.exists() and stamp.read_text().strip() == digest
        kw = KeywordIndex(path)
        try:
            if fresh and kw.count() == len(self.data.msgs):
                log("  [%s] BM25 index reused (%d rows)" % (self.dataset, kw.count()))
            else:
                if stamp.exists():
                    stamp.unlink()
                kw.replace_all((uid, [(m.mid, m.content) for m in ms]) for uid, ms in self.data.by_user.items())
                stamp.write_text(digest)
                log("  [%s] BM25 index built: %d rows, %.0f s" % (self.dataset, kw.count(), time.time() - t0))
            cache = d / ("%s.hits%d.json" % (self.dataset, depth))
            qkey = hashlib.sha256(json.dumps([[q["user_id"], q["query"]] for q in self.questions]).encode()).hexdigest()
            if cache.exists():
                j = json.loads(cache.read_text())
                if j.get("digest") == digest and j.get("qkey") == qkey and j.get("depth") == depth:
                    self.bm25 = {(u, q): [(m, s) for m, s in hits] for u, q, hits in j["hits"]}
                    log("  [%s] BM25 hits reused for %d questions" % (self.dataset, len(self.bm25)))
                    return
            t1 = time.time()
            rows = []
            for q in self.questions:
                key = (q["user_id"], q["query"])
                if key in self.bm25:
                    continue
                hits = kw.search(q["user_id"], q["query"], depth)
                self.bm25[key] = hits
                rows.append([key[0], key[1], hits])
            cache.write_text(json.dumps({"digest": digest, "qkey": qkey, "depth": depth, "hits": rows}))
            log("  [%s] BM25 hits for %d questions: %.0f s" % (self.dataset, len(rows), time.time() - t1))
        finally:
            kw.close()
