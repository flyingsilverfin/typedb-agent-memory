"""Arm A1: InvMem (AML Cycle 1 #1, Overall 45.06) run in-process from its own code, with our embedder.

Source: github.com/wenxiaof345-ctrl/vanilla-rag-memory @ 31ab7bf, checked out at
/home/user/research/aml-typedb-memory/a2-repo/adapters/vanilla-rag-memory (override with TAM_INVMEM_SRC=<.../src>).
We import `vanilla_rag.memory_store` and call `SQLiteMemoryStore.add` and `.search` exactly as their FastAPI
handlers do (api.py:171-188); none of their logic is copied. memory_store imports only numpy and their own modules
(sentence-transformers and torch are imported lazily by the embedder/reranker classes we do not use), so nothing
is stubbed. Their constructor arguments are the defaults of api.py:get_store (api.py:67-85, = .env.example):
chunk 320 tokens / 40 overlap, retrieval_mode hybrid, RRF k 60, lexical weight 0.5, no context embedding, no option
views, no reranker, temporal_enrichment off, result_window 1, result_window_seed_k 20. Their store is a temp SQLite
file under runs/arms/tmp.

The one swap: the embedder. `TamInvMemEmbedder` implements their Embedder protocol (embeddings.py:6-9) with our
cached Qwen3-Embedding-0.6B: documents without instruction (`Embedder.embed`), queries with our query instruction
(`Embedder.embed_queries`). InvMem embeds 320-token chunks of long messages; those chunk texts are not in our cache
(BEAM 100K: 10,054 of 12,906 chunks), and the run must not start a large embedding job, so `missing` decides:
  "parent"  (default) a chunk missing from the cache gets its source message's cached vector, and the count is
            reported. Chunking, BM25 over chunks, fusion, expansion and rendering stay InvMem's own; only the dense
            score of chunks of long messages changes (it becomes the whole message's similarity).
  "embed"   embed the missing chunks through the shared cache (the exact recipe; use when the Mac is free).
  "fail"    raise.

Mapping back: their rows are inserted in (message, chunk) order per Add (memory_store.py:375-390, 425-446); after
each add we read the request's row ids in rowid order and zip them with the chunk list computed by their own
`split_memory_text`, so every returned row maps to exactly one of our message ids (all chunks of a message map to
its base id, as split parts `#pN` do).
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from tam.arms.data import Msg, Prepared
from tam.tier0v2 import Item

INVMEM_SRC = Path(os.environ.get(
    "TAM_INVMEM_SRC", "/home/user/research/aml-typedb-memory/a2-repo/adapters/vanilla-rag-memory/src"))
INVMEM_COMMIT = "31ab7bf"

# api.py:67-85 defaults (MEMORY_* environment variables unset), i.e. the configuration of the scored run.
INVMEM_DEFAULTS = dict(chunk_tokens=320, overlap_tokens=40, retrieval_mode="hybrid", rrf_k=60, lexical_weight=0.5,
                       context_messages=0, option_view_weight=0.0, reranker=None, rerank_candidates=200,
                       temporal_enrichment=False, result_window=1, result_window_seed_k=20)


def import_invmem():
    """Their memory_store module, imported from their source tree."""
    src = str(INVMEM_SRC)
    if not (INVMEM_SRC / "vanilla_rag" / "memory_store.py").exists():
        raise FileNotFoundError("InvMem source not found at %s (set TAM_INVMEM_SRC)" % src)
    if src not in sys.path:
        sys.path.insert(0, src)
    from vanilla_rag import memory_store  # noqa: E402
    return memory_store


class TamInvMemEmbedder:
    """InvMem's Embedder protocol over our embedder: precomputed message and query vectors, plus a fallback."""

    def __init__(self, embedder, doc_vecs: dict, query_vecs: dict, missing: str = "parent"):
        if missing not in ("parent", "embed", "fail"):
            raise ValueError("missing must be parent, embed or fail")
        self.embedder = embedder
        self.doc_vecs = doc_vecs        # exact text -> vector (our cached message embeddings)
        self.query_vecs = query_vecs    # raw query text -> vector (embedded with our query instruction)
        self.missing = missing
        self.parent: dict = {}          # chunk text -> source message content, set per Add
        self.fallbacks = 0
        self.embedded_docs = 0
        self.embedded_queries = 0
        self.identity = "tam:%s|query=tam-instruction|missing=%s" % (getattr(embedder, "model", "?"), missing)

    def encode_documents(self, texts: list) -> np.ndarray:
        out, todo = [], []
        for i, t in enumerate(texts):
            v = self.doc_vecs.get(t)
            if v is None:
                if self.missing == "parent":
                    p = self.parent.get(t)
                    if p not in self.doc_vecs:  # e.g. a context-embedding override: never embed silently
                        raise KeyError("no source message vector for chunk text %r..." % t[:80])
                    v = self.doc_vecs[p]
                    self.fallbacks += 1
                elif self.missing == "fail":
                    raise KeyError("chunk text not in the embedding cache: %r..." % t[:80])
                else:
                    todo.append(i)
            out.append(v)
        if todo:
            vecs = self.embedder.embed([texts[i] for i in todo])
            self.embedded_docs += len(todo)
            for i, v in zip(todo, vecs):
                out[i] = v
                self.doc_vecs[texts[i]] = v
        return np.stack(out).astype(np.float32)

    def encode_queries(self, texts: list) -> np.ndarray:
        # With options, InvMem embeds query + "\nOptions:\n" + options (memory_store.py:470-479); that text is not
        # precomputed and goes through the guarded embedder (none of the four prepared datasets has options).
        out = []
        for t in texts:
            v = self.query_vecs.get(t)
            if v is None:
                v = self.embedder.embed_queries([t])[0]
                self.query_vecs[t] = v
                self.embedded_queries += 1
            out.append(v)
        return np.stack(out).astype(np.float32)


class A1Arm:
    """InvMem's SQLiteMemoryStore fed with the prepared Adds and queried through its own search."""
    name = "A1"
    budget_aware = False

    def __init__(self, data: Prepared, embedder, doc_vecs: dict, query_vecs: dict, *, tmp_dir: Path,
                 missing: str = "parent", keep: bool = False, **overrides):
        self.ms = import_invmem()
        self.data = data
        self.keep = keep
        self.config = dict(INVMEM_DEFAULTS, **overrides)
        self.label = "A1" if not overrides else "A1:" + ",".join("%s=%s" % kv for kv in sorted(overrides.items()))
        self.emb = TamInvMemEmbedder(embedder, doc_vecs, query_vecs, missing)
        self.dir = Path(tmp_dir) / ("invmem_%s_%d_%d" % (data.dataset, os.getpid(), id(self)))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.store = self.ms.SQLiteMemoryStore(self.dir / "memory.db", self.emb, **self.config)
        self.row_msg: dict[str, Msg] = {}
        self.chunks = 0
        self._load()

    def _load(self) -> None:
        split = self.ms.split_memory_text
        ck, ov = self.store.chunk_tokens, self.store.overlap_tokens
        con = sqlite3.connect(self.dir / "memory.db")
        try:
            for add in self.data.adds:
                plan: list[Msg] = []
                self.emb.parent = {}
                for m in add.msgs:
                    for c in split(m.content, ck, ov):
                        plan.append(m)
                        self.emb.parent.setdefault(c, m.content)
                messages = [self.ms.MemoryMessage(role=m.role, content=m.content, timestamp=m.timestamp)
                            for m in add.msgs]
                n = self.store.add(add.request_id, add.user_id, add.session_id, messages)
                ids = [r[0] for r in con.execute("SELECT id FROM memories WHERE request_id = ? ORDER BY rowid",
                                                 (add.request_id,))]
                if n != len(plan) or len(ids) != len(plan):
                    raise AssertionError("InvMem stored %d rows for %s, expected %d" % (len(ids), add.request_id,
                                                                                        len(plan)))
                for rid, m in zip(ids, plan):
                    self.row_msg[rid] = m
                self.chunks += len(plan)
        finally:
            con.close()
        self.emb.parent = {}

    def stats(self) -> dict:
        return {"rows": self.chunks, "messages": len(self.data.msgs), "parent_vector_fallbacks": self.emb.fallbacks,
                "embedded_chunks": self.emb.embedded_docs, "embedded_queries": self.emb.embedded_queries,
                "config": {k: v for k, v in self.config.items() if k != "reranker"}, "commit": INVMEM_COMMIT,
                "missing_policy": self.emb.missing}

    def search(self, user_id: str, query: str, options: Optional[Sequence[str]] = None,
               top_k: int = 100) -> list[Item]:
        hits = self.store.search(user_id, query, top_k, list(options) if options else None)
        out = []
        for h in hits:
            m = self.row_msg[h.id]
            if m.user_id != user_id:
                raise AssertionError("InvMem returned row %s of user %r for user %r" % (h.id, m.user_id, user_id))
            out.append(Item.single(h.content, m.mid, h.score, m.timestamp, h.id, (m.sidx, m.spos)))
        return out

    def close(self) -> None:
        if not self.keep:
            shutil.rmtree(self.dir, ignore_errors=True)
