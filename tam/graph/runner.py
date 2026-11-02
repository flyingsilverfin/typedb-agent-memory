"""Shared setup for N3: one dataset restricted to the users with an extraction store, the A2 backbone index, the
baseline arm (A2 fitw0), per-user memory graphs, and cached vectors (guarded: a run never starts a large embedding
job)."""
from __future__ import annotations

import json
from typing import Optional

import numpy as np

from tam import config
from tam.arms.backbone import A2Arm, BackboneIndex, parse_variant
from tam.arms.data import build
from tam.arms.embed import GuardedEmbedder
from tam.graph.store import build_graph, load_dump, users_with_store
from tam.tier0v2 import FRAMING_TOKENS, TokenCounter

TMP = config.RUNS_DIR / "graph" / "tmp"


def load_users(ds: str, users: set):
    root = config.DATA_DIR / "prepared" / ds

    def adds():
        with open(root / "adds.jsonl") as f:
            for line in f:
                a = json.loads(line)
                if a["user_id"] in users:
                    yield a
    data = build(ds, adds(), [], None)
    qs = [json.loads(l) for l in open(root / "questions.jsonl", encoding="utf-8")]
    data.questions = [q for q in qs if q["user_id"] in users]
    data.manifest = json.loads((root / "manifest.json").read_text())
    return data


class Context:
    def __init__(self, dataset: str, source: str = "p2", variant: str = "pseudo", max_uncached: int = 200,
                 embedder=None, users: Optional[list] = None, all_questions: bool = False):
        self.dataset, self.source, self.variant = dataset, source, variant
        if source == "none":   # no extraction: only the non-graph controls (userturn, window) can run
            su = sorted({json.loads(l)["user_id"] for l in open(config.DATA_DIR / "prepared" / dataset /
                                                                  "questions.jsonl", encoding="utf-8")})
        else:
            su = [u for u in users_with_store(source) if u.startswith(dataset + ":")]
        if users is not None:
            su = [u for u in su if u in set(users)]
        self.users = su
        self.data = load_users(dataset, set(su))
        if embedder is None:
            from tam.models import Embedder
            embedder = Embedder()
        self.emb = GuardedEmbedder(embedder, max_uncached)
        vecs = self.emb.embed([m.content for m in self.data.msgs])
        qs = self.data.questions if all_questions else [q for q in self.data.questions if q["evidence"]]
        self.questions = qs
        uq = list(dict.fromkeys(q["query"] for q in self.data.questions if (all_questions or q["evidence"])))
        self._qv = dict(zip(uq, self.emb.embed_queries(uq))) if uq else {}
        TMP.mkdir(parents=True, exist_ok=True)
        self.ix = BackboneIndex(self.data, vecs, self.qvec, tmp_dir=TMP, recall_n=200, bm25_n=200)
        self.tok = TokenCounter()
        self.a2 = A2Arm(self.ix, **parse_variant("fitw0"), tok=self.tok, framing=FRAMING_TOKENS)
        self._graphs: dict = {}
        self.dumps: dict = {}

    def qvec(self, text: str) -> np.ndarray:
        v = self._qv.get(text)
        if v is None:
            v = self._qv[text] = self.emb.embed_queries([text])[0]
        return v

    def graph(self, user_id: str):
        if self.source == "none":
            raise RuntimeError("no extraction store (source none): only non-graph strategies can run")
        g = self._graphs.get(user_id)
        if g is None:
            dump = load_dump(self.source, user_id)
            self.dumps[user_id] = dump
            g = self._graphs[user_id] = build_graph(dump, self.emb.embed, self.source, self.data.owner,
                                                    self.variant)
        return g

    def close(self):
        self.ix.close()
