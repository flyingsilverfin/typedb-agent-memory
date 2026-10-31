"""Tier 0 scoring on a tiny synthetic prepared dataset, with a stub embedder (no model server needed)."""
import hashlib
import json

import numpy as np
import pytest

from tam import config, tier0


class StubEmbedder:
    """Bag-of-words hashing embedder: deterministic, and similar texts get similar vectors."""
    model = "stub"

    def _vec(self, text):
        v = np.zeros(64, dtype=np.float32)
        for w in text.lower().replace(":", " ").replace("?", " ").split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        return v / max(np.linalg.norm(v), 1e-9)

    def embed(self, texts, progress=False):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, 64), np.float32)

    def embed_queries(self, qs):
        return self.embed(qs)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    root = tmp_path / "prepared" / "toy"
    root.mkdir(parents=True)
    adds = [
        {"request_id": "toy:u1:chunk-0", "user_id": "toy:u1", "session_id": "toy:u1:s1",
         "messages": [{"role": "user", "content": "Ann: I moved to Berlin", "timestamp": 1709456460000},
                      {"role": "assistant", "content": "Assistant: nice city", "timestamp": 1709456470000},
                      {"role": "user", "content": "Ann: my dog is called Rex " + "very long " * 200}],
         "_message_ids": ["toy:u1:1", "toy:u1:2", "toy:u1:3#p1"]},
        {"request_id": "toy:u2:chunk-0", "user_id": "toy:u2", "session_id": "toy:u2:s1",
         "messages": [{"role": "user", "content": "Bob: I moved to Berlin too"}],
         "_message_ids": ["toy:u2:1"]},
    ]
    qs = [
        {"qa_id": "q1", "user_id": "toy:u1", "query": "where did Ann move?", "options": None, "answer": "Berlin",
         "category": "single-hop", "evidence": ["toy:u1:1"], "governance": None},
        {"qa_id": "q2", "user_id": "toy:u1", "query": "what is the dog called?", "options": None, "answer": "Rex",
         "category": "single-hop", "evidence": ["toy:u1:3"], "governance": "knowledge_update"},
        {"qa_id": "q3", "user_id": "toy:u2", "query": "unlabelled", "options": None, "answer": "x",
         "category": "other", "evidence": [], "governance": None},
    ]
    (root / "adds.jsonl").write_text("".join(json.dumps(a) + "\n" for a in adds))
    (root / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    (root / "manifest.json").write_text(json.dumps({"dataset": "toy", "revision": "test"}))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return root


def test_tier0_scores_and_isolates_users(prepared):
    res = tier0.run("toy", embedder=StubEmbedder(), write=False)
    assert res["questions_scored"] == 2 and res["questions_without_evidence"] == 1
    rows = {r["qa_id"]: r for r in res["rows"]}
    assert rows["q1"]["recall@10"] == 1.0          # only 3 candidates, all within top 10
    assert rows["q2"]["recall@10"] == 1.0          # "#p1" part matches the source id
    assert rows["q1"]["budget8192"] == 1.0
    assert res["summary"]["by_governance"]["knowledge_update"]["n"] == 1


def test_budget_excludes_items_past_the_prefix(prepared):
    msgs, _, _ = tier0.load_prepared("toy")
    long_msg = next(m for m in msgs if m.mid.endswith("#p1"))
    short = next(m for m in msgs if m.mid == "toy:u1:1")
    q = {"qa_id": "x", "category": None, "governance": None, "evidence": ["toy:u1:1"]}
    row = tier0.score_question(q, [(long_msg, 0.9), (short, 0.5)], {})
    assert row["recall@10"] == 1.0
    assert row["tokens_to_first_evidence"] > 400
    assert tier0.render(short).startswith("[2024-03-03 09:01] Ann:")


def test_budget_cuts_evidence_past_the_token_prefix(prepared, monkeypatch):
    """Evidence ranked after ~420 tokens of other text falls outside a 100-token budget but inside a 1,000 one."""
    monkeypatch.setattr(tier0, "BUDGETS", (100, 1_000))
    msgs, _, _ = tier0.load_prepared("toy")
    long_msg = next(m for m in msgs if m.mid.endswith("#p1"))
    short = next(m for m in msgs if m.mid == "toy:u1:1")
    q = {"qa_id": "x", "category": None, "governance": None, "evidence": ["toy:u1:1"]}
    row = tier0.score_question(q, [(long_msg, 0.9), (short, 0.5)], {})
    assert row["budget100"] == 0.0 and row["budget100_all"] == 0.0
    assert row["budget1000"] == 1.0 and row["budget1000_all"] == 1.0
    first = tier0.score_question(q, [(short, 0.9), (long_msg, 0.5)], {})
    assert first["budget100"] == 1.0          # same evidence ranked first fits the small budget


def test_rank_never_crosses_users(prepared):
    msgs, _, _ = tier0.load_prepared("toy")
    emb = StubEmbedder()
    r = tier0.NumpyRanker(msgs, emb.embed([m.content for m in msgs]))
    hits = r.rank("toy:u1", emb.embed_queries(["moved to Berlin"])[0], 100)
    assert all(m.user_id == "toy:u1" for m, _ in hits)
