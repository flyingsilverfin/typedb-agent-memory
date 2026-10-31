"""Per-question retrieved items: the one input Tier 1 takes from a retrieval arm.

An item is `{content, message_ids, score}`, and a question's items are already in rank order (AML "preserves
participant response order"; Tier 1 never re-sorts). Accepted files (`load_items`):

* arm output, JSONL, one line per question:
      {"qa_id": "...", "items": [{"content": "...", "message_ids": ["..."], "score": 0.83}, ...]}
  (`"arm"`, `"dataset"` and any other keys are ignored);
* recorded service responses, JSONL, one line per question, AML's Search JSON either inline or wrapped:
      {"qa_id": "...", "data": [{"id": "...", "content": "...", "score": 0.8, "created_at": "..."}]}
      {"qa_id": "...", "response": {"data": [...]}}
  An item's `message_ids` is then `[id]`;
* the same records as one JSON document: a list of records, `{"questions": [...]}` / `{"rows": [...]}`, or a
  mapping `{qa_id: items-or-Search-JSON}`.

`tier0_numpy_items` builds the same shape from the Tier 0 single-message ranking (tam/tier0.py NumpyRanker over
the cached embeddings), which is what the smoke run uses.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

TOP_K = 100  # AML formal runs: top_k = 100; more items fail AML's contract check


@dataclass
class Item:
    content: str
    message_ids: list[str]
    score: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _content(value) -> str:
    # The contract says content is a non-empty string; anything else is serialised the way the AML-replica
    # harness does it (local-harness/aml_local_run.py:246).
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def normalise_items(raw) -> list[Item]:
    """Arm item list, Search JSON `{"data": [...]}`, or `{"items": [...]}` -> list[Item], order kept."""
    if isinstance(raw, dict):
        if "response" in raw and isinstance(raw["response"], dict):
            raw = raw["response"]
        if "data" in raw:
            raw = raw["data"]
        elif "items" in raw:
            raw = raw["items"]
        else:
            raise ValueError(f"cannot find items in keys {sorted(raw)[:8]}")
    if not isinstance(raw, list):
        raise ValueError(f"items must be a list, got {type(raw).__name__}")
    out = []
    for it in raw:
        if isinstance(it, str):
            out.append(Item(it, []))
            continue
        if not isinstance(it, dict) or "content" not in it:
            raise ValueError(f"item without content: {str(it)[:120]}")
        mids = it.get("message_ids")
        if mids is None:
            mids = [it["id"]] if it.get("id") is not None else []
        elif isinstance(mids, str):
            mids = [mids]
        score = it.get("score")
        out.append(Item(_content(it["content"]), [str(m) for m in mids],
                        float(score) if isinstance(score, (int, float)) else None))
    return out


def _record_items(rec: dict) -> tuple[str, list[Item]]:
    qa_id = rec.get("qa_id") or rec.get("id")
    if not qa_id:
        raise ValueError(f"record without qa_id: {str(rec)[:120]}")
    body = {k: rec[k] for k in ("items", "data", "response") if k in rec}
    if not body:
        raise ValueError(f"record {qa_id} has no items/data/response")
    return str(qa_id), normalise_items(body)


def load_items(path: str | Path) -> dict[str, list[Item]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    out: dict[str, list[Item]] = {}
    records: list[dict] | None = None
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        doc = json.loads(text)
        if isinstance(doc, list):
            records = doc
        elif isinstance(doc, dict) and isinstance(doc.get("questions") or doc.get("rows"), list):
            records = doc.get("questions") or doc.get("rows")
        elif isinstance(doc, dict) and "qa_id" in doc:
            records = [doc]
        elif isinstance(doc, dict):
            for qa_id, raw in doc.items():
                out[str(qa_id)] = normalise_items(raw)
            return out
        else:
            raise ValueError(f"{path}: unsupported items document")
    for rec in records:
        qa_id, items = _record_items(rec)
        if qa_id in out:
            raise ValueError(f"{path}: duplicate qa_id {qa_id}")
        out[qa_id] = items
    return out


def write_items(path: str | Path, items_by_qa: dict[str, list[Item]], arm: str, dataset: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"qa_id": qa_id, "arm": arm, "dataset": dataset,
                                        "items": [i.as_dict() for i in items]}, ensure_ascii=False) + "\n"
                            for qa_id, items in items_by_qa.items()), encoding="utf-8")


def tier0_numpy_items(dataset: str, questions: list[dict], top_k: int = TOP_K, embedder=None,
                      allow_embed: bool = False) -> dict[str, list[Item]]:
    """Single-message ranking from Tier 0 (exact cosine, tam/tier0.py) for the given questions.

    Item content is `tier0.render(m)`: "[YYYY-MM-DD HH:MM] <labelled message>", what a backbone Search item looks
    like. Only the users the questions belong to are loaded. Embeddings come from the on-disk cache; with
    allow_embed False a cache miss raises instead of sending work to the (busy) model server.
    """
    # imported here: tier0 loads numpy and tiktoken
    from tam import tier0
    from tam.models import Embedder, EmbeddingCache

    msgs, _, _ = tier0.load_prepared(dataset)
    users = {q["user_id"] for q in questions}
    msgs = [m for m in msgs if m.user_id in users]
    emb = embedder or Embedder()
    if not allow_embed and getattr(emb, "_cache", None) is not None:
        texts = [m.content for m in msgs] + [f"Instruct: {emb.query_task}\nQuery:{q['query']}" for q in questions]
        keys = list({EmbeddingCache.key(emb.model, emb.dims, t) for t in texts})
        missing = len(keys) - len(emb._cache.get_many(keys))
        if missing:
            raise RuntimeError(f"{missing} of {len(keys)} texts are not in the embedding cache; "
                               "pass allow_embed=True (--allow-embed) to embed them on the model server")
    vecs = emb.embed([m.content for m in msgs])
    qvecs = emb.embed_queries([q["query"] for q in questions])
    ranker = tier0.NumpyRanker(msgs, vecs)
    out: dict[str, list[Item]] = {}
    for q, qv in zip(questions, qvecs):
        ranked = ranker.rank(q["user_id"], qv, top_k)
        out[q["qa_id"]] = [Item(tier0.render(m), [m.mid], round(s, 6)) for m, s in ranked]
    return out
