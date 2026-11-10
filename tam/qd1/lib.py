"""QD1: question decomposition (docs/QD1.md). The model rewrites the question into at most 3 search queries and never answers."""
from __future__ import annotations

import json
import random
import re

SYSTEM = ("You rewrite a question into search queries for a memory store of chat messages. Write at most 3 short, "
          "self-contained search queries that together would retrieve the facts needed to answer the question (one per "
          "fact or item to look up; use fewer when one is enough). Do NOT answer the question and do not guess facts. "
          "Reply with JSON only: {\"queries\": [\"...\", \"...\"]}.")


def messages(question: str) -> list:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Question: %s\n\nJSON:" % question}]


def parse(text: str, original: str) -> list:
    try:
        d = json.loads(text)
        qs = d.get("queries", []) if isinstance(d, dict) else d
        qs = [str(x).strip() for x in qs if str(x).strip()]
    except Exception:  # noqa: BLE001
        qs = []
    out = []
    for q in qs:
        if q not in out:
            out.append(q)
    return out[:3] or [original]    # unparseable or empty: the original question is the single sub-query


def interleave(lists: list, limit: int = 100) -> list:
    """Round-robin by rank over the sub-query lists (items are dicts with 'id'), dedupe by id and by content."""
    seen_id, seen_c, out = set(), set(), []
    for rank in range(max((len(l) for l in lists), default=0)):
        for l in lists:
            if rank < len(l):
                it = l[rank]
                if it["id"] in seen_id or it["content"] in seen_c:
                    continue
                seen_id.add(it["id"]); seen_c.add(it["content"]); out.append(it)
    return out[:limit]
