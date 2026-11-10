"""VF1: verification note for 'I don't know' (docs/VF1.md)."""
from __future__ import annotations

import json
import re

from tam.tier1.reader import count_tokens

CLS_SYSTEM = ("You check whether a memory store covers what a question asks about. You are given memory items and a question. "
              "Reply with exactly one of: covered, not covered. 'covered' means the items contain information about the specific "
              "thing the question asks about (the person, event, object or fact), even if incomplete. 'not covered' means no item "
              "mentions it. Do NOT answer the question.")
THING_SYSTEM = ("From a question, write the short noun phrase naming the thing it asks about, as it would follow 'No stored "
                "memory mentions ...' (for example: the user's trip to Lisbon). Do NOT answer the question. Reply with the phrase only.")
PREFIX_TOKENS = 8192


def prefix_items(items: list, limit: int = PREFIX_TOKENS) -> list:
    out, used = [], 0
    for it in items:
        n = count_tokens(it.content) + 4
        if used + n > limit and out:
            break
        out.append(it); used += n
    return out


def cls_messages(question: str, items: list) -> list:
    body = "\n".join(it.content for it in prefix_items(items))
    return [{"role": "system", "content": CLS_SYSTEM},
            {"role": "user", "content": "Memory items:\n%s\n\nQuestion: %s\n\nAnswer (covered / not covered):" % (body, question)}]


def parse_cls(text: str):
    t = text.strip().lower()
    if t.startswith("not covered") or t.startswith("not_covered"):
        return "not covered"
    if t.startswith("covered"):
        return "covered"
    return None


def thing_messages(question: str) -> list:
    return [{"role": "system", "content": THING_SYSTEM}, {"role": "user", "content": "Question: %s\n\nPhrase:" % question}]


def note(thing: str) -> str:
    thing = re.sub(r"\s+", " ", thing.strip().strip('"').rstrip(".")) or "this"
    return "No stored memory mentions %s." % thing
