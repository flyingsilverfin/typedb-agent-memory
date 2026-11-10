"""UB1 extraction ceiling: the extraction prompt, the question subset, input building and timeline rendering."""
from __future__ import annotations

import json
import re
from datetime import date, datetime

from tam.dg1 import grammar
from tam.ub1 import common as C

MAX_QUESTIONS = 30
N_ITEMS = 20
MAX_ITEM_CHARS = 6000

PROMPT = """You extract dated events from a person's chat memories, to help answer a question about them.

Question: {question}

Below are {n} memory items. Each item starts with a timestamp in square brackets; that timestamp is the "today" of everything said in the item, so relative expressions ("yesterday", "last week", "two months ago", "next Friday") are relative to it.

{items}

List the events in the items that bear on the question (at most 12). For each event give:
- "event": a short phrase naming what happened, with the people or things involved
- "date_expression": the words that date it in the item (copy them), or "item timestamp" if the item gives no other date
- "resolved": the calendar date as "YYYY-MM-DD", or "YYYY-MM-DD/YYYY-MM-DD" (first and last day) when the expression names a period, or null if it cannot be dated
- "item": the item number it comes from

Do not answer the question. Reply with JSON only: {{"events": [...]}}"""


def pick_subset(qs: list[dict]) -> list[str]:
    """Frozen rule: non-abstention duration questions and BEAM event_ordering questions, then BEAM summarization questions in
    sha256(qa_id) order, up to 30 in all."""
    core = [q for q in qs if not q["_abst"] and (q["_duration"] or q["category"] == "event_ordering")]
    fill = sorted((q for q in qs if not q["_abst"] and q["category"] == "summarization" and q not in core),
                  key=lambda q: C.sha(q["qa_id"]))
    out = (core + fill)[:MAX_QUESTIONS]
    return [q["qa_id"] for q in out]


def s0_items(qid: str, n: int = N_ITEMS) -> list[dict]:
    for line in open(C.ROOT / "var/dr1/items/S0.jsonl"):
        if line.startswith('{"qa_id": "%s"' % qid):
            return json.loads(line)["items"][:n]
    raise KeyError(qid)


def render_prompt(question: str, items: list[dict]) -> str:
    body = "\n\n".join("Item %d:\n%s" % (i + 1, it["content"][:MAX_ITEM_CHARS]) for i, it in enumerate(items))
    return PROMPT.format(question=question, n=len(items), items=body)


def item_anchor(content: str) -> date | None:
    m = re.match(r"\[(\d{4}-\d{2}-\d{2})", content)
    return date.fromisoformat(m.group(1)) if m else None


def parse_events(raw: str) -> list[dict]:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return []
    try:
        ev = json.loads(m.group(0)).get("events", [])
    except Exception:  # noqa: BLE001
        return []
    return [e for e in ev if isinstance(e, dict) and e.get("event")]


def event_dates(e: dict, items: list[dict]) -> tuple[date, date] | None:
    """First and last day from the extractor's 'resolved'; else the grammar on its date expression against the item's anchor."""
    r = e.get("resolved")
    if isinstance(r, str):
        try:
            a, _, b = r.partition("/")
            d0 = date.fromisoformat(a.strip())
            return d0, date.fromisoformat(b.strip()) if b else d0
        except ValueError:
            pass
    try:
        anchor = item_anchor(items[int(e["item"]) - 1]["content"])
    except (KeyError, ValueError, IndexError, TypeError):
        anchor = None
    expr = str(e.get("date_expression") or "")
    if anchor:
        if expr.lower().startswith("item timestamp"):
            return anchor, anchor
        ms = grammar.parse(expr, anchor)
        if ms:
            return ms[0].first_day, ms[0].last_day
    return None


def build_timeline(events: list[dict], items: list[dict]) -> tuple[list[dict], int]:
    """R3-style items from extracted events; returns (items, number of events dropped for having no date)."""
    rows, dropped = [], 0
    for k, e in enumerate(events[:12]):
        dd = event_dates(e, items)
        if dd is None:
            dropped += 1
            continue
        rows.append((dd[0], k, dd[1], e))
    rows.sort(key=lambda x: (x[0], x[1]))
    if not rows:
        return [], dropped
    d0 = rows[0][0]
    out = []
    for d, _, d1, e in rows:
        until = "" if d1 == d else " [until %s]" % d1.isoformat()
        line = C.r3_line((d - d0).days + 1, d, "", "%s (%s)%s" % (str(e["event"]).strip(), str(e.get("date_expression", "")).strip(), until))
        out.append({"content": line, "message_ids": [], "score": None})
    return out, dropped
