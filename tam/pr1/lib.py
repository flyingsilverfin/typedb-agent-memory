"""PR1: pruning arms (docs/PR1.md). Item lists come from DR1's S0 capture (var/dr1/items/S0.jsonl)."""
from __future__ import annotations

import json
import re
from datetime import date, datetime

from tam.night3.common import ROOT
from tam.tier1.items import Item
from tam.ub1 import common as UC

TOP_N = 30          # items the selector sees
CLIP = 500          # characters of each item shown to the selector
FALLBACK = 5
PREFIX = re.compile(r"^\[(\d{4}-\d\d-\d\d) (\d\d:\d\d)\] ")

SEL_SYSTEM = ("You filter search results. You are given a question and numbered memory items. List the numbers of the items "
              "that contain information relevant to answering the question (facts, dates, or events it asks about). "
              "Do NOT answer the question. Reply with JSON only: {\"ids\": [numbers]}.")


def s0_items() -> dict:
    out = {}
    for line in open(ROOT / "var/dr1/items/S0.jsonl"):
        r = json.loads(line)
        out[r["qa_id"]] = [Item(**i) for i in r["items"]]
    return out


def sel_messages(query: str, items: list) -> list:
    lines = []
    for i, it in enumerate(items[:TOP_N], 1):
        c = it.content.replace("\n", " ")
        lines.append("[%d] %s%s" % (i, c[:CLIP], "..." if len(c) > CLIP else ""))
    user = "Question: %s\n\nMemory items:\n%s\n\nJSON:" % (query, "\n".join(lines))
    return [{"role": "system", "content": SEL_SYSTEM}, {"role": "user", "content": user}]


def parse_ids(text: str, n: int) -> list:
    try:
        d = json.loads(text)
        ids = d.get("ids", []) if isinstance(d, dict) else d
    except Exception:  # noqa: BLE001
        ids = [int(x) for x in re.findall(r"\d+", text)]
    out = []
    for x in ids:
        try:
            k = int(x)
        except Exception:  # noqa: BLE001
            continue
        if 1 <= k <= n and k not in out:
            out.append(k)
    return sorted(out)


def selected(items: list, ids: list) -> list:
    """Selected items in rank order; top FALLBACK if none."""
    if not ids:
        return list(items[:FALLBACK])
    return [items[i - 1] for i in ids]


def timeline(sel: list) -> list:
    """Selected items sorted by their time prefix (ties keep rank), day numbers from the first, relative phrases resolved."""
    rows = []
    for rank, it in enumerate(sel):
        m = PREFIX.match(it.content)
        d = date.fromisoformat(m.group(1)) if m else date(1970, 1, 1)
        t = m.group(2) if m else "00:00"
        body = it.content[m.end():] if m else it.content
        rows.append((d, t, rank, body, it))
    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    d0 = rows[0][0]
    out = []
    for d, t, _, body, it in rows:
        text = "day %d · %s %s\n%s" % ((d - d0).days + 1, d.strftime("%A %d %b %Y"), t, UC.resolve_inline(body, d))
        out.append(Item(text, it.message_ids, it.score))
    return out
