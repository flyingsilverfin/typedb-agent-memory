"""EV1: date-anchored event extraction (docs/EV1.md). Rules find every date mention of a user's messages; a model only writes the event phrase."""
from __future__ import annotations

import json
import re
from datetime import date

from tam.dg1 import grammar
from tam.dg1.events import sentences
from tam.night4 import common as C
from tam.tier1.items import Item
from tam.ub1 import common as UC

MARK = re.compile(r"\s*->->.*$")
SYSTEM = ("You label dated mentions in a person's messages. For each numbered mention you get the date phrase, the date it resolves to, "
          "the sentence containing it and the neighbouring sentences. Write a short event phrase (at most 14 words, third person, no date in it) "
          "for what happened, was done, or was planned at that date. If the date phrase does not mark an event or state of the person "
          "(for example a generic time reference), write \"none\". Reply with JSON only: {\"events\": [{\"id\": <number>, \"event\": \"...\"}]}.")


def mentions_for(ds: str, users: set) -> list:
    msgs = UC.load_messages(ds, users)
    out = []
    for bid, m in sorted(msgs.items(), key=lambda kv: (kv[1]["user"], kv[1]["ts"], kv[1]["seq"])):
        spk, body = UC.split_speaker(m["text"])
        if spk.strip(": ").lower() == "assistant":
            continue
        body = MARK.sub("", body)
        anchor = UC.dt(m["ts"]).date()
        sents = [s.strip() for s in sentences(body)]
        pos, spans = 0, []
        for s in sents:
            k = body.find(s, pos); spans.append((k, k + len(s))); pos = k + len(s)
        for mt in grammar.parse(body, anchor):
            si = next((i for i, (a, b) in enumerate(spans) if a <= mt.start_char < b + 1), None)
            if si is None:
                continue
            out.append({"dataset": ds, "user": m["user"], "mid": bid, "ts": m["ts"], "phrase": mt.phrase, "expr": mt.expr,
                        "first": mt.first_day.isoformat(), "last": mt.last_day.isoformat(), "speaker": spk.strip(": "),
                        "prev": sents[si - 1][:300] if si > 0 else "", "sent": sents[si][:500], "next": sents[si + 1][:300] if si + 1 < len(sents) else ""})
    for i, r in enumerate(out):
        r["id"] = "%s#%05d" % (ds, i)
    return out


def prompt_block(batch: list) -> str:
    parts = []
    for k, r in enumerate(batch, 1):
        parts.append("%d. phrase: \"%s\" = %s | sentence: %s%s%s" % (
            k, r["phrase"], r["first"] if r["first"] == r["last"] else r["first"] + ".." + r["last"], r["sent"],
            (" | before: " + r["prev"]) if r["prev"] else "", (" | after: " + r["next"]) if r["next"] else ""))
    return "\n".join(parts)


def parse_events(text: str) -> dict:
    try:
        d = json.loads(text)
        ev = d["events"] if isinstance(d, dict) else d
    except Exception:  # noqa: BLE001
        ev = [{"id": int(a), "event": b} for a, b in re.findall(r"\"id\"\s*:\s*(\d+)\s*,\s*\"event\"\s*:\s*\"([^\"]*)\"", text)]
    out = {}
    for e in ev:
        try:
            out[int(e["id"])] = str(e["event"]).strip()
        except Exception:  # noqa: BLE001
            pass
    return out


def render_block(events: list, qdate_none=True) -> Item:
    """events: list of dict(event, first, last, mdate). Sorted by first day, day numbers from the first line (UB1 R3)."""
    ev = sorted(events, key=lambda e: (e["first"], e["last"]))
    d0 = date.fromisoformat(ev[0]["first"])
    lines = ["Dated events (from the user's messages, sorted by date):"]
    for e in ev:
        a, b = date.fromisoformat(e["first"]), date.fromisoformat(e["last"])
        if a == b:
            when = "day %d · %s" % ((a - d0).days + 1, a.strftime("%A %d %b %Y"))
        else:
            when = "day %d..%d · %s .. %s" % ((a - d0).days + 1, (b - d0).days + 1, a.strftime("%a %d %b %Y"), b.strftime("%a %d %b %Y"))
        lines.append("%s: %s (said on %s)" % (when, e["event"], e["mdate"]))
    return Item("\n".join(lines), sorted({e["mid"] for e in ev}), None)
