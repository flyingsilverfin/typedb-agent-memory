"""SM1 task builders and scorers for candidates 2 (PR1 pick), 3 (VF1 coverage), 4 (DG event matching).
Prompts of PR1 and VF1 are the original ones (tam.pr1.lib, tam.vf1.lib) so only the model changes."""
from __future__ import annotations

import json
import re
from datetime import date

from tam.dg1 import grammar
from tam.dg1.events import compute, gold_numbers, unit_of
from tam.pr1 import lib as P
from tam.vf1 import lib as V


def last_json(text: str):
    """The last top-level balanced {...} object in text that parses (thinking text before it is ignored), else None."""
    t = text or ""
    found, depth, start = None, 0, None
    instr = esc = False
    for i, ch in enumerate(t):
        if instr:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': instr = False
            continue
        if ch == '"' and depth > 0:
            instr = True
        elif ch == "{":
            if depth == 0: start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                try: found = json.loads(t[start:i + 1])
                except Exception: pass  # noqa: BLE001,E701
    return found


# ------------------------------------------------------------------------------------------------ PR1
def pr1_ids(text: str, n: int):
    d = last_json(text)
    if d is None or not isinstance(d.get("ids", None), list):
        return None  # unparsed: reported, counted as the fallback top 5 (as PR1)
    return P.parse_ids(json.dumps({"ids": d["ids"]}), n)


# ------------------------------------------------------------------------------------------------ VF1
def vf1_verdict(text: str):
    return V.parse_cls((text or "").strip().splitlines()[-1] if (text or "").strip() else "")


# ------------------------------------------------------------------------------------------------ DG
DG_SYSTEM = (
    "You locate events in a conversation. You get a question about how much time passed between two events (or since one event) "
    "and numbered conversation messages with the date each was sent. For each event the question names, pick the message that "
    "reports it and copy the exact words from that message that say when the event happened (for example 'last Friday', "
    "'on March 3', 'two weeks ago'). If the message gives no time words for the event, use an empty string: the event then "
    "counts as happening on the day the message was sent. Do NOT work out the answer. Reply with JSON only: "
    "{\"events\": [{\"event\": \"<short name>\", \"message\": \"M<number>\", \"time_words\": \"<exact words or empty>\"}], "
    "\"since_now\": <true if the question measures from one event to the present, otherwise false>}. "
    "Give two events, or one event when since_now is true.")
DG_DIRECT = ("You answer a question about time from conversation messages, each with the date it was sent. Work out the answer. "
             "Reply with JSON only: {\"answer\": <number of %s>}.")
CLIP = 2500


def dg_block(msgs: list) -> str:
    out = []
    for i, m in enumerate(msgs, 1):
        t = m["text"].replace("\n", " ")
        out.append("M%d (sent %s %s): %s" % (i, m["day"].strftime("%A"), m["day"].isoformat(), t[:CLIP] + (" ..." if len(t) > CLIP else "")))
    return "\n".join(out)


def dg_match_messages(question: str, msgs: list) -> list:
    return [{"role": "system", "content": DG_SYSTEM},
            {"role": "user", "content": "Question: %s\n\nMessages:\n%s\n\nJSON:" % (question, dg_block(msgs))}]


def dg_direct_messages(question: str, msgs: list, unit: str) -> list:
    return [{"role": "system", "content": DG_DIRECT % (unit + "s")},
            {"role": "user", "content": "Question: %s\n\nMessages:\n%s\n\nJSON:" % (question, dg_block(msgs))}]


def event_day(msg: dict, words: str) -> date:
    """First one-day grammar mention inside the model's quoted words (anchor = the message's day), else the message day."""
    if words and words.strip():
        for m in grammar.parse(words, msg["day"]):
            if (m.end - m.start).days == 1:
                return m.first_day
    return msg["day"]


def dg_score(text: str, msgs: list, question: str, gold, unit: str, last_day: date | None):
    """-> dict(status, value, exact, pm1). Same scoring as DG1: +-1 unit of any gold number, unparsed counted wrong."""
    d = last_json(text)
    if not d or not isinstance(d.get("events"), list) or not d["events"]:
        return {"status": "unparsed"}
    days = []
    for ev in d["events"][:2]:
        mm = re.fullmatch(r"M(\d+)", str(ev.get("message", "")).strip())
        if not mm or not (1 <= int(mm.group(1)) <= len(msgs)):
            return {"status": "badmsg"}
        days.append(event_day(msgs[int(mm.group(1)) - 1], str(ev.get("time_words", ""))))
    if len(days) == 1:
        if last_day is None:
            return {"status": "noanchor"}
        days.append(last_day)
    val = compute((days[1] - days[0]).days, unit)
    g = gold_numbers(gold)
    return {"status": "ok", "value": val, "days": [x.isoformat() for x in days],
            "exact": val in g if g else None, "pm1": any(abs(val - x) <= 1 for x in g) if g else None}


def dg_direct_score(text: str, gold) -> dict:
    d = last_json(text)
    try:
        v = float(d["answer"])
    except Exception:  # noqa: BLE001
        return {"status": "unparsed"}
    g = gold_numbers(gold)
    return {"status": "ok", "value": v, "exact": any(round(v) == x for x in g), "pm1": any(abs(v - x) <= 1 for x in g)}
