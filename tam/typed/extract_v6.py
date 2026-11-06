"""E2 re-extraction diagnostic: prompt v5t = E1's prompt v5 (tam/typed/extract_v5.py, unchanged) plus one field,
`subject_thing`: the specific thing inside the subject that the attribute belongs to (an item, component, document,
problem, account, event or topic the user names), reusing a thing the menu lists for the subject. Code then keys the
fine slot on (subject, thing + attribute) and the family on (subject, thing) (scripts/typed_e2_v5t.py,
tam/typed/family.py's `thing` basis). Diagnostic only: run on at most three users (docs/E2.md).

Ollama's grammar emits properties alphabetically; `subject_thing` sorts after `subject_parent`, so the model names
the thing after the subject and the attribute.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from typing import Optional

from tam.typed import extract_v5 as V5
from tam.typed.extract_v5 import Extraction, parse_reply

PROMPT_VERSION = "v5t"

SCHEMA = copy.deepcopy(V5.SCHEMA)
_item = SCHEMA["properties"]["statements"]["items"]
_item["properties"]["subject_thing"] = {"type": ["string", "null"]}
_item["required"] = sorted(_item["required"] + ["subject_thing"])

_RULE = """ A subject often holds several things: a project has components, documents, accounts, problems and tools; the user has budgets, funds, trips, courses and problems they work on. subject_thing names the specific thing the attribute belongs to, so that statements about one thing stay together and statements about different things stay apart."""

_FIELD = """
- subject_thing: the specific thing inside the subject that this attribute belongs to, as a short lowercase noun phrase the user would recognise: an item, component, document, problem, account, event or topic ("portfolio gallery", "test suite", "car fund", "birthday paradox problem", "wedding budget", "cover letter"). Reuse a thing listed under "things" for that subject when it is the same thing, even when the wording differs. Two different things (two budgets, two trips, two problems) get two different names. null when the attribute is about the subject as a whole (home city, age, employer, relationship)."""

SYSTEM = V5.SYSTEM.replace(" A subject is a thing, never an attribute or a value.",
                           " A subject is a thing, never an attribute or a value." + _RULE)
SYSTEM = SYSTEM.replace("\n- tense:", _FIELD + "\n- tense:", 1)
assert _FIELD in SYSTEM and _RULE in SYSTEM

# the examples: v5's, with the thing each statement belongs to (and "things" in their menus)
_THINGS = [
    [None, None, None, None, None, None],
    ["portfolio gallery", "test suite", "test suite", None, None, "styling"],
    [None, None, None, None],
]


def _with_things(out: dict, things: list) -> dict:
    o = copy.deepcopy(out)
    for st, t in zip(o["statements"], things):
        st["subject_thing"] = t
    return o


_EX2_IN = V5._EX2_IN.replace("S1 = portfolio site (project); known: card count = 6; css framework = Tailwind; "
                             "layout width = 1200 px",
                             "S1 = portfolio site (project); known: portfolio gallery card count = 6; styling css "
                             "framework = Tailwind; layout width = 1200 px; things: portfolio gallery; styling")
assert _EX2_IN != V5._EX2_IN
EXAMPLES = [(V5._EX1_IN, _with_things(V5._EX1_OUT, _THINGS[0])),
            (_EX2_IN, _with_things(V5._EX2_OUT, _THINGS[1])),
            (V5._EX3_IN, _with_things(V5._EX3_OUT, _THINGS[2]))]


def build_messages(chunk_text: str) -> list[dict]:
    out = [{"role": "system", "content": SYSTEM}]
    for ex_in, ex_out in EXAMPLES:
        out.append({"role": "user", "content": ex_in})
        out.append({"role": "assistant", "content": json.dumps(ex_out, ensure_ascii=False, sort_keys=True)})
    out.append({"role": "user", "content": chunk_text})
    return out


@dataclass
class RawStatementT(V5.RawStatement):
    thing: Optional[str] = None


def validate(doc) -> tuple[list, list[str]]:
    """v5's validation, plus the thing (lowercase, stripped; None when empty)."""
    stmts, issues = V5.validate(doc)
    rows = [r for r in (doc.get("statements") or [] if isinstance(doc, dict) else []) if isinstance(r, dict)
            and (r.get("claim") or "").strip() and str(r.get("kind") or "").strip() and (r.get("subject") or "").strip()]
    out = []
    for st, r in zip(stmts, rows):
        t = V5._s(r.get("subject_thing"))
        out.append(RawStatementT(**{k: getattr(st, k) for k in st.__dataclass_fields__},
                                 thing=t.lower().strip() if t else None))
    return out, issues


class Extractor:
    def __init__(self, chat=None, max_tokens: int = 2500):
        if chat is None:
            from tam.models import ChatModel
            chat = ChatModel()
        self.chat = chat
        self.max_tokens = max_tokens

    def call(self, prompt: str) -> Extraction:
        t0 = time.time()
        res = self.chat.chat(build_messages(prompt), temperature=0.0, max_tokens=self.max_tokens,
                             json_schema=SCHEMA, schema_name="statements")
        doc, pre = parse_reply(res.text)
        stmts, issues = validate(doc)
        return Extraction(stmts, pre + issues, res.text, res.prompt_tokens, res.completion_tokens,
                          time.time() - t0)


def replay(raw: str):
    doc, pre = parse_reply(raw or "{}")
    stmts, issues = validate(doc)
    return stmts, pre + issues
