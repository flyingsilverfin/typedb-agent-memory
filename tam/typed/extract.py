"""The typed layer's extractor: one AML Add chunk + the user's current fact keys -> validated statements.

The model's only job is JSON per statement (kind, text, fact key, value, cardinality, negation, tense, time
expression with a resolved interval and precision, evidence message indices, retraction/correction targets,
subjects). Everything else (restatement, supersession, conflict, retraction) is decided in tam/typed/resolve.py.

The extractor stand-in is qwen3:30b-a3b-instruct-2507 on Ollama (for gpt-4o-mini), called through
tam.models.ChatModel with a strict JSON schema. The prompt's examples are synthetic, not dataset text.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from tam.typed.resolve import KINDS, PRECISIONS, TENSES, Statement, norm_value, parse_date, statement_key

USER_CAP = 2000          # characters of a user message shown to the extractor
ASSISTANT_CAP = 500      # characters of an assistant message (advice and code rarely hold user facts)
MAX_STATEMENTS = 10
_BEAM_MARKER = re.compile(r"\s*->->\s*\d+\s*,\s*\d+\s*$")

_NULLABLE = {"type": ["string", "null"]}
KNOWN_HEADER = "KNOWN KEYS (from earlier chunks; only for choosing keys, they are not part of this chunk):"
REMINDER = "Extract only what the CHUNK messages say."

SCHEMA = {
    "type": "object",
    "properties": {
        "statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "text": {"type": "string"},
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "card": {"type": "string", "enum": ["one", "many"]},
                    "neg": {"type": "boolean"},
                    "tense": {"type": "string", "enum": list(TENSES)},
                    "time": {"anyOf": [{"type": "null"}, {
                        "type": "object",
                        "properties": {"expr": _NULLABLE, "start": _NULLABLE, "end": _NULLABLE,
                                       "prec": {"type": "string", "enum": list(PRECISIONS)}},
                        "required": ["expr", "start", "end", "prec"],
                    }]},
                    "correction": {"type": "boolean"},
                    "targets": {"type": "array", "items": {"type": "string"}},
                    "ev": {"type": "array", "items": {"type": "integer"}},
                    "subjects": {"type": "array", "items": {"type": "string"}},
                    "updates": _NULLABLE,
                },
                "required": ["kind", "text", "key", "value", "card", "neg", "tense", "time", "correction",
                             "targets", "ev", "subjects", "updates"],
            },
        }
    },
    "required": ["statements"],
}

PROMPT_VERSION = "v3"   # B0.2: + the `updates` flag; v2 (B0) is in commit cb5679e, v1 (Phase A) in bf8a44c

SYSTEM = """You read one chunk of a chat between a user and an assistant and extract what a personal memory should keep about the user. Answer with JSON only.

Make one statement for each fact, preference or event that the USER states about themself, the people they know, or their projects and things. Only the user's own words count: never take a fact, name, number or suggestion from an Assistant message, even if the user then says "sounds good". A question or request is not a fact: never write "the user asks/wants to know/needs help/is looking for recommendations"; write only a fact the question reveals ("How do I speed up my Flask 2.3 app?" -> the user's app uses Flask 2.3). KNOWN KEYS lists what earlier chunks said, with a description of each; it is only there so you reuse the right key. Never output a statement because it is in KNOWN KEYS; output it only if a CHUNK message says it. At most 10 statements: keep what the user could later ask about (names, places, dates, numbers, counts, scores, versions, deadlines, choices, plans, and changes to any of these).

Fields:
- kind: fact (a state that holds over time, including plans, deadlines and counts), preference (likes, dislikes, wants), event (a one-off thing that happened), retraction (the user asks to forget or not keep something).
- text: one self-contained sentence in the third person ("The user ..."), naming the specific thing and keeping exact names, numbers and dates.
- key: "thing|attribute" in snake_case, specific enough that two different things never share it. thing = what the value belongs to: a project or a part of it, a person, a place, a pet ("budget_app", "dashboard_api", "sprint_1", "contact_form", "rachel"); "user" only for the person themself (home city, job, hobbies, allergies). attribute = the property, with its unit when it has one ("response_time_ms", "deadline", "card_count", "home_city"). Wrong: "user|response_time", "user|deadline", "user|debugging_method". Right: "dashboard_api|response_time_ms", "sprint_1|deadline". The attribute names the slot, never the value ("user|home_city", not "user|munich"). REUSE a KNOWN KEY when its description is about the same thing, also when the value changed or contradicts it. For "I have never done X", use the key a statement that the user did X would use, with value "never".
- value: the shortest value: "Munich", "250", "165", "2024-04-05" (dates as YYYY-MM-DD). A known key gets a new value only when the user says it changed or gives a different value for the same thing (now, updated, moved, new, instead, no longer); the same value in other words, or with more detail, keeps the known value.
- card: "one" if the slot holds one value at a time (home city, employer, a deadline, a count, a score, a status, the version in use, the preferred X); "many" if it holds several at once (hobbies, allergies, pets, tools used, places visited).
- neg: true when a many-valued item does not or no longer hold ("no longer plays tennis").
- tense: current (true as of the message), past (was true and has ended: "used to", "before I moved", "previously"), ever (a claim about the whole past: "I have never ...", "I have always ...").
- time: null unless the text says when the fact became true (or the event happened) or stopped being true. A date that is itself the value (a deadline, a due date, the day something is scheduled for) goes in value, and time stays null. Otherwise expr = the exact time phrase, start/end = the resolved date (YYYY, YYYY-MM or YYYY-MM-DD) from the message date in parentheses; prec = its precision. Only for a real time phrase ("in 2019", "last week", "on March 3", "since January"); for now, currently, recently, just, today, time is null (the message date is used). Never guess a date.
- correction: true only when the user says an earlier statement was wrong, a mistake rather than a change ("sorry, I meant 40, not 30", "I never actually moved").
- targets: for a retraction, the keys to forget (from KNOWN KEYS; "thing|*" forgets everything about a thing); for a correction of a many-valued slot, the wrong "key=value"; otherwise [].
- ev: the [index] numbers of the USER messages that state it.
- subjects: names of the people, places, organisations or things it is about; [] if none.
- updates: the KNOWN KEY whose value this statement changes, only when the user says it changed or replaces it (now, moved, updated, new, instead, no longer, increased to, switched to, started); otherwise null. null for a first mention, a restatement, more detail on the same value, a correction of a mistake, or a different thing."""

_EX1_IN = """USER NAME: unknown
CHUNK:
[0] (2026-06-09) User: We relocated to Munich last week for my partner Sam's new job at Siemens. Before Berlin I lived in Hamburg for five years.
[1] (2026-06-09) Assistant: Congratulations on the move! How are you finding Munich? You could try the Viktualienmarkt and the English Garden.
[2] (2026-06-09) User: Sounds good. I gave up tennis though, and I've started bouldering twice a week. Do you know any good bouldering gyms?

KNOWN KEYS (from earlier chunks; only for choosing keys, they are not part of this chunk):
sam|employer = Bosch  (The user's partner Sam works at Bosch.)
user|dog_name = Rex  (The user's dog is called Rex.)
user|home_city = Berlin  (The user lives in Berlin.)
user|hobby (many) = tennis  (The user plays tennis on weekends.)
user|morning_routine = runs 5 km before work  (The user runs 5 km before work.)

Extract only what the CHUNK messages say."""

_T0 = None   # no time phrase


def _st(kind, text, key, value, card="one", neg=False, tense="current", time_=None, correction=False,
        targets=(), ev=(0,), subjects=(), updates=None):
    return {"kind": kind, "text": text, "key": key, "value": value, "card": card, "neg": neg, "tense": tense,
            "time": time_, "correction": correction, "targets": list(targets), "ev": list(ev),
            "subjects": list(subjects), "updates": updates}


_LASTWEEK = {"expr": "last week", "start": "2026-06-01", "end": None, "prec": "week"}
_EX1_OUT = {"statements": [
    _st("fact", "The user lives in Munich.", "user|home_city", "Munich", time_=_LASTWEEK, subjects=["Munich"],
        updates="user|home_city"),
    _st("event", "The user moved to Munich for their partner Sam's new job at Siemens.", "user|relocation",
        "Munich", card="many", time_=_LASTWEEK, subjects=["Munich", "Sam", "Siemens"]),
    _st("fact", "The user's partner Sam works at Siemens.", "sam|employer", "Siemens", subjects=["Sam", "Siemens"],
        updates="sam|employer"),
    _st("fact", "The user lived in Hamburg for five years before Berlin.", "user|home_city", "Hamburg",
        tense="past", subjects=["Hamburg"]),
    _st("fact", "The user no longer plays tennis.", "user|hobby", "tennis", card="many", neg=True, ev=[2],
        updates="user|hobby"),
    _st("fact", "The user goes bouldering twice a week.", "user|hobby", "bouldering", card="many", ev=[2]),
]}

_EX2_IN = """USER NAME: Dana Lee
CHUNK:
[0] (2024-03-15) Dana Lee: I've added two more projects, so the portfolio gallery now shows 8 project cards. I've never written any unit tests for this site. Which test runner should I use?
[1] (2024-03-15) Assistant: Great progress! Jest is popular: ```js test('renders', () => {...})```. You could also cache the API to get it under 200ms.
[2] (2024-03-15) Dana Lee: I prefer Vitest over Jest. The search API is down to 180ms now. My demo day is on April 2, and the site has used Tailwind since January.

KNOWN KEYS (from earlier chunks; only for choosing keys, they are not part of this chunk):
portfolio_site|card_count = 6  (Dana Lee's portfolio gallery shows 6 project cards.)
portfolio_site|layout_width_px = 1200  (Dana Lee's portfolio site targets a 1200px layout.)
portfolio_site|css_framework (many) = Tailwind  (The portfolio site uses Tailwind.)
search_api|response_time_ms = 240  (Dana Lee's search API responds in 240ms.)
user|meeting_timezone = CET  (Dana Lee schedules meetings in CET.)

Extract only what the CHUNK messages say."""

_EX2_OUT = {"statements": [
    _st("fact", "Dana Lee's portfolio gallery shows 8 project cards.", "portfolio_site|card_count", "8",
        subjects=["portfolio site"], updates="portfolio_site|card_count"),
    _st("fact", "Dana Lee has never written any unit tests for the portfolio site.", "portfolio_site|unit_tests",
        "never", tense="ever", subjects=["portfolio site"]),
    _st("preference", "Dana Lee prefers Vitest over Jest for testing the portfolio site.",
        "portfolio_site|test_runner_preference", "Vitest", ev=[2], subjects=["Vitest", "Jest"]),
    _st("fact", "Dana Lee's search API now responds in 180ms.", "search_api|response_time_ms", "180", ev=[2],
        subjects=["search API"], updates="search_api|response_time_ms"),
    _st("fact", "Dana Lee's demo day is on 2024-04-02.", "user|demo_day", "2024-04-02", ev=[2]),
    _st("fact", "The portfolio site has used Tailwind since January 2024.", "portfolio_site|css_framework",
        "Tailwind", card="many", time_={"expr": "since January", "start": "2024-01", "end": None, "prec": "month"},
        ev=[2], subjects=["Tailwind"]),
]}

_EX3_IN = """USER NAME: unknown
CHUNK:
[0] (2026-06-20) User: Sorry, I got that wrong before: I ordered 40 cupcakes for the party, not 30. And it's shellfish I'm allergic to, not peanuts.
[1] (2026-06-20) Assistant: Thanks for clarifying, 40 cupcakes and a shellfish allergy.
[2] (2026-06-20) User: Also, please forget what I told you about Sam's job.

KNOWN KEYS (from earlier chunks; only for choosing keys, they are not part of this chunk):
party|cupcake_order_count = 30  (The user ordered 30 cupcakes for the party.)
party|date = 2026-06-27  (The user's party is on 2026-06-27.)
sam|employer = Siemens  (The user's partner Sam works at Siemens.)
user|allergy (many) = peanuts  (The user is allergic to peanuts.)
user|home_city = Munich  (The user lives in Munich.)

Extract only what the CHUNK messages say."""

_EX3_OUT = {"statements": [
    _st("fact", "The user ordered 40 cupcakes for the party.", "party|cupcake_order_count", "40", correction=True),
    _st("fact", "The user is allergic to shellfish.", "user|allergy", "shellfish", card="many", correction=True,
        targets=["user|allergy=peanuts"], subjects=["shellfish"]),
    _st("retraction", "The user asked to forget what they said about Sam's job.", "sam|employer", "",
        targets=["sam|employer"], ev=[2], subjects=["Sam"]),
]}

EXAMPLES = [(_EX1_IN, _EX1_OUT), (_EX2_IN, _EX2_OUT), (_EX3_IN, _EX3_OUT)]


# ------------------------------------------------------------------------------------------------ P2: prompt v4
# v4 = prompt v3 + a `tags` field (docs/STAGE3_TAGS.md's recommendation: 3-6 tags naming the thing and the
# attribute, numbers kept inside names, tags shown with KNOWN KEYS reused), for gpt-4o-mini with OpenAI's strict
# structured output. v3 above is unchanged, so B0.2 / B1 replies replay exactly as before.
PROMPT_VERSION_V4 = "v4"
MAX_TAGS = 6


def _strict(schema):
    """OpenAI strict mode: every object lists all its properties as required and allows no others."""
    if isinstance(schema, dict):
        out = {k: _strict(v) for k, v in schema.items()}
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"])
        return out
    if isinstance(schema, list):
        return [_strict(x) for x in schema]
    return schema


def _with_tags(schema: dict) -> dict:
    item = schema["properties"]["statements"]["items"]
    props = {}
    for k, v in item["properties"].items():          # tags just before updates: the order OpenAI emits
        if k == "updates":
            props["tags"] = {"type": "array", "items": {"type": "string"}}
        props[k] = v
    new_item = dict(item, properties=props, required=list(props))
    return {**schema, "properties": {"statements": {**schema["properties"]["statements"], "items": new_item}}}


SCHEMA_V4 = _strict(_with_tags(SCHEMA))

_TAGS_RULE = """- tags: 3 to 6 short lowercase tags naming what the statement is about, most specific first: the specific thing (a project or a part of it, a person, a place, a pet, an event, a tool: "dashboard api", "sprint 1", "contact form", "rachel", "flask-login") and the attribute ("response time", "deadline", "card count", "home city"), plus the larger thing it belongs to when there is one ("portfolio site"). Keep numbers inside names ("sprint 1", never just "sprint"); never a bare number, amount or date, never "user" or the user's name. Names of tools, people, places and organisations are good tags. REUSE the exact tags shown with KNOWN KEYS when the statement is about the same thing or attribute, and give a never-claim the same tags as a statement that the user did it.
"""
_V3_KNOWN = "KNOWN KEYS lists what earlier chunks said, with a description of each; it is only there so you reuse the right key."
_V4_KNOWN = ("KNOWN KEYS lists what earlier chunks said, with a description and the tags of each; it is only there "
             "so you reuse the right key and tags.")
assert _V3_KNOWN in SYSTEM and "\n- updates:" in SYSTEM
SYSTEM_V4 = SYSTEM.replace(_V3_KNOWN, _V4_KNOWN).replace("\n- updates:", "\n" + _TAGS_RULE.rstrip("\n") + "\n- updates:")


def _add_known_tags(ex_in: str, tags: dict) -> str:
    """Append "[tags: ...]" to the example's KNOWN KEYS lines (as TypedStore.key_list(show_tags=True) writes)."""
    out = []
    for line in ex_in.split("\n"):
        key = line.split(" ", 1)[0]
        if key in tags:
            line += "  [tags: " + "; ".join(tags[key]) + "]"
        out.append(line)
    return "\n".join(out)


def _tagged(doc: dict, tags: list[list[str]]) -> dict:
    sts = []
    for st, tg in zip(doc["statements"], tags):
        d = {}
        for k, v in st.items():
            if k == "updates":
                d["tags"] = tg
            d[k] = v
        sts.append(d)
    assert len(sts) == len(tags)
    return {"statements": sts}


EXAMPLES_V4 = [
    (_add_known_tags(_EX1_IN, {"sam|employer": ["sam", "employer", "bosch"],
                               "user|dog_name": ["dog", "dog name", "rex"],
                               "user|home_city": ["home city", "berlin", "residence"],
                               "user|hobby": ["hobby", "tennis", "sport"],
                               "user|morning_routine": ["morning routine", "running", "exercise"]}),
     _tagged(_EX1_OUT, [["home city", "munich", "residence", "relocation"], ["relocation", "munich", "sam", "siemens"],
                        ["sam", "employer", "siemens"], ["home city", "hamburg", "residence"],
                        ["hobby", "tennis", "sport"], ["hobby", "bouldering", "climbing", "sport"]])),
    (_add_known_tags(_EX2_IN, {"portfolio_site|card_count": ["portfolio gallery", "project cards", "card count"],
                               "portfolio_site|layout_width_px": ["portfolio site", "layout", "layout width"],
                               "portfolio_site|css_framework": ["portfolio site", "css framework", "tailwind"],
                               "search_api|response_time_ms": ["search api", "response time", "latency"],
                               "user|meeting_timezone": ["meetings", "timezone", "schedule"]}),
     _tagged(_EX2_OUT, [["portfolio gallery", "project cards", "card count"],
                        ["portfolio site", "unit tests", "testing"],
                        ["portfolio site", "test runner", "vitest", "jest", "testing"],
                        ["search api", "response time", "latency"], ["demo day", "date", "schedule"],
                        ["portfolio site", "css framework", "tailwind"]])),
    (_add_known_tags(_EX3_IN, {"party|cupcake_order_count": ["party", "cupcake order", "order count"],
                               "party|date": ["party", "party date", "schedule"],
                               "sam|employer": ["sam", "employer", "siemens"],
                               "user|allergy": ["allergy", "peanuts", "food allergy"],
                               "user|home_city": ["home city", "munich", "residence"]}),
     _tagged(_EX3_OUT, [["party", "cupcake order", "order count"], ["allergy", "shellfish", "food allergy"],
                        ["sam", "employer", "job"]])),
]
for _ex_in, _ in EXAMPLES_V4:
    assert _ex_in.count("[tags: ") == 5, _ex_in


_TAG_SPACE = re.compile(r"\s+")


def norm_tags(raw) -> list[str]:
    """The model's tags: lowercased, whitespace collapsed, empty, "user" and duplicates dropped, at most 6."""
    out: list[str] = []
    for t in raw or []:
        t = _TAG_SPACE.sub(" ", str(t)).strip().strip(".,;:").lower()
        if t and t not in ("user", "the user") and t not in out:
            out.append(t)
    return out[:MAX_TAGS]


OPENAI_URL = "https://api.openai.com/v1"
OPENAI_EXTRACTOR = "gpt-4o-mini-2024-07-18"     # AML's reader model and version


def openai_chat(model: str = OPENAI_EXTRACTOR, timeout: float = 300.0):
    """The paid extractor: gpt-4o-mini through tam.models.ChatModel (so tam.spend logs and caps every call). The
    API key comes from the environment variable TAM_OPENAI_API_KEY only; it is never logged or written. The
    embedder keeps TAM_MODEL_URL (local Ollama), which is why the key is not passed as TAM_MODEL_API_KEY."""
    import os
    from tam.models import ChatModel
    key = os.environ.get("TAM_OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("TAM_OPENAI_API_KEY is not set")
    return ChatModel(model=model, base_url=OPENAI_URL, api_key=key, timeout=timeout)


@dataclass
class ChunkMessage:
    content: str
    role: str
    date: str                     # YYYY-MM-DD of the message


def render_chunk(msgs: list[ChunkMessage], key_lines: list[str], user_name: Optional[str]) -> str:
    """The user turn of the prompt: the chunk first, then the known keys, then a one-line reminder (the model
    echoed the key list as new statements when the keys came first)."""
    lines = [f"USER NAME: {user_name or 'unknown'}", "CHUNK:"]
    for i, m in enumerate(msgs):
        text = _BEAM_MARKER.sub("", m.content)
        cap = ASSISTANT_CAP if m.role == "assistant" else USER_CAP
        if len(text) > cap:
            text = text[:cap].rstrip() + " ...[cut]"
        lines.append(f"[{i}] ({m.date}) {text}")
    lines += ["", KNOWN_HEADER]
    lines += key_lines or ["(none yet)"]
    lines += ["", REMINDER]
    return "\n".join(lines)


def build_messages(chunk_text: str, prompt: str = "v3") -> list[dict]:
    if prompt == "v4":
        # OpenAI's structured output emits properties in the schema's order, so the v4 examples keep that order
        out = [{"role": "system", "content": SYSTEM_V4}]
        for ex_in, ex_out in EXAMPLES_V4:
            out.append({"role": "user", "content": ex_in})
            out.append({"role": "assistant", "content": json.dumps(ex_out, ensure_ascii=False)})
        out.append({"role": "user", "content": chunk_text})
        return out
    out = [{"role": "system", "content": SYSTEM}]
    for ex_in, ex_out in EXAMPLES:
        out.append({"role": "user", "content": ex_in})
        # Ollama's schema grammar emits properties in alphabetical order, so the examples use the same order
        out.append({"role": "assistant", "content": json.dumps(ex_out, ensure_ascii=False, sort_keys=True)})
    out.append({"role": "user", "content": chunk_text})
    return out


@dataclass
class Extraction:
    statements: list[Statement]
    issues: list[str] = field(default_factory=list)
    raw: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


def _s(v) -> Optional[str]:
    if v is None:
        return None
    v = str(v).strip()
    return v if v and v.lower() not in ("null", "none", "unknown", "n/a") else None


def validate(doc, n_msgs: int) -> tuple[list[Statement], list[str]]:
    """Model JSON -> Statements. Fixes what code can fix (enums, dates, indices) and records each fix; drops
    statements it cannot use."""
    issues: list[str] = []
    rows = doc.get("statements") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        return [], ["no statements list"]
    out: list[Statement] = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            issues.append(f"{i}: not an object")
            continue
        kind = r.get("kind") if r.get("kind") in KINDS else None
        text = (r.get("text") or "").strip()
        key = (r.get("key") or "").strip()
        if kind is None or not text or (not key and kind != "retraction"):
            issues.append(f"{i}: dropped (kind={r.get('kind')!r}, text={bool(text)}, key={bool(key)})")
            continue
        value = str(r.get("value") if r.get("value") is not None else "").strip()
        if not value and kind != "retraction":
            value = text
            issues.append(f"{i}: empty value, text used")
        card = r.get("card") if r.get("card") in ("one", "many") else "one"
        if kind == "event":
            card = "many"      # an occurrence never makes another one untrue; a movable date is a fact
        tense = r.get("tense") if r.get("tense") in TENSES else "current"
        t = r.get("time") if isinstance(r.get("time"), dict) else {}   # null = no time phrase
        expr, start, end = _s(t.get("expr")), _s(t.get("start")), _s(t.get("end"))
        prec = t.get("prec") if t.get("prec") in PRECISIONS else "unknown"
        if start and parse_date(start) is None:
            issues.append(f"{i}: unparseable start {start!r} dropped")
            start = None
        if end and parse_date(end) is None:
            issues.append(f"{i}: unparseable end {end!r} dropped")
            end = None
        if (start or end) and not expr:
            # "never invents a date it was not given": a resolved date needs the phrase it came from
            issues.append(f"{i}: date without a time phrase dropped ({start!r}, {end!r})")
            start = end = None
        ev = []
        for x in r.get("ev") or []:
            try:
                x = int(x)
            except (TypeError, ValueError):
                continue
            if 0 <= x < n_msgs and x not in ev:
                ev.append(x)
        if not ev:
            issues.append(f"{i}: no valid evidence index ({r.get('ev')!r})")
        targets = [str(x).strip() for x in (r.get("targets") or []) if str(x).strip()]
        if kind == "retraction" and not targets and key:
            targets = [key]
        out.append(Statement(kind=kind, text=text, key=key, value=value, card=card, neg=bool(r.get("neg")),
                             tense=tense, time_expr=expr, start=start, end=end, precision=prec,
                             correction=bool(r.get("correction")), targets=targets, evidence=ev,
                             subjects=[str(x) for x in (r.get("subjects") or []) if str(x).strip()][:6],
                             updates=_s(r.get("updates")), tags=norm_tags(r.get("tags"))))
    return out, issues


def fallback_evidence(stmts: list[Statement], msgs: list[ChunkMessage]) -> list[str]:
    """A statement without a valid index gets the user message sharing most words with its text."""
    notes = []
    for k, s in enumerate(stmts):
        if s.evidence:
            continue
        words = set(re.findall(r"[a-z0-9]{3,}", s.text.lower()))
        best, score = None, 0
        for i, m in enumerate(msgs):
            if m.role == "assistant":
                continue
            sc = len(words & set(re.findall(r"[a-z0-9]{3,}", m.content.lower())))
            if sc > score:
                best, score = i, sc
        if best is not None:
            s.evidence = [best]
            notes.append(f"{k}: evidence by word overlap -> [{best}]")
    return notes


_STOP = {"the", "and", "for", "with", "from", "that", "this", "his", "her", "their", "user", "users", "about",
         "into", "over", "of", "in", "on", "to", "a", "an", "is", "are", "was", "be", "or", "at", "by", "it", "as"}
_MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
                "november", "december"]


_WEAK = {"yes", "no", "never", "true", "false", "none", "not", "always"}


def supported(s: Statement, texts: list[str]) -> bool:
    """Does the evidence text carry the statement's value? Half of the value's normalised tokens (a date in any
    common spelling) must occur in it. A value made only of weak tokens (a small number, yes/no/never) occurs almost
    anywhere or nowhere, so then half of the statement's own words must occur instead."""
    text = " ".join(texts).lower()
    p = parse_date(s.value) if re.match(r"^\d{4}-\d{2}", s.value.strip()) else None
    if p is not None:
        d = p[0]
        mon = _MONTH_NAMES[d.month - 1]
        return (s.value.strip()[:10] in text or (mon in text or mon[:3] in text)
                and re.search(r"\b%d(st|nd|rd|th)?\b" % d.day, text) is not None)
    text_toks = set(norm_value(text).split())

    def has(t: str) -> bool:
        return t in text_toks or re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", text) is not None
    toks = [t for t in norm_value(s.value).split() if t not in _STOP]
    strong = [t for t in toks if t not in _WEAK and not (t.isdigit() and len(t) <= 3)]
    if strong:
        return sum(1 for t in strong if has(t)) / len(strong) >= 0.5
    if toks and not all(has(t) for t in toks if t not in _WEAK):
        return False
    words = [w for w in re.findall(r"[a-z]{4,}", s.text.lower()) if w not in _STOP]
    return not words or sum(1 for w in words if has(w)) / len(words) >= 0.5


def text_supported(s: Statement, texts: list[str]) -> bool:
    """Half of the statement's own content words occur in the evidence."""
    text = " ".join(texts).lower()
    words = [w for w in set(re.findall(r"[a-z]{4,}", s.text.lower())) if w not in _STOP]
    return bool(words) and sum(1 for w in words if w in text) / len(words) >= 0.5


def drop_echoes(stmts: list[Statement], msgs: list[ChunkMessage], known: set, user_names=(),
                keep_changes: bool = False) -> list[str]:
    """Remove statements that only repeat a KNOWN KEYS line: same key and value as a current memory, and the
    value is not in the messages given as evidence. With keep_changes (B0.2), a statement whose own text is in
    the evidence and reports a change (a change word, or the `updates` flag) is kept and marked change_text: the
    model wrote the known value, but the user said something changed ("Rachel moved back to the suburbs" with
    the value "Chicago"). In place; returns the issues."""
    from tam.typed.resolve import CHANGE_CUE
    notes, keep = [], []
    for k, s in enumerate(stmts):
        if s.kind != "retraction" and not s.correction:
            _, key, val = statement_key(s, user_names)
            texts = [msgs[i].content for i in s.evidence]
            if (key, val) in known and not supported(s, texts) and keep_changes and text_supported(s, texts) \
                    and (s.updates or CHANGE_CUE.search(s.text)):
                s.change_text = True
                notes.append(f"{k}: known value but the text reports a change, kept ({s.text[:60]!r})")
            elif (key, val) in known and not supported(s, texts):
                notes.append(f"{k}: echo of known key dropped ({key} = {s.value!r}, ev {s.evidence})")
                continue
        keep.append(s)
    stmts[:] = keep
    return notes


def parse_reply(text: str) -> tuple[dict, list[str]]:
    """The model's reply -> JSON. A reply cut off by max_tokens (a runaway statement list) keeps its complete
    statements: the text is cut after the last complete one and the list closed."""
    try:
        return json.loads(text), []
    except json.JSONDecodeError as e:
        cut = text.rfind("}, {")
        if cut > 0:
            try:
                doc = json.loads(text[:cut + 1] + "]}")
                return doc, [f"truncated reply, {len(doc.get('statements', []))} complete statements kept ({e})"]
            except json.JSONDecodeError:
                pass
        return {}, [f"invalid JSON: {e}"]


_REQUEST = re.compile(r"^\s*(?:the user|[A-Z][\w.'-]*(?: [A-Z][\w.'-]*)?)(?:'s)?\s+(?:is |was )?(?:"
                      r"asks?|asked|asking|wants? to know|wanted to know|wonders?|wondering|requests?|requested|"
                      r"needs? help|needed help|seeks?|seeking|is curious|curious|is unsure|unsure|"
                      r"looking for (?:help|advice|recommendations?|suggestions?|tips|resources))\b", re.IGNORECASE)


def attribute(stmts: list[Statement], msgs: list[ChunkMessage]) -> list[str]:
    """Facts come from the user's own messages: evidence in assistant messages is dropped, a statement left with
    none is re-attached to the user message that shares most of its words (at least half), else dropped; a
    question or request written up as a fact ("The user asks ...", "wants to know ...") is dropped. In place."""
    notes, keep = [], []
    for k, s in enumerate(stmts):
        if s.kind != "retraction" and _REQUEST.search(s.text):
            notes.append(f"{k}: request or question dropped ({s.text[:60]!r})")
            continue
        user_ev = [i for i in s.evidence if msgs[i].role != "assistant"]
        if s.evidence and not user_ev:
            words = [w for w in set(re.findall(r"[a-z]{4,}", s.text.lower())) if w not in _STOP]
            best, score = None, 0.0
            for i, m in enumerate(msgs):
                if m.role == "assistant" or not words:
                    continue
                text = m.content.lower()
                sc = sum(1 for w in words if w in text) / len(words)
                if sc > score:
                    best, score = i, sc
            if best is None or score < 0.5:
                notes.append(f"{k}: only assistant evidence, dropped ({s.text[:60]!r})")
                continue
            user_ev = [best]
            notes.append(f"{k}: assistant evidence -> user message [{best}]")
        s.evidence = user_ev
        keep.append(s)
    stmts[:] = keep
    return notes


def postprocess(doc, msgs: list[ChunkMessage], known: set = frozenset(), user_names=(),
                user_only: bool = False, keep_changes: bool = False) -> tuple[list, list]:
    """Model JSON (or the raw reply text) -> usable statements: validate, fill missing evidence, (B0) keep only
    the user's own statements, drop echoes of the key list."""
    pre: list[str] = []
    if isinstance(doc, str):
        doc, pre = parse_reply(doc)
    stmts, issues = validate(doc, len(msgs))
    issues = pre + issues
    issues += fallback_evidence(stmts, msgs)
    if user_only:
        issues += attribute(stmts, msgs)
    issues += drop_echoes(stmts, msgs, known, user_names, keep_changes)
    return stmts, issues


class Extractor:
    def __init__(self, chat=None, max_tokens: int = 3000, user_only: bool = True, keep_changes: bool = True,
                 prompt: str = "v3"):
        """prompt: "v3" (B0.2, local Ollama) or "v4" (P2: v3 + tags, OpenAI strict schema)."""
        if chat is None:
            from tam.models import ChatModel
            chat = ChatModel()
        if prompt not in ("v3", "v4"):
            raise ValueError(prompt)
        self.chat = chat
        self.max_tokens = max_tokens
        self.user_only = user_only
        self.keep_changes = keep_changes
        self.prompt = prompt

    def extract(self, msgs: list[ChunkMessage], key_lines: list[str], user_name: Optional[str],
                known: set = frozenset()) -> Extraction:
        prompt = render_chunk(msgs, key_lines, user_name)
        t0 = time.time()
        res = self.chat.chat(build_messages(prompt, self.prompt), temperature=0.0, max_tokens=self.max_tokens,
                             json_schema=SCHEMA_V4 if self.prompt == "v4" else SCHEMA, schema_name="statements")
        stmts, issues = postprocess(res.text, msgs, known, [user_name] if user_name else [], self.user_only,
                                    self.keep_changes)
        return Extraction(stmts, issues, res.text, res.prompt_tokens, res.completion_tokens, time.time() - t0)
