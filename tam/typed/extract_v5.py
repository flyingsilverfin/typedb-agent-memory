"""E1 extractor v5: a narrower job for the model; code and TypeDB do the rest.

Prompt v4 (tam/typed/extract.py) minus the free-text keys, the evidence indices, the change flag, the correction
targets and the tags. The model sees:

* the chunk, every message labelled by the speech-act gate (tam/typed/gate.py): which user messages state facts,
  which only ask or request, which are pasted text; the assistant's turns;
* SUBJECTS: a short menu (at most 15) of the user's own subjects from the registry (tam/typed/registry.py), with
  local ids (S0 = the user), their class, their whole and the attributes already used for them.

and writes, per statement: a claim sentence, its kind (fact / preference / event / intent / retraction_request),
the subject (a menu id, or the name, class and parent of a new subject), the subject's attribute (a short phrase),
the value and its cardinality, polarity, tense and time. Code then resolves the subject in the registry, keeps
numbers in names, picks the evidence (tam/typed/evidence.py: user messages only, by cosine), and inserts the typed
memory through the pre-registered templates of tam/typed/memstore.py.

Ollama's grammar emits a schema's properties in alphabetical order, so the field names sort in the order the model
should decide them: claim, kind, polarity, subject, subject_attribute, subject_kind, subject_parent, tense, time,
value, value_card. The examples are synthetic.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from tam.typed import gate as G
from tam.typed.resolve import parse_date

PROMPT_VERSION = "v5"
KINDS = ("fact", "preference", "event", "intent", "retraction_request")
SUBJECT_KINDS = ("person", "project", "component", "place", "organisation", "thing", "event_series")
PRECISIONS = ("day", "week", "month", "year", "unknown")
USER_CAP = 2000
ASSISTANT_CAP = 500
PASTED_CAP = 400
MAX_STATEMENTS = 10
_BEAM_MARKER = re.compile(r"\s*->->\s*\d+\s*,\s*\d+\s*$")
SUBJECTS_HEADER = "SUBJECTS (the user's known subjects; only for choosing ids, they are not part of this chunk):"
REMINDER = "Extract only what the CHUNK messages say."

_NULLABLE = {"type": ["string", "null"]}
SCHEMA = {
    "type": "object",
    "properties": {
        "statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "polarity": {"type": "string", "enum": ["positive", "negative"]},
                    "subject": {"type": "string"},
                    "subject_attribute": {"type": "string"},
                    "subject_kind": {"anyOf": [{"type": "null"},
                                               {"type": "string", "enum": list(SUBJECT_KINDS)}]},
                    "subject_parent": _NULLABLE,
                    "tense": {"type": "string", "enum": ["current", "past", "ever"]},
                    "time": {"anyOf": [{"type": "null"}, {
                        "type": "object",
                        "properties": {"end": _NULLABLE, "expr": _NULLABLE,
                                       "prec": {"type": "string", "enum": list(PRECISIONS)}, "start": _NULLABLE},
                        "required": ["end", "expr", "prec", "start"],
                    }]},
                    "value": {"type": "string"},
                    "value_card": {"type": "string", "enum": ["one", "many"]},
                },
                "required": ["claim", "kind", "polarity", "subject", "subject_attribute", "subject_kind",
                             "subject_parent", "tense", "time", "value", "value_card"],
            },
        }
    },
    "required": ["statements"],
}

SYSTEM = """You read one chunk of a chat between a user and an assistant and extract what a personal memory should keep about the user. Answer with JSON only.

Every CHUNK message carries a label; code has already decided what each user message is:
- [USER, states facts] and [USER, states facts and asks]: the user's own words. Facts, preferences, events and intents come only from these (and intents also from requests).
- [USER, question only: no fact can come from it]: context only. A question is not a fact: "do I need to tell my bank?" says nothing true about the user.
- [USER, request or plan only: at most an intent]: write an intent only for a plan, goal or standing instruction, never for a one-off request for help.
- [USER, pasted text: not about the user's own life]: an article, transcript, essay or search result the user pasted. Nothing in it is about the user.
- [ASSISTANT]: never take a fact, name, number or suggestion from it, even if the user then agrees ("sounds good").

Make one statement for each fact, preference, event or intent that the user states about themself, the people they know, or their projects and things. Keep what the user could later ask about: names, places, dates, numbers, counts, scores, versions, deadlines, choices, plans, and changes to any of these. Skip small talk, general knowledge, the assistant's advice and one-off requests for help. At most 10 statements.

SUBJECTS lists the user's known subjects with ids and, for each, attributes already known with their latest values (the values are only there to help you choose the subject and attribute; they are not new statements); S0 is always the user. Every statement is about one subject: the thing the value belongs to (a project or a part of it, a person, a pet, a place, an organisation, a thing, a recurring series such as a sprint or a course week). Use the id when the subject is listed. Otherwise write the new subject's name and give its kind and, when it is part of something, its parent (an id or a name). Use S0 only for the user's own personal attributes (home city, job, age, hobbies, allergies, routines). A project, plan, initiative, product, app, trip, course, event or document the user works on or talks about is its own subject even when it is the user's ("AI hiring pilot", "portfolio site", "Lisbon trip"): its goals, deadlines, budgets, metrics, tools and statuses are its attributes, not S0's. Keep numbers in names: "sprint 1" and "sprint 2" are two subjects, never just "sprint". A subject is a thing, never an attribute or a value.

Fields:
- claim: one self-contained sentence in the third person ("The user ..."), naming the specific thing and keeping exact names, numbers and dates.
- kind: fact (a state that holds over time, including deadlines, counts, statuses and versions in use), preference (likes, dislikes, favourites, the preferred X), event (a one-off thing that happened or is scheduled), intent (a plan, goal or standing instruction the user states: "I plan to move in June", "I want to run a marathon this year", "always answer in metric units"; wanting help, an explanation or an answer in this chat is not an intent), retraction_request (the user asks to forget or not keep something).
- polarity: negative when the user says it does not or no longer holds ("no longer plays tennis", "has never used Docker"); otherwise positive.
- subject: the id from SUBJECTS ("S3"), or the name of a new subject ("sprint 2", "Rachel", "contact form").
- subject_attribute: the subject's property, a short lowercase phrase without the value or the unit: "deadline", "response time", "home city", "card count", "employer", "test runner". Make it specific enough that a different value stated later for the same subject and attribute replaces this one: "probability of rolling a 4", not "probability"; "screening time target", not "objective". Reuse an attribute listed for that subject when it is the same property, also when the value changed.
- subject_kind: for a new subject, one of person, project, component (a part of a project), place, organisation, thing, event_series; null when subject is an id.
- subject_parent: for a new subject, the id or name of what it is part of ("contact form" is part of "portfolio site"); otherwise null.
- tense: current (true as of the message), past (was true and has ended: "used to", "before I moved", "previously"), ever (a claim about the whole past: "I have never ...", "I have always ...").
- time: null unless the text says when it became true, happened or stopped. A date that is itself the value (a deadline, a due date, the day something is scheduled for) goes in value, and time stays null. Otherwise expr = the exact time phrase, start/end = the resolved date (YYYY, YYYY-MM or YYYY-MM-DD) from the message date in parentheses, prec = its precision. Only for a real time phrase ("in 2019", "last week", "on March 3", "since January"); for now, currently, recently, just or today, time is null. Never guess a date.
- value: the shortest value, with its unit: "Munich", "250 ms", "165", "2024-04-05" (dates as YYYY-MM-DD). For a yes/no property: "yes", "no" or "never".
- value_card: "one" if the property holds one value at a time (home city, employer, a deadline, a count, a score, a status, the version in use, the preferred X); "many" if it holds several at once (hobbies, allergies, pets, tools used, places visited, goals, concerns, interests, people involved)."""

_EX1_IN = """USER NAME: unknown
CHUNK:
[0] (2026-06-09) [USER, states facts] User: We relocated to Munich last week for my partner Sam's new job at Siemens. Before Berlin I lived in Hamburg for five years.
[1] (2026-06-09) [ASSISTANT] Assistant: Congratulations on the move! How are you finding Munich? You could try the Viktualienmarkt and the English Garden.
[2] (2026-06-09) [USER, states facts and asks] User: Sounds good. I gave up tennis though, and I've started bouldering twice a week. Do you know any good bouldering gyms?

SUBJECTS (the user's known subjects; only for choosing ids, they are not part of this chunk):
S0 = the user (person); known: home city = Berlin; hobby = tennis / chess; morning routine = yoga
S1 = Sam (person); known: relationship = partner; employer = BMW
S2 = Rex (thing); known: breed = beagle

Extract only what the CHUNK messages say."""


def _st(claim, kind, subject, attribute, value, card="one", polarity="positive", tense="current", time_=None,
        skind=None, parent=None):
    return {"claim": claim, "kind": kind, "polarity": polarity, "subject": subject, "subject_attribute": attribute,
            "subject_kind": skind, "subject_parent": parent, "tense": tense, "time": time_, "value": value,
            "value_card": card}


_LASTWEEK = {"end": None, "expr": "last week", "prec": "week", "start": "2026-06-01"}
_EX1_OUT = {"statements": [
    _st("The user lives in Munich.", "fact", "S0", "home city", "Munich", time_=_LASTWEEK),
    _st("The user moved to Munich for their partner Sam's new job at Siemens.", "event", "S0", "relocation",
        "Munich", card="many", time_=_LASTWEEK),
    _st("The user's partner Sam works at Siemens.", "fact", "S1", "employer", "Siemens"),
    _st("The user lived in Hamburg for five years before Berlin.", "fact", "S0", "home city", "Hamburg",
        tense="past"),
    _st("The user no longer plays tennis.", "fact", "S0", "hobby", "tennis", card="many", polarity="negative"),
    _st("The user goes bouldering twice a week.", "fact", "S0", "hobby", "bouldering", card="many"),
]}

_EX2_IN = """USER NAME: Dana Lee
CHUNK:
[0] (2024-03-15) [USER, states facts and asks] Dana Lee: I've added two more projects, so the portfolio gallery now shows 8 project cards. I've never written any unit tests for this site. Which test runner should I use?
[1] (2024-03-15) [ASSISTANT] Assistant: Great progress! Jest is popular: ```js test('renders', () => {...})```. You could also cache the API to get it under 200ms.
[2] (2024-03-15) [USER, states facts] Dana Lee: I prefer Vitest over Jest. The search API is down to 180ms now, and the second sprint ends on April 12. The site has used Tailwind since January.
[3] (2024-03-15) [USER, question only: no fact can come from it] Dana Lee: Should I deploy the portfolio to Netlify or Vercel?

SUBJECTS (the user's known subjects; only for choosing ids, they are not part of this chunk):
S0 = the user (Dana Lee) (person); known: meeting timezone = CET
S1 = portfolio site (project); known: card count = 6; css framework = Tailwind; layout width = 1200 px
S2 = search api (component; part of S1); known: response time = 250 ms
S3 = sprint 1 (event series; part of S1); known: end date = 2024-03-29

Extract only what the CHUNK messages say."""

_EX2_OUT = {"statements": [
    _st("Dana Lee's portfolio gallery shows 8 project cards.", "fact", "S1", "card count", "8"),
    _st("Dana Lee has never written any unit tests for the portfolio site.", "fact", "S1", "unit tests", "never",
        polarity="negative", tense="ever"),
    _st("Dana Lee prefers Vitest over Jest for testing the portfolio site.", "preference", "S1", "test runner",
        "Vitest"),
    _st("Dana Lee's search API now responds in 180 ms.", "fact", "S2", "response time", "180 ms"),
    _st("The second sprint of Dana Lee's portfolio site ends on 2024-04-12.", "fact", "sprint 2", "end date",
        "2024-04-12", skind="event_series", parent="S1"),
    _st("The portfolio site has used Tailwind since January 2024.", "fact", "S1", "css framework", "Tailwind",
        card="many", time_={"end": None, "expr": "since January", "prec": "month", "start": "2024-01"}),
]}

_EX3_IN = """USER NAME: unknown
CHUNK:
[0] (2026-06-20) [USER, request or plan only: at most an intent] User: From now on, please give me all recipe quantities in grams.
[1] (2026-06-20) [ASSISTANT] Assistant: Sure, I'll use grams from now on.
[2] (2026-06-20) [USER, pasted text: not about the user's own life] User: Here is the interview transcript: Interviewer: Where did you grow up? Maria: In Lisbon. I moved to Porto in 2010 and opened a cafe. Interviewer: ...[cut]
[3] (2026-06-20) [USER, states facts and asks] User: I'm planning to open a bakery in Porto next spring with my sister Ana. Can you summarise the transcript? Also, please forget what I told you about Sam's job.

SUBJECTS (the user's known subjects; only for choosing ids, they are not part of this chunk):
S0 = the user (person); known: home city = Lisbon; allergy = peanuts
S1 = Sam (person); known: employer = Siemens

Extract only what the CHUNK messages say."""

_EX3_OUT = {"statements": [
    _st("The user wants recipe quantities given in grams.", "intent", "S0", "recipe units", "grams"),
    _st("The user plans to open a bakery in Porto next spring with their sister Ana.", "intent", "bakery",
        "opening plan", "Porto, next spring", skind="project"),
    _st("The user's sister is called Ana.", "fact", "Ana", "relationship", "sister", skind="person"),
    _st("The user asked to forget what they said about Sam's job.", "retraction_request", "S1", "employer",
        "forget"),
]}

EXAMPLES = [(_EX1_IN, _EX1_OUT), (_EX2_IN, _EX2_OUT), (_EX3_IN, _EX3_OUT)]


@dataclass
class Msg:
    content: str
    role: str
    date: str               # YYYY-MM-DD
    act: str                # gate act ("assistant" for the assistant)


def render_chunk(msgs: list[Msg], menu_lines: list[str], user_name: Optional[str]) -> str:
    lines = [f"USER NAME: {user_name or 'unknown'}", "CHUNK:"]
    for i, m in enumerate(msgs):
        text = _BEAM_MARKER.sub("", m.content)
        cap = ASSISTANT_CAP if m.role == "assistant" else PASTED_CAP if m.act == "pasted" else USER_CAP
        if len(text) > cap:
            text = text[:cap].rstrip() + " ...[cut]"
        lines.append(f"[{i}] ({m.date}) [{G.label_text(m.act)}] {text}")
    lines += ["", SUBJECTS_HEADER]
    lines += menu_lines
    lines += ["", REMINDER]
    return "\n".join(lines)


def build_messages(chunk_text: str) -> list[dict]:
    out = [{"role": "system", "content": SYSTEM}]
    for ex_in, ex_out in EXAMPLES:
        out.append({"role": "user", "content": ex_in})
        out.append({"role": "assistant", "content": json.dumps(ex_out, ensure_ascii=False, sort_keys=True)})
    out.append({"role": "user", "content": chunk_text})
    return out


@dataclass
class RawStatement:
    claim: str
    kind: str
    polarity: str
    subject: str
    attribute: str
    subject_kind: Optional[str]
    subject_parent: Optional[str]
    tense: str
    value: str
    card: str
    time_expr: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    precision: str = "unknown"


@dataclass
class Extraction:
    statements: list
    issues: list = field(default_factory=list)
    raw: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


def parse_reply(text: str) -> tuple[dict, list[str]]:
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


def _s(v) -> Optional[str]:
    if v is None:
        return None
    v = str(v).strip()
    return v if v and v.lower() not in ("null", "none", "unknown", "n/a") else None


def validate(doc) -> tuple[list[RawStatement], list[str]]:
    """Model JSON -> RawStatements. Enum fields are kept as written (the schema in TypeDB is what rejects invalid
    ones); a statement without a claim, subject or kind is dropped; dates without a time phrase are dropped."""
    issues: list[str] = []
    rows = doc.get("statements") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        return [], ["no statements list"]
    out = []
    for i, r in enumerate(rows[:MAX_STATEMENTS + 5]):
        if not isinstance(r, dict):
            issues.append(f"{i}: not an object")
            continue
        claim = (r.get("claim") or "").strip()
        kind = str(r.get("kind") or "").strip()
        subject = (r.get("subject") or "").strip()
        if not claim or not kind or not subject:
            issues.append(f"{i}: dropped (claim={bool(claim)}, kind={kind!r}, subject={subject!r})")
            continue
        t = r.get("time") if isinstance(r.get("time"), dict) else {}
        expr, start, end = _s(t.get("expr")), _s(t.get("start")), _s(t.get("end"))
        prec = str(t.get("prec") or "unknown")
        if start and parse_date(start) is None:
            issues.append(f"{i}: unparseable start {start!r} dropped")
            start = None
        if end and parse_date(end) is None:
            issues.append(f"{i}: unparseable end {end!r} dropped")
            end = None
        if (start or end) and not expr:
            issues.append(f"{i}: date without a time phrase dropped ({start!r}, {end!r})")
            start = end = None
        out.append(RawStatement(
            claim=claim, kind=kind, polarity=str(r.get("polarity") or "positive"), subject=subject,
            attribute=(r.get("subject_attribute") or "").strip(), subject_kind=_s(r.get("subject_kind")),
            subject_parent=_s(r.get("subject_parent")), tense=str(r.get("tense") or "current"),
            value=str(r.get("value") if r.get("value") is not None else "").strip(),
            card=str(r.get("value_card") or "one"), time_expr=expr, start=start, end=end, precision=prec))
    if len(out) > MAX_STATEMENTS:
        issues.append(f"{len(out)} statements, the first {MAX_STATEMENTS} kept")
        out = out[:MAX_STATEMENTS]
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


def replay(raw: str) -> tuple[list[RawStatement], list[str]]:
    doc, pre = parse_reply(raw or "{}")
    stmts, issues = validate(doc)
    return stmts, pre + issues
