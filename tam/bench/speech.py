"""Message-level heuristics for the E0 benchmark (no model): a speech-act guess for a user message, numbered names
("sprint 1", "the second phase") and tokens a memory may have taken from the assistant.

These are measuring devices, not the E1 gate: their agreement with the labels (bench/extraction/speech_acts.json,
attribution.json) is reported next to every number they produce.

Speech act of a user message (speaker prefix and BEAM's "->-> 1,1" trailer removed, code blocks cut):

* **pasted**: long (>= 1,200 characters) and transcript-like (>= 3 "Name:" lines outside code), or announced
  ("here is the transcript / my essay / the text"). Code blocks are cut, not counted as pasted text: users paste
  their own code next to facts about it.
* each remaining sentence is a **question** (ends in "?", or opens with a question word / an inverted auxiliary),
  a **request** (opens with please / can you / help me / write / explain ...), or an **assertion** (anything else
  with content: a first-person statement or a statement about a named thing).
* message: `assertion` (assertions only), `mixed` (assertions and questions / requests), or the non-assertion kind
  (`question`, `request`, `pasted`) when no sentence asserts anything.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

_PREFIX = re.compile(r"^\s*[^:\n]{1,40}:\s+")
_TRAILER = re.compile(r"\s*->->\s*[\d,\s]+$")
_FENCE = re.compile(r"```.*?(?:```|$)", re.S)
_SPEAKER_LINE = re.compile(r"^\s*(?:\*\*)?[A-Z][\w .'\-]{0,30}(?:\*\*)?:\s+\S", re.M)
_ANNOUNCE = re.compile(r"\b(?:here(?:'s| is| are)|below is|i(?:'ve| have) pasted|pasting)\b.{0,40}\b(?:transcript|"
                       r"essay|draft|text|article|email|letter|code|script|passage|excerpt|notes|report|story|poem)\b",
                       re.I)
_QWORD = re.compile(r"^(?:how|what|why|when|where|which|who|whom|whose|is|are|am|was|were|do|does|did|can|could|"
                    r"would|will|should|shall|may|might|have|has|had|isn't|aren't|don't|doesn't|won't|wouldn't|"
                    r"any (?:ideas|suggestions|tips|thoughts))\b", re.I)
_REQUEST = re.compile(r"^(?:please|kindly|can you|could you|would you|will you|help me|i need (?:your )?help|"
                      r"i(?:'d| would) like (?:you|some help|help|advice|suggestions|tips)|i want you to|"
                      r"i(?:'m| am) (?:wondering|curious|looking for (?:advice|help|suggestions|tips|ideas))|"
                      r"let me know|tell me|show me|give me|write|draft|create|generate|explain|suggest|recommend|"
                      r"list|summari[sz]e|rewrite|translate|provide|outline|make|design|plan|describe|compare|"
                      r"check|review|fix|calculate|find)\b", re.I)
_FIRST_PERSON_FACT = re.compile(r"\b(?:i'm|i am|i've|i have|i had|i was|i got|i use|i'm using|i started|i finished|"
                                r"i moved|i live|i work|my [a-z]+ (?:is|are|was|has|reached|includes)|we're|we have|"
                                r"our [a-z]+ (?:is|are|was|has))\b", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORDISH = re.compile(r"[A-Za-z]{2,}")


def clean(content: str) -> str:
    t = _PREFIX.sub("", content or "", count=1)
    return _TRAILER.sub("", t).strip()


def sentence_act(s: str) -> Optional[str]:
    s = s.strip().strip('"').strip()
    if len(_WORDISH.findall(s)) < 2:
        return None
    act = "request" if _REQUEST.match(s) else ("question" if s.endswith("?") or _QWORD.match(s) else "assertion")
    if act != "assertion" and _FIRST_PERSON_FACT.search(s):
        return "mixed"                 # "I'm working on X with a deadline of May 1, can you help ...?"
    return act


def message_act(content: str) -> str:
    t = clean(content)
    if len(t) >= 1200 and len(_SPEAKER_LINE.findall(_FENCE.sub(" ", t))) >= 3:
        return "pasted"
    if _ANNOUNCE.search(t[:300]) and len(t) >= 600:
        return "pasted"
    body = _FENCE.sub(" ", t)
    acts = [a for a in (sentence_act(s) for s in _SENT.split(body)) if a]
    if not acts:
        return "request"
    if "mixed" in acts or "assertion" in acts:
        return "assertion" if all(a == "assertion" for a in acts) else "mixed"
    return "question" if acts.count("question") >= acts.count("request") else "request"


NON_ASSERTION = {"question", "request", "pasted"}


# ------------------------------------------------------------------------------------------------ numbered names
SEQ_NOUNS = ("sprint", "phase", "week", "chapter", "module", "season", "episode", "level", "round", "milestone",
             "iteration", "lesson", "unit", "volume", "draft", "quarter", "stage", "act", "book", "part", "session",
             "assignment", "lab", "task", "test", "exam", "day", "grade", "semester", "term", "year", "q")
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}
_NOUNS = "|".join(sorted((n for n in SEQ_NOUNS if n != "q"), key=len, reverse=True))
_NUMBERED = re.compile(r"\b(" + _NOUNS + r")s?[ _\-#]?(\d{1,2})\b|\b(q)([1-4])\b", re.I)
_ORDINAL = re.compile(r"\b(" + "|".join(ORDINALS) + r")[ _\-]+(" + _NOUNS + r")\b", re.I)
# "year 2024" and "day 15" in dates are not names: a 4-digit or a day-of-month after "day" in a date is excluded by
# the 1-2 digit limit and by requiring the noun to be the memory's topic (below).


def numbered_names(text: str) -> set[tuple[str, int]]:
    out = set()
    for m in _NUMBERED.finditer(text or ""):
        noun, num = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        out.add((noun.lower(), int(num)))
    for m in _ORDINAL.finditer(text or ""):
        out.add((m.group(2).lower(), ORDINALS[m.group(1).lower()]))
    return out


def _has_word(text: str, noun: str) -> bool:
    return re.search(r"\b" + re.escape(noun) + r"s?\b", text or "", re.I) is not None


def identity_keeps(noun: str, num: int, fields: Iterable[str]) -> bool:
    """Do the identity fields (subject, slot, tags) name the numbered thing ("sprint_1", "sprint 1", "first
    sprint", "q3")?"""
    s = " ".join(f for f in fields if f)
    if any(n == noun and k == num for n, k in numbered_names(s.replace("_", " ").replace("|", " "))):
        return True
    return False


def number_drop(mem: dict, evidence_texts: list[str]) -> Optional[dict]:
    """None when the memory is not about a numbered thing; else which names it is about and whether its identity
    fields keep them. A memory is about (noun, n) when its user evidence names it and the noun appears in the
    memory's text, slot or tags."""
    names = set()
    for t in evidence_texts:
        names |= numbered_names(t)
    if not names:
        return None
    ident = [mem.get("subject") or "", mem.get("slot") or "", " ".join(mem.get("tags") or [])]
    topic = " ".join([mem.get("text") or ""] + ident).replace("_", " ")
    rel = sorted((n, k) for n, k in names if _has_word(topic, n) and not (n == "year" or n == "day" and k > 7))
    if not rel:
        return None
    kept = [x for x in rel if identity_keeps(x[0], x[1], ident)]
    in_text = [x for x in rel if x in numbered_names(mem.get("text") or "")]
    return {"names": rel, "identity_keeps": bool(kept), "text_keeps": bool(in_text)}


# ------------------------------------------------------------------------------------------------ attribution
_TOK = re.compile(r"\b(?:\d[\d,.:]*\d|\d)\b|(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z\-]{2,}\b")


def content_tokens(text: str, ignore: set[str]) -> set[str]:
    """Numbers and capitalised words not starting the sentence: the values a memory could have taken from someone."""
    out = set()
    for m in _TOK.finditer(text or ""):
        tok = m.group(0)
        if tok.lower() in ignore:
            continue
        out.add(tok)
    return out


def assistant_sourced(mem_text: str, user_texts: list[str], assistant_texts: list[str], ignore: set[str]) -> list:
    """Tokens of the memory that no cited user message contains but an assistant message of the same Adds does."""
    u = " ".join(user_texts).lower()
    a = " ".join(assistant_texts).lower()
    out = []
    for tok in sorted(content_tokens(mem_text, ignore)):
        t = tok.lower()
        if t not in u and t in a:
            out.append(tok)
    return out
