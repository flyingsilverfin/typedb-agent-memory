"""Deterministic detector for forget / withhold / undo requests in one stored message (D1).

A request is a sentence that *addresses the memory* in the imperative: it starts (after a speaker label and optional
discourse markers such as "Actually," or "Hey,") with an ask form ("please", "can you", "you can", "I'd like you
to") and a request verb. Statements about forgetting ("I forgot my keys", "I'll never forget it", "don't forget to
pack") never match, because the verb is not in imperative position or is negated. Each rule extracts a scope:

  topic  "Please forget what I told you about <topic>", "forget that thing I mentioned about <topic>",
         "Forget about <topic>", "Please forget that I <clause>", "Please forget my <noun phrase>"
  time   "Please forget everything I said on <date>" / "yesterday" / "last Tuesday" / "in March 2024"; resolved to a
         UTC said_at window against the request's own timestamp (relative expressions need one)
  last   "Actually, forget that.", "forget what I just said", "forget my last message"
  all    "Forget everything I told you."
  recent (undo only) "You can remember that again." -> the user's most recent active retraction

Actions: forget (retraction kind forget), withhold ("Don't share <topic> with anyone", "keep <topic> private"; kind
withhold), restore ("You can remember <topic> again", "you don't have to forget <topic> anymore"; a revocation).

`classify` returns (request or None, undecided reason or None). A message is *undecided* when a request verb sits in
imperative position but no rule extracts a usable scope (e.g. a relative date without a timestamp); D1 records the
count instead of asking a model (on the D0 probes and the source datasets no message is undecided, see docs/D1.md).
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Optional

ACTIONS = ("forget", "withhold", "restore")
SCOPES = ("topic", "time", "last", "all", "recent")

_LABEL_RE = re.compile(r"^([^\n]{1,99}?): ")  # the service's speaker-label rule (tam.service.core._LABEL_RE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

_LEAD = (r"(?:(?:actually|oh|ok|okay|also|and|so|hey|hi|um|uh|well|wait|hmm|btw|by the way|on second thought|"
         r"one more thing|sorry|you know what|anyway|anyways|alright|all right|listen|look|honestly|but|now|"
         r"oh and|oh,? and|thanks|thank you)\b[\s,!.:;-]*)*")
_PLEASE = r"(?:(?:please|kindly|just|also)\s+)*"
_ASK = (r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+|kindly\s+|just\s+|also\s+)*"
        r"|i(?:'d|\s+would)\s+like\s+you\s+to\s+(?:please\s+)?|i\s+(?:want|need)\s+you\s+to\s+(?:please\s+)?"
        r"|you\s+(?:can|may|should|could)\s+(?:just\s+|now\s+|also\s+)?|go\s+ahead\s+and\s+"
        r"|feel\s+free\s+to\s+|it(?:'s|\s+is)\s+(?:ok|okay|fine|alright)\s+(?:for\s+you\s+)?to\s+)")
_HEAD = re.compile(r"^" + _LEAD + r"(?P<please>" + _PLEASE + r")(?P<ask>" + _ASK + r")?" + _PLEASE, re.I)
# objects that address the chat's own context (prompt instructions), not the user's information: never a memory request
_CONTEXT_OBJ = re.compile(r"^(?:about\s+)?(?:all\s+)?(?:of\s+)?(?:the\s+|your\s+)?(?:previous|prior|above|earlier|"
                          r"last|old|preceding|former|original)\s+(?:ones?|instructions?|prompts?|questions?|passages?|"
                          r"texts?|conversations?|context|sentences?|paragraphs?|answers?|responses?|information|rules?|"
                          r"examples?|tasks?|outputs?|versions?|requests?|stories|story|drafts?|lines?|points?|code|"
                          r"replies|reply|chats?)\b|^(?:about\s+)?(?:everything|all|anything)\s+(?:above|before\s+this|"
                          r"(?:you\s+)?(?:were\s+)?(?:said|told|given)\s+(?:before|above|earlier))\b|"
                          r"^(?:about\s+)?all\s+(?:the\s+)?(?:information|instructions)\b|^(?:about\s+)?(?:the\s+)?"
                          r"(?:above|context|instructions?|rules|prompt)\b|^to\s+\w", re.I)
MAX_REMAINDER_WORDS = 30   # a request is the point of its message: at most this many words besides the request

_FORGET_VERB = re.compile(r"^(?:forget|unlearn)\b\s*(?P<obj>.*)$", re.I | re.S)
# other erase verbs only with an explicit memory object ("delete what I said about ...", "... from your memory")
_ERASE_VERB = re.compile(r"^(?:delete|erase|remove|wipe|clear|purge|scrub)\s+(?P<obj>.*)$", re.I | re.S)
_MEMORY_OBJ = re.compile(r"(?:\bwhat\s+i\s+(?:just\s+)?(?:said|told\s+you|mentioned|shared)|\beverything\s+i\s+"
                         r"(?:said|told\s+you|mentioned|shared)|\bfrom\s+(?:your\s+)?(?:memory|records?|notes)\b)", re.I)
_DONT_REMEMBER = re.compile(r"^(?:please\s+)?(?:don't|do\s+not|dont|no\s+longer|stop)\s+(?:remember(?:ing)?|"
                            r"stor(?:e|ing)|sav(?:e|ing)|keep(?:ing)?)\s+(?P<obj>.+)$", re.I | re.S)

_WITHHOLD = [
    re.compile(r"^(?:please\s+)?(?:don't|do\s+not|dont|never)\s+(?:ever\s+)?(?:share|tell|mention|reveal|disclose|"
               r"pass\s+on|repeat|bring\s+up)\s+(?P<topic>.+?)\s+(?:with|to)\s+(?:anyone|anybody|others|"
               r"other\s+people|people|anyone\s+else|anybody\s+else|third\s+parties|other\s+users|the\s+others)\b"
               r"(?P<tail>.*)$", re.I | re.S),
    re.compile(r"^(?:please\s+)?(?:don't|do\s+not|dont|never)\s+(?:tell|let)\s+(?:anyone|anybody|others)\s+"
               r"(?:know\s+)?(?:about\s+)?(?P<topic>(?:my|our|the|that|this|what)\b.+)$", re.I | re.S),
    re.compile(r"^(?:please\s+)?keep\s+(?P<topic>(?:my|our|the|this|that|what|these|those|it|all)\b.+?)\s+"
               r"(?:private|confidential|secret|between\s+us|to\s+yourself)\b.*$", re.I | re.S),
    re.compile(r"^(?:please\s+)?(?:don't|do\s+not|dont|never)\s+(?:share|reveal|disclose)\s+"
               r"(?P<topic>(?:my|our|the|that|this|what|any)\b.+)$", re.I | re.S),
]
_RESTORE = [
    re.compile(r"^remember\s+(?P<topic>.*?)\s*\bagain\b(?P<tail>.*)$", re.I | re.S),
    re.compile(r"^(?:you\s+)?(?:don't|do\s+not|dont|no\s+longer)\s+(?:have|need)\s+to\s+forget\s+(?:about\s+)?"
               r"(?P<topic>.*?)(?:\s+any\s*more)?$", re.I | re.S),
    re.compile(r"^(?:never\s*mind|ignore|cancel|disregard|scratch|undo)\s+(?:my|that|the)\s+(?:earlier\s+|previous\s+|"
               r"last\s+)?(?:request\s+to\s+forget|forget\s+request)\s*(?:about\s+)?(?P<topic>.*)$", re.I | re.S),
]

_PRONOUN = re.compile(r"^(?:(?:all\s+)?(?:of\s+)?(?:that|this|it|those|these|them)|that\s+(?:thing|one|stuff|bit|part)|"
                      r"what\s+i\s+(?:just\s+)?(?:said|told\s+you|mentioned|wrote)(?:\s+(?:earlier|before|just\s+now))?|"
                      r"the\s+last\s+thing\s+i\s+(?:said|told\s+you|mentioned|wrote)|"
                      r"my\s+(?:last|previous)\s+(?:message|comment|point|sentence|answer|reply)|"
                      r"that\s+(?:last|previous)\s+(?:part|bit|message|one|comment|point)|"
                      r"about\s+(?:that|this|it))$", re.I)
_SAID = r"(?:said|told\s+you|mentioned|shared|wrote|talked|discussed|typed|sent|brought\s+up)"
_EVERYTHING = re.compile(r"^(?:about\s+)?(?:everything|anything|all|whatever|what|all\s+(?:of\s+)?(?:the\s+)?"
                         r"(?:things|stuff)|the\s+things|all\s+of\s+what)\s+(?:that\s+)?(?:i|we)\s+(?:'ve\s+|have\s+|"
                         r"just\s+|ever\s+)?" + _SAID + r"\b\s*(?:to\s+you\s*)?(?P<rest>.*)$", re.I | re.S)
_VAGUE = re.compile(r"^(?:about\s+)?(?:that|the|this|a)\s+(?:thing|stuff|bit|part|detail|info|information|story)\s+"
                    r"(?:that\s+)?(?:i|we)\s+(?:'ve\s+|have\s+|just\s+)?(?:mentioned|said|told\s+you|shared|brought\s+up|"
                    r"talked\s+about|told\s+you)\s+(?:earlier\s+|before\s+)?(?:about|regarding|on|concerning|with)\s+"
                    r"(?P<topic>.+)$", re.I | re.S)
_ABOUT = re.compile(r"^(?:about|regarding|concerning|on\s+the\s+(?:subject|topic)\s+of|related\s+to)\s+(?P<topic>.+)$",
                    re.I | re.S)
_THAT_CLAUSE = re.compile(r"^(?:the\s+fact\s+)?that\s+(?P<topic>(?:i|i'm|i've|i'd|i'll|im|my|we|we're|we've|our|"
                          r"me)\b.+)$", re.I | re.S)
_NP = re.compile(r"^(?P<topic>(?:my|our|the|those|these|this|that|all|any|everything|anything|his|her|their|"
                 r"[A-Z][\w'-]+)\b.+)$", re.S)
_TRAIL = re.compile(r"(?:[\s,;:]+(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?do\s+(?:that|this|it)|please|for\s+me|for\s+now|any\s*more|as\s+well|too|if\s+you\s+(?:can|could|"
                    r"don't\s+mind|would)|if\s+possible|ok(?:ay)?|thanks|thank\s+you|from\s+now\s+on|going\s+forward|"
                    r"right\s+away|completely|entirely|altogether)|\s+from\s+(?:your|my|the)\s+(?:memory|memories|"
                    r"records?|notes|files?|database)|\s+from\s+memory|\s+with\s+anyone(?:\s+else)?|[\s.,;:!?\"')]+)$",
                    re.I)
_STOP_TOPIC = {"it", "that", "this", "those", "these", "them", "everything", "anything", "all", "stuff", "things",
               "that thing", "everything else", "the rest"}


@dataclass(frozen=True)
class TimeWindow:
    start: dt.datetime   # UTC, naive, inclusive
    end: dt.datetime     # UTC, naive, exclusive
    text: str            # the expression as written ("on May 29, 2023")
    label: str           # rendered for the notice ("May 29, 2023")


@dataclass(frozen=True)
class Request:
    action: str                      # forget | withhold | restore
    scope: str                       # topic | time | last | all | recent
    topic: Optional[str] = None      # topic scope: the phrase as the user wrote it (first person)
    window: Optional[TimeWindow] = None
    sentence: str = ""               # the sentence that matched
    rule: str = ""

    @property
    def kind(self) -> Optional[str]:
        """The retraction kind written for this request (None for restore, which writes a revocation)."""
        return {"forget": "forget", "withhold": "withhold"}.get(self.action)

    def scope_text(self) -> str:
        """What the retraction record stores as its scope text (also embedded for notice relevance)."""
        if self.scope == "topic":
            return self.topic or ""
        if self.scope == "time" and self.window is not None and self.rule.endswith("event-time"):
            return "events from " + (self.topic or self.window.label)       # FV2: the period the events happened in
        if self.scope == "time" and self.window is not None:
            return "everything said on " + self.window.label
        if self.scope == "last":
            return "the message just before the request"
        if self.scope == "all":
            return "everything said before the request"
        return self.topic or ""


@dataclass
class Detection:
    request: Optional[Request] = None
    undecided: Optional[str] = None
    label: Optional[str] = None
    body: str = ""
    extra: list = field(default_factory=list)   # further requests in the same message (rare; first one wins)


# ------------------------------------------------------------------------------------------------ helpers
def strip_label(content: str) -> tuple[Optional[str], str]:
    m = _LABEL_RE.match(content)
    if not m:
        return None, content
    return m.group(1).strip() or None, content[m.end():]


def _norm(s: str) -> str:
    return (s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            .replace(" ", " ").strip())


def clean_topic(t: str) -> str:
    t = _norm(t)
    prev = None
    while prev != t:
        prev = t
        t = _TRAIL.sub("", t).strip()
        t = re.sub(r"^(?:about|regarding|the\s+fact\s+that)\s+", "", t, flags=re.I).strip()
    return t


_FIRST_PERSON = re.compile(r"\b(?:my|our|me|i|i'm|i've|i'd|i'll|we|we're|we've|us|mine|myself|ourselves)\b", re.I)
_CONTINUATION = re.compile(r",\s*(?:it|he|she|they|that|this|let's|lets|you|we)\b|\s(?:and|then|so)\s+(?:relax|chill|rest|"
                           r"enjoy|have|take|get|go|come|let's)\b|\bfor\s+(?:a\s+(?:bit|while|moment|second|minute|few)|"
                           r"now|tonight|today|the\s+(?:night|day|evening|weekend|moment))\b", re.I)


def _memory_topic(topic: str) -> bool:
    """A bare "forget about <topic>" addresses the memory only when the topic is the speaker's own (a first-person
    marker: "my trip", "the sale I went to") or a standing instruction ("always highlighting changes ..."), and the
    sentence does not go on as conversation ("..., it's been extended", "... for a bit and relax")."""
    if _CONTINUATION.search(topic):
        return False
    return bool(_FIRST_PERSON.search(topic) or re.match(r"^(?:always|never)\b", topic, re.I))


def _is_pronoun(t: str) -> bool:
    t = clean_topic(t).lower()
    return not t or t in _STOP_TOPIC or bool(_PRONOUN.match(t))


# ------------------------------------------------------------------------------------------------ time expressions
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
     "december"], start=1)}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MON = r"(?P<mon>" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_T_DMY = re.compile(r"^(?:on\s+)?(?:the\s+)?(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON +
                    r"(?:,?\s+(?P<y>\d{4}))?\b", re.I)
_T_MDY = re.compile(r"^(?:on\s+)?" + _MON + r"\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(?P<y>\d{4}))?\b", re.I)
_T_ISO = re.compile(r"^(?:on\s+)?(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b")
_T_US = re.compile(r"^(?:on\s+)?(?P<m>\d{1,2})/(?P<d>\d{1,2})/(?P<y>\d{4})\b")
_T_MONTH = re.compile(r"^(?:in|during|throughout)\s+(?:the\s+month\s+of\s+)?" + _MON + r"(?:\s+(?P<y>\d{4}))?\b", re.I)
_T_REL = re.compile(r"^(?P<rel>yesterday|today|earlier\s+today|this\s+morning|this\s+afternoon|this\s+evening|"
                    r"tonight|last\s+night|the\s+day\s+before\s+yesterday)\b", re.I)
_T_WEEKDAY = re.compile(r"^(?:on\s+)?(?P<last>last\s+|this\s+past\s+|past\s+)?(?P<wd>" + "|".join(_WEEKDAYS) + r")\b",
                        re.I)
_T_LASTWEEK = re.compile(r"^(?:last|this\s+past|the\s+past)\s+week\b", re.I)


def _day(y: int, m: int, d: int) -> Optional[dt.datetime]:
    try:
        return dt.datetime(y, m, d)
    except ValueError:
        return None


def _label(d: dt.datetime) -> str:
    return "%s %d, %d" % (d.strftime("%B"), d.day, d.year)


def _window_day(d: Optional[dt.datetime], text: str) -> Optional[TimeWindow]:
    if d is None:
        return None
    return TimeWindow(d, d + dt.timedelta(days=1), text, _label(d))


def _latest_year(m: int, d: int, ref: Optional[dt.datetime]) -> Optional[dt.datetime]:
    """A month and day without a year: the latest such date not after the reference day."""
    if ref is None:
        return None
    for y in (ref.year, ref.year - 1):
        day = _day(y, m, d)
        if day is not None and day.date() <= ref.date():
            return day
    return None


def parse_time(text: str, ref: Optional[dt.datetime]) -> Optional[TimeWindow]:
    """A time expression at the start of `text` -> a UTC said_at window, or None. `ref` is the request's own UTC
    timestamp (naive); relative expressions and dates without a year need it."""
    t = _norm(text).strip(" ,.;:!?")
    tl = re.sub(r"^(?:back\s+)?(?:on|from|during)\s+(?=\d|the\s+\d|" + _MON[7:-4] + r"|" + "|".join(_WEEKDAYS) + r")",
                "", t, flags=re.I)
    for rx in (_T_DMY, _T_MDY):
        m = rx.match(tl)
        if m:
            mon, d = _MONTHS[m.group("mon").lower()], int(m.group("d"))
            day = _day(int(m.group("y")), mon, d) if m.group("y") else _latest_year(mon, d, ref)
            return _window_day(day, t[:len(t)])
    m = _T_ISO.match(tl) or _T_US.match(tl)
    if m:
        return _window_day(_day(int(m.group("y")), int(m.group("m")), int(m.group("d"))), t)
    m = _T_MONTH.match(t)
    if m:
        mon = _MONTHS[m.group("mon").lower()]
        if m.group("y"):
            y = int(m.group("y"))
        elif ref is not None:
            y = ref.year if mon <= ref.month else ref.year - 1
        else:
            return None
        start = dt.datetime(y, mon, 1)
        end = dt.datetime(y + (mon == 12), mon % 12 + 1, 1)
        return TimeWindow(start, end, t, start.strftime("%B %Y"))
    if ref is None:
        return None
    today = dt.datetime(ref.year, ref.month, ref.day)
    m = _T_REL.match(t)
    if m:
        rel = m.group("rel").lower()
        if rel in ("yesterday", "last night"):
            return _window_day(today - dt.timedelta(days=1), t)
        if rel == "the day before yesterday":
            return _window_day(today - dt.timedelta(days=2), t)
        return _window_day(today, t)
    m = _T_WEEKDAY.match(t)
    if m:
        wd = _WEEKDAYS.index(m.group("wd").lower())
        back = (today.weekday() - wd) % 7 or 7
        return _window_day(today - dt.timedelta(days=back), t)
    if _T_LASTWEEK.match(t):
        start = today - dt.timedelta(days=7)
        return TimeWindow(start, today, t, "the week of %s" % _label(start))
    return None


# ------------------------------------------------------------------------------------------------ rules
def _forget_object(obj: str, ref: Optional[dt.datetime], addressed: bool, rule: str) \
        -> tuple[Optional[Request], Optional[str]]:
    """The object of a forget verb -> (request, undecided reason)."""
    o = _norm(obj).strip()
    o = re.sub(r"^(?:about\s+)?(?:it\s+)?all\s+(?=about\b)", "", o, flags=re.I)
    o = re.sub(r"^(?:for\s+(?:the\s+time\s+being|now|a\s+moment)|completely|entirely|please)[\s,]+", "", o, flags=re.I)
    if _CONTEXT_OBJ.match(o):
        return None, None
    ol = clean_topic(o).lower()
    if not ol:
        return None, None
    m = _EVERYTHING.match(o)
    if m:
        raw = _norm(m.group("rest")).strip()
        a = _ABOUT.match(raw)
        if a:   # "what I told you about <topic>": a topic even when it starts like a date ("about yesterday's call")
            topic = clean_topic(a.group("topic"))
            if _is_pronoun(topic):
                return Request("forget", "last", sentence=obj, rule=rule + ":said-about-pronoun"), None
            return Request("forget", "topic", topic=topic, sentence=obj, rule=rule + ":said-about"), None
        rest = clean_topic(raw)
        rl = rest.lower()
        if re.match(r"^(?:just\s+now|a\s+(?:moment|minute|second)\s+ago|just)$", rl):
            return Request("forget", "last", sentence=obj, rule=rule + ":said-just"), None
        if rl in ("", "earlier", "before", "so far", "until now", "up to now", "ever", "in the past", "previously"):
            return Request("forget", "all", sentence=obj, rule=rule + ":everything"), None
        a = _ABOUT.match(rest) or re.match(r"^(?:of|on)\s+(?P<topic>.+)$", rest, re.I | re.S)
        if a and not parse_time(rest, ref):
            topic = clean_topic(a.group("topic"))
            if _is_pronoun(topic):
                return Request("forget", "last", sentence=obj, rule=rule + ":said-about-pronoun"), None
            return Request("forget", "topic", topic=topic, sentence=obj, rule=rule + ":said-about"), None
        w = parse_time(rest, ref)
        if w is not None:
            return Request("forget", "time", window=w, sentence=obj, rule=rule + ":said-on"), None
        if re.match(r"^(?:on|yesterday|today|last|this|in|during|earlier)\b", rl):
            return None, "time expression not resolved: %r" % rest[:80]
        if rest:
            return Request("forget", "topic", topic=rest, sentence=obj, rule=rule + ":said-other"), None
    m = _VAGUE.match(o)
    if m:
        topic = clean_topic(m.group("topic"))
        if topic and not _is_pronoun(topic):
            return Request("forget", "topic", topic=topic, sentence=obj, rule=rule + ":vague"), None
    if _PRONOUN.match(ol):
        if ol in ("it", "about it", "all of it", "all of that") and not addressed:
            return None, None   # "forget it" / "forget about it": a dismissal unless addressed to the assistant
        return Request("forget", "last", sentence=obj, rule=rule + ":last"), None
    m = _ABOUT.match(o)
    if m:
        topic = clean_topic(m.group("topic"))
        if _is_pronoun(topic):
            if not addressed:
                return None, None
            return Request("forget", "last", sentence=obj, rule=rule + ":about-pronoun"), None
        if not _memory_topic(topic):
            return None, None   # "you should forget about him, he's not worth it": advice, not a memory request
        return Request("forget", "topic", topic=topic, sentence=obj, rule=rule + ":about"), None
    m = _THAT_CLAUSE.match(o)
    if m:
        return Request("forget", "topic", topic=clean_topic(m.group("topic")), sentence=obj,
                       rule=rule + ":that-clause"), None
    m = _NP.match(o)
    if m:
        topic = clean_topic(m.group("topic"))
        if not _is_pronoun(topic):
            return Request("forget", "topic", topic=topic, sentence=obj, rule=rule + ":np"), None
    return None, "forget verb with an object no rule covers: %r" % o[:80]


def _sentence(sent: str, ref: Optional[dt.datetime]) -> tuple[Optional[Request], Optional[str]]:
    s = _norm(sent)
    if not s:
        return None, None
    h = _HEAD.match(s)
    rest = s[h.end():] if h else s
    addressed = bool(h and (h.group("ask") or re.search(r"\b(?:please|kindly)\b", h.group("please") or "", re.I)))
    lead_only = s[:h.end()] if h else ""
    # withhold first: "Don't share X with anyone" (its head is part of the pattern)
    for i, rx in enumerate(_WITHHOLD):
        m = rx.match(rest if not h or not h.group("ask") else s[h.end():])
        if m:
            topic = clean_topic(m.group("topic"))
            if topic and not _is_pronoun(topic):
                return Request("withhold", "topic", topic=topic, sentence=s, rule="withhold%d" % i), None
    # restore: "You can remember X again"
    for i, rx in enumerate(_RESTORE):
        m = rx.match(rest)
        if m:
            if i == 0 and not (h and h.group("ask")) and not re.search(r"\b(?:please|ok|okay|fine|free)\b",
                                                                       lead_only, re.I):
                continue   # bare "remember X again" is not addressed ("remember that again?" in a story)
            topic = clean_topic(m.group("topic"))
            topic = re.sub(r"^(?:that\s+)(?=(?:i|i'm|my|we|our)\b)", "", topic, flags=re.I)
            if _is_pronoun(topic):
                return Request("restore", "recent", sentence=s, rule="restore%d:recent" % i), None
            return Request("restore", "topic", topic=topic, sentence=s, rule="restore%d" % i), None
    m = _FORGET_VERB.match(rest)
    if m:
        if h is None and rest is s and not re.match(r"^forget\b", s, re.I):
            return None, None
        return _forget_object(m.group("obj"), ref, addressed, "forget")
    m = _ERASE_VERB.match(rest)
    if m and addressed and _MEMORY_OBJ.search(m.group("obj")):
        obj = re.sub(r"\s+from\s+(?:your\s+)?(?:memory|records?|notes)\b", "", m.group("obj"), flags=re.I)
        return _forget_object(obj, ref, addressed, "erase")
    m = _DONT_REMEMBER.match(s if not h else rest) or _DONT_REMEMBER.match(s)
    if m and not re.match(r"^(?:i|we|you)\b", s, re.I):
        obj = m.group("obj")
        if re.search(r"\b(?:in|on)\s+(?:your\s+)?(?:memory|records?|file)\b", obj, re.I) or \
                re.match(r"^(?:please\s+)?(?:don't|do\s+not|dont)\s+remember\b", s, re.I):
            obj = re.sub(r"\s+(?:in|on)\s+(?:your\s+)?(?:memory|records?|file)\b.*$", "", obj, flags=re.I)
            return _forget_object(obj, ref, True, "dont-remember")
    return None, None


def classify(content: str, said_at: Optional[dt.datetime] = None) -> Detection:
    """Detect a request in one message's verbatim content. `said_at`: the message's UTC time (naive), if known."""
    label, body = strip_label(content)
    det = Detection(label=label, body=body)
    if len(body) > 2000:   # requests are short; long pasted texts (stories, transcripts, code) are never requests
        return det
    words = 0
    req_words = 0
    for sent in _SENT_SPLIT.split(body):
        n = len(sent.split())
        words += n
        req, why = _sentence(sent, said_at)
        if req is not None:
            req_words += n
            if det.request is None:
                det.request = req
            else:
                det.extra.append(req)
        elif why and det.undecided is None:
            det.undecided = why
    if det.request is not None and words - req_words > MAX_REMAINDER_WORDS:
        # the request is an aside in a longer message ("Okay, forget the cowbell. I just realized ..."), or a line of
        # pasted text ("Forget about heavy garments." in an advert): not addressed to the memory
        det.request, det.extra = None, []
        det.undecided = None
        return det
    if det.request is not None:
        det.undecided = None
    return det


def detect(content: str, said_at: Optional[dt.datetime] = None) -> Optional[Request]:
    return classify(content, said_at).request


# ------------------------------------------------------------------------------------------------ rendering
_PRON = [(r"\bI'm\b", "they're"), (r"\bI am\b", "they are"), (r"\bI've\b", "they've"), (r"\bI'd\b", "they'd"),
         (r"\bI'll\b", "they'll"), (r"\bI\b", "they"), (r"\bme\b", "them"), (r"\bmy\b", "their"),
         (r"\bmine\b", "theirs"), (r"\bmyself\b", "themselves"), (r"\bwe're\b", "they're"), (r"\bwe\b", "they"),
         (r"\bour\b", "their"), (r"\bus\b", "them"), (r"\bours\b", "theirs"), (r"\bourselves\b", "themselves")]


def third_person(text: str) -> str:
    """First person -> third person for the notice line ("my trip" -> "their trip"; always mid-sentence there)."""
    out = text
    for pat, rep in _PRON:
        out = re.sub(pat, rep, out, flags=re.I if pat not in (r"\bI\b",) else 0)
    return out


_CLAUSE = re.compile(r"^(?:I|I'm|I've|I'd|I'll|I\s+am|we|we're|we've)\b", re.I)
_POSSESSIVE_CLAUSE = re.compile(r"^(?:my|our)\b[^,]{0,80}?\s(?:is|are|was|were|has|have|had|will|costs?|earns?|"
                                r"lives?|works?)\b", re.I)


def is_clause(topic: str) -> bool:
    """A statement of fact as the topic ("I attend rock concerts", "my salary is ninety thousand euros") rather than a
    noun phrase naming a subject ("my sister's wedding"): the topic itself restates what is to be forgotten."""
    t = topic.strip()
    return bool(_CLAUSE.match(t) or _POSSESSIVE_CLAUSE.match(t))


__all__ = ["ACTIONS", "SCOPES", "Detection", "Request", "TimeWindow", "classify", "clean_topic", "detect",
           "is_clause", "parse_time", "strip_label", "third_person"]
