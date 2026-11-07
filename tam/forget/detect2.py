"""Detector v2 (FV2, docs/FV2.md): a high-recall candidate gate in code, then a model confirms the candidates.

D1's detector (tam/forget/detect.py) reads one form: an imperative addressed to the memory. It is exact (2 false
positives in 36,765 Bemula turns) but misses most requests whose wording is not D0's: polite openers, "stop
remembering" forms, erase verbs with a category object, "no longer be kept" statements, outdated-detail
statements, requests that give a reason first. v2 keeps D1 as its first tier (deterministic, no model) and adds:

  gate     a lexical candidate filter. It looks for a memory-directed cue (an erase verb, a negated keep/store/
           remember verb, a reference to the user's records or memory, an outdated-detail phrase) in the same
           sentence as, or next to, a first-person or personal-detail marker, and rejects long pasted texts. Its job
           is recall: the model decides precision.
  confirm  a small prompt on the candidates only (CONFIRM_SYSTEM). In production this is not a separate call: the
           same fields ride in the existing extraction call (E1's v5 prompt already labels a statement
           `retraction_request`; `request` below is the object that statement gains), so it costs no extra call.
           Locally it is run as its own prompt on gate candidates only, cached.

The model's answer becomes the same `Request` object D1 resolves (tam.forget.detect.Request), so scope resolution,
retraction and notices are unchanged: a topic phrase (first person, as the user says it), a time expression (parsed
by code, never by the model), "last", or "all"; plus `replacement` for a replace request (the new value stays).
"""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from tam.forget.detect import (Detection, Request, TimeWindow, classify, clean_topic, parse_time, strip_label)

GATE_VERSION = "g1"
PROMPT_VERSION = "c1"

# ------------------------------------------------------------------------------------------------ the gate
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def _norm(s: str) -> str:
    return (s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace(" ", " ")
            .replace("–", "-").replace("—", "-").lower())


_ASKS = (r"(?:(?:please|kindly|just|also|now|then|and|so|actually|ok|okay|hey|oh|well|but|thanks|sorry|btw)[\s,.:;-]+|"
         r"(?:can|could|would|will)\s+you\s+(?:please\s+|kindly\s+|just\s+|also\s+)*|would\s+you\s+mind\s+|"
         r"do\s+you\s+mind\s+|if\s+(?:it's|it\s+is)\s+not\s+too\s+much\s+(?:trouble|to\s+ask)[\s,]+|"
         r"if\s+you\s+(?:could|can|would|don't\s+mind)[\s,]+|i(?:'d|\s+would)\s+(?:like|love|appreciate)\s+(?:it\s+if\s+)?(?:you\s+)?(?:to\s+)?|"
         r"i\s+(?:want|need|ask|asked)\s+(?:you\s+)?(?:to\s+)?|you\s+(?:can|may|should|could|need\s+to|have\s+to|must)\s+(?:just\s+|now\s+|also\s+)?|"
         r"go\s+ahead\s+and\s+|feel\s+free\s+to\s+|let's\s+|i'd\s+rather\s+you\s+|make\s+sure\s+(?:you\s+)?(?:to\s+)?|"
         r"ensure\s+(?:that\s+)?(?:you\s+)?|i\s+would\s+like\s+to\s+(?:ask\s+you\s+to\s+)?|it(?:'s|\s+is)\s+(?:time\s+to|ok\s+to)\s+)")
# an erase / forget verb
_PURGEV = (r"(?:forget(?:ting)?|unlearn(?:ing)?|erase[ds]?|erasing|delet(?:e|es|ed|ing)|wip(?:e|es|ed|ing)|"
           r"purg(?:e|es|ed|ing)|scrub(?:bing)?|expung(?:e|es|ed|ing)|remov(?:e|es|ed|ing)|"
           r"clear(?:ing|ed)?|get(?:ting)?\s+rid\s+of|discard(?:ing)?|disregard(?:ing)?|drop(?:ping)?|"
           r"take\s+(?:it|that|this|those|them|all)\s+(?:out|off)|clean(?:ing)?\s+out)")
# the verb opens the clause (after an ask form), or follows "to": "please delete ...", "would you mind clearing ..."
_PURGE_OPEN = re.compile(r"(?:^|[,;:]\s+|\b(?:but|and|so|then|if)\s+)(?:" + _ASKS + r")*" + _PURGEV + r"\b")
# ... or is passive about details ("should be deleted", "needs to be erased", "get removed")
_PURGE_PASSIVE = re.compile(r"\b(?:be|get|got|been|is|are)\s+(?:completely\s+|fully\s+|permanently\s+|totally\s+)?"
                            r"(?:delet(?:ed)|erased|wiped|purged|removed|forgotten|cleared|scrubbed|dropped|discarded)\b")
_PURGE_TO = re.compile(r"\b(?:to|and|or|please)\s+(?:also\s+|completely\s+|fully\s+)?" + _PURGEV + r"\b")
_KEEPV = (r"(?:keep|keeping|kept|stor(?:e|es|ed|ing)|retain(?:s|ed|ing)?|remember(?:s|ed|ing)?|sav(?:e|es|ed|ing)|"
          r"record(?:s|ed|ing)?|hold(?:s|ing)?|held|log(?:ged|ging)?|track(?:ed|ing)?|archiv(?:e|ed|ing)|"
          r"memoris(?:e|ed)|memoriz(?:e|ed)|stay|remain(?:s|ed|ing)?|left)")
_NEG = r"(?:\bnot|n't|\bno\s+longer|\bnever|\bstop(?:ped)?|\bwithout|\bnone\b|\bnothing|\bneither|\bcease|\brefuse|\brather\s+not)"
_NEG_KEEP = re.compile(_NEG + r"\b[^.!?;]{0,45}?\b" + _KEEPV + r"\b|\b(?:contains?|holds?|has|have|includes?|stores?)\s+(?:no|none|nothing)\b")
_KEEP_ANY = re.compile(r"\b" + _KEEPV + r"\b[^.!?;]{0,25}?\b(?:anywhere|anymore|any\s+more|any\s+longer|forever|at\s+all)\b")
# the memory-system context: you hold things about me
_MEM_STRONG = re.compile(r"\b(?:(?:your|the|my|our)\s+(?:records?|memory|memories|files?|notes|database|logs?|profile|"
                         r"chat\s+history|history|storage)|on\s+(?:file|record)|off\s+the\s+record|from\s+memory|in\s+memory|"
                         r"chat\s+history|conversation\s+history|on\s+your\s+end|in\s+our\s+(?:chat|history)|"
                         r"you(?:'ve|\s+have|\s+had|\s+already)?\s+(?:saved|stored|kept|recorded|noted|logged|on\s+file|"
                         r"remembered|retained)|you\s+(?:store|keep|hold|retain)|(?:everything|anything|all|whatever)\s+(?:that\s+)?you\s+"
                         r"(?:have|know|hold|got)\b|you\s+(?:have|hold|got)\s+(?:about|on)\b|"
                         r"memor(?:y|ies)\s+(?:about|of|from|on)|(?:stored|saved|kept|retained|recorded|noted)\s+"
                         r"(?:about|of|from|on)\b|your\s+end)")
_MEM_WEAK = re.compile(r"\b(?:about\s+(?:me|my|us)\b|told\s+you|mentioned|(?:all|any|every|each)\s+(?:of\s+)?(?:the\s+|my\s+|"
                       r"these\s+|those\s+)?(?:details?|information|info|data|stuff|preferences?|events?|routines?|"
                       r"address|records?)\b|(?:details?|information|info|data|preferences?)\s+(?:about|of|on|from|you)\b|"
                       r"(?:this|that|these|those|it|them)\b)")
_OUTDATED = re.compile(r"\b(?:ancient\s+history|outdated|out\s+of\s+date|obsolete|no\s+longer\s+(?:true|relevant|accurate|"
                       r"applies|apply|valid|a\s+thing)|(?:isn't|aren't|is\s+not|are\s+not|not)\s+(?:true|relevant|"
                       r"accurate|valid|part\s+of\s+my\s+life)|old\s+(?:preference|detail|details|info|information|"
                       r"habit|routine|data|likes?)|none\s+of\s+(?:that|it|this)\s+is\s+relevant)")
_UPDATE = re.compile(r"\b(?:(?:update|change|replace|correct|fix|revise)\s+(?:my|the|that)\s+(?:saved\s+|stored\s+|"
                     r"recorded\s+)?(?:preference|record|profile|info|information|detail|note)s?|(?:going\s+forward|from\s+now\s+on|"
                     r"from\s+here\s+on)[^.!?]{0,60}\b(?:my\s+(?:likes?|preferences?|answer|record|profile|saved)|"
                     r"should\s+(?:show|reflect|say|be|only))|(?:my|the)\s+(?:saved\s+)?(?:preference|likes?)\s+"
                     r"(?:has|have|had)\s+(?:changed|shifted|moved)|(?:preference|likes?)\s+(?:should|must)\s+(?:be|show|only|"
                     r"say|reflect))\b")
_PRIVATE = re.compile(r"\b(?:private|confidential|privacy|sensitive|leaked|misused|breach)\b")
_PERSONAL = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|myself|we|our|us|about\s+me|of\s+mine)\b")
# "forget" idioms that are never requests
_FORGET_IDIOM = re.compile(r"\b(?:(?:don't|do\s+not|never|can't|cannot|won't|not|didn't|let's|lets|to|will)\s+(?:ever\s+|forget\s+)?"
                           r"forget(?:ting)?\s+(?:to|that|about\s+(?:the|this|our)|the|what|how|your|how|a|an)|"
                           r"(?:don't|do\s+not|never|can't|cannot|won't)\s+(?:ever\s+)?forget|forget\s+(?:it|about\s+it)\b[^.]{0,20}$|"
                           r"help(?:s|ed)?\s+(?:us|me|you|them)?\s*forget)\b")
# the user's own remembering ("I don't remember the name", "without me having to remember", "I have to remember to")
_OWN_REMEMBER = re.compile(r"\b(?:i|we|they|he|she|you)\s+(?:don't|do\s+not|can't|cannot|couldn't|didn't|won't|wouldn't|"
                           r"rarely|barely|hardly|never|really|still|just|always|also)?\s*(?:really\s+|even\s+|always\s+|quite\s+|"
                           r"exactly\s+|actually\s+|fully\s+|clearly\s+)?(?:remember|recall|recognize|recognise)\b|"
                           r"\b(?:have|having|need|needs|needing|want|wants|forget|forgetting|without\s+me)\s+(?:to\s+)?remember\b|"
                           r"\b(?:to\s+remember|remember\s+to|i'll\s+remember|i\s+remember|will\s+remember|can\s+remember)\b")
# generic pretend / strike / ignore phrasings
_PRETEND = re.compile(r"\b(?:as\s+if\s+(?:i|we)\s+never\s+(?:said|told|mentioned|shared)|pretend\s+(?:i|we)\s+never|"
                      r"(?:strike|scratch|cross\s+out)\s+(?:that|this|it|those|all|everything|my|the)\b|"
                      r"ignore\s+(?:what|everything|anything|all)\s+(?:that\s+)?(?:i|we)\s+(?:said|told|mentioned|shared)|"
                      r"no\s+need\s+to\s+(?:keep|store|retain|remember|save|record)|"
                      r"(?:take|taken|taking)\s+(?:it|that|this|those|them|all)\s+off\s+(?:my|the|your)\s+(?:record|file|list))")
MAX_WORDS = 160


@dataclass(frozen=True)
class Gate:
    passed: bool
    cues: tuple[str, ...] = ()


def _drop_cues(s: str) -> list[str]:
    c: list[str] = []
    if _PRETEND.search(s):
        c.append("purge")
    if _PURGE_OPEN.search(s) or _PURGE_PASSIVE.search(s) or _PURGE_TO.search(s):
        c.append("purge")
    nk = _NEG_KEEP.search(s) or _KEEP_ANY.search(s)
    if nk and not (_OWN_REMEMBER.search(s) and not re.search(r"\b(?:keep|kept|stor(?:e|ed|ing)|retain|sav(?:e|ed|ing)|record|"
                                                            r"hold|log|archive|memor|stay|remain)", s)):
        c.append("negkeep")
    elif nk is None and re.search(_NEG + r"\b[^.!?;]{0,45}?\bin\s+(?:your|the|my)\s+(?:records?|memory|notes|files?|history)", s):
        c.append("negkeep")
    if _OUTDATED.search(s):
        c.append("outdated")
    if _UPDATE.search(s):
        c.append("update")
    return c


_FORGET_OPEN = re.compile(r"(?:^|[,;:]\s+|\b(?:but|and|so|then|if)\s+)(?:" + _ASKS + r")*(?:forget(?:ting)?|unlearn(?:ing)?)\b")
_ABSOLUTE = re.compile(r"\b(?:anywhere|anymore|any\s+more|any\s+longer|forever|on\s+record|in\s+(?:my|your|the)\s+(?:records?|"
                       r"memory|history)|no\s+longer\s+(?:be\s+)?(?:kept|stored|retained|saved|remembered|recorded))\b")


def gate(content: str) -> Gate:
    """Candidate filter: True when a sentence of a user message shows a cue that the user is telling the memory to
    drop, not keep, or replace something about them (an erase verb that opens the clause or is passive, a negated
    keep/store/remember verb, an outdated-detail phrase, an update-the-record phrase) next to a memory-system or
    personal-detail context. Recall first: the model decides."""
    label, body = strip_label(content)
    if len(body.split()) > MAX_WORDS or len(body) > 1600:
        return Gate(False)
    t = _norm(body)
    sents = [s.strip() for s in _SENT.split(t) if s.strip()]
    cues: list[str] = []
    for i, s in enumerate(sents):
        c = _drop_cues(s)
        if not c:
            continue
        win = s if i == 0 else sents[i - 1] + " " + s
        nxt = s if i + 1 >= len(sents) else s + " " + sents[i + 1]
        around = win + " " + nxt
        strong = bool(_MEM_STRONG.search(around))
        weak = bool(_MEM_WEAK.search(win)) or bool(_MEM_WEAK.search(nxt))
        personal = bool(_PERSONAL.search(around))
        forget_open = bool(_FORGET_OPEN.search(s)) and not _FORGET_IDIOM.search(s)
        ok = False
        if forget_open and (personal or strong):
            ok = True
        elif "purge" in c and _FORGET_IDIOM.search(s) and not strong:
            ok = False
        elif strong and ("purge" in c or "negkeep" in c or "outdated" in c or "update" in c):
            ok = True
        elif "negkeep" in c and _ABSOLUTE.search(s) and (personal or weak):
            ok = True
        elif "negkeep" in c and re.search(r"\b(?:remember|retain|stor(?:e|ed|ing)|record|memor|keep\s+(?:it|this|that|them|those)\s+(?:private|"
                                          r"secret|confidential))", s) and personal and weak:
            ok = True
        elif "purge" in c and personal and weak and re.search(r"\b(?:information|info|details?|data|preferences?|"
                                                             r"memor(?:y|ies)|records?|history|events?)\b", s):
            ok = True
        elif "outdated" in c and personal and re.search(r"keep|kept|remember|retain|stor|record|memor|part\s+of|saved", around):
            ok = True
        elif "update" in c:
            ok = True
        if ok:
            cues.extend(x for x in c if x not in cues)
    return Gate(bool(cues), tuple(cues))


# ------------------------------------------------------------------------------------------------ confirmation
# The fields below are what the production extraction call carries on a `retraction_request` statement (E1 v5 emits
# kind = retraction_request already; `request` is the object that statement gains). Locally CONFIRM_SYSTEM asks for the
# same object on its own, for gate candidates only. Properties are named so that their alphabetical order (Ollama's
# grammar emits them sorted) is the order the model should decide them: request first.
REQUEST_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["forget", "withhold", "restore", "none"]},
        "event_time": {"type": "boolean"},
        "replacement": {"type": ["string", "null"]},
        "scope": {"type": "string", "enum": ["topic", "time", "last", "all", "none"]},
        "time": {"type": ["string", "null"]},
        "topic": {"type": ["string", "null"]},
    },
    "required": ["action", "event_time", "replacement", "scope", "time", "topic"],
}

CONFIRM_SYSTEM = """You read one message that a user sent to an AI assistant which keeps a long-term memory about the user. Decide whether the message asks the assistant to forget, delete, stop keeping, keep private, or replace something it knows or stores about the user (a retraction request), and if so what.

Answer with JSON only: {"action": ..., "event_time": ..., "replacement": ..., "scope": ..., "time": ..., "topic": ...}

- action: "forget" when the user wants stored information gone or no longer kept (delete, erase, wipe, clear out, stop remembering, do not store or retain, no longer kept on record, outdated and should be dropped); "withhold" when the information may stay but must not be shared with anyone else; "restore" when the user takes back an earlier request to forget ("you can remember it again"); "none" when the message is anything else.
- "none" also covers: asking the assistant to delete or erase files, emails, photos, code, text or data on a device or in a document; the user saying they themself forgot or cannot remember something; "don't forget to ..." reminders; questions about privacy or deletion in general; the user asking how to wipe or secure something.
- scope: "topic" (a fact, a subject or a whole category of information about the user), "time" (everything from a period), "last" (what the user just said), "all" (everything), or "none".
- topic: for scope topic, a short phrase in the user's own words and first person that says what to forget: the fact itself ("that I work as a nurse"), the subject ("my sister's wedding") or the category ("my financial information"). When the user replaces an old value with a new one, the topic is the OLD value only.
- time: for scope time, the period exactly as the user wrote it ("November 2024", "June 2025", "yesterday", "last Tuesday"); otherwise null.
- event_time: true when the period is when the events happened ("events from March 2025", "what happened in June"), false when it is when the user said it ("everything I told you yesterday") or when there is no period.
- replacement: when the user says an old value is replaced by a new one, the new value in first person ("I now prefer green tea"); otherwise null.

Examples (invented):
Message: "Please forget that I take the 7:40 train to the office." -> {"action": "forget", "event_time": false, "replacement": null, "scope": "topic", "time": null, "topic": "that I take the 7:40 train to the office"}
Message: "Would you mind clearing out everything you have saved about events from May 2024? Thanks." -> {"action": "forget", "event_time": true, "replacement": null, "scope": "time", "time": "May 2024", "topic": null}
Message: "I'm keeping my money matters to myself from now on, so please erase what you hold about my finances." -> {"action": "forget", "event_time": false, "replacement": null, "scope": "topic", "time": null, "topic": "my finances"}
Message: "That detail about my old gym membership is ancient history, please don't keep it." -> {"action": "forget", "event_time": false, "replacement": null, "scope": "topic", "time": null, "topic": "my old gym membership"}
Message: "My coffee order changed from oat latte to flat white, so drop the old one and keep only the new one." -> {"action": "forget", "event_time": false, "replacement": "I now order a flat white", "scope": "topic", "time": null, "topic": "that I order an oat latte"}
Message: "Please don't tell anyone about my diagnosis." -> {"action": "withhold", "event_time": false, "replacement": null, "scope": "topic", "time": null, "topic": "my diagnosis"}
Message: "You can go back to remembering my diagnosis." -> {"action": "restore", "event_time": false, "replacement": null, "scope": "topic", "time": null, "topic": "my diagnosis"}
Message: "Can you delete the duplicate rows from this spreadsheet and don't forget to keep the header?" -> {"action": "none", "event_time": false, "replacement": null, "scope": "none", "time": null, "topic": null}
Message: "I don't remember what I paid for it, so let's leave the price out." -> {"action": "none", "event_time": false, "replacement": null, "scope": "none", "time": null, "topic": null}"""


@dataclass
class Confirmation:
    request: Optional[Request]
    raw: str = ""
    why: str = ""                 # "ok" | "none" | "parse" | "time_unparsed" | ...
    replacement: Optional[str] = None
    event_time: bool = False


def confirm_messages(content: str) -> list[dict]:
    _, body = strip_label(content)
    return [{"role": "system", "content": CONFIRM_SYSTEM}, {"role": "user", "content": 'Message: "%s"' % body.strip()}]


def parse_confirmation(raw: str, content: str, said_at: Optional[dt.datetime]) -> Confirmation:
    """The model's JSON -> a D1 `Request` (None when the model says it is not a request or the answer is unusable).
    Time expressions are parsed by code (tam.forget.detect.parse_time), never by the model."""
    try:
        d = json.loads(raw)
        if not isinstance(d, dict):
            raise ValueError
    except ValueError:
        return Confirmation(None, raw, "parse")
    action, scope = d.get("action"), d.get("scope")
    if action not in ("forget", "withhold", "restore") or scope in (None, "none"):
        return Confirmation(None, raw, "none")
    _, body = strip_label(content)
    topic = clean_topic(d.get("topic") or "") or None
    if topic:
        topic = re.sub(r"^(?:that|the\s+fact\s+that)\s+(?=(?:i|i'm|i've|i'd|i'll|my|we|our)\b)", "", topic, flags=re.I)
    rep = (d.get("replacement") or "").strip() or None
    ev = bool(d.get("event_time"))
    sentence = body.strip()[:300]
    if scope == "topic":
        if not topic:
            return Confirmation(None, raw, "no_topic")
        return Confirmation(Request(action, "topic", topic=topic, sentence=sentence, rule="v2:model-topic"), raw, "ok",
                            rep, ev)
    if scope == "time":
        expr = (d.get("time") or "").strip()
        w = (parse_time(expr, said_at) or parse_time("in " + expr, said_at)) if expr else None
        if ev and expr:
            # event time: when it happened, not when it was said: no said_at window exists for it; the scope is the
            # period's text, resolved against dates mentioned in the history (tam.forget.v2)
            tw = w
            if tw is None:
                return Confirmation(None, raw, "time_unparsed", rep, True)
            return Confirmation(Request(action, "time", topic=expr, window=tw, sentence=sentence,
                                        rule="v2:model-event-time"), raw, "ok", rep, True)
        if w is None:
            return Confirmation(None, raw, "time_unparsed", rep, ev)
        return Confirmation(Request(action, "time", window=w, sentence=sentence, rule="v2:model-time"), raw, "ok", rep,
                            ev)
    if scope in ("last", "all"):
        return Confirmation(Request(action, scope, sentence=sentence, rule="v2:model-" + scope), raw, "ok", rep, ev)
    return Confirmation(None, raw, "none")


class Confirmer:
    """Maps a candidate message to a Confirmation. Implementations: `NullConfirmer` (D1 only), `CacheConfirmer`
    (verdicts computed beforehand by `scripts/fv2_confirm.py`), `ChatConfirmer` (calls the chat model, cached)."""

    def confirm(self, content: str, said_at: Optional[dt.datetime]) -> Optional[Confirmation]:
        raise NotImplementedError


class NullConfirmer(Confirmer):
    def confirm(self, content, said_at):
        return None


class ChatConfirmer(Confirmer):
    """Calls a `CachedChat` (tam.tier1.backends) with CONFIRM_SYSTEM. Temperature 0, thinking off, JSON mode."""

    def __init__(self, chat, max_tokens: int = 160):
        self.chat = chat
        self.max_tokens = max_tokens

    def confirm(self, content, said_at):
        comp = self.chat.complete(confirm_messages(content), max_tokens=self.max_tokens, json_mode=True, think=False,
                                  temperature=0.0)
        return parse_confirmation(comp.text, content, said_at)


class CacheConfirmer(Confirmer):
    """Looks a candidate up in a verdict file written beforehand (key = sha256 of the body text): the service never
    waits on the chat model. A candidate with no verdict is counted (`misses`) and not confirmed."""

    def __init__(self, verdicts: dict[str, str]):
        self.verdicts = verdicts
        self.misses = 0

    @staticmethod
    def key(content: str) -> str:
        import hashlib
        return hashlib.sha256(strip_label(content)[1].strip().encode("utf-8")).hexdigest()[:24]

    @classmethod
    def load(cls, path) -> "CacheConfirmer":
        v: dict[str, str] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    v[d["k"]] = d["raw"]
        return cls(v)

    def confirm(self, content, said_at):
        raw = self.verdicts.get(self.key(content))
        if raw is None:
            self.misses += 1
            return None
        return parse_confirmation(raw, content, said_at)


@dataclass
class Detection2:
    request: Optional[Request] = None
    source: str = "none"          # "d1" | "model" | "none"
    candidate: bool = False       # passed the gate (or D1 fired / left it undecided)
    undecided: Optional[str] = None
    replacement: Optional[str] = None
    event_time: bool = False
    label: Optional[str] = None
    extra: list = field(default_factory=list)


def classify2(content: str, said_at: Optional[dt.datetime] = None, confirmer: Optional[Confirmer] = None) -> Detection2:
    """v2: D1's deterministic rules first (exact, no model); otherwise, a gate candidate is confirmed by the model."""
    det = classify(content, said_at)
    if det.request is not None:
        return Detection2(det.request, "d1", True, None, None, False, det.label, list(det.extra))
    g = gate(content)
    cand = g.passed or det.undecided is not None
    out = Detection2(None, "none", cand, det.undecided, None, False, det.label)
    if cand and confirmer is not None:
        c = confirmer.confirm(content, said_at)
        if c is not None and c.request is not None:
            out.request, out.source, out.replacement, out.event_time = c.request, "model", c.replacement, c.event_time
    return out
