"""E1 speech-act gate: deterministic labels for the user messages of a chunk, before the model sees it.

Every user message gets one label:

* **pasted**: text the user pasted rather than said about themself: a transcript (two or more speakers, each with
  two or more "Name:" lines), an announced paste ("rewrite the following paragraph:", "here is the text:", "web
  search results:") followed by a long body, a table dump, a code-only message, or a long message whose body is
  barely first person (an article, search results, an answer key). A message that announces the user's own resume
  or CV is not pasted (it is the user's life).
* otherwise each prose sentence (code blocks, the speaker prefix and BEAM's "->-> 1,14" trailer cut) is a
  **question** (ends in "?", or opens with a question word, an inverted auxiliary or "I wonder"), a **request**
  (opens with please / can you / help me / write / explain ..., "I'm looking for advice", "any tips"), an
  **assertion** (any other sentence with content), or nothing (acknowledgements: "thanks", "sounds good").
  A question or request that carries a first-person fact ("How do I speed up my Flask 2.3 app?", "..., considering
  my deadline is May 1?") counts as a question *and* an assertion: such sentences are how BEAM users state facts.
* the message: **assertion** (assertions only), **mixed** (assertions and questions / requests), **question** or
  **request** (no assertion; the more frequent of the two), **request** also for a message with no content.

What may cite what (evidence.py enforces it; the extractor sees every message for context):

* facts, preferences and events: assertion and mixed messages only;
* intents (plans, goals, standing instructions): assertion and mixed messages, and question or request messages
  only with a standing-instruction cue ("from now on", "always", "never", "remember that"): a one-off request for
  help is not a plan;
* retraction requests: any user message that is not pasted;
* pasted text and assistant messages: nothing.

Different from tam/bench/speech.py (the benchmark's measuring device, left unchanged): transcripts need repeated
speakers (a list of "Deadline: ..." fields is the user's own), announced and low-first-person pastes, code-only and
table messages, acknowledgements, first-person facts inside questions and requests ("my", "our", "considering").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

ACTS = ("assertion", "mixed", "question", "request", "pasted")
FACT_CITABLE = {"assertion", "mixed"}
INTENT_CITABLE = {"assertion", "mixed", "question", "request"}      # with a standing-instruction cue for the last two
REQUEST_CITABLE = {"assertion", "mixed", "question", "request"}     # retraction requests: any message not pasted
# A standing instruction or a lasting plan inside a request ("from now on, give me quantities in grams"): the only
# thing a question or request message can support (as an intent). A one-off request for help supports nothing.
_STANDING = re.compile(
    r"\b(?:from now on|going forward|in (?:the )?future|for future reference|every time|whenever|always|never|"
    r"each time|remember (?:that|to)|keep in mind|please note|note that|make sure (?:you|to always)|"
    r"don't (?:ever )?(?:forget|mention|bring up|remind)|stop (?:suggesting|recommending|using|calling)|"
    r"call me|refer to me as|my name is)\b", re.I)

_PREFIX = re.compile(r"^\s*[^:\n]{1,40}:\s+")
_TRAILER = re.compile(r"\s*->->\s*[\d,\s]+$")
_FENCE = re.compile(r"```.*?(?:```|$)", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]{1,200}`")
_SPEAKER = re.compile(r"^\s*(?:\*\*)?([A-Z][\w.'\-]*(?: [A-Z\d][\w.'\-]*){0,2})(?:\*\*)?\s*:\s+\S", re.M)
_ANNOUNCE = re.compile(
    r"\b(?:(?:here(?:'s| is| are)|below (?:is|are)|i(?:'ve| have) (?:pasted|copied|attached|included)|pasting|"
    r"copied below|(?:the|this) following|as follows|input text|web search results|search results|"
    r"(?:rules|text|instructions|details|information|content|article|essay|story|passage|paragraph|transcript) below)\b"
    r"|\bbelow:"
    r"|\b(?:on|of|from|for|in|about) this\s*[\"“:]"
    # the assistant's own earlier text pasted back ("I'm bringing this idea from you in another chat: ...")
    r"|\b(?:idea|text|answer|response|story|plan|list|outline|draft|summary|script|essay|poem|description|"
    r"suggestion)s? (?:from you|you (?:gave|wrote|made|suggested|came up with|generated|sent))\b"
    r"|\b(?:in|from) (?:another|a previous|an earlier|a different|our last|a separate|the other) "
    r"(?:chat|conversation|session|thread)\b"
    r"|\byou (?:wrote|generated|suggested|gave me|came up with) (?:this|the following)\b)", re.I)
_OWN_DOC = re.compile(r"\bmy (?:own )?(?:resume|résumé|cv|bio|profile|linkedin)\b", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_FIRST = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|me|my|mine|myself|we|we're|we've|our|ours|us)\b", re.I)

_QWORD = re.compile(
    r"^(?:how|what|what's|why|when|where|which|who|whom|whose|is|are|am|was|were|do|does|did|can|could|would|will|"
    r"should|shall|may|might|have|has|had|isn't|aren't|don't|doesn't|didn't|won't|wouldn't|shouldn't|can't|"
    r"i wonder|i(?:'m| am) (?:wondering|curious)|i was wondering|wondering|do you (?:know|think|have)|"
    r"any (?:idea|ideas|thoughts)|is there|are there|anything else)\b", re.I)
# Without a "?" a sentence is a question only when it opens like one: a question word followed by an auxiliary or a
# quantifier ("how do", "what is", "how many"), an auxiliary followed by its subject ("do you", "is there", "can I"),
# or "I wonder". "Had a great weekend hiking in Wales." and "When I moved to Berlin, I ..." are statements.
_Q_OPEN = re.compile(
    r"^(?:(?:how|what|why|when|where|which|who|whom|whose)\s+(?:do|does|did|is|are|am|was|were|can|could|should|"
    r"would|will|shall|may|might|has|have|had|much|many|long|often|about|if|else|kind|type|sort|exactly)|what's|how's|"
    r"who's|where's|when's|why's|whats|"
    r"(?:is|are|am|was|were|do|does|did|can|could|would|will|should|shall|may|might|isn't|aren't|don't|doesn't|didn't|"
    r"won't|wouldn't|shouldn't|can't|couldn't)\s+(?:you|i|we|it|there|this|that|these|those|anyone|anybody|someone|"
    r"somebody|they|he|she)|(?:have|has|had)\s+(?:you|i|we|they|he|she|it|anyone|anybody)|"
    r"i wonder|i(?:'m| am) (?:wondering|curious)|i was wondering|wondering|do you (?:know|think|have)|"
    r"any (?:idea|ideas|thoughts)|anything else)\b", re.I)
_REQUEST = re.compile(
    r"^(?:(?:in|for|on|about|regarding|based on|using|with) [^,?]{1,60},\s*)?(?:please|pls|kindly|can you|could you|would you|will you|can u|could u|help me|i need (?:your |some )?"
    r"(?:help|advice|ideas|suggestions|recommendations|tips|guidance)|i(?:'d| would) (?:like|love) (?:you|some|to "
    r"(?:know|get|see|learn|hear))|i want you to|i(?:'m| am) looking for (?:some )?(?:advice|help|suggestions|tips|"
    r"ideas|recommendations|guidance|resources|information)|any (?:suggestions|tips|recommendations|advice)|"
    r"let me know|tell me|show me|give me|walk me|write|draft|create|generate|explain|suggest|recommend|list|"
    r"summari[sz]e|rewrite|rephrase|paraphrase|translate|provide|outline|make|design|describe|compare|check|review|"
    r"fix|calculate|find|continue|elaborate|expand|shorten|add|include|remove|change|format|convert|"
    r"let'?s (?:play|pretend|imagine|write|create|brainstorm|start|begin|try|roleplay|role-play|move on|continue)|"
    r"(?:ok|okay|now|so|and|great|thanks|thank you)[,!.]? (?:now |can you |please |could you )?"
    r"(?:write|give|make|create|show|tell|list|explain|add|do|continue|help|elaborate|rewrite|suggest))\b", re.I)
# A first-person fact inside a question or a request: "considering I have 5 sprints", "I'm building ...", "we have 40%
# female ...", "my deadline is May 1". Not after an auxiliary or "if" ("do I need to ...?", "if I had removed ..."):
# those are part of the question. A bare "my X" in a question is not enough ("do I need to update my Dockerfile?").
_FP_CLAUSE = re.compile(
    r"\b(?:i(?:'m| am)|i(?:'ve| have)|i had|i was|i got|i use|i used|i live|i work|i own|i bought|i moved|i started|"
    r"i finished|i completed|i decided|i plan|i(?:'ll| will) be|i just|i recently|i already|i currently|i never|"
    r"i always|i usually|i love|i like|i hate|i prefer|i went|i made|i set|i built|i wrote|i tried|i implemented|"
    r"i added|i signed|i joined|i took|i spent|i(?:'m| am) planning|"
    r"we(?:'re| are)|we(?:'ve| have)|we had|we were|we use|we plan|we just|my [a-z\-]+ (?:is|are|was|were|has|have|"
    r"had|will|reached|includes|got)|our [a-z\-]+ (?:is|are|was|were|has|have|had|will)|considering (?:that )?"
    r"(?:my|our|i|we)|given (?:that )?(?:my|our|i|we)|since (?:i|my|we|our)|after (?:i|we)|because (?:i|my|we|our))\b",
    re.I)
_AUX_BEFORE = re.compile(r"\b(?:do|does|did|can|could|should|would|will|shall|may|might|must|if|whether|when|how|"
                         r"what|why|where|which|am|are|is|was|were|have|has|had)\s+$", re.I)


def _fp_fact(s: str) -> bool:
    for m in _FP_CLAUSE.finditer(s):
        if not _AUX_BEFORE.search(s[:m.start()][-12:]):
            return True
    return False


# Opinions about the conversation or general knowledge, not about the user: "It's interesting how badgers ...",
# "That's great to know about ...", "Wow, it's impressive to see ...".
_OPINION = re.compile(
    r"^(?:wow|oh|ah|hmm+|great|thanks|thank you|ok(?:ay)?)?[,!.]?\s*(?:it(?:'s| is)|that(?:'s| is)|this is|how)\s+"
    r"(?:so |really |very |super |quite |pretty |truly |such )?(?:a )?(?:interesting|fascinating|amazing|great|cool|"
    r"impressive|surprising|helpful|good|useful|incredible|wonderful|awesome|nice|neat|crazy|wild|"
    r"good to know|great to know|interesting to)\b", re.I)
# A plan or wish with nothing specific in it ("I'd like to try out some of these techniques", "I'll give it a
# try"): it can be an intent, never a fact.
_INTENT = re.compile(
    r"^(?:(?:so|well|ok(?:ay)?|yeah|great|thanks|i think|maybe|actually|also|and)[,]?\s+)*(?:i(?:'d| would) "
    r"(?:like|love) to|i want to|i(?:'m| am) (?:hoping|going|planning|trying|looking) to|i hope to|i plan to|i(?:'ll| "
    r"will)|i(?:'m| am) (?:thinking|interested) (?:of|about|in)|i might|i may|let'?s)\b", re.I)
_SPECIFIC = re.compile(r"\d|(?<!^)(?<![.!?]\s)\b(?!I\b)[A-Z][\w\-]+")


_ACK = re.compile(
    r"^(?:(?:ok(?:ay)?|cool|great|perfect|awesome|nice|thanks?|thank you(?: so much)?|sounds? (?:good|great)|"
    r"got it|i see|makes sense|that(?:'s| is) (?:(?:really|very|so|super) )?(?:helpful|great|perfect|useful|"
    r"interesting|good|awesome|amazing)|yes|yeah|yep|sure|no|nope|hmm+|wow|alright|right|exactly|"
    r"(?:that )?sounds like a (?:plan|good idea|great idea)|love it|good idea|great idea|i appreciate it|"
    r"appreciate it|cheers|haha|lol)[\s,.!]*)+$", re.I)


@dataclass
class Gate:
    act: str                                  # assertion | mixed | question | request | pasted
    prose: str                                # the user's own text: prefix, trailer and code cut (empty if pasted)
    sentences: list = field(default_factory=list)   # [(sentence, act or None)], act incl. "question+fact"
    reason: str = ""
    standing: bool = False                    # a standing-instruction cue in the prose (see _STANDING)

    @property
    def fact_citable(self) -> bool:
        return self.act in FACT_CITABLE

    @property
    def intent_citable(self) -> bool:
        return self.act in FACT_CITABLE or (self.act in INTENT_CITABLE and self.standing)


def clean(content: str) -> str:
    t = _PREFIX.sub("", content or "", count=1)
    return _TRAILER.sub("", t).strip()


def _words(s: str) -> list[str]:
    return _WORD.findall(s)


def sentence_act(s: str) -> Optional[str]:
    """question | request | assertion | intent | question+fact | request+fact | None (no content)."""
    s = s.strip().strip('"“”').strip()
    if len(_words(s)) < 2 or _ACK.match(s) or (_OPINION.match(s) and not _fp_fact(s)):
        return None
    if _REQUEST.match(s):
        act = "request"
    elif s.endswith("?") or _Q_OPEN.match(s):
        act = "question"
    elif _INTENT.match(s) and not _SPECIFIC.search(s[1:]):
        return "intent"
    else:
        return "assertion"
    if _fp_fact(s):
        return act + "+fact"
    return act


def _transcript(body: str) -> bool:
    labels = [m.group(1).strip().lower() for m in _SPEAKER.finditer(body)]
    if len(labels) < 4:
        return False
    counts: dict = {}
    for x in labels:
        counts[x] = counts.get(x, 0) + 1
    repeated = [x for x, n in counts.items() if n >= 2]
    turns = sum(1 for a, b in zip(labels, labels[1:]) if a != b)
    return len(repeated) >= 2 and turns >= 3


def _table(body: str) -> bool:
    lines = [ln for ln in body.split("\n") if ln.strip()]
    if len(lines) < 4:
        return " | " in body and body.count("|") >= 6 and len(_FIRST.findall(body)) == 0
    tab = sum(1 for ln in lines if ln.count("|") >= 2 or ln.count("\t") >= 2)
    return tab / len(lines) >= 0.6


def first_person_rate(text: str) -> float:
    w = _words(text)
    return 100.0 * len(_FIRST.findall(text)) / max(len(w), 1)


def pasted_reason(t: str) -> Optional[str]:
    """Why the cleaned message is pasted text, or None."""
    body = _FENCE.sub(" ", t)
    if _transcript(body) and len(t) >= 600:
        return "transcript"
    if len(t) >= 400 and _table(body):
        return "table"
    if len(_words(body)) < 3 and len(t) >= 80:
        return "code only"
    head = body[:300]
    if len(body) >= 800 and _ANNOUNCE.search(head) and not _OWN_DOC.search(head):
        return "announced paste"
    if len(body) >= 1500 and not _OWN_DOC.search(head):
        rest = body[300:]
        if len(_words(rest)) >= 150 and first_person_rate(rest) < 1.0:
            return "long text, little first person"
    return None


def gate_message(content: str, role: str = "user") -> Gate:
    """The gate label of one message (assistant messages are never citable; they get act "assistant")."""
    t = clean(content)
    if role == "assistant":
        return Gate("assistant", "", [], "assistant turn")
    why = pasted_reason(t)
    if why:
        return Gate("pasted", "", [], why)
    prose = _INLINE_CODE.sub(lambda m: m.group(0).strip("`"), _FENCE.sub(" ", t))
    sents = [s.strip() for s in _SENT.split(prose) if s and s.strip()]
    tagged = [(s, sentence_act(s)) for s in sents]
    acts = [a for _, a in tagged if a]
    asserts = sum(1 for a in acts if a == "assertion" or a.endswith("+fact"))
    asks = [a.split("+")[0] for a in acts if a not in ("assertion", "intent")]
    standing = bool(_STANDING.search(prose))
    if not acts:
        return Gate("request", prose.strip(), tagged, "no content", standing)
    if asserts and not asks:
        act = "assertion"
    elif asserts:
        act = "mixed"
    elif "intent" in acts:
        act = "request"                    # plans or wishes only: an intent at most
    else:
        act = "question" if asks.count("question") >= asks.count("request") else "request"
    return Gate(act, prose.strip(), tagged, "intent only" if act == "request" and "intent" in acts else "", standing)


LABEL_TEXT = {
    "assertion": "USER, states facts",
    "mixed": "USER, states facts and asks",
    "question": "USER, question only: no fact can come from it",
    "request": "USER, request or plan only: at most an intent",
    "pasted": "USER, pasted text: not about the user's own life",
    "assistant": "ASSISTANT",
}


def label_text(act: str) -> str:
    return LABEL_TEXT[act]
