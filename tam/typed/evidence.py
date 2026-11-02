"""E1 evidence by code: the model writes a statement, code decides which messages say it.

Segments. Every user message that is not pasted text is cut into **clauses** (at commas, semicolons, colons, dashes
and before "but / so / because / although / which / considering / and I ..."; BEAM users write facts as long run-on
sentences, so a sentence is too coarse: "I'm Craig, a 44-year-old colour technologist, and I'm trying to learn
probability, ... can you help me ...?" is one sentence). A message's segments are windows of 1-3 consecutive clauses
of one sentence, each sentence, each pair of adjacent sentences, and the whole prose up to 1,500 characters (code
blocks, the speaker prefix and BEAM's trailer are never part of a segment). Assistant messages are cut into
sentences (at most 40). A message's score for a statement is the highest cosine between the statement text
(written in the first person: "The user's ..." -> "my ...", see `first_person`) and one of its segments
(qwen3-embedding, document side for both).

Citability (the gate at clause level, tam/typed/gate.py):

* facts, preferences and events may cite only **assertion** and **mixed** messages, and only through segments with no
  **ask clause** (a request: "can you help me ...", "please ...", "let me know ..."; or a question: a clause ending in
  "?", or a question-word clause of a sentence that ends in "?"). In "I'm having trouble with the modal focus in my
  project, can you check if I've applied tabindex correctly?" the first clause can support a fact, the request
  cannot.
* intents (plans, goals, standing instructions) may cite assertion and mixed messages through segments without an
  ask clause, and any segment of a message (also a question or request message) that carries a standing-instruction
  cue ("from now on", "always"); a one-off request for help supports nothing ("How can I limit the dropdown height?"
  is not the plan "wants to limit the dropdown height"). Retraction requests may cite any user message that is not
  pasted.
* pasted text and assistant messages: never.

Then (thresholds calibrated in scripts/typed_e1_calib.py on users outside every evaluation set; docs/E1.md):

1. **Support**: the best citable message must score at least `tau`; below it the statement is dropped: "gated
   source" when a non-citable user segment (a question, a request) would have reached `tau`, "assistant-sourced
   (cosine)" when an assistant sentence scores `tau` or more and `margin` above it, else "no supporting user
   message".
2. **Assistant's words**: a supported statement is still dropped as "assistant-sourced (cosine)" when its best user
   score is below `strong` and an assistant sentence scores `margin` or more above it, and as "assistant-sourced
   (tokens)" when a number or a capitalised name of the statement occurs in an assistant message of the chunk and
   in no user message (years and the user's own name excepted).
3. **Evidence** = the best citable message, plus any other citable message within `second` of it and above `tau`
   (at most `max_ev`), in message order.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from tam.typed import gate as G

TAU = 0.62            # calibrated (scripts/typed_e1_calib.py); see docs/E1.md
STRONG = 0.80         # a user segment this close: the assistant's echo does not matter
MARGIN = 0.08         # best assistant sentence this far above the best user segment -> assistant-sourced
SECOND = 0.03         # other citable messages within this of the best are cited too
MAX_EV = 3
WHOLE_CAP = 1500
ASSISTANT_SENTENCES = 40
MAX_WINDOW = 3

_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[A-Za-z0-9]")
_CLAUSE = re.compile(
    r"(?<=[,;:])\s+|\s+[-–—]\s+|\s+(?=(?:but|so|because|although|though|whereas|which|considering|"
    r"given that|and then|and also|and i|and i'm|and i've|and my|and we|and our|and it's|and now|while i|since i|"
    r"since my|since we|plus)\b)", re.I)
_FILLER = re.compile(r"^(?:(?:and|but|so|or|also|plus|then|hmm+|well|ok(?:ay)?|like|actually|anyway|now|oh|"
                     r"yeah|um+|uh)[,]?\s+)+", re.I)
_ASK_ANY = re.compile(
    r"\b(?:can|could|would|will) (?:you|u)\b|\bplease\b|\bhelp me\b|\b(?:let me know|tell me|show me|give me|"
    r"walk me through|remind me)\b|\bi need (?:your |some |a little )?(?:help|advice|ideas|suggestions|"
    r"recommendations|tips|guidance)\b|\bany (?:suggestions|tips|recommendations|advice|ideas|thoughts)\b|"
    r"\bi(?:'d| would) (?:like|love|appreciate) (?:you|your|some (?:help|advice|tips|suggestions))\b|"
    r"\bi want you to\b|\bi(?:'m| am) (?:wondering|curious)\b|\bi wonder\b", re.I)


def _words(s: str) -> int:
    return len(s.split())


def clauses(sentence: str) -> list[str]:
    parts = [p.strip() for p in _CLAUSE.split(sentence or "") if p and p.strip()]
    out: list[str] = []
    for p in parts:                                    # a clause of one word joins the next one
        if out and _words(out[-1]) < 2:
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    if len(out) > 1 and _words(out[-1]) < 2:
        last = out.pop()
        out[-1] = out[-1] + " " + last
    return out


def is_ask(clause: str, sentence_is_question: bool, first: bool = True) -> bool:
    """A request clause, or a question clause: one that opens with a question word or an inverted auxiliary in a
    sentence ending in "?", or the sentence's first clause when it ends in "?" itself ("... considering our metrics
    improved to 50%?" is a fact clause of a question)."""
    c = _FILLER.sub("", clause.strip().strip('"“”').strip())
    if not c:
        return False
    if G._REQUEST.match(c) or _ASK_ANY.search(c):
        return True
    if sentence_is_question and G._QWORD.match(c):
        return True
    return first and c.endswith("?")


@dataclass
class Seg:
    text: str
    fact_ok: bool


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text or "") if s and s.strip() and _WORD.search(s)]


CODE_CAP, CODE_BLOCKS = 600, 3


def code_blocks(content: str) -> list[str]:
    """The user's own code or configuration (fenced blocks, at most 3, 600 characters each): a fact stated only
    there ("a netlify.toml header rule for Content-Security-Policy") is still the user's."""
    out = []
    for m in G._FENCE.finditer(G.clean(content or "")):
        body = re.sub(r"^```[\w+-]*\s*|```$", "", m.group(0).strip()).strip()
        if len(body.split()) >= 3:
            out.append(body[:CODE_CAP])
    return out[:CODE_BLOCKS]


def user_segments(prose: str, code: Optional[list] = None) -> list[Seg]:
    """Clause windows, sentences, sentence pairs and the whole prose of one user message, each with fact_ok, plus
    its code blocks (fact_ok: the user's own configuration)."""
    sents = _sentences(prose)
    out: dict[str, bool] = {c: True for c in (code or [])}

    def put(t: str, ok: bool) -> None:
        t = t.strip()
        if _words(t) >= 3 and _WORD.search(t):
            out[t] = out.get(t, True) and ok if t in out else ok

    sent_ok = []
    for s in sents:
        cl = clauses(s)
        q = s.rstrip().endswith("?")
        asks = [is_ask(c, q, k == 0) for k, c in enumerate(cl)]
        sent_ok.append(not any(asks))
        for i in range(len(cl)):
            for w in range(1, MAX_WINDOW + 1):
                if i + w <= len(cl):
                    put(" ".join(cl[i:i + w]), not any(asks[i:i + w]))
        put(s, sent_ok[-1])
    for k in range(len(sents) - 1):
        put(sents[k] + " " + sents[k + 1], sent_ok[k] and sent_ok[k + 1])
    whole = (prose or "").strip()[:WHOLE_CAP]
    put(whole, all(sent_ok))
    return [Seg(t, ok) for t, ok in out.items()]


_STOP = {"that", "this", "with", "have", "from", "your", "they", "their", "what", "when", "will", "would", "could",
         "should", "about", "which", "there", "these", "those", "into", "some", "more", "also", "been", "were", "then",
         "than", "them", "user", "user's", "users", "just", "like", "make", "sure", "want", "wants", "help", "need",
         "using", "used", "uses", "here", "very", "much", "many", "each", "other", "only", "over", "such", "well"}
_CONTENT = re.compile(r"[a-z][a-z'\-]{3,}|\d+(?:[.,:]\d+)*")


def content_keys(text: str) -> set:
    """Content words (first 5 letters, so plurals and verb forms meet) and numbers of a text."""
    out = set()
    for w in _CONTENT.findall((text or "").lower()):
        if w[0].isdigit():
            out.add(w)
        elif w not in _STOP:
            out.add(w[:5])
    return out


def assistant_segments(prose: str, keys: Optional[set] = None) -> list[Seg]:
    """The assistant's sentences (at most 40); with `keys`, only those sharing a content word or a number with a
    statement of this chunk (the others cannot be what a statement echoes, and embedding every sentence of long
    assistant turns would cost more than the extraction call)."""
    sents = [s for s in _sentences(prose) if _words(s) >= 3][:ASSISTANT_SENTENCES]
    if keys is not None:
        sents = [s for s in sents if content_keys(s) & keys]
    return [Seg(s, False) for s in sents]


# kept for callers of the first version
def segments(prose: str, assistant: bool = False) -> list[str]:
    return [s.text for s in (assistant_segments(prose) if assistant else user_segments(prose))]


def assistant_prose(content: str) -> str:
    return G._FENCE.sub(" ", G.clean(content))


# ------------------------------------------------------------------------------------------------ claims
def first_person(claim: str, user_names=()) -> str:
    """'The user's sister Ana lives in Porto.' -> 'my sister Ana lives in Porto.'; 'Craig Baker is a 44-year-old
    colour technologist.' -> 'I am a 44-year-old colour technologist.' (the messages are in the first person)."""
    s = claim or ""
    names = [re.escape(n) for n in sorted({x for u in user_names if u for x in (u, u.split()[0])}, key=len,
                                          reverse=True)]
    who = r"(?:the user|user" + ("|" + "|".join(names) if names else "") + r")"
    s = re.sub(r"\b" + who + r"(?:'s|’s)\s", "my ", s, flags=re.I)
    s = re.sub(r"\b" + who + r" (?:is|was) ", lambda m: "I am " if " is " in m.group(0).lower() else "I was ", s,
               flags=re.I)
    s = re.sub(r"\b" + who + r" has ", "I have ", s, flags=re.I)
    s = re.sub(r"\b" + who + r" does ", "I do ", s, flags=re.I)
    s = re.sub(r"\b" + who + r"\b", "I", s, flags=re.I)
    s = re.sub(r"\b(?:their|his|her)\b", "my", s)
    s = re.sub(r"\b(?:themselves|themself|himself|herself)\b", "myself", s)
    return s


@dataclass
class ChunkVectors:
    """Segments and unit vectors per message of one chunk."""
    roles: list
    acts: list                      # gate act per message ("assistant" for assistant turns)
    segs: list                      # list[list[Seg]]
    vecs: list                      # list[np.ndarray (n_seg, d)]
    texts: list                     # the raw content per message (for the token check)
    fact_mask: list = field(default_factory=list)   # list[np.ndarray bool (n_seg,)]
    standing: list = field(default_factory=list)    # per message: a standing-instruction cue (gate)


def prepare(contents: list[str], roles: list[str], gates: list, embedder, claims: Optional[list[str]] = None
            ) -> ChunkVectors:
    """Segment and embed a chunk; `claims` (the statements to be scored) limits the assistant sentences embedded."""
    keys = set().union(*(content_keys(c) for c in claims)) if claims is not None else None
    segs = []
    for c, r, g in zip(contents, roles, gates):
        if r == "assistant":
            segs.append(assistant_segments(assistant_prose(c), keys))
        elif g.act == "pasted":
            segs.append([])
        else:
            segs.append(user_segments(g.prose, code_blocks(c)))
    flat = [s.text for ss in segs for s in ss]
    V = embedder.embed(flat) if flat else np.zeros((0, 1024), dtype=np.float32)
    vecs, masks, k = [], [], 0
    for ss in segs:
        vecs.append(np.asarray(V[k:k + len(ss)], dtype=np.float64))
        masks.append(np.array([s.fact_ok for s in ss], dtype=bool))
        k += len(ss)
    return ChunkVectors(list(roles), [g.act for g in gates], segs, vecs, list(contents), masks,
                        [bool(getattr(g, "standing", False)) for g in gates])


def message_scores(cv: ChunkVectors, claim_vec: np.ndarray, facts_only=False) -> list[float]:
    """Per message: the best segment cosine. facts_only (a bool, or one bool per message): only the segments without
    an ask clause."""
    q = np.asarray(claim_vec, dtype=np.float64)
    out = []
    flags = facts_only if isinstance(facts_only, (list, tuple)) else [facts_only] * len(cv.vecs)
    for v, mk, fo in zip(cv.vecs, cv.fact_mask or [None] * len(cv.vecs), flags):
        if not len(v):
            out.append(-1.0)
            continue
        s = v @ q
        if fo and mk is not None:
            s = s[mk]
        out.append(float(s.max()) if len(s) else -1.0)
    return out


# ------------------------------------------------------------------------------------------------ tokens
_TOK = re.compile(r"\b\d[\d,.:]*\d\b|\b\d{2,}\b|(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z\-]{2,}\b")
_IGNORE = {"user", "the", "assistant", "they", "their", "this", "that", "these", "with", "and", "for",
           # month and day names: the model writes "February 1, 2024" for the user's "Feb 1st"
           "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
_YEAR = re.compile(r"^(?:19|20)\d\d$")
_ISO = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?(?:T[\d:]+)?\b")


def _norm_num(t: str) -> str:
    return re.sub(r"(?<=\d)[,](?=\d{3})", "", t)


def assistant_only_tokens(text: str, user_texts: list[str], assistant_texts: list[str], ignore=()) -> list[str]:
    """Numbers (two or more digits, years excepted: a date the model resolved from the message date) and
    capitalised names of the statement that no user message of the chunk holds but an assistant message does."""
    ign = {x.lower() for x in ignore} | _IGNORE
    u = _norm_num(" ".join(user_texts)).lower()
    a = _norm_num(" ".join(assistant_texts)).lower()
    out = []
    text = _ISO.sub(" ", text or "")            # the prompt asks for ISO dates: "2024-04-12" is not "04" and "12"
    for m in _TOK.finditer(text):
        tok = _norm_num(m.group(0))
        t = tok.lower()
        if t in ign or _YEAR.match(t):
            continue
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])")
        if not pat.search(u) and pat.search(a):
            out.append(tok)
    return sorted(set(out))


# ------------------------------------------------------------------------------------------------ picking
@dataclass
class Pick:
    evidence: list = field(default_factory=list)     # message indices
    scores: list = field(default_factory=list)       # their scores
    score: float = -1.0                               # best citable user score
    best_user_any: float = -1.0                       # best score over all user segments (citable or not)
    best_assistant: float = -1.0
    dropped: Optional[str] = None                     # reason, or None when kept
    tokens: list = field(default_factory=list)        # assistant-only tokens


FACT_KINDS = ("fact", "preference", "event")


def citable(act: str, kind: str, standing: bool = False) -> bool:
    if kind in FACT_KINDS:
        return act in G.FACT_CITABLE
    if kind == "intent":
        return act in G.FACT_CITABLE or (act in G.INTENT_CITABLE and standing)
    return act in G.REQUEST_CITABLE


def pick(cv: ChunkVectors, claim_vec: np.ndarray, kind: str, claim_text: str = "", ignore=(),
         tau: float = TAU, margin: float = MARGIN, second: float = SECOND, max_ev: int = MAX_EV,
         strong: float = STRONG, gate_on: bool = True, token_check: bool = True) -> Pick:
    stand0 = cv.standing or [False] * len(cv.roles)
    # facts, and intents outside a standing instruction, need a clause that is not a request or a question
    only = [gate_on and (kind in FACT_KINDS or (kind == "intent" and not stand0[i])) for i in range(len(cv.roles))]
    sc_all = message_scores(cv, claim_vec)
    sc = message_scores(cv, claim_vec, facts_only=only)
    user = [i for i, r in enumerate(cv.roles) if r != "assistant"]
    stand = cv.standing or [False] * len(cv.roles)
    cit = [i for i in user if citable(cv.acts[i], kind, stand[i])] if gate_on else [i for i in user if len(cv.vecs[i])]
    asst = [i for i, r in enumerate(cv.roles) if r == "assistant"]
    p = Pick()
    p.best_user_any = max((sc_all[i] for i in user), default=-1.0)
    p.best_assistant = max((sc_all[i] for i in asst), default=-1.0)
    best = max(cit, key=lambda i: sc[i]) if cit else None
    p.score = sc[best] if best is not None else -1.0
    if best is None or p.score < tau:
        if p.best_assistant >= tau and p.best_assistant >= max(p.score, p.best_user_any) + margin:
            p.dropped = "assistant-sourced (cosine)"
        elif p.best_user_any >= tau:
            p.dropped = "gated source"
        else:
            p.dropped = "no supporting user message"
        return p
    if p.score < strong and p.best_assistant >= p.score + margin:
        p.dropped = "assistant-sourced (cosine)"
        return p
    if token_check:
        toks = assistant_only_tokens(claim_text, [cv.texts[i] for i in user], [cv.texts[i] for i in asst], ignore)
        if toks:
            p.tokens = toks
            p.dropped = "assistant-sourced (tokens)"
            return p
    ev = [i for i in cit if sc[i] >= tau and sc[i] >= p.score - second]
    ev = sorted(sorted(ev, key=lambda i: -sc[i])[:max_ev])
    p.evidence = ev
    p.scores = [sc[i] for i in ev]
    return p
