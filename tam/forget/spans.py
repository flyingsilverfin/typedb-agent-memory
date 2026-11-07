"""Statement spans (FV2, docs/FV2.md): cut a message into statements, cut retracted statements out of it, and read the
typed values a statement carries.

A *span* is one statement of a message: a sentence, one line of a list or of a JSON/profile block, or one clause of a
very long sentence. Offsets are character positions in the stored content (including the speaker label), so a span
is identified by (message, start, end) and survives a re-segmentation of the same content (the segmentation is
deterministic and pure). TypeDB stores a span only when a retraction touches it (schema/retraction_v2.tql); an
unwritten span is a surviving one.

`cut(content, hidden)` renders a message without its retracted spans: the label stays, the surviving spans keep their
order, and nothing remains (an empty string) when no span survives, which is when the message is hidden.

`typed_values(text)` extracts the values a statement states in a form that survives rewording: numbers (currency and
thousands separators removed), times, years and month-years (as YYYY-MM), quoted strings, e-mails and URLs, and
capitalised names that are not just a sentence's first word. Two statements that carry the same typed values and are
close in embedding space say the same thing (the restatement closure, tam/forget/scope2.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

_LABEL_RE = re.compile(r"^([^\n]{1,99}?): ")   # the service's speaker-label rule (tam.service.core._LABEL_RE)

_ABBR = ("mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "approx", "a.m", "p.m",
         "u.s", "u.k", "inc", "ltd", "co", "fig", "eq", "ca", "cf", "est", "min", "max", "avg", "dept", "gov", "gen",
         "sgt", "col", "lt", "capt", "rev", "hon", "mt", "ft", "oz", "lb", "vol", "ph.d", "m.d", "jan", "feb", "mar", "apr",
         "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mon", "tue", "tues", "wed", "thu", "thur", "thurs",
         "fri", "sat", "sun")
# a sentence boundary: terminal punctuation (+ closing quotes/brackets), whitespace, then something that starts a sentence
_BOUND = re.compile(r"(?<=[.!?])[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9À-ɏ一-鿿])|\n+|(?<=[.!?])[\"'”’)\]]*\s+(?=[-*•]\s)")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
MAX_WORDS_PER_SPAN = 48


@dataclass(frozen=True)
class Span:
    i: int          # ordinal in the message
    start: int      # offsets into the stored content
    end: int
    text: str

    def key(self) -> tuple[int, int]:
        return (self.start, self.end)


def body_start(content: str) -> int:
    m = _LABEL_RE.match(content)
    return m.end() if m else 0


def _is_abbrev_end(text: str, pos: int) -> bool:
    """True when the '.' just before `pos` ends an abbreviation or a single capital initial, not a sentence."""
    j = pos
    while j > 0 and text[j - 1] in " \t\n\"'”’)]":
        j -= 1
    if j == 0 or text[j - 1] != ".":
        return False
    k = j - 1
    w = k
    while w > 0 and (text[w - 1].isalnum() or text[w - 1] == "."):
        w -= 1
    tok = text[w:k].lower()
    return tok in _ABBR or (len(tok) == 1 and tok.isalpha() and text[w:k].isupper())


def split_spans(content: str) -> list[Span]:
    """Statements of a message in order. Pure; offsets index `content`."""
    b = body_start(content)
    text = content
    bounds: list[tuple[int, int]] = []     # (end of previous, start of next) pieces
    last = b
    for m in _BOUND.finditer(text, b):
        if _is_abbrev_end(text, m.start() + 1 if text[m.start():m.start() + 1] in ".!?" else m.start()) and "\n" not in m.group():
            continue
        bounds.append((last, m.start()))
        last = m.end()
    bounds.append((last, len(text)))
    pieces: list[tuple[int, int]] = []
    for s, e in bounds:
        # trim whitespace; a bullet marker belongs to its line
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e - s <= 0:
            continue
        pieces.extend(_split_long(text, s, e))
    # merge fragments of fewer than two words into the previous piece (or the next one at the start)
    merged: list[list[int]] = []
    for s, e in pieces:
        if merged and (len(text[s:e].split()) < 2 or not re.search(r"\w", text[s:e])):
            merged[-1][1] = e
        else:
            merged.append([s, e])
    if len(merged) >= 2 and len(text[merged[0][0]:merged[0][1]].split()) < 2:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [Span(i, s, e, text[s:e]) for i, (s, e) in enumerate(merged)]


_CLAUSE_SPLIT = re.compile(r";\s+|\s+[-–—]\s+|:\s+(?=[a-z])")


def _split_long(text: str, s: int, e: int) -> list[tuple[int, int]]:
    seg = text[s:e]
    if len(seg.split()) <= MAX_WORDS_PER_SPAN:
        return [(s, e)]
    out = []
    last = 0
    for m in _CLAUSE_SPLIT.finditer(seg):
        if len(seg[last:m.start()].split()) >= 6 and len(seg[m.end():].split()) >= 6:
            out.append((s + last, s + m.start()))
            last = m.end()
    out.append((s + last, e))
    return out


def cut(content: str, hidden: Iterable[tuple[int, int]]) -> str:
    """The message without its hidden spans (offsets as in split_spans). Keeps the label; "" when no span survives.
    A hidden range that is not exactly a span of the current segmentation hides every span it overlaps."""
    hid = sorted(set(hidden))
    if not hid:
        return content
    spans = split_spans(content)
    if not spans:
        return ""
    keep = [sp for sp in spans if not any(sp.start < e and s < sp.end for s, e in hid)]
    if not keep:
        return ""
    b = body_start(content)
    out = content[:b]
    prev: Optional[Span] = None
    for sp in keep:
        if prev is not None:
            gap = content[prev.end:sp.start]
            out += "\n" if "\n" in gap and prev.i + 1 == sp.i else (" " if prev.i + 1 == sp.i else " ")
        out += sp.text
        prev = sp
    return out


def survivors(content: str, hidden: Iterable[tuple[int, int]]) -> list[Span]:
    hid = list(hidden)
    return [sp for sp in split_spans(content) if not any(sp.start < e and s < sp.end for s, e in hid)]


# ------------------------------------------------------------------------------------------------ dependents
# a sentence that continues the previous one ("It was ...", "That is why ...", "Also, ...") says nothing alone
_DEPENDENT = re.compile(r"^(?:it|its|it's|this|that|that's|these|those|they|them|their|he|she|his|her|there|here|so|"
                        r"also|and|but|because|which|since|then|thus|therefore|however|moreover|plus|too)\b", re.I)


def is_dependent(span_text: str) -> bool:
    return bool(_DEPENDENT.match(span_text.strip().lstrip("-*•0123456789.) ")))


# a short statement that points back ("I see them at least once a week.", "That was in May.") says nothing alone
_ANAPHORA = re.compile(r"\b(?:it|its|it's|them|they|their|this|that|that's|those|these|there|he|she|him|his|her|then|"
                       r"same|such)\b", re.I)


def is_anaphoric(span_text: str, max_words: int = 14) -> bool:
    t = span_text.strip()
    return len(t.split()) <= max_words and bool(_ANAPHORA.search(t))


# ------------------------------------------------------------------------------------------------ typed values
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
           "december"]
_MON = {m: i + 1 for i, m in enumerate(_MONTHS)}
_MON.update({m[:3]: i + 1 for i, m in enumerate(_MONTHS)})
_MON["sept"] = 9
_MON_RE = r"(?:" + "|".join(sorted(_MON, key=len, reverse=True)) + r")"
_MONTH_YEAR = re.compile(r"\b(" + _MON_RE + r")\.?,?\s+(?:\d{1,2}(?:st|nd|rd|th)?,?\s+)?((?:19|20)\d{2})\b", re.I)
_DMY = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MON_RE + r")\.?,?\s+((?:19|20)\d{2})\b", re.I)
_ISO = re.compile(r"\b((?:19|20)\d{2})-(\d{1,2})(?:-\d{1,2})?\b")
_NUM = re.compile(r"(?<![\w.])[$€£]?\d[\d,]*(?:\.\d+)?(?:\s?(?:%|k|m|bn|kg|km|mi|lb|lbs|ms|s|min|h|hrs?|gb|mb|tb|usd|eur))?(?![\w])", re.I)
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?:\s?[ap]m)?\b", re.I)
_QUOTED = re.compile(r"[\"“]([^\"”]{3,60})[\"”]")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_URL = re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.I)
_CAPS = re.compile(r"\b[A-Z][\w'’-]*(?:\s+(?:of|de|la|le|van|von|del|the|and|&)?\s*[A-Z][\w'’-]*)*")
_STOPCAPS = {"i", "i'm", "i've", "i'd", "i'll", "the", "a", "an", "my", "our", "we", "you", "it", "he", "she", "they",
             "this", "that", "these", "those", "yes", "no", "ok", "okay", "thanks", "please", "sure", "also", "and",
             "but", "so", "if", "when", "what", "how", "why", "who", "where", "can", "could", "would", "should", "do",
             "does", "did", "is", "are", "was", "were", "have", "has", "had", "let", "let's", "hi", "hello", "hey",
             "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "user", "assistant",
             "actually", "however", "by", "for", "with", "to", "in", "on", "at", "from", "as", "after", "before",
             "now", "then", "there", "here", "just", "maybe", "well", "oh", "great", "good", "nice", "thank", "sorry",
             "your", "his", "her", "their", "its", "not", "all", "any", "some", "one", "two", "first", "second",
             "last", "next", "today", "tomorrow", "yesterday", "january", "february", "march", "april", "may", "june",
             "july", "august", "september", "october", "november", "december", "dr", "mr", "mrs", "ms", "prof", "jan", "feb",
             "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "st", "mt"}


def _norm_num(s: str) -> str:
    return re.sub(r"[\s,$€£]", "", s.lower())


def typed_values(text: str) -> frozenset[str]:
    """The values a statement states, as normalised strings with a type prefix (n:, t:, d:, q:, e:, u:, p:)."""
    t = text
    out: set[str] = set()
    for m in _MONTH_YEAR.finditer(t):
        out.add("d:%s-%02d" % (m.group(2), _MON[m.group(1).lower().rstrip(".")]))
    for m in _DMY.finditer(t):
        out.add("d:%s-%02d" % (m.group(2), _MON[m.group(1).lower().rstrip(".")]))
    for m in _ISO.finditer(t):
        out.add("d:%s-%02d" % (m.group(1), int(m.group(2))))
    for m in _TIME.finditer(t):
        out.add("t:" + re.sub(r"\s", "", m.group().lower()))
    for m in _QUOTED.finditer(t):
        out.add("q:" + re.sub(r"\W+", " ", m.group(1).lower()).strip())
    for m in _EMAIL.finditer(t):
        out.add("e:" + m.group().lower())
    for m in _URL.finditer(t):
        out.add("u:" + m.group().lower().rstrip(".,)"))
    scrub = _TIME.sub(" ", t)
    for m in _NUM.finditer(scrub):
        v = _norm_num(m.group())
        digits = re.sub(r"\D", "", v)
        if len(digits) >= 2 or "%" in v:
            out.add("n:" + v)
    # capitalised names that are not only a sentence's first word
    for m in _CAPS.finditer(t):
        name = m.group().strip()
        low = name.lower()
        if low in _STOPCAPS:
            continue
        words = [w for w in re.split(r"\s+", low) if w not in _STOPCAPS]
        if not words:
            continue
        at_start = t[:m.start()].strip(" \"'“‘([-*•0123456789.)") == ""
        if at_start and len(low.split()) == 1:
            continue
        out.add("p:" + " ".join(words))
    return frozenset(out)


def typed_overlap(a: frozenset[str], b: frozenset[str]) -> float:
    """Share of `a`'s typed values that `b` also states (1.0: all of them; defined as 0.0 when `a` has none)."""
    if not a:
        return 0.0
    return len(a & b) / len(a)


__all__ = ["Span", "body_start", "cut", "is_anaphoric", "is_dependent", "split_spans", "survivors", "typed_overlap", "typed_values"]
