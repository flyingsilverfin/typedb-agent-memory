"""DG1 step 1: rule-based class of a temporal question: point | range | duration | ordering | other."""
from __future__ import annotations
import re

UNIT = r"(days?|weeks?|months?|years?|hours?|minutes?|seconds?)"
_ORDER = re.compile(r"\b(which (?:one |event |trip |project |\w+ )?(?:did|do|was|were|happened|came|has|have)\b.*\b(first|earlier|earliest|later|latest|last|before|after|more recently|most recently)\b"
                    r"|which .*\b(first|earlier|earliest|more recently|most recently|latest)\b"
                    r"|\b(first|earlier|later|more recently|most recently|sooner)\b.*,? or\b"
                    r"|in what order|\bin order\b(?=[.?! ]*(?:mention|$))|in which order|the order in which|order of|chronolog|walk me through the order|list the order"
                    r"|who .*\b(first|earlier|more recently)\b|what .*\b(first|earlier|most recently)\b.*\bor\b)", re.I)
_DUR = re.compile(r"(how (?:many|much|long)\b.*\b" + UNIT + r"\b|how long\b|how much time|\b" + UNIT + r" (?:passed|elapsed|between|since)\b"
                  r"|how (?:many|much) \w+ (?:have|has|had) (?:passed|elapsed)|\bhow many " + UNIT + r"\b|time (?:between|elapsed))", re.I)
_RANGE = re.compile(r"(\bin the (?:last|past|previous) (?:\w+ )?" + UNIT + r"|\b(?:last|this past|past) (?:week|weekend|month|year|summer|spring|fall|winter|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
                    r"|\b(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+) " + UNIT + r" ago\b|\byesterday\b|\bin (?:january|february|march|april|may|june|july|august|september|october|november|december)\b"
                    r"|\bin (?:19|20)\d\d\b|\bbetween .* and .*(?:19|20)\d\d|\bon (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|\bthis (?:week|month|year)\b|\brecently\b|\bearlier this\b|\bthe other day\b)", re.I)
_POINT = re.compile(r"^\s*(?:and )?(?:when|what (?:date|day|time|month|year)|on what (?:date|day)|in what (?:month|year)|what year|what month)\b|\bwhen (?:did|was|is|will|were|does|do|has|have)\b", re.I)


def classify(q: str) -> str:
    if _ORDER.search(q) and not re.search(r"how (?:many|much|long)", q, re.I):
        return "ordering"
    if _DUR.search(q):
        return "duration"
    if _POINT.search(q):
        return "point"
    if _RANGE.search(q):
        return "range"
    return "other"
