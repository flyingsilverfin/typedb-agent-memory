"""E1 "same thing?" check inside a slot, by code: two statements with the same subject and attribute can still be
about different things when the model reuses a generic attribute ("understanding probability" for P(heads) = 1/2 and
for P(rolling a 4) = 1/6; "learning goal" for eight different goals). N2 found such pairs are a third of the wrong
updates, and a typed comparison of two values cannot see them.

The **residual** of a statement is what its sentence says besides the subject, the attribute and the value: its
content words (tam/tags/derive.words: lemmatised, stopwords, numbers and the user's name dropped) minus the words of
the subject name, the attribute and the value, minus generic state and change verbs ("lives", "moved", "improved",
"now", "plans"), which say that a value holds or changed, not which thing it belongs to. Two statements of one slot
are about the same thing when the classifier calls them the same value (identical, equivalent, refinement,
generalisation), when either residual is empty (nothing in the sentence tells them apart), or when the residuals'
overlap (Jaccard) is at least JACCARD (calibrated in scripts/typed_e1_calib.py thing, on users outside every
evaluation set; docs/E1.md).
"""
from __future__ import annotations

from tam.tags.derive import user_tokens, words

JACCARD = 0.10       # a link guard only: at 0.10 it keeps 30 / 39 same-thing pairs of one slot and blocks 27 / 64 others

GENERIC = set("""
live lives lived living move moves moved moving work works worked working start starts started starting stop stops
stopped switch switched switching change changes changed changing update updated updating improve improves improved
improving increase increased decrease decreased reduce reduced reducing current currently recently new old
previous previously still begin began begun finish finished complete completed become became remain remains set
reach reached drop dropped rise rose grow grew grown go going went gone come came plan plans planned planning
decide decided take took taken give gave given hold holds held keep keeps kept aim aims aimed aiming goal trying
tried tries want wanted wanting already ago around approximately total overall believe believes believed
understand understands understood know knows knew learn learns learned learning calculate calculates calculated
calculating consider considers considered considering expect expects expected hope hopes hoping intend intends
intended mention mentions mentioned say says said note notes noted share shares shared tell tells told state
states stated confirm confirms confirmed find finds found see sees saw look looks looking make makes made
get gets got getting currently since until today now day week month year time
""".split())


def residual(text: str, subject: str, attribute: str, value: str, user_name: str | None = None) -> set:
    ut = user_tokens(user_name)
    drop = set(words(subject or "", ut)) | set(words(attribute or "", ut)) | set(words(value or "", ut))
    return {w for w in words(text or "", ut) if w not in drop and w not in GENERIC and w != "user"}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def same_thing(ra: set, rb: set, threshold: float = JACCARD) -> bool:
    if not ra or not rb:
        return True
    return jaccard(ra, rb) >= threshold
