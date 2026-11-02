"""The typed layer's resolver: pure code over an in-memory store, no model call.

The extractor (tam/typed/extract.py) turns one Add into validated statements. This module decides what each
statement does to the user's typed store, by comparing fact keys and validity intervals only:

* same key, same normalised value                                   -> restatement (add evidence, no new memory)
* same key, different value, new start after the current one's start -> supersession (old gets valid_to)
* same key, different value, new start before the current one's      -> late-arriving history (new gets valid_to,
                                                                        linked as superseded by the current one)
* same key, different value, starts that cannot be ordered            -> conflict (both stay current)
* kind retraction                                                     -> every memory with a target key retracted
                                                                        (history included), their evidence
                                                                        messages suppressed

and closes the gaps listed in docs/STAGE3.md: many-valued slots (the value joins the key, only a negation
supersedes), statements about the past (inserted closed, linked as superseded, never current), corrections (the
wrong value is retracted, the value it replaced is reopened), restated values and key normalisation.

Time. A statement's start is a span of instants. An instant is (day ordinal, seconds into the day, position of the
message in the user's stream), so two statements that carry only their message's time are ordered by when they
were said, down to message order inside one session (BEAM and LongMemEval give every message of a session the
same timestamp). An explicit time ("in 2019", "last week") is a span at its precision; "unknown" (a claim about
the whole past, such as "I have never ...", or a past state with no date) spans everything and is never ordered.
Two starts are ordered only when one span ends before the other begins.

The store mirrors schema/memory.tql: memories with fact_key, valid_from/valid_to and time_granularity, sourcing
(evidence), supersession, conflict and retraction; `current`, `superseded_chain`, `conflict_partners` and
`suppressed_messages` mirror the schema functions.
"""
from __future__ import annotations

import calendar
import datetime as dt
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Iterable, Optional

KINDS = ("fact", "preference", "event", "retraction")
TENSES = ("current", "past", "ever")
PRECISIONS = ("day", "week", "month", "year", "unknown")
NEG = float("-inf")
POS = float("inf")
EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)


# ------------------------------------------------------------------------------------------------ time
@dataclass(frozen=True)
class Span:
    """The instants a start (or end) may fall in. lo/hi are (day ordinal, seconds into the day, stream position)."""
    lo: tuple
    hi: tuple
    label: Optional[str]          # "2026-06-09", "2026-06", "2019", "week of 2026-06-01"; None when unknown
    precision: str                # day | week | month | year | unknown; "message" = the time it was said
    source: str                   # explicit | message | unknown

    @property
    def known(self) -> bool:
        return self.source != "unknown"

    def as_dict(self) -> dict:
        return {"label": self.label, "precision": self.precision, "source": self.source}


UNKNOWN = Span((NEG, NEG, NEG), (POS, POS, POS), None, "unknown", "unknown")


def before(a: Span, b: Span) -> bool:
    """a certainly starts before b."""
    return a.hi < b.lo


def utterance_span(said_at: dt.datetime, upos: int) -> Span:
    d = said_at.date()
    secs = said_at.hour * 3600 + said_at.minute * 60 + said_at.second
    inst = (d.toordinal(), float(secs), float(upos))
    return Span(inst, inst, d.isoformat(), "message", "message")


_DATE_RE = re.compile(r"^\s*(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?")


def parse_date(text: Optional[str]) -> Optional[tuple[dt.date, dt.date, str]]:
    """'2026', '2026-06', '2026-06-09' (anything after is ignored) -> (first day, last day, format precision)."""
    if not text or not isinstance(text, str):
        return None
    m = _DATE_RE.match(text)
    if not m:
        return None
    y = int(m.group(1))
    if not 1 <= y <= 9999:
        return None
    try:
        if m.group(3):
            d = dt.date(y, int(m.group(2)), int(m.group(3)))
            return d, d, "day"
        if m.group(2):
            mo = int(m.group(2))
            return dt.date(y, mo, 1), dt.date(y, mo, calendar.monthrange(y, mo)[1]), "month"
        return dt.date(y, 1, 1), dt.date(y, 12, 31), "year"
    except ValueError:
        return None


_COARSER = {"day": 0, "week": 1, "month": 2, "year": 3}


def explicit_span(text: Optional[str], precision: Optional[str], utter: Optional[Span] = None,
                  clamp: bool = True) -> Optional[Span]:
    """A model-resolved date at its precision. The coarser of the model's precision and the string's format
    wins (a model that says "day" for "2026-06" gets a month). With clamp, a span that contains the moment the
    statement was made ends there (a fact cannot start after it was stated: "this week", "today")."""
    p = parse_date(text)
    if p is None:
        return None
    lo, hi, fmt = p
    prec = precision if precision in _COARSER else fmt
    if _COARSER[fmt] > _COARSER[prec]:
        prec = fmt
    if prec == "week":
        hi = lo + dt.timedelta(days=6)
        label = "week of " + lo.isoformat()
    elif prec == "month" and fmt == "day":
        lo = lo.replace(day=1)
        hi = lo.replace(day=calendar.monthrange(lo.year, lo.month)[1])
        label = lo.strftime("%Y-%m")
    elif prec == "year" and fmt != "year":
        lo, hi = dt.date(lo.year, 1, 1), dt.date(lo.year, 12, 31)
        label = str(lo.year)
    else:
        label = {"day": lo.isoformat(), "month": lo.strftime("%Y-%m"), "year": str(lo.year)}[fmt]
    span_lo = (lo.toordinal(), NEG, NEG)
    span_hi = (hi.toordinal(), POS, POS)
    if clamp and utter is not None and utter.known and span_lo <= utter.lo < span_hi:
        span_hi = utter.hi
    return Span(span_lo, span_hi, label, prec, "explicit")


def end_dates(label: Optional[str]) -> Optional[tuple[dt.date, dt.date]]:
    """A valid_to label ("2026-06", "week of 2026-06-01", ...) -> (first day, last day)."""
    if not label:
        return None
    if label.startswith("week of "):
        p = parse_date(label[8:])
        return (p[0], p[0] + dt.timedelta(days=6)) if p else None
    p = parse_date(label)
    return (p[0], p[1]) if p else None


# ------------------------------------------------------------------------------------------------ keys
_SELF = {"user", "i", "me", "my", "myself", "the_user", "users", "user_s", "self"}


def _norm_part(s: str) -> str:
    s = s.strip().lower().replace("'s", "")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    s = re.sub(r"^(the|my|a|an)_", "", s)
    return s


def norm_slot(key: str, user_names: Iterable[str] = ()) -> str:
    """Model key -> 'subject|property'. A missing subject is the user; the user's own name maps to 'user'."""
    key = (key or "").split("=", 1)[0]
    if "|" in key:
        subj, prop = key.split("|", 1)
    else:
        subj, prop = "user", key
    subj, prop = _norm_part(subj), _norm_part(prop.replace("|", "_"))
    names = {_norm_part(n) for n in user_names if n} | {_norm_part(n.split()[0]) for n in user_names if n}
    if subj in _SELF or subj in names or not subj:
        subj = "user"
    return f"{subj}|{prop or 'unspecified'}"


_ARTICLES = {"the", "a", "an"}


_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MDY = re.compile(r"^\s*([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\s*$")
_DMY = re.compile(r"^\s*(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\.?,?\s+(\d{4})\s*$")


def _as_iso_date(v: str) -> Optional[str]:
    for rx, order in ((_MDY, "mdy"), (_DMY, "dmy")):
        m = rx.match(v)
        if m:
            a, b, y = m.groups()
            mon, day = (a, b) if order == "mdy" else (b, a)
            if mon in _MONTHS:
                try:
                    return dt.date(int(y), _MONTHS[mon], int(day)).isoformat()
                except ValueError:
                    return None
    return None


def norm_value(value: str) -> str:
    """Case, punctuation, articles, number/unit spacing and date spelling do not make a new value:
    '250 ms' == '250ms', 'April 5, 2024' == '2024-04-05'."""
    v = (value or "").lower()
    iso = _as_iso_date(v)
    if iso:
        v = iso
    v = re.sub(r"(\d)[,](\d{3})", r"\1\2", v)                 # 1,200 -> 1200
    v = re.sub(r"\bv(?=\d)", "", v)                              # "v5.3.0" == "5.3.0"
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", v)
    toks = [t for t in toks if t not in _ARTICLES]
    out: list[str] = []
    for t in toks:                                               # "250 ms" -> "250ms"
        if out and re.fullmatch(r"[0-9.]+", out[-1]) and re.fullmatch(r"[a-z]{1,4}", t):
            out[-1] += t
        else:
            out.append(t)
    return " ".join(out)


# ------------------------------------------------------------------------------------------------ inputs
@dataclass
class Statement:
    """One validated extractor statement (see tam/typed/extract.py for the JSON it comes from)."""
    kind: str
    text: str
    key: str
    value: str
    card: str = "one"                 # one | many
    neg: bool = False
    tense: str = "current"            # current | past | ever
    time_expr: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    precision: str = "unknown"
    correction: bool = False
    targets: list = field(default_factory=list)
    evidence: list = field(default_factory=list)   # indices into the Add's messages
    subjects: list = field(default_factory=list)
    updates: Optional[str] = None     # B0.2: the known key the user says this statement changes (model's flag)
    change_text: bool = False         # set by the echo guard: the value repeats a known one, the text reports a change
    tags: list = field(default_factory=list)       # P2 (prompt v4): 3-6 tags naming the thing and the attribute


MAX_MEMORY_TAGS = 10

CHANGE_CUE = re.compile(
    r"\b(?:now|updated?|new|newly|moved|changed?|switch(?:ed)?|instead|no longer|anymore|increased|decreased|"
    r"reduced|improved|dropped|raised|grew|upgrad\w*|downgrad\w*|revised|postponed|pushed back|delayed|"
    r"rescheduled|replac\w*|reached|back to|again|from \S+ to)\b", re.IGNORECASE)


def statement_key(s: "Statement", user_names: Iterable[str] = ()) -> tuple[str, str, str]:
    """(slot, key, compared value): a many-valued statement's value joins its key and its polarity is what is
    compared; a one-valued statement compares its normalised value ("not ..." when negated)."""
    slot = norm_slot(s.key, user_names)
    nval = norm_value(s.value)
    if s.card == "many":
        return slot, f"{slot}={nval}", "no" if s.neg else "yes"
    already = (nval.split() or [""])[0] in {"never", "no", "none", "not"}     # "never" with neg is still "never"
    return slot, slot, ("not " + nval) if s.neg and not already else nval


@dataclass
class MessageRef:
    message_id: str
    said_at: dt.datetime
    upos: int                        # position in the user's stream (Add order)
    role: str = "user"


# ------------------------------------------------------------------------------------------------ store
@dataclass
class Memory:
    mid: str
    kind: str
    text: str
    key: str                          # slot for one-valued facts; slot=value for many-valued ones
    slot: str
    value: str
    nvalue: str                       # normalised value; many-valued: polarity ("yes"/"no")
    card: str
    neg: bool
    tense: str
    start: Span
    valid_to: Optional[str] = None    # label of the end (ISO at its precision)
    valid_to_kind: Optional[str] = None   # successor | stated | bound (ended no later than) | None
    time_expression: Optional[str] = None
    recorded_at: str = ""             # the Add's latest message time (ISO)
    add_index: int = 0
    evidence: list = field(default_factory=list)       # message ids
    stated: list = field(default_factory=list)         # dates it was stated (one per evidence group)
    subjects: list = field(default_factory=list)
    status: str = "activated"
    corrects: list = field(default_factory=list)       # mids this memory corrected
    upos: int = 0                     # stream position of its first evidence message (date order of lines)
    flagged: bool = False             # the extractor said this statement changes a known value (B0.2)
    tags: list = field(default_factory=list)          # P2 (prompt v4): the extractor's tags, merged on restatement

    @property
    def open(self) -> bool:
        return self.valid_to is None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["start"] = self.start.as_dict()
        return d


@dataclass
class Supersession:
    superseded: str
    successor: str
    recorded_at: str
    void: bool = False                # set when the successor is retracted by a correction (link kept, inert)


@dataclass
class Conflict:
    a: str
    b: str
    recorded_at: str


@dataclass
class Extension:
    base: str                         # the memory that still holds
    addition: str                     # the same thing with more detail (schema: extension)
    recorded_at: str


@dataclass
class Retraction:
    request: list                     # message ids that asked for it
    memories: list
    messages: list                    # suppressed evidence messages
    targets: list
    reason: str                       # forget | correction
    recorded_at: str


class TypedStore:
    """One user's typed memories and the governance relations between them (one memory_space)."""

    def __init__(self, user_id: str, user_names: Iterable[str] = (), suppress_on_correction: bool = False,
                 same_thing: Optional[float] = None, extend_on_superset: bool = False,
                 ordered_never: bool = False, require_update_flag: bool = False):
        """same_thing: cosine threshold of the "same thing?" check (B0). With it, apply() needs one vector per
        statement; a one-valued statement joins the variant of its slot whose memories it is most similar to
        (at or above the threshold), else it opens a new variant (`slot#2`, ...), so unrelated facts that the
        model put under one key never supersede or conflict; never-claims conflict with similar positive
        memories. None = Phase A behaviour (keys alone decide). extend_on_superset: a value that contains the
        current one plus more ("HTML5 validation" -> "HTML5 validation and a JS fallback") is an extension, not
        a supersession."""
        self.user_id = user_id
        self.user_names = [n for n in user_names if n]
        self.suppress_on_correction = suppress_on_correction
        self.same_thing = same_thing
        self.extend_on_superset = extend_on_superset
        # B0.2. ordered_never: a never-claim conflicts only with a positive memory stated before it; a positive
        # statement after a never-claim supersedes it. require_update_flag: a forward supersession (a later
        # different value, a negation, a positive after a never-claim) needs the extractor's `updates` flag naming
        # this slot; without it the two values coexist, unlinked. History placement stays pure code.
        self.ordered_never = ordered_never
        self.require_update_flag = require_update_flag
        self.vec: dict = {}                               # mid -> unit vector of the memory's text
        self.pos_vec: dict = {}                           # never-claim mid -> vector of its positive form
        self.extensions: list[Extension] = []
        self.memories: dict[str, Memory] = {}
        self.supersessions: list[Supersession] = []
        self.conflicts: list[Conflict] = []
        self.retractions: list[Retraction] = []
        self.log: list[dict] = []
        self.latest: Optional[dt.datetime] = None       # "now" = the latest message time seen for this user
        self.slot_card: dict[str, str] = {}               # slot -> one | many, fixed by its first statement
        self._n = 0

    # ---------------------------------------------------------------- read side (mirrors the schema functions)
    def retracted_ids(self, reason: Optional[str] = None) -> set:
        return {m for r in self.retractions if reason is None or r.reason == reason for m in r.memories}

    def _live_links(self) -> list[Supersession]:
        # A correction voids the links into the wrong value (which reopens what it replaced); forgetting a newer
        # value does not make the older one current again, so links to forgotten memories stay live.
        return [s for s in self.supersessions if not s.void]

    def successors(self, mid: str) -> list[str]:
        return [s.successor for s in self._live_links() if s.superseded == mid]

    def predecessors(self, mid: str) -> list[str]:
        return [s.superseded for s in self._live_links() if s.successor == mid]

    def is_current(self, m: Memory, now: Optional[dt.date] = None) -> bool:
        if m.status != "activated" or m.mid in self.retracted_ids() or self.successors(m.mid):
            return False
        if m.tense == "past":                       # a statement about the past is never current
            return False
        if m.valid_to is not None:
            if now is None:
                return False
            end = end_dates(m.valid_to)
            if end is None or end[1] < now or (m.valid_to_kind == "bound" and end[0] <= now):
                return False
        return True

    def current(self, now: Optional[dt.date] = None) -> list[Memory]:
        """current_memories(space, now): activated, not superseded, not expired, not retracted."""
        now = now or (self.latest.date() if self.latest else None)
        return [m for m in self.memories.values() if self.is_current(m, now)]

    def superseded_chain(self, mid: str) -> list[Memory]:
        """Every older value, transitively, newest first; retracted ones are passed through but not returned."""
        dead = self.retracted_ids()
        out, seen, todo = [], {mid}, [mid]
        while todo:
            cur = todo.pop(0)
            for p in self.predecessors(cur):
                if p not in seen:
                    seen.add(p)
                    if p not in dead:
                        out.append(self.memories[p])
                    todo.append(p)
        return out

    def conflict_partners(self, mid: str) -> list[Memory]:
        """The current memories that disagree with mid (a superseded or retracted partner no longer conflicts)."""
        out = []
        for c in self.conflicts:
            other = c.b if c.a == mid else c.a if c.b == mid else None
            if other and self.is_current(self.memories[other], self.latest.date() if self.latest else None):
                out.append(self.memories[other])
        return out

    def suppressed_messages(self) -> set:
        return {m for r in self.retractions for m in r.messages}

    def key_list(self, chunk_text: str = "", max_keys: int = 80, describe: bool = False,
                 show_tags: bool = False) -> list[str]:
        """The user's current fact keys with their values, for the extractor prompt. Over max_keys, the keys
        sharing most words with the chunk are kept, then the most recently stated ones. With describe, each line
        ends with the latest memory's text as a short description, and each variant of a slot is its own line.
        With show_tags (P2, prompt v4), the line also lists the tags of its memories (latest first, at most 6), so
        the extractor can reuse them."""
        slots: dict[str, list[Memory]] = {}
        for m in self.current():
            group = m.key if (describe and m.card == "one") else m.slot
            slots.setdefault(group, []).append(m)
        lines = []
        for group, ms in slots.items():
            ms.sort(key=lambda m: m.add_index)
            slot = ms[0].slot
            many = any(m.card == "many" for m in ms)
            vals = []
            for m in ms:
                v = "not " + m.value if m.neg else m.value
                if v not in vals:
                    vals.append(v)
            mark = " (many)" if many else (" (conflicting)" if len(vals) > 1 else "")
            line = f"{slot}{mark} = " + "; ".join(vals)[:160]
            if describe:
                desc = ms[-1].text if len(ms[-1].text) <= 90 else ms[-1].text[:87].rstrip() + "..."
                line += f"  ({desc})"
            if show_tags:
                tags = []
                for m in reversed(ms):
                    tags += [t for t in m.tags if t not in tags]
                if tags:
                    line += "  [tags: " + "; ".join(tags[:6]) + "]"
            lines.append((group, max(m.add_index for m in ms), line))
        if len(lines) > max_keys:
            words = set(re.findall(r"[a-z0-9]{3,}", chunk_text.lower()))

            def overlap(line):
                return len(set(re.findall(r"[a-z0-9]{3,}", line[2].lower().replace("_", " "))) & words)
            by_overlap = sorted(lines, key=lambda l: (-overlap(l), -l[1]))
            keep = {l[0] for l in by_overlap[: max_keys - 20]}
            keep |= {l[0] for l in sorted(lines, key=lambda l: -l[1])[:20]}
            lines = [l for l in lines if l[0] in keep]
        return [l[2] for l in sorted(lines, key=lambda l: l[0])]

    # ---------------------------------------------------------------- write side
    def _new_id(self) -> str:
        self._n += 1
        return f"mem{self._n:04d}"

    def _note(self, action: str, stmt_i: int, add_index: int, **kw) -> None:
        self.log.append({"add": add_index, "stmt": stmt_i, "action": action, **kw})

    def _supersede(self, old: Memory, new: Memory, at: str) -> None:
        self.supersessions.append(Supersession(old.mid, new.mid, at))

    def apply(self, statements: list[Statement], msgs: list[MessageRef], add_index: int = 0,
              recorded_at: Optional[str] = None, vectors=None, pos_vectors=None) -> list[dict]:
        """Resolve one Add's statements, in order of their first evidence message. Returns this Add's log.
        vectors: one unit vector per statement (its text), needed when same_thing is set. pos_vectors: for a
        never-claim, the vector of positive_form(text) (None for other statements)."""
        self._vectors = vectors
        start_log = len(self.log)
        for m in msgs:
            if self.latest is None or m.said_at > self.latest:
                self.latest = m.said_at
        rec = recorded_at or (max(m.said_at for m in msgs).isoformat() if msgs else "")
        order = sorted(range(len(statements)),
                       key=lambda i: (min(statements[i].evidence) if statements[i].evidence else len(msgs), i))
        for i in order:
            s = statements[i]
            ev = [msgs[j] for j in sorted(set(s.evidence)) if 0 <= j < len(msgs)]
            if not ev:
                self._note("skip", i, add_index, reason="no evidence message")
                continue
            if s.kind == "retraction":
                self._retract(s, i, ev, add_index, rec)
            else:
                self._vec_now = None if vectors is None else vectors[i]
                self._pos_now = None if pos_vectors is None else pos_vectors[i]
                self._ev_now = ev
                self._tags_now = list(s.tags or [])
                self._resolve(s, i, ev, add_index, rec)
        return self.log[start_log:]

    # retraction -------------------------------------------------------------------------------------------
    def _matches(self, m: Memory, target: str) -> bool:
        if "=" in target:
            slot, _, val = target.partition("=")
            return m.key == target or (m.card == "one" and m.slot == slot and m.nvalue == val)
        if target.endswith("|*"):
            return m.slot.startswith(target[:-1])
        return m.slot == target

    def _norm_target(self, t: str) -> str:
        t = (t or "").strip()
        if t.endswith("|*") or t.endswith("|"):
            subj = norm_slot(t.rstrip("*").rstrip("|") + "|x", self.user_names).split("|")[0]
            return subj + "|*"
        slot = norm_slot(t, self.user_names)
        if "=" in t:
            return slot + "=" + norm_value(t.split("=", 1)[1])
        return slot

    def _retract(self, s: Statement, i: int, ev: list[MessageRef], add_index: int, rec: str) -> None:
        targets = [self._norm_target(t) for t in (s.targets or [s.key]) if t]
        dead = self.retracted_ids("forget")      # a corrected memory can still be forgotten (and its messages hidden)
        hit = [m for m in self.memories.values()
               if m.mid not in dead and any(self._matches(m, t) for t in targets)]
        if not hit:
            self._note("retraction-unmatched", i, add_index, targets=targets, text=s.text)
            return
        msgs = sorted({e for m in hit for e in m.evidence})
        self.retractions.append(Retraction([e.message_id for e in ev], [m.mid for m in hit], msgs, targets,
                                           "forget", rec))
        self._note("retract", i, add_index, targets=targets, memories=[m.mid for m in hit], suppressed=msgs)

    # facts, preferences, events ---------------------------------------------------------------------------
    def known_pairs(self) -> set:
        """(key, normalised value) of every current memory: what the extractor was shown as KNOWN KEYS (a
        one-valued memory by its slot, whatever variant it sits in)."""
        return {(m.slot if m.card == "one" else m.key, m.nvalue) for m in self.current()}

    def _make(self, s: Statement, ev: list[MessageRef], add_index: int, rec: str) -> Memory:
        slot, key, polarity = statement_key(s, self.user_names)
        many = s.card == "many"
        utter = utterance_span(ev[0].said_at, ev[0].upos)
        tense = s.tense
        if s.kind == "event" and tense == "past":
            tense = "current"              # an occurrence record stays true; its time is when it happened
        if tense == "past" and (polarity.split() or [""])[0] == "never":
            tense = "ever"                 # "has never done X" is a claim about the whole past, not an ended state
        if tense == "ever":
            start = UNKNOWN
        elif tense == "past":
            start = explicit_span(s.start, s.precision, utter, clamp=False) or UNKNOWN
        else:
            start = explicit_span(s.start, s.precision, utter) or utter
        m = Memory(mid=self._new_id(), kind=s.kind, text=s.text.strip(), key=key, slot=slot, value=s.value.strip(),
                   nvalue=polarity, card="many" if many else "one", neg=bool(s.neg), tense=tense, start=start,
                   time_expression=s.time_expr, recorded_at=rec, add_index=add_index,
                   evidence=[e.message_id for e in ev], stated=[ev[0].said_at.date().isoformat()],
                   subjects=list(s.subjects or []), upos=ev[0].upos,
                   flagged=bool(s.updates) and norm_slot(s.updates, self.user_names) == slot,
                   tags=list(s.tags or [])[:MAX_MEMORY_TAGS])
        end = self._end_span(s, utter)
        if end is not None and s.kind != "event":
            m.valid_to, m.valid_to_kind = end.label, "stated"
        elif tense == "past":
            m.valid_to, m.valid_to_kind = utter.label, "bound"
        return m

    @staticmethod
    def _end_span(s: Statement, utter: Optional[Span]) -> Optional[Span]:
        """The stated end; the model's precision applies to it when it gave no start."""
        return explicit_span(s.end, s.precision if not s.start else None, utter, clamp=False)

    def _add_evidence(self, m: Memory, ev: list[MessageRef]) -> None:
        for e in ev:
            if e.message_id not in m.evidence:
                m.evidence.append(e.message_id)
        d = ev[0].said_at.date().isoformat()
        if d not in m.stated:
            m.stated.append(d)
        for t in getattr(self, "_tags_now", None) or []:      # P2: a restatement's tags join the memory's (cap 10)
            if t not in m.tags and len(m.tags) < MAX_MEMORY_TAGS:
                m.tags.append(t)

    def _same_key(self, key: str) -> list[Memory]:
        dead = self.retracted_ids()
        return [m for m in self.memories.values() if m.key == key and m.mid not in dead]

    def _resolve(self, s: Statement, i: int, ev: list[MessageRef], add_index: int, rec: str) -> None:
        if s.kind != "event":
            # a slot has one cardinality: the first statement about it fixes it ("Rachel moved to Chicago" as one
            # value, then "moved back to the suburbs" as a many-valued item would never meet)
            slot = norm_slot(s.key, self.user_names)
            card = self.slot_card.setdefault(slot, s.card)
            if card != s.card:
                s = replace(s, card=card)
                self._note("card-fixed", i, add_index, key=slot, card=card)
        new = self._make(s, ev, add_index, rec)
        vec = getattr(self, "_vec_now", None)
        if vec is not None:
            self.vec[new.mid] = vec
        pos = getattr(self, "_pos_now", None)
        if pos is not None:
            self.pos_vec[new.mid] = pos
        if self.same_thing is not None and vec is not None and new.card == "one":
            self._choose_variant(new, i, add_index)
        same = self._same_key(new.key)
        current = [m for m in same if m.open and not self.successors(m.mid) and m.tense != "past"]
        if s.correction:
            self._correct(new, s, i, add_index, rec, current)
            same = self._same_key(new.key)
            current = [m for m in same if m.open and not self.successors(m.mid) and m.tense != "past"]

        # 1. restatement: the same value, current (or, for a statement about the past, in the key's history)
        for m in current:
            if m.nvalue == new.nvalue and new.tense != "past" and s.change_text and self._may_supersede(new) \
                    and before(m.start, new.start):
                # the value repeats the current one but the text reports a change ("Rachel moved back to the
                # suburbs" written with the known value "Chicago"): the newer statement replaces the older one
                self.memories[new.mid] = new
                m.valid_to, m.valid_to_kind = new.start.label, "successor"
                self._supersede(m, new, rec)
                self._note("supersede", i, add_index, old=m.mid, new=new.mid, key=new.key, old_value=m.value,
                           new_value=new.value, valid_to=m.valid_to, via="changed-text")
                return
            if m.nvalue == new.nvalue and new.tense != "past":
                self._add_evidence(m, ev)
                m.corrects += [x for x in new.corrects if x not in m.corrects]
                if new.start.known and m.start.known and before(new.start, m.start) and not self.predecessors(m.mid):
                    m.start = new.start            # an earlier known start for the same value
                self._note("restate", i, add_index, memory=m.mid, key=m.key, value=m.value)
                # the restatement is a new statement too: a different current value that certainly started
                # before it is superseded by the restated memory (this is how a conflict gets resolved later)
                for c in current:
                    if c is not m and c.nvalue != new.nvalue and before(c.start, new.start) \
                            and self._may_supersede(new) and not (self.ordered_never and _is_never(c) != _is_never(m)):
                        c.valid_to, c.valid_to_kind = new.start.label, "successor"
                        self._supersede(c, m, rec)
                        self._note("supersede", i, add_index, old=c.mid, new=m.mid, key=m.key, old_value=c.value,
                                   new_value=m.value, valid_to=c.valid_to, via="restatement")
                return
        if new.tense == "past":
            for m in sorted(same, key=lambda x: not x.open):      # an open value first: "used to" closes it
                if m.nvalue == new.nvalue:
                    if m.open:
                        # "I used to live in Berlin" while Berlin is current: the state ended.
                        end = self._end_span(s, None)
                        m.valid_to = end.label if end else new.valid_to
                        m.valid_to_kind = "stated" if end else "bound"
                        self._add_evidence(m, ev)
                        self._note("close", i, add_index, memory=m.mid, key=m.key, valid_to=m.valid_to)
                    else:
                        self._add_evidence(m, ev)
                        self._note("restate-history", i, add_index, memory=m.mid, key=m.key, value=m.value)
                    return

        # 2. a statement about the past: inserted closed, linked before the current value, never current
        if new.tense == "past":
            self.memories[new.mid] = new
            succ = [c for c in current if c.nvalue != new.nvalue and (not new.start.known or before(new.start, c.start)
                                                                     or not c.start.known)]
            if succ:
                c = self._splice_before(new, succ[0], rec)
                if new.valid_to_kind == "bound" and c.start.known and c.start.label:
                    new.valid_to, new.valid_to_kind = c.start.label, "successor"
                self._note("history", i, add_index, memory=new.mid, key=new.key, value=new.value, successor=c.mid)
            else:
                self._note("history", i, add_index, memory=new.mid, key=new.key, value=new.value, successor=None)
            return

        # 3. no current value: insert; earlier closed values of the slot without a successor are linked to it
        self.memories[new.mid] = new
        if not current:
            linked = []
            for h in same:
                if h.mid != new.mid and not h.open and not self.successors(h.mid) and h.nvalue != new.nvalue \
                        and (not h.start.known or not new.start.known or before(h.start, new.start)):
                    self._supersede(h, new, rec)
                    linked.append(h.mid)
            self._note("insert", i, add_index, memory=new.mid, key=new.key, value=new.value, linked_history=linked)
            self._never_conflicts(new, i, add_index, rec)
            return

        # 4. a different value than the current one(s): order the starts
        if self.extend_on_superset and not _is_never(new):
            for c in current:
                if _superset(c.nvalue, new.nvalue) and not _is_never(c):
                    # the same value with less detail ("Bootstrap 5.3.0" then "5.3.0"): a restatement of c
                    self._add_evidence(c, ev)
                    self._note("restate", i, add_index, memory=c.mid, key=c.key, value=c.value, via="subset",
                               new_value=new.value)
                    del self.memories[new.mid]
                    self.vec.pop(new.mid, None)
                    self.pos_vec.pop(new.mid, None)
                    return
        for c in current:
            if c.nvalue == new.nvalue:
                continue
            if self.ordered_never and _is_never(c) != _is_never(new):
                continue                       # a never-claim and a positive statement: _never_conflicts orders them
            if self.extend_on_superset and _superset(new.nvalue, c.nvalue) and not _is_never(c):
                self.extensions.append(Extension(c.mid, new.mid, rec))
                self._note("extend", i, add_index, base=c.mid, addition=new.mid, key=new.key, base_value=c.value,
                           value=new.value)
                continue
            if before(c.start, new.start):
                if not self._may_supersede(new):
                    self._note("coexist", i, add_index, old=c.mid, new=new.mid, key=new.key, old_value=c.value,
                               new_value=new.value, reason="no update flag")
                    continue
                c.valid_to, c.valid_to_kind = new.start.label, "successor"
                self._supersede(c, new, rec)
                self._note("supersede", i, add_index, old=c.mid, new=new.mid, key=new.key,
                           old_value=c.value, new_value=new.value, valid_to=c.valid_to, flagged=new.flagged)
            elif before(new.start, c.start):
                succ = self._splice_before(new, c, rec)
                new.valid_to, new.valid_to_kind = succ.start.label, "successor"
                self._note("history-late", i, add_index, memory=new.mid, successor=succ.mid, key=new.key,
                           value=new.value, current_value=c.value)
            else:
                self.conflicts.append(Conflict(c.mid, new.mid, rec))
                self._note("conflict", i, add_index, a=c.mid, b=new.mid, key=new.key, a_value=c.value,
                           b_value=new.value, a_start=c.start.as_dict(), b_start=new.start.as_dict())
        if new.open and not self.successors(new.mid):
            self._never_conflicts(new, i, add_index, rec)

    # the "same thing?" check (B0) ----------------------------------------------------------------------------
    def _sim(self, a: str, b: str) -> Optional[float]:
        if a in self.vec and b in self.vec:
            return float(self.vec[a] @ self.vec[b])
        return None

    def _choose_variant(self, new: Memory, i: int, add_index: int) -> None:
        """Put a one-valued statement in the variant of its slot it is the same thing as: the variant holding
        the same current value (a restatement needs no check), else the variant whose memories are most similar
        if at or above the threshold, else a new variant `slot#n`."""
        dead = self.retracted_ids()
        group: dict[str, list[Memory]] = {}
        for m in self.memories.values():
            if m.slot == new.slot and m.card == "one" and m.mid not in dead:
                group.setdefault(m.key, []).append(m)
        if not group:
            return
        if new.tense != "past":
            for key, ms in group.items():
                if any(m.nvalue == new.nvalue and m.open and not self.successors(m.mid) for m in ms):
                    new.key = key
                    return
        scores = {}
        for key, ms in group.items():
            cur = [m for m in ms if m.open and not self.successors(m.mid)] or ms
            sims = [x for x in (self._sim(m.mid, new.mid) for m in cur) if x is not None]
            if sims:
                scores[key] = max(sims)
        best = max(scores, key=scores.get) if scores else None
        if best is not None and scores[best] >= self.same_thing:
            new.key = best
            return
        n = 2
        while f"{new.slot}#{n}" in group:
            n += 1
        new.key = f"{new.slot}#{n}"
        self._note("new-variant", i, add_index, key=new.key, value=new.value, nearest=best,
                   cosine=round(scores[best], 3) if best else None)

    def _never_conflicts(self, new: Memory, i: int, add_index: int, rec: str) -> None:
        """A never-claim conflicts with every current positive memory or event of its slot that is the same
        thing (cosine at or above the threshold), and with the single most similar one of another slot; a
        positive memory likewise with current never-claims."""
        if self.same_thing is None or new.mid not in self.vec:
            return
        neg_new = _is_never(new)
        paired = {frozenset((c.a, c.b)) for c in self.conflicts}
        cands = []
        for m in self.current():
            if m.mid == new.mid or _is_never(m) == neg_new or frozenset((m.mid, new.mid)) in paired:
                continue
            never, positive = (new, m) if neg_new else (m, new)
            nv = self.pos_vec.get(never.mid, self.vec.get(never.mid))
            sim = float(nv @ self.vec[positive.mid]) if nv is not None and positive.mid in self.vec else None
            if sim is not None and sim >= self.same_thing:
                cands.append((sim, m))
        same_slot = [c for c in cands if c[1].slot == new.slot]
        other = sorted((c for c in cands if c[1].slot != new.slot), key=lambda c: -c[0])[:1]
        for sim, m in same_slot + other:
            never, positive = (new, m) if neg_new else (m, new)
            if self.ordered_never and _said_order(positive) > _said_order(never):
                # the user said they never did it, then that they did: a change, not a contradiction
                if self._may_supersede(positive):
                    never.valid_to, never.valid_to_kind = positive.start.label, "successor"
                    self._supersede(never, positive, rec)
                    self._note("supersede", i, add_index, old=never.mid, new=positive.mid, key=positive.key,
                               old_value=never.value, new_value=positive.value, valid_to=never.valid_to,
                               via="after-never", cosine=round(sim, 3))
                else:
                    self._note("coexist", i, add_index, old=never.mid, new=positive.mid, key=positive.key,
                               reason="positive after never-claim, no update flag", cosine=round(sim, 3))
                continue
            self.conflicts.append(Conflict(m.mid, new.mid, rec))
            self._note("conflict-never", i, add_index, a=m.mid, b=new.mid, a_key=m.key, b_key=new.key,
                       a_value=m.value, b_value=new.value, cosine=round(sim, 3))

    def _may_supersede(self, new: Memory) -> bool:
        """A forward supersession by `new` is allowed: always in pure-code configs; with require_update_flag only
        when the extractor flagged the statement as changing this slot."""
        return not self.require_update_flag or new.flagged

    def _splice_before(self, new: Memory, c: Memory, rec: str) -> Memory:
        """Put new into c's chain at its place by start: walk back while a predecessor certainly starts after
        new; link new before the memory reached, and after a predecessor that certainly starts before it.
        Returns new's successor."""
        while True:
            later = [self.memories[l.superseded] for l in self.supersessions
                     if l.successor == c.mid and not l.void and new.start.known
                     and self.memories[l.superseded].start.known
                     and before(new.start, self.memories[l.superseded].start)
                     and self.memories[l.superseded].nvalue != new.nvalue]
            if not later:
                break
            c = later[0]
        for link in self.supersessions:
            if link.successor == c.mid and not link.void:
                p = self.memories[link.superseded]
                if p.start.known and new.start.known and before(p.start, new.start):
                    link.void = True
                    self._supersede(p, new, rec)
                    p.valid_to, p.valid_to_kind = new.start.label, "successor"
        self._supersede(new, c, rec)
        return c

    def _correct(self, new: Memory, s: Statement, i: int, add_index: int, rec: str, current: list[Memory]) -> None:
        """'That was wrong' (not 'that changed'): retract the wrong value(s), reopen what they had replaced."""
        if s.targets:
            targets = [self._norm_target(t) for t in s.targets]
            dead = self.retracted_ids()
            wrong = [m for m in self.memories.values() if m.mid not in dead
                     and not (m.key == new.key and m.nvalue == new.nvalue)
                     and any(self._matches(m, t) for t in targets)]
        else:
            wrong = [m for m in current if m.nvalue != new.nvalue]
        if not wrong:
            self._note("correction-unmatched", i, add_index, key=new.key, value=new.value)
            return
        msgs = sorted({e for m in wrong for e in m.evidence}) if self.suppress_on_correction else []
        self.retractions.append(Retraction(list(new.evidence), [m.mid for m in wrong], msgs,
                                           [m.key for m in wrong], "correction", rec))
        new.corrects = [m.mid for m in wrong]
        reopened = []
        for w in wrong:
            for link in self.supersessions:
                if link.successor == w.mid and not link.void:
                    link.void = True
                    p = self.memories[link.superseded]
                    if p.valid_to_kind == "successor":
                        p.valid_to, p.valid_to_kind = None, None
                        reopened.append(p.mid)
        self._note("correct", i, add_index, retracted=[m.mid for m in wrong], reopened=reopened, key=new.key)

    # ---------------------------------------------------------------- dump
    def dump(self) -> dict:
        now = self.latest.date() if self.latest else None
        cur = {m.mid for m in self.current(now)}
        return {
            "user_id": self.user_id,
            "now": now.isoformat() if now else None,
            "memories": [dict(m.as_dict(), current=m.mid in cur) for m in self.memories.values()],
            "supersessions": [asdict(s) for s in self.supersessions],
            "conflicts": [asdict(c) for c in self.conflicts],
            "extensions": [asdict(e) for e in self.extensions],
            "retractions": [asdict(r) for r in self.retractions],
            "suppressed_messages": sorted(self.suppressed_messages()),
            "log": self.log,
        }


_NEG_WORDS = re.compile(r"\b(?:never(?: ever)?|not ever|no longer|hasn't|haven't|has not|have not|didn't|did not|"
                        r"doesn't|does not|don't|do not)\b\s*", re.IGNORECASE)


def positive_form(text: str) -> str:
    """'The user has never integrated any Flask-Login' -> 'The user has integrated Flask-Login': what a
    never-claim denies. Negation pulls embeddings apart only a little, but enough to hide a contradiction
    (cosine 0.77-0.83 against 0.88-0.95 in the positive form on the B0 sample), so never-claims are matched in
    this form."""
    t = _NEG_WORDS.sub("", text)
    t = re.sub(r"\bany\s+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def looks_never(s: "Statement") -> bool:
    """Before resolution: is this statement a never-claim (its value starts with never, or a whole-past claim
    that is negative)?"""
    first = (norm_value(s.value).split() or [""])[0]
    return first == "never" or (s.tense == "ever" and (s.neg or first in {"no", "none", "not", "false"}))


_NEVER_FIRST = {"never"}
_NEG_FIRST = {"no", "none", "not", "false"}


def _is_never(m: Memory) -> bool:
    """A claim that something never happened / never held ("I have never used Flask-Login")."""
    first = (m.nvalue.split() or [""])[0]
    return first in _NEVER_FIRST or (m.tense == "ever" and (m.neg or first in _NEG_FIRST))


def _said_order(m: Memory) -> tuple:
    """When a memory was first said: (date, position in the user's stream)."""
    return ((m.stated or [""])[0], m.upos)


def _superset(a: str, b: str) -> bool:
    """Value a holds every token of value b and more: the same thing with more detail (a negated value never
    contains its positive)."""
    if a.startswith("not ") or b.startswith("not "):
        return False
    ta, tb = set(a.split()), set(b.split())
    return bool(tb) and tb < ta


def ms_to_datetime(ts: Optional[int]) -> dt.datetime:
    return EPOCH + dt.timedelta(milliseconds=int(ts or 0))
