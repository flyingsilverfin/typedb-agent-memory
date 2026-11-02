"""Value normaliser: a memory's value (and, where the value is bare, its text and key) as typed atoms.

An **atom** is one typed piece of a value:

* ``quantity``: a number with a unit, converted to a base unit (ms/s/min/h/day -> s; B/KB/MB -> bytes; mm/cm/km/mi
  -> m; $/EUR/... -> money per currency; % ; px; a counted noun such as "165 commits" -> ``count:commit``; a rate
  such as "1,200 calls per day" -> ``count:call/day``; a ratio "4 out of 5"; a range "5-7 months"). It is an
  interval [lo, hi] in base units with a comparator (= exact, ~ approximate, < upper bound, > lower bound) and the
  resolution of the number as written (``step``: 1.4 s has a step of 0.1 s, so 1.43 s refines it).
* ``version``: a software version with its name ("Bootstrap v5.3.0" -> bootstrap, (5, 3, 0)); a bare version takes
  its name from the text ("Marshmallow 3.19.0") or the key (``python_version``).
* ``date``: a date or date-time as an interval of minutes at its precision (year, month, week, day, minute);
  a missing year comes from the day it was said.
* ``clock``: a time of day without a date ("3 PM", "16:30").
* ``status``: a lifecycle word (planned / in_progress / done / blocked / cancelled).
* ``bool``: yes / no style values.

Whatever is left of the value after the atoms are taken out is the **residual**: content tokens, case-folded,
light-stemmed, stopwords removed; ``items`` are the value split at commas, semicolons, "and", "&", "+".

A memory's **polarity** is pos, neg (a current negative: "no longer", "not X", value "no") or never (a claim about
the whole past: "has never ...").

Text-level atoms (every atom of the memory's sentence) are kept for two uses: giving a bare value its unit, name,
comparator or year, and a fallback alignment when two values are of different types (relate.py). "from X to Y",
"up from X", "initially X ... now Y" mark atoms as ``from`` / ``to`` (a transition the sentence itself reports).
"""
from __future__ import annotations

import calendar
import datetime as dt
import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Optional

# ------------------------------------------------------------------------------------------------ vocabularies
_TIME = {"ms": 0.001, "msec": 0.001, "msecs": 0.001, "millisecond": 0.001, "milliseconds": 0.001,
         "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
         "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
         "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
         "day": 86400.0, "days": 86400.0, "week": 604800.0, "weeks": 604800.0, "wk": 604800.0, "wks": 604800.0,
         "month": 2629746.0, "months": 2629746.0, "year": 31556952.0, "years": 31556952.0, "yr": 31556952.0,
         "yrs": 31556952.0}
_DATA = {"b": 1.0, "byte": 1.0, "bytes": 1.0, "kb": 1e3, "kilobyte": 1e3, "kilobytes": 1e3, "kib": 1024.0,
         "mb": 1e6, "megabyte": 1e6, "megabytes": 1e6, "mib": 1024.0 ** 2, "gb": 1e9, "gigabyte": 1e9,
         "gigabytes": 1e9, "gib": 1024.0 ** 3, "tb": 1e12, "terabyte": 1e12, "terabytes": 1e12}
_LENGTH = {"mm": 0.001, "millimeter": 0.001, "millimeters": 0.001, "cm": 0.01, "centimeter": 0.01,
           "centimeters": 0.01, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "km": 1000.0,
           "kilometer": 1000.0, "kilometers": 1000.0, "kilometre": 1000.0, "kilometres": 1000.0, "mi": 1609.344,
           "mile": 1609.344, "miles": 1609.344, "ft": 0.3048, "foot": 0.3048, "feet": 0.3048, "inch": 0.0254,
           "inches": 0.0254}
_MASS = {"mg": 1e-6, "g": 0.001, "gram": 0.001, "grams": 0.001, "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0,
         "kgs": 1.0, "lb": 0.45359237, "lbs": 0.45359237, "oz": 0.028349523125}
_OTHER = {"px": ("pixel", "px", 1.0), "pixel": ("pixel", "px", 1.0), "pixels": ("pixel", "px", 1.0),
          "hz": ("frequency", "hz", 1.0), "khz": ("frequency", "hz", 1e3), "mhz": ("frequency", "hz", 1e6),
          "ghz": ("frequency", "hz", 1e9), "fps": ("fps", "fps", 1.0), "rpm": ("rpm", "rpm", 1.0),
          "bpm": ("bpm", "bpm", 1.0), "mph": ("speed", "m/s", 0.44704), "kph": ("speed", "m/s", 1 / 3.6),
          "kmh": ("speed", "m/s", 1 / 3.6), "kcal": ("energy", "kcal", 1.0), "calories": ("energy", "kcal", 1.0),
          "calorie": ("energy", "kcal", 1.0)}
UNITS: dict[str, tuple[str, str, float]] = {}
for _d, _u, _tab in (("time", "s", _TIME), ("data", "byte", _DATA), ("length", "m", _LENGTH), ("mass", "kg", _MASS)):
    for _k, _f in _tab.items():
        UNITS[_k] = (_d, _u, _f)
UNITS.update(_OTHER)
# one- and two-letter units are only read when written against the number ("1.4s", "45KB"), never after a space
_ATTACHED_ONLY = {"s", "h", "b", "g", "mi", "ft", "mm", "cm", "km", "mb", "gb", "kb", "tb", "ms", "hr", "yr", "wk",
                  "lb", "oz", "mg"}
_ATTACHED_ONLY_STRICT = {"s", "h", "b", "g"}

CURRENCY_SYMBOL = {"us$": "usd", "ec$": "xcd", "$": "usd", "€": "eur", "£": "gbp", "¥": "jpy", "₹": "inr"}
CURRENCY_WORD = {"usd": "usd", "dollar": "usd", "dollars": "usd", "bucks": "usd", "eur": "eur", "euro": "eur",
                 "euros": "eur", "gbp": "gbp", "xcd": "xcd", "jpy": "jpy", "inr": "inr", "cad": "cad", "aud": "aud"}
MULTIPLIER = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "bn": 1e9, "b": 1e9,
              "billion": 1e9}
PERIODS = {"second": "s", "sec": "s", "minute": "min", "min": "min", "hour": "h", "hr": "h", "day": "day",
           "daily": "day", "night": "day", "week": "week", "weekly": "week", "month": "month", "monthly": "month",
           "year": "year", "yearly": "year", "annually": "year", "session": "session", "problem": "problem"}

NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
                "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
                "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
                "dozen": 12, "a dozen": 12}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6, "7th": 7, "8th": 8,
            "9th": 9, "10th": 10}
# nouns that name one member of a numbered sequence ("sprint 2", "the first phase", "Q3"): general English, not
# taken from any dataset
SEQ_NOUNS = {"sprint", "phase", "stage", "week", "chapter", "module", "episode", "season", "round", "level", "part",
             "step", "milestone", "lesson", "unit", "iteration", "quarter", "semester", "term", "grade", "act",
             "scene", "volume", "task", "ticket", "draft", "trimester", "cycle", "batch", "wave", "release",
             "version", "edition", "test", "exam", "game", "match", "leg", "lap", "session", "class", "course",
             "set", "series", "book"}

COMPARATORS = [  # (phrase before the number, comparator); longest first
    ("no more than", "<"), ("not more than", "<"), ("less than", "<"), ("fewer than", "<"), ("at most", "<"),
    ("up to", "<"), ("a maximum of", "<"), ("maximum of", "<"), ("max of", "<"), ("under", "<"), ("below", "<"),
    ("within", "<"), ("capped at", "<"), ("cap of", "<"), ("no longer than", "<"), ("lower than", "<"),
    ("more than", ">"), ("at least", ">"), ("over", ">"), ("above", ">"), ("exceeding", ">"), ("greater than", ">"),
    ("a minimum of", ">"), ("minimum of", ">"), ("higher than", ">"), ("upwards of", ">"),
    ("approximately", "~"), ("approx", "~"), ("around", "~"), ("about", "~"), ("roughly", "~"), ("nearly", "~"),
    ("almost", "~"), ("close to", "~"), ("circa", "~"), ("some", "~"), ("~", "~"), ("<=", "<"), (">=", ">"),
    ("<", "<"), (">", ">"),
]

STATUS = {
    "planned": {"planned", "planning", "plan", "scheduled", "considering", "upcoming", "pending", "todo", "intended",
                "proposed", "booked", "will"},
    "in_progress": {"in progress", "ongoing", "started", "starting", "underway", "in development", "implementing",
                    "drafting", "working", "partially", "partial", "progress", "trying", "testing", "in review",
                    "reviewing"},
    "done": {"completed", "complete", "done", "finished", "implemented", "approved", "merged", "deployed",
             "submitted", "passed", "resolved", "fixed", "launched", "released", "published", "achieved",
             "delivered", "integrated", "configured", "installed", "set up", "accepted"},
    "blocked": {"blocked", "stuck", "failing", "failed", "broken", "not working", "erroring", "on hold", "paused"},
    "cancelled": {"cancelled", "canceled", "dropped", "abandoned", "rejected", "declined", "withdrawn"},
}
STATUS_WORD = {w: k for k, ws in STATUS.items() for w in ws}
BOOL_TRUE = {"yes", "true", "enabled", "on", "active", "y"}
BOOL_FALSE = {"no", "false", "disabled", "off", "inactive", "none", "n"}
NEG_FIRST = {"no", "not", "none", "false", "never", "nothing", "nobody", "neither", "nor"}

STOP = set("""a an the and or but of to in on at by for with from into onto over as is are was were be been being am
it its this that these those there here he she they them his her hers their theirs him i me my mine we us our ours you
your yours who whom whose which what when where why how all any each every some such no nor not only own same so than
too very can will just should now has have had having do does did doing would could might must shall may also about
up down out off again further then once both few more most other s t don about via per using use used uses currently
current user user's users""".split())
GENERIC_NAMES = {"framework", "library", "tool", "tools", "database", "api", "language", "package", "plugin",
                 "software", "app", "application", "version", "system", "platform", "service", "module", "sdk",
                 "engine", "server", "client", "project", "model", "schema", "release"}
IRREGULAR = {"women": "woman", "men": "man", "people": "person", "children": "child", "mice": "mouse",
             "geese": "goose", "teeth": "tooth", "feet": "foot", "data": "data", "criteria": "criterion",
             "series": "series", "species": "species", "news": "news", "analytics": "analytics", "class": "class",
             "glass": "glass", "process": "process", "status": "status", "focus": "focus", "bus": "bus",
             "canvas": "canvas", "address": "address", "business": "business", "access": "access"}

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS["sept"] = 9
_MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

CHANGE_CUE = re.compile(
    r"\b(?:now|no longer|anymore|instead|switch(?:ed|ing)?|moved|moving|changed?|changing|updated?|upgrad\w+|"
    r"downgrad\w+|migrat\w+|replac\w+|increased?|decreased?|reduced|raised|lowered|extended|shortened|adjusted|"
    r"revised|rescheduled|postponed|pushed back|delayed|brought forward|moved up|grew|grown|risen|rose|dropped|"
    r"cut|bumped|went (?:up|down)|has become|became|reached|back to|new|newly|again|improved|expanded|boosted|"
    r"from \S+ to)\b", re.IGNORECASE)
CHANGE_VERB = re.compile(
    r"\b(?:moved|moving|changed?|shifted|pushed|rescheduled|extended|postponed|delayed|brought|updated?|increased?|"
    r"decreased?|reduced|improved|dropped|grew|grown|went|rose|risen|fell|upgrad\w+|downgrad\w+|switched|cut|"
    r"raised|lowered|bumped|adjusted|revised|shortened|lengthened|expanded|boosted|slashed|trimmed|optimi[sz]ed|"
    r"climbed|jumped|declined|went)\b", re.IGNORECASE)
ADDITION_CUE = re.compile(r"\b(?:another|additional|an extra|one more|a second)\b", re.IGNORECASE)
_ROLE_WORD = re.compile(r"\b(?:(start(?:s|ing|ed)?|begin(?:s|ning)?|commenc\w+|kick(?:s|ing|ed)? off|first day|since)|"
                        r"(deadline|due|end(?:s|ing|ed)?|finish(?:es|ing)?|by|until|till|through|closes?|cutoff))\b",
                        re.IGNORECASE)


# v2 (written after the first blind round, tested on a second one): modality of a number, date-change and strong
# change cues
_TARGET = re.compile(r"\b(?:target(?:s|ing|ed)?|goals?|aim(?:s|ing|ed)?|objectives?|wants? to|wanted to|trying to|tries to|"
                     r"try to|plan(?:s|ning)? to|hop(?:e|es|ing) to|would like to|intend(?:s|ing)? to|strives? to|"
                     r"establish(?:ing)?)\b", re.IGNORECASE)
_MEASURED = re.compile(r"\b(?:reached|achieved|scored|spent|completed|lost|gained|improved|reduced|increased|"
                       r"decreased|dropped|grew|took|saved|earned|measured|recorded|usually|typically|normally|"
                       r"currently|has been|have been|went|got)\b", re.IGNORECASE)
DATE_CHANGE = re.compile(r"\b(?:moved|moving|moves|resched\w*|postpon\w*|push(?:ed|ing)? (?:back|out|up|to)|delay\w*|"
                         r"extend\w*|brought forward|chang\w*|new|now|instead|updat\w*|shift\w*|bumped|revis\w*|"
                         r"adjust\w*|replac\w*)\b", re.IGNORECASE)
STRONG_CHANGE = re.compile(r"\b(?:moved|moving|relocat\w*|switch\w*|chang(?:ed|ing) (?:to|from|over)|replac\w*|instead|"
                           r"no longer|any ?more|upgrad\w*|downgrad\w*|migrat\w*|transferr\w*|swapp\w*|back to)\b",
                           re.IGNORECASE)


def modality(text: str, start: int) -> str:
    """target | measured | "": the last target cue (target, goal, aims, wants to, trying to, plans to) or measured
    cue (reached, achieved, spent, reduced, usually, currently ...) in the clause before a number."""
    win = text[max(0, start - 80):start]
    win = re.split(r"[.;:!?]", win)[-1]
    last, mod = -1, ""
    for rx, lab in ((_TARGET, "target"), (_MEASURED, "measured")):
        for m in rx.finditer(win):
            if m.start() > last:
                last, mod = m.start(), lab
    return mod


def date_role(text: str, start: int) -> str:
    """start | end | "": the last start word (start, begin, since) or end word (deadline, due, end, by, until)
    in the 60 characters of the sentence before a date."""
    role = ""
    for m in _ROLE_WORD.finditer(text[max(0, start - 60):start]):
        role = "start" if m.group(1) else "end"
    return role
OLD_MARKER = re.compile(r"\b(?:from|instead of|rather than|replacing|replaced|no longer|switched from|moved from|"
                        r"over|previously|formerly|used to|was|were|initially|originally|up from|down from)\s*$",
                        re.IGNORECASE)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-+#'][a-z0-9]+)*[+#]*")
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


# ------------------------------------------------------------------------------------------------ atoms
@dataclass(frozen=True)
class Atom:
    kind: str                       # quantity | version | date | clock | status | bool
    lo: float = 0.0                 # quantity: base units; date: minutes since 0001-01-01; clock: minutes into the day
    hi: float = 0.0
    dim: str = ""                   # quantity: time | data | money:usd | percent | count:commit | ratio | bare ...
    unit: str = ""                  # quantity: base unit label (s, byte, usd, %, commit/day ...)
    cmp: str = "="                  # = | ~ | < | >
    step: float = 0.0               # resolution of the written number, in base units
    num: Optional[float] = None     # the number as written (before the unit conversion)
    name: str = ""                  # version: squashed name ("flasklogin"); "" when unknown
    parts: tuple = ()               # version components (ints)
    prec: str = ""                  # date: year | month | week | day | minute
    label: str = ""                 # status / bool label; version key "5.3.0"; date label "2024-04-05"
    role: str = "value"             # value | from | to
    surface: str = ""
    span: tuple = (0, 0)
    source: str = "value"           # value | text | key: where a property of the atom came from
    qual: str = ""                  # date: start | end | "" (the role word before the date in the sentence)
    mod: str = ""                   # quantity (v2): target | measured | "" (the cue word before it in the sentence)

    @property
    def point(self) -> bool:
        return self.lo == self.hi

    def show(self) -> str:
        if self.kind == "quantity":
            c = "" if self.cmp == "=" else self.cmp
            rng = f"{self.lo:g}" if self.lo == self.hi else f"{self.lo:g}..{self.hi:g}"
            return f"q[{c}{rng} {self.unit or '-'} ({self.dim})]"
        if self.kind == "version":
            return f"v[{self.name or '?'} {self.label}]"
        if self.kind == "date":
            return f"d[{self.label}/{self.prec}]"
        if self.kind == "clock":
            return f"t[{int(self.lo) // 60:02d}:{int(self.lo) % 60:02d}]"
        return f"{self.kind}[{self.label}]"


@dataclass
class Facets:
    """Everything the classifier compares about one memory."""
    mid: str
    polarity: str                   # pos | neg | never
    canon: str                      # canonical value string
    atoms: list                     # typed atoms of the value (roles value / from / to)
    residual: frozenset             # content tokens of the value left after the atoms
    items: tuple                    # value split into items (each a canonical token string)
    predicate: frozenset            # for a negated value: what is negated ("not working" -> {work})
    text_atoms: list                # typed atoms of the sentence
    text_tokens: frozenset          # content tokens of the sentence
    seq: dict                       # numbered-sequence mentions: noun -> {numbers}
    change_cue: bool                # the sentence reports a change
    addition_cue: bool              # the sentence says "another / an additional / a second" one
    kind: str                       # fact | preference | event
    card: str                       # one | many
    tense: str
    said: tuple                     # (date iso, stream position) the memory was first said
    said_date: Optional[dt.date]
    event_date: Optional[tuple]     # an explicit start (lo, hi) in minutes, or None
    value: str = ""
    text: str = ""
    key: str = ""
    date_cue: bool = False          # (v2) the sentence says a date moved: rescheduled, postponed, extended, new ...
    strong_cue: bool = False        # (v2) the sentence says a value was replaced: moved, switched, instead, no longer

    @property
    def value_kind(self) -> str:
        """The value's type: the kind of its first value/to atom, else bool/status, items, text or empty."""
        main = [a for a in self.atoms if a.role != "from"]
        if main:
            return main[0].kind
        if len(self.items) > 1:
            return "items"
        return "text" if self.residual else "empty"


# ------------------------------------------------------------------------------------------------ helpers
def _clean(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace("−", "-").replace(" ", " ")
    return s


def stem(tok: str) -> str:
    t = tok.lower()
    if t in IRREGULAR:
        return IRREGULAR[t]
    if len(t) <= 3 or not t.isalpha():
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith(("ches", "shes", "xes", "zes", "sses")):
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    if t.endswith("ing") and len(t) > 5:
        t = t[:-3]
        if len(t) > 2 and t[-1] == t[-2] and t[-1] not in "lsz":
            t = t[:-1]
    elif t.endswith("ed") and len(t) > 4:
        t = t[:-2]
        if len(t) > 2 and t[-1] == t[-2] and t[-1] not in "lsz":
            t = t[:-1]
    return t


def tokens(s: str) -> list[str]:
    return _TOKEN.findall(_clean(s).lower())


def content_tokens(s: str, extra_stop: frozenset = frozenset()) -> frozenset:
    return frozenset(stem(t) for t in tokens(s) if t not in STOP and t not in extra_stop and stem(t) not in STOP)


def squash(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def canon_value(v: str) -> str:
    """Case, punctuation, articles and spacing do not make a new value; numbers lose thousands separators."""
    v = _clean(v).lower().strip()
    v = re.sub(r"(\d),(\d{3})\b", r"\1\2", v)
    v = re.sub(r"(\d),(\d{3})\b", r"\1\2", v)
    v = re.sub(r"\bv(?=\d)", "", v)
    toks = [t for t in _TOKEN.findall(v) if t not in {"the", "a", "an"}]
    return " ".join(toks)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _step(s: str) -> float:
    s = s.replace(",", "")
    return 10.0 ** -len(s.split(".", 1)[1]) if "." in s else 1.0


def _minutes(d: dt.date, minute: int = 0) -> float:
    return float(d.toordinal() * 1440 + minute)


def _date_atom(lo: dt.date, hi: dt.date, prec: str, label: str, span, surface, minute: Optional[int] = None) -> Atom:
    if minute is not None:
        lo_m = hi_m = _minutes(lo, minute)
        prec = "minute"
        label = f"{label} {minute // 60:02d}:{minute % 60:02d}"
    else:
        lo_m, hi_m = _minutes(lo), _minutes(hi, 1439)
    return Atom("date", lo=lo_m, hi=hi_m, prec=prec, label=label, span=span, surface=surface)


def _safe_date(y: int, m: int, d: int) -> Optional[dt.date]:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def _taken(spans: list, a: int, b: int) -> bool:
    return any(not (b <= x or a >= y) for x, y in spans)


def _comparator(low: str, start: int) -> str:
    before = low[max(0, start - 24):start].rstrip()
    for phrase, c in COMPARATORS:
        if before.endswith(phrase):
            k = len(before) - len(phrase)
            if k == 0 or not before[k - 1].isalnum() or not phrase[0].isalnum():
                return c
    return "="


# ------------------------------------------------------------------------------------------------ extraction
def _clock_minutes(h: int, m: int, ampm: Optional[str]) -> Optional[int]:
    if ampm:
        ampm = ampm.replace(".", "")
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if ampm.startswith("p") else 0)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None
    return h * 60 + m


_CLOCK_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?(a\.?m\.?|p\.?m\.?)(?![a-z])|\b(\d{1,2}):(\d{2})(?::\d{2})?\b")


def extract_dates(s: str, low: str, said: Optional[dt.date], spans: list, key_hint: bool = False) -> list[Atom]:
    out: list[Atom] = []
    year0 = said.year if said else None

    def add(a: Atom):
        out.append(a)
        spans.append(a.span)

    # ISO date with optional time
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})(?:[t ](\d{1,2}):(\d{2})(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:?\d{2})?)?\b",
                         low):
        if _taken(spans, *m.span()):
            continue
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if not d:
            continue
        minute = _clock_minutes(int(m.group(4)), int(m.group(5)), None) if m.group(4) else None
        add(_date_atom(d, d, "day", d.isoformat(), m.span(), s[m.start():m.end()], minute))
    # ISO month
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})\b(?!-\d)", low):
        if _taken(spans, *m.span()):
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1000 <= y <= 2999:
            lo = dt.date(y, mo, 1)
            hi = dt.date(y, mo, calendar.monthrange(y, mo)[1])
            add(_date_atom(lo, hi, "month", lo.strftime("%Y-%m"), m.span(), s[m.start():m.end()]))
    # Month day[-day][, year] / Month day to Month day
    rx = re.compile(r"\b(" + _MON + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s*(?:-|to|through|until)\s*(?:(" + _MON +
                    r")\.?\s+)?(\d{1,2})(?:st|nd|rd|th)?)?(?:,?\s+(\d{4}))?\b")
    for m in rx.finditer(low):
        if _taken(spans, *m.span()):
            continue
        mon = MONTHS.get(m.group(1)[:3] if m.group(1)[:4] != "sept" else "sept", MONTHS.get(m.group(1)[:3]))
        if mon is None:
            continue
        y = int(m.group(5)) if m.group(5) else year0
        if y is None:
            continue
        d1 = _safe_date(y, mon, int(m.group(2)))
        if not d1:
            continue
        if m.group(4):
            mon2 = MONTHS.get(m.group(3)[:3]) if m.group(3) else mon
            d2 = _safe_date(y, mon2, int(m.group(4))) if mon2 else None
            if d2 and d2 >= d1 and not m.group(3) and "-" in m.group(0):
                add(_date_atom(d1, d2, "day", f"{d1.isoformat()}..{d2.isoformat()}", m.span(), s[m.start():m.end()]))
                continue
            if d2 and m.group(3):
                # "April 25 to May 1": two dates (a range unless a change verb makes it a transition, see below)
                e1 = m.start() + len(m.group(1)) + 1 + len(m.group(2))
                add(_date_atom(d1, d1, "day", d1.isoformat(), (m.start(), e1), s[m.start():e1]))
                add(_date_atom(d2, d2, "day", d2.isoformat(), (e1, m.end()), s[e1:m.end()]))
                continue
        # stop the match at the first day when the "-dd" part was not used
        end = m.end() if not m.group(4) else m.start(4) - 1
        if m.group(4) and m.group(5):
            end = m.end()
        add(_date_atom(d1, d1, "day", d1.isoformat(), (m.start(), max(end, m.start() + 3)), s[m.start():end]))
    # day Month [year]
    rx = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MON + r")\b\.?,?(?:\s+(\d{4}))?")
    for m in rx.finditer(low):
        if _taken(spans, *m.span()):
            continue
        mon = MONTHS.get(m.group(2)[:3])
        y = int(m.group(3)) if m.group(3) else year0
        d = _safe_date(y, mon, int(m.group(1))) if (mon and y) else None
        if d:
            add(_date_atom(d, d, "day", d.isoformat(), m.span(), s[m.start():m.end()]))
    # Month year
    rx = re.compile(r"\b(" + _MON + r")\.?,?\s+(\d{4})\b")
    for m in rx.finditer(low):
        if _taken(spans, *m.span()):
            continue
        mon = MONTHS.get(m.group(1)[:3])
        y = int(m.group(2))
        if mon:
            lo = dt.date(y, mon, 1)
            hi = dt.date(y, mon, calendar.monthrange(y, mon)[1])
            add(_date_atom(lo, hi, "month", lo.strftime("%Y-%m"), m.span(), s[m.start():m.end()]))
    # bare month name ("in March") as a month of the said year: only after in/by/since/until/during/of
    rx = re.compile(r"\b(?:in|by|since|until|till|during|of|for|early|mid|late|end of|this|next|last)\s+(" + _MON + r")\b(?!\s+\d)")
    for m in rx.finditer(low):
        if _taken(spans, m.start(1), m.end(1)) or year0 is None:
            continue
        mon = MONTHS.get(m.group(1)[:3])
        if mon and m.group(1) not in ("may", "mar"):
            lo = dt.date(year0, mon, 1)
            hi = dt.date(year0, mon, calendar.monthrange(year0, mon)[1])
            add(_date_atom(lo, hi, "month", lo.strftime("%Y-%m"), (m.start(1), m.end(1)), s[m.start(1):m.end(1)]))
    # year alone: after a time preposition, or when the whole string is a year, or the key says it is a date
    for m in re.finditer(r"\b(1[89]\d{2}|20\d{2}|2100)\b(?!\s*(?:%|[a-z]))", low):
        if _taken(spans, *m.span()):
            continue
        before = low[max(0, m.start() - 12):m.start()]
        whole = low.strip() == m.group(1)
        if re.search(r"\b(?:in|since|from|until|till|by|during|of|back in|year|circa|around|before|after)\s*$", before) \
                or whole and key_hint or (whole and len(low.strip()) == 4 and key_hint):
            y = int(m.group(1))
            add(_date_atom(dt.date(y, 1, 1), dt.date(y, 12, 31), "year", str(y), m.span(), m.group(1)))
    # clock times: merged into an adjacent day date as a date-time, else a clock atom
    for m in _CLOCK_RE.finditer(low):
        if _taken(spans, *m.span()):
            continue
        if m.group(4):
            minute = _clock_minutes(int(m.group(4)), int(m.group(5)), None)
        else:
            minute = _clock_minutes(int(m.group(1)), int(m.group(2) or 0), m.group(3))
        if minute is None:
            continue
        near = [a for a in out if a.kind == "date" and a.prec == "day" and a.lo != a.hi
                and (0 <= m.start() - a.span[1] <= 8 or 0 <= a.span[0] - m.end() <= 8)]
        if near and near[0].lo + 1439 == near[0].hi:
            d = near[0]
            day = dt.date.fromordinal(int(d.lo) // 1440)
            merged = _date_atom(day, day, "day", day.isoformat(), (min(d.span[0], m.start()), max(d.span[1], m.end())),
                                d.surface + " " + s[m.start():m.end()], minute)
            out[out.index(d)] = merged
            spans.append(m.span())
            continue
        add(Atom("clock", lo=float(minute), hi=float(minute), label=f"{minute // 60:02d}:{minute % 60:02d}",
                 span=m.span(), surface=s[m.start():m.end()]))
    return out


_VERSION_RE = re.compile(r"(?<![\w.$])(v|version\s?|ver\.?\s?)?(\d+(?:\.\d+){1,3}|(?<=v)\d+)(?![\w%]|\.\d)")


def extract_versions(s: str, low: str, spans: list, key_says_version: bool = False) -> list[Atom]:
    out = []
    for m in re.finditer(r"(?<![\w.$])(v|version\s?|ver\.?\s?)?(\d+(?:\.\d+){0,3})(?![\w%]|\.\d)", low):
        if _taken(spans, *m.span()):
            continue
        prefix, ver = m.group(1), m.group(2)
        dots = ver.count(".")
        after = low[m.end():m.end() + 14]
        if re.match(r"\s?(?:" + "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True)) + r"|%|percent|x\s?\d)\b",
                    after):
            continue
        if not prefix and dots == 0:
            continue
        orig_before = s[max(0, m.start() - 40):m.start()]
        prev_word = re.search(r"([A-Za-z][\w\-+#.]*)\s*$", orig_before)
        named = bool(prev_word) and prev_word.group(1).lower() not in STOP and \
            prev_word.group(1).lower() not in MONTHS and not prev_word.group(1).lower().startswith(("about", "around"))
        name_like = named and (prev_word.group(1)[0].isupper() or re.search(r"[\-+#]|\d", prev_word.group(1)) is not None)
        if not (prefix or dots >= 2 or key_says_version or name_like):
            continue
        parts = tuple(int(x) for x in ver.split("."))
        out.append(Atom("version", parts=parts, label=".".join(map(str, parts)), span=m.span(),
                        surface=s[m.start():m.end()]))
        spans.append(m.span())
    # names: walk back over version/from/to words; inherit from a version just before ("5.3.0 to 5.3.1")
    named = []
    for a in out:
        named.append(replace(a, name=_version_name(s, low, a, out)))
    return named


_SKIP_BACK = {"version", "v", "ver", "from", "to", "release", "and", "or", "the", "of", "using", "with", "uses",
              "use", "used", "upgrading", "upgraded", "upgrade", "running", "on", "is", "in", "at", "->", "s"}


def _version_name(s: str, low: str, a: Atom, all_versions: list) -> str:
    m = re.search(r"\bversion\s+[\d.]+\s+of\s+(?:the\s+)?([a-z][\w\-]*(?:\s+[a-z][\w\-]*)?)", low[a.span[0] - 8 if a.span[0] >= 8 else 0:])
    if m and low[a.span[0]:a.span[1]].strip().lstrip("version").strip() in m.group(0):
        return squash(m.group(1))
    words = list(re.finditer(r"[A-Za-z0-9][\w\-+#.']*", s[:a.span[0]]))
    i = len(words) - 1
    while i >= 0:
        w = words[i].group(0).lower().rstrip(".")
        prev = [v for v in all_versions if v is not a and v.span[0] <= words[i].start() < v.span[1] + 1]
        if prev:
            return _version_name(s, low, prev[0], all_versions)
        if w in _SKIP_BACK or w.startswith("v") and w[1:].replace(".", "").isdigit():
            i -= 1
            continue
        if w in STOP or w in MONTHS or not re.match(r"[a-z]", w):
            return ""
        name = w
        if w in GENERIC_NAMES and i > 0:
            w2 = words[i - 1].group(0).lower()
            if w2 not in STOP and re.match(r"[a-z]", w2):
                name = w2 + " " + w
        return squash(name)
    return ""


def _unit_alternation() -> str:
    return "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True))


_UNIT_ALT = _unit_alternation()
_NUMWORD_ALT = "|".join(sorted(map(re.escape, NUMBER_WORDS), key=len, reverse=True))
_RATE_RE = re.compile(r"^\s*(?:per|a|an|each|every|/)\s?(second|sec|minute|min|hour|hr|day|night|week|month|year|session|problem)s?\b")
_STOP_RUN = {"of", "in", "for", "to", "with", "by", "on", "at", "and", "or", "from", "per", "this", "that", "which",
             "who", "after", "before", "since", "including", "into", "is", "are", "was", "were", "has", "have", "had",
             "as", "than", "out", "each", "every", "over", "under", "about", "a", "an", "the", "it", "its", "so", "but",
             "while", "during", "until", "when", "if", "via", "using", "across", "between", "among", "within",
             "without", "per", "be", "been", "will", "would", "can", "could", "should", "did", "do", "does", "his",
             "her", "their", "my", "our", "your", "she", "he", "they", "we", "i", "you", "more", "less", "total",
             "now", "just", "only", "also", "already", "still", "yet"}


def _count_noun(low: str, end: int, value: float) -> tuple[Optional[str], int]:
    """The head noun after a number: the last plural-looking word of the run of words that follows it (up to 4,
    stopping at a preposition, verb-like word or punctuation). Returns (stemmed noun or None, end of the noun)."""
    run = []
    for m in re.finditer(r"\s*([a-z][a-z\-']*)", low[end:end + 60]):
        if m.start() != (run[-1][2] - end if run else 0):
            break
        w = m.group(1)
        if w in _STOP_RUN or w in MONTHS or w in UNITS:
            break
        run.append((w, end + m.start(1), end + m.end(1)))
        if len(run) >= 4:
            break
        nxt = low[end + m.end(1):end + m.end(1) + 1]
        if nxt and nxt not in " -":
            break
    if not run:
        return None, end
    head = None
    for w, a, b in run:
        if w in IRREGULAR or (w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3):
            head = (w, b)
        elif w.endswith(("ed", "ing")) and head is not None:
            break
    if head is None:
        if value == 1 and run[0][0] not in _STOP_RUN and not run[0][0].endswith(("ed", "ing", "ly")):
            head = (run[0][0], run[0][2])
        else:
            return None, end
    return stem(head[0]), head[1]


def extract_quantities(s: str, low: str, spans: list) -> list[Atom]:
    out: list[Atom] = []

    def add(a: Atom):
        out.append(a)
        spans.append(a.span)

    def rate(after_end: int) -> tuple[str, int]:
        m = _RATE_RE.match(low[after_end:after_end + 20])
        if m:
            return "/" + PERIODS.get(m.group(1), m.group(1)), after_end + m.end()
        return "", after_end

    # money with a symbol before
    for m in re.finditer(r"(us\$|ec\$|\$|€|£|¥|₹)\s?(" + _NUM + r")(?:\s?(k|thousand|million|mn|m|billion|bn)\b)?", low):
        if _taken(spans, *m.span()):
            continue
        mult = MULTIPLIER.get(m.group(3) or "", 1.0)
        v = _num(m.group(2)) * mult
        cur = CURRENCY_SYMBOL[m.group(1)]
        r, e = rate(m.end())
        add(Atom("quantity", lo=v, hi=v, dim="money:" + cur + r, unit=cur + r, cmp=_comparator(low, m.start()),
                 step=_step(m.group(2)) * mult, num=_num(m.group(2)), span=(m.start(), e), surface=s[m.start():e]))
    # money with a currency word after
    for m in re.finditer(r"(?<![\w.])(" + _NUM + r")\s?(k|thousand|million|mn|billion|bn)?\s?(usd|dollars?|bucks|eur|euros?|gbp|xcd|jpy|inr|cad|aud)\b", low):
        if _taken(spans, *m.span()):
            continue
        mult = MULTIPLIER.get(m.group(2) or "", 1.0)
        v = _num(m.group(1)) * mult
        cur = CURRENCY_WORD[m.group(3)]
        r, e = rate(m.end())
        add(Atom("quantity", lo=v, hi=v, dim="money:" + cur + r, unit=cur + r, cmp=_comparator(low, m.start()),
                 step=_step(m.group(1)) * mult, num=_num(m.group(1)), span=(m.start(), e), surface=s[m.start():e]))
    # ratios: "4 out of 5", "4/5"
    for m in re.finditer(r"(?<![\w./])(" + _NUM + r")\s?(?:out of|/)\s?(" + _NUM + r")(?![\w/])", low):
        if _taken(spans, *m.span()):
            continue
        a, b = _num(m.group(1)), _num(m.group(2))
        if b == 0 or ("/" in m.group(0) and (b > 100 or a > b)):
            continue
        v = a / b
        add(Atom("quantity", lo=v, hi=v, dim="ratio", unit="ratio", cmp=_comparator(low, m.start()), step=1.0 / b / 2,
                 num=a, label=f"{m.group(1)}/{m.group(2)}", span=m.span(), surface=s[m.start():m.end()]))
    # 2-D sizes "150x150px", "150px by 150px"
    for m in re.finditer(r"(?<![\w.])(\d+)\s?(?:px)?\s?(?:x|×|by)\s?(\d+)\s?(px|pixels)?\b", low):
        if _taken(spans, *m.span()) or (not m.group(3) and "x" not in m.group(0)):
            continue
        add(Atom("quantity", lo=float(m.group(1)), hi=float(m.group(1)), dim="size2d", unit=f"x{m.group(2)}px",
                 num=float(m.group(1)), label=f"{m.group(1)}x{m.group(2)}", span=m.span(), surface=s[m.start():m.end()]))
    # ranges with a unit after the second number: "5-7 months", "10-12 hours"
    for m in re.finditer(r"(?<![\w.])(" + _NUM + r")\s?(?:-|to)\s?(" + _NUM + r")\s?(%|percent|" + _UNIT_ALT + r")\b", low):
        if _taken(spans, *m.span()):
            continue
        u = m.group(3)
        if u in ("%", "percent"):
            dim, unit, f = "percent", "%", 1.0
        else:
            if u in _ATTACHED_ONLY_STRICT:
                continue
            dim, unit, f = UNITS[u]
        lo, hi = sorted((_num(m.group(1)) * f, _num(m.group(2)) * f))
        r, e = rate(m.end())
        add(Atom("quantity", lo=lo, hi=hi, dim=dim + r, unit=unit + r, cmp=_comparator(low, m.start()),
                 step=_step(m.group(1)) * f, num=_num(m.group(1)), span=(m.start(), e), surface=s[m.start():e]))
    # percentages
    for m in re.finditer(r"(?<![\w.])(-?" + _NUM + r")\s?(%|percent\b|pct\b|per cent\b|percentage points?\b)", low):
        if _taken(spans, *m.span()):
            continue
        v = _num(m.group(1))
        add(Atom("quantity", lo=v, hi=v, dim="percent", unit="%", cmp=_comparator(low, m.start()), step=_step(m.group(1)),
                 num=v, span=m.span(), surface=s[m.start():m.end()]))
    # numbers (or number words) with a unit
    for m in re.finditer(r"(?<![\w.])(" + _NUM + r"|" + _NUMWORD_ALT + r")(\s?)(" + _UNIT_ALT + r")\b", low):
        if _taken(spans, *m.span()):
            continue
        u, gap = m.group(3), m.group(2)
        if gap and u in _ATTACHED_ONLY:
            continue
        if not gap and not m.group(1)[0].isdigit():          # "ones" is not "one s"
            continue
        if u in ("min", "mins") and not m.group(1)[0].isdigit():
            continue
        raw = m.group(1)
        n = float(NUMBER_WORDS[raw]) if raw in NUMBER_WORDS else _num(raw)
        dim, unit, f = UNITS[u]
        r, e = rate(m.end())
        add(Atom("quantity", lo=n * f, hi=n * f, dim=dim + r, unit=unit + r, cmp=_comparator(low, m.start()),
                 step=(_step(raw) if raw[0].isdigit() else 1.0) * f, num=n, span=(m.start(), e),
                 surface=s[m.start():e]))
    # counted nouns: "165 commits", "two new projects", "1,200 calls per day"
    for m in re.finditer(r"(?<![\w.$#])(" + _NUM + r"|" + _NUMWORD_ALT + r")(?![\w.%/])", low):
        if _taken(spans, *m.span()):
            continue
        raw = m.group(1)
        n = float(NUMBER_WORDS[raw]) if raw in NUMBER_WORDS else _num(raw)
        noun, end = _count_noun(low, m.end(), n)
        if noun is None:
            continue
        r, e = rate(end)
        add(Atom("quantity", lo=n, hi=n, dim="count:" + noun + r, unit=noun + r, cmp=_comparator(low, m.start()),
                 step=_step(raw) if raw[0].isdigit() else 1.0, num=n, span=(m.start(), max(e, end)),
                 surface=s[m.start():max(e, end)]))
    # bare numbers
    for m in re.finditer(r"(?<![\w.$#/:-])(-?" + _NUM + r")(?![\w%/:]|\.\d)", low):
        if _taken(spans, *m.span()):
            continue
        v = _num(m.group(1))
        add(Atom("quantity", lo=v, hi=v, dim="bare", unit="", cmp=_comparator(low, m.start()), step=_step(m.group(1)),
                 num=v, span=m.span(), surface=s[m.start():m.end()]))
    return out


def _status_bool(s: str, low: str, spans: list, is_value: bool) -> list[Atom]:
    """Value-level only: a status word leading a short value, or a yes/no value."""
    if not is_value:
        return []
    rest = " ".join(t for t in tokens(low) if t not in {"the", "a", "an"})
    if rest in BOOL_TRUE:
        return [Atom("bool", label="true", surface=s, span=(0, len(s)))]
    if rest in BOOL_FALSE:
        return [Atom("bool", label="false", surface=s, span=(0, len(s)))]
    toks = rest.split()
    if not toks or len(toks) > 4:
        return []
    for n in (2, 1):
        head = " ".join(toks[:n])
        if head in STATUS_WORD:
            return [Atom("status", label=STATUS_WORD[head], surface=s, span=(0, len(s)))]
    return []


def _mark_transitions(low: str, atoms: list[Atom]) -> list[Atom]:
    """from X to Y / X to Y (in a value) / up|down from X / initially X ... now Y: X is 'from', Y is 'to'."""
    atoms = sorted(atoms, key=lambda a: a.span[0])
    out = list(atoms)
    for i, a in enumerate(atoms):
        for j in range(i + 1, min(i + 3, len(atoms))):
            b = atoms[j]
            if a.kind != b.kind or (a.kind == "quantity" and not _dims_compatible(a, b)):
                continue
            between = low[a.span[1]:b.span[0]]
            before = low[max(0, a.span[0] - 60):a.span[0]]
            is_from = re.search(r"\bfrom\s*(?:version\s*|v\s*|about\s*|around\s*|roughly\s*)?$", before) is not None
            joined = re.fullmatch(r"\s*(?:to|->|→|=>)\s*(?:version\s*|v\s*|about\s*|around\s*|just\s*|only\s*)?", between)
            later = re.search(r"\b(?:now|currently|then|but|and|,)\b.*\b(?:now|is|are|to|at)\b\s*(?:about\s*|around\s*)?$", between)
            initially = re.search(r"\b(?:initially|originally|previously|was|were|used to be|started at|from)\s*(?:about\s*|around\s*)?$", before)
            if a.kind == "date":
                # dates: "from X to Y" is a transition only after a change verb ("moved the call from ... to ...")
                if not (joined and is_from and CHANGE_VERB.search(before)):
                    continue
            elif not ((joined and (is_from or True)) or (initially and later)):
                continue
            if joined and a.kind == "quantity" and re.search(r"\b(?:between|ranging|range|ranges)\b", before[-30:]):
                continue
            out[i] = replace(out[i], role="from")
            out[j] = replace(out[j], role="to")
            break
    for i, a in enumerate(out):
        before = low[max(0, a.span[0] - 14):a.span[0]]
        if re.search(r"\b(?:up|down)\s+from\s*$", before) and a.role == "value":
            out[i] = replace(a, role="from")
            prev = [k for k in range(i) if out[k].kind == a.kind and out[k].role == "value"
                    and (a.kind != "quantity" or _dims_compatible(out[k], a))]
            if prev:
                out[prev[-1]] = replace(out[prev[-1]], role="to")
    return out


def _dims_compatible(a: Atom, b: Atom) -> bool:
    """Same dimension, or either side a bare number, or two counts (the counted noun is often a synonym: "6 items"
    / "8 cards"); a rate never meets a non-rate."""
    if a.dim == b.dim or a.dim == "bare" or b.dim == "bare":
        return True
    if a.dim.startswith("count:") and b.dim.startswith("count:"):
        return ("/" in a.dim) == ("/" in b.dim)
    return False


def extract_atoms(s: str, said: Optional[dt.date] = None, is_value: bool = False,
                  key_says_version: bool = False, key_says_date: bool = False) -> tuple[list[Atom], list]:
    s = _clean(s)
    low = s.lower()
    spans: list = []
    atoms = extract_dates(s, low, said, spans, key_hint=key_says_date)
    atoms += extract_versions(s, low, spans, key_says_version)
    atoms += extract_quantities(s, low, spans)
    atoms += _status_bool(s, low, spans, is_value)
    atoms = _mark_transitions(low, [a for a in atoms if a.kind != "status" and a.kind != "bool"]) + \
        [a for a in atoms if a.kind in ("status", "bool")]
    return sorted(atoms, key=lambda a: a.span[0]), spans


def residual_tokens(s: str, spans: list) -> frozenset:
    s = _clean(s)
    keep = []
    last = 0
    for a, b in sorted(spans):
        if a > last:
            keep.append(s[last:a])
        last = max(last, b)
    keep.append(s[last:])
    rest = " ".join(keep)
    words = {w for w in COMPARATORS_WORDS}
    return frozenset(t for t in content_tokens(rest) if t not in words and not t.isdigit())


COMPARATORS_WORDS = {stem(w) for phrase, _ in COMPARATORS for w in phrase.split() if w.isalpha()} | \
    {"version", "ver", "approx"}


def split_items(v: str) -> tuple:
    v = _clean(v)
    v = re.sub(r"(\d),(\d{3})\b", r"\1\2", v)
    parts = re.split(r"\s*(?:,|;|\band\b|&|\+(?=\s)|\s/\s|\|)\s*", v)
    out = []
    for p in parts:
        ct = content_tokens(p)
        if ct:
            out.append(" ".join(sorted(ct)))
    return tuple(out)


def numbered_mentions(text: str) -> dict:
    """noun -> {numbers}: 'sprint 2', 'the first sprint', 'Q3', 'phase II' (roman numerals up to X)."""
    low = _clean(text).lower()
    out: dict = {}
    roman = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}
    for m in re.finditer(r"\b([a-z]+)\s*#?\s*(\d{1,2}|i{1,3}|iv|v|vi{1,3}|ix|x)\b(?!\s*(?:%|\.\d|(?:" + _UNIT_ALT + r")\b))", low):
        noun = stem(m.group(1))
        if noun not in SEQ_NOUNS:
            continue
        n = m.group(2)
        val = int(n) if n.isdigit() else roman.get(n)
        if val is not None and (n.isdigit() or noun in {"phase", "part", "act", "chapter", "volume", "stage", "book"}):
            out.setdefault(noun, set()).add(val)
    for m in re.finditer(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|1st|2nd|3rd|[4-9]th|10th)\s+([a-z]+)\b", low):
        noun = stem(m.group(2))
        if noun in SEQ_NOUNS:
            out.setdefault(noun, set()).add(ORDINALS[m.group(1)])
    for m in re.finditer(r"\bq([1-4])\b", low):
        out.setdefault("quarter", set()).add(int(m.group(1)))
    return out


# ------------------------------------------------------------------------------------------------ key hints
def key_property(key: str) -> list[str]:
    k = (key or "").split("=", 1)[0].split("#", 1)[0]
    prop = k.split("|", 1)[1] if "|" in k else k
    return [t for t in re.split(r"[^a-z0-9]+", prop.lower()) if t]


def key_unit(key: str) -> Optional[tuple[str, str, float]]:
    toks = key_property(key)
    for t in reversed(toks[-2:]):
        if t in UNITS and t not in {"m", "s", "h", "b", "g", "in", "mi"} or t in {"ms", "kb", "mb", "gb", "px"}:
            return UNITS[t]
        if t in ("pct", "percent", "percentage", "rate") and t != "rate":
            return ("percent", "%", 1.0)
        if t in CURRENCY_WORD:
            cur = CURRENCY_WORD[t]
            return ("money:" + cur, cur, 1.0)
    if toks and toks[-1] in ("count", "number", "num", "total") and len(toks) >= 2:
        noun = stem(toks[-2])
        if noun not in GENERIC_NAMES:
            return ("count:" + noun, noun, 1.0)
    return None


def key_version_name(key: str) -> str:
    toks = key_property(key)
    if "version" not in toks and "ver" not in toks:
        return ""
    name = [t for t in toks if t not in {"version", "ver", "release", "current", "used", "in", "use", "number"}]
    if not name or (len(name) == 1 and name[0] in GENERIC_NAMES):
        return ""
    return squash("".join(name))


def key_says_date(key: str) -> bool:
    toks = set(key_property(key))
    return bool(toks & {"date", "year", "deadline", "when", "since", "day", "time", "start", "end", "due", "anchor",
                        "schedule", "scheduled", "timeline", "birthday", "anniversary"})


# ------------------------------------------------------------------------------------------------ memory facets
_NEVER_TEXT = re.compile(r"\bnever\b|\bnot (?:once|ever)\b|\bhas(?:n't| not) (?:ever )?\w+ed\b.*\bbefore\b", re.I)
_NO_LONGER = re.compile(r"\bno longer\b|\bnot \w+ (?:any ?more|anymore)\b|\b(?:doesn't|don't|isn't|aren't) \w+ (?:any ?more|anymore)\b|\bstopped (?:using|doing|going|playing|working)\b|\bquit\b|\bgave up\b", re.I)


_HAS_NEVER = re.compile(r"\b(?:has|have|had|is|was|were|are)\s+never\b|\bnever\s+(?:once|ever|actually|really)?\s*\w+(?:ed|en|t)\b", re.I)


def _never_clause(value: str, text: str) -> bool:
    """The sentence's claim is a never-claim about the value: "X has never met Kelly" with value "Kelly" (at least
    half of the value's words come after the "never")."""
    m = _HAS_NEVER.search(text or "")
    if not m:
        return False
    vt = content_tokens(value)
    if not vt:
        return True
    after = content_tokens((text or "")[m.start():])
    return len(vt & after) * 2 >= len(vt)


def polarity(value: str, text: str, tense: str, neg: bool) -> tuple[str, frozenset]:
    """pos | neg | never, and for a negated value the tokens it negates."""
    toks = tokens(value)
    first = toks[0] if toks else ""
    if "never" in toks or (tense == "ever" and (neg or first in NEG_FIRST or _NEVER_TEXT.search(text or ""))) \
            or _never_clause(value, text):
        pred = frozenset(t for t in content_tokens(value) if t not in {"never", "no", "not"})
        return "never", pred
    if neg or first in {"no", "not", "none", "false", "disabled"} or re.search(r"\bno longer\b", value or "", re.I):
        pred = frozenset(t for t in content_tokens(value) if t not in {"never", "no", "not", "none", "longer"})
        return "neg", pred
    m = _NO_LONGER.search(text or "")
    if m and toks:
        after = set(tokens((text or "")[m.start():m.end() + 40]))
        if set(toks) & after - STOP:
            return "neg", frozenset(content_tokens(value))
    return "pos", frozenset()


def _said_date(m: dict) -> Optional[dt.date]:
    st = (m.get("stated") or [None])[0] or (m.get("start") or {}).get("label")
    try:
        return dt.date.fromisoformat(str(st)[:10]) if st else None
    except ValueError:
        return None


def said_key(m: dict) -> tuple:
    """When a memory was first said: (date, stream position; the add index and memory number break ties)."""
    num = int(re.sub(r"\D", "", m.get("mid", "0")) or 0)
    return ((m.get("stated") or [""])[0], m.get("upos", -1), m.get("add_index", 0), num)


def _event_date(m: dict) -> Optional[tuple]:
    st = m.get("start") or {}
    if st.get("source") != "explicit" or not st.get("label"):
        return None
    lab = st["label"]
    if lab.startswith("week of "):
        lab = lab[8:]
    p = re.match(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", lab)
    if not p:
        return None
    y = int(p.group(1))
    if p.group(3):
        d = _safe_date(y, int(p.group(2)), int(p.group(3)))
        return (_minutes(d), _minutes(d, 1439)) if d else None
    if p.group(2):
        mo = int(p.group(2))
        return _minutes(dt.date(y, mo, 1)), _minutes(dt.date(y, mo, calendar.monthrange(y, mo)[1]), 1439)
    return _minutes(dt.date(y, 1, 1)), _minutes(dt.date(y, 12, 31), 1439)


def _enrich(a: Atom, text_atoms: list[Atom], key: str, text: str = "") -> Atom:
    """A bare value atom takes its unit / comparator / name from the same number or version in the sentence, else
    from the key ('response_time_ms', 'python_version', 'commit_count')."""
    if a.kind == "quantity":
        same = [t for t in text_atoms if t.kind == "quantity" and t.num is not None and a.num is not None
                and abs(t.num - a.num) < 1e-9]
        if a.dim == "bare":
            withunit = [t for t in same if t.dim != "bare"]
            if withunit:
                t = withunit[0]
                return replace(a, lo=t.lo, hi=t.hi, dim=t.dim, unit=t.unit, step=t.step, cmp=t.cmp if a.cmp == "=" else a.cmp,
                               role=t.role if t.role != "value" and a.role == "value" else a.role, source="text")
            ku = key_unit(key)
            if ku:
                dim, unit, f = ku
                return replace(a, lo=a.lo * f, hi=a.hi * f, dim=dim, unit=unit, step=a.step * f, source="key")
        if a.cmp == "=" and same and same[0].cmp != "=":
            a = replace(a, cmp=same[0].cmp)
        if a.role == "value" and same and same[0].role == "to":
            a = replace(a, role="to")
        return a
    if a.kind == "version" and not a.name:
        same = [t for t in text_atoms if t.kind == "version" and t.parts == a.parts and t.name]
        if same:
            return replace(a, name=same[0].name, source="text")
        kn = key_version_name(key)
        if kn:
            return replace(a, name=kn, source="key")
        m = re.search(r"\bversion\s+of\s+(?:the\s+)?([A-Za-z][\w\-+#.]*)", text)
        if m and m.group(1).lower() not in STOP and m.group(1).lower() not in GENERIC_NAMES:
            return replace(a, name=squash(m.group(1)), source="text")
    return a


def facets(m: dict) -> Facets:
    """Typed facets of one memory (a TypedStore dump record)."""
    value = _clean(str(m.get("value") or ""))
    text = _clean(str(m.get("text") or ""))
    key = m.get("key") or m.get("slot") or ""
    said = _said_date(m)
    kv = bool(key_version_name(key)) or "version" in key_property(key)
    kd = key_says_date(key)
    t_atoms, t_spans = extract_atoms(text, said, is_value=False)
    v_atoms, v_spans = extract_atoms(value, said, is_value=True, key_says_version=kv, key_says_date=kd)
    v_atoms = [_enrich(a, t_atoms, key, text) for a in v_atoms]
    t_atoms = [replace(t, qual=date_role(text, t.span[0])) if t.kind == "date" else
               replace(t, mod=modality(text, t.span[0])) if t.kind == "quantity" else t for t in t_atoms]
    v_atoms = [_quant_mod(a, t_atoms) if a.kind == "quantity" else a for a in v_atoms]
    v_atoms = [_date_qual(a, t_atoms) if a.kind == "date" else a for a in v_atoms]
    pol, pred = polarity(value, text, m.get("tense", "current"), bool(m.get("neg")))
    # the sentence's own transition into the value: "reduced from 300KB to 180KB" with value 180KB
    main = [a for a in v_atoms if a.role != "from"]
    if main and not any(a.role == "from" for a in v_atoms):
        for t in t_atoms:
            if t.role == "to" and t.kind == main[0].kind and _same_number(t, main[0]):
                frm = [f for f in t_atoms if f.role == "from" and f.kind == t.kind and f.span[1] <= t.span[0]]
                if frm:
                    f = frm[-1]
                    if main[0].kind == "quantity" and f.dim == "bare" and main[0].dim != "bare":
                        f = replace(f, dim=main[0].dim, unit=main[0].unit)
                    v_atoms = [replace(f, source="text")] + [replace(a, role="to") if a is main[0] else a
                                                             for a in v_atoms]
                break
    residual = residual_tokens(value, v_spans)
    vnames = {a.name for a in v_atoms if a.kind == "version" and a.name}
    if vnames:
        residual = frozenset(t for t in residual if not any(squash(t) and squash(t) in n for n in vnames))
    if pol in ("never", "neg"):
        residual = frozenset(t for t in residual if t not in {"never", "no", "not", "none", "longer"})
    return Facets(
        mid=m.get("mid", ""), polarity=pol, canon=canon_value(value), atoms=v_atoms, residual=residual,
        items=split_items(value), predicate=pred, text_atoms=t_atoms, text_tokens=content_tokens(text),
        seq=numbered_mentions(text), change_cue=bool(CHANGE_CUE.search(text)),
        addition_cue=bool(ADDITION_CUE.search(text)), date_cue=bool(DATE_CHANGE.search(text)),
        strong_cue=bool(STRONG_CHANGE.search(text)), kind=m.get("kind", "fact"),
        card=m.get("card", "one"), tense=m.get("tense", "current"), said=said_key(m), said_date=said,
        event_date=_event_date(m), value=value, text=text, key=key)


def _quant_mod(a: Atom, t_atoms: list) -> Atom:
    for t in t_atoms:
        if t.kind == "quantity" and t.mod and _same_number(t, a):
            return replace(a, mod=t.mod)
    return a


def _date_qual(a: Atom, t_atoms: list) -> Atom:
    for t in t_atoms:
        if t.kind == "date" and t.lo <= a.lo and a.hi <= t.hi + 1439 and t.qual:
            return replace(a, qual=t.qual)
    return a


def _same_number(t: Atom, a: Atom) -> bool:
    if t.kind == "quantity":
        return (t.num is not None and a.num is not None and abs(t.num - a.num) < 1e-9) or \
            (t.dim == a.dim and abs(t.lo - a.lo) < 1e-9 and abs(t.hi - a.hi) < 1e-9)
    if t.kind == "version":
        return t.parts == a.parts
    return t.lo == a.lo and t.hi == a.hi


def describe(f: Facets) -> str:
    atoms = " ".join(a.show() + ("<" + a.role + ">" if a.role != "value" else "") for a in f.atoms)
    return (f"{f.polarity} {f.value_kind}: {atoms} res={sorted(f.residual)} items={list(f.items)}"
            + (f" seq={f.seq}" if f.seq else "") + (" cue" if f.change_cue else ""))
