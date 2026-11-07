"""DT1: a rule-based resolver of relative time expressions against a message's own session date.

No model, no clock, no timezone conversion. The anchor is the wall-clock calendar date of the message's timestamp as
the datasets define it (LoCoMo `date_time`, LongMemEval `haystack_dates`, BEAM `time_anchor` are wall-clock strings
without a zone; the loaders store them as Unix ms read as UTC, so the UTC calendar date of the timestamp IS the
dataset's date). Precision is kept: an expression that names a day resolves to a day, "last week" to a calendar week
(Monday to Sunday), "last month" to a month, "last year" to a year, and vague spans ("a few days ago") stay vague.

Conventions (taken from linguistic usage, then checked against LoCoMo's own gold dates in scripts/dt1_check.py):
  yesterday / last night / the day before yesterday / N days ago / tomorrow / the day after tomorrow     -> day
  last <weekday> / this past <weekday>      -> the latest such weekday strictly before the anchor date     -> day
  last week, N weeks ago (N >= 1), next week -> the Monday to Sunday week containing (anchor -/+ 7N)       -> week
  last weekend / this weekend               -> a Saturday-Sunday pair                                       -> week
  last month / N months ago / next month    -> calendar month                                               -> month
  last year / N years ago / next year       -> calendar year                                                -> year
  last <Month>, last summer/spring/fall     -> the latest past occurrence                                   -> month / season
  a few|couple of|several <unit> ago        -> "a few <unit> before <anchor>"                               -> approx
  Month D / D Month without a year          -> the same date with the year nearest to the anchor            -> day
Not annotated on purpose: today, tonight, this morning (the session date already says it), bare weekdays, "next
<weekday>" and "in N days" (the datasets' own gold uses conflicting conventions or the phrase is often a duration),
"recently", "the other day".
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS)}
MONTH_NUM.update({m[:3]: i + 1 for i, m in enumerate(MONTHS)})
MONTH_NUM["sept"] = 9
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
WEEKDAY_NUM = {d: i for i, d in enumerate(WEEKDAYS)}
WEEKDAY_NUM.update({d[:3]: i for i, d in enumerate(WEEKDAYS)})
WEEKDAY_NUM.update({"tues": 1, "wed": 2, "thur": 3, "thurs": 3})

NUMWORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30}

# formats ------------------------------------------------------------------------------------------------------------


def month_name(m: int) -> str:
    return calendar.month_name[m]


def fmt_day(d: date) -> str:
    return "%d %s %d" % (d.day, month_name(d.month), d.year)


def fmt_month(y: int, m: int) -> str:
    return "%s %d" % (month_name(m), y)


def fmt_range(a: date, b: date) -> str:
    """Both ends written in full, so a reader (and a date extractor) never has to infer a year."""
    return "%s to %s" % (fmt_day(a), fmt_day(b))


# resolution -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Resolution:
    start: int                 # span of the expression in the text
    end: int
    phrase: str                # the expression as written
    kind: str                  # rule name: yesterday, last_weekday, last_week, n_months_ago, completion, ...
    precision: str             # day | week | month | year | season | approx
    date_from: date            # inclusive range the expression resolves to (a day: from == to)
    date_to: date
    label: str                 # the text appended after the expression, without the brackets

    @property
    def annotation(self) -> str:
        return " [= %s]" % self.label


def _week_of(d: date) -> tuple[date, date]:
    mon = d - timedelta(days=d.weekday())
    return mon, mon + timedelta(days=6)


def _add_months(y: int, m: int, n: int) -> tuple[int, int]:
    k = y * 12 + (m - 1) + n
    return k // 12, k % 12 + 1


def _month_span(y: int, m: int) -> tuple[date, date]:
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def _num(tok: str) -> Optional[int]:
    tok = tok.lower()
    if tok.isdigit():
        return int(tok)
    return NUMWORDS.get(tok)


def _last_weekday(anchor: date, wd: int) -> date:
    """Latest date strictly before `anchor` that falls on weekday `wd` (0 = Monday)."""
    delta = (anchor.weekday() - wd) % 7
    return anchor - timedelta(days=delta or 7)


def _weekend_on_or_after(anchor: date) -> date:
    """Saturday of the weekend that contains or follows `anchor`."""
    wd = anchor.weekday()
    if wd == 6:
        return anchor - timedelta(days=1)
    return anchor + timedelta(days=5 - wd)


def _weekend_before(anchor: date) -> date:
    """Saturday of the latest weekend that lies entirely before `anchor`."""
    wd = anchor.weekday()
    if wd == 5:
        return anchor - timedelta(days=7)
    if wd == 6:
        return anchor - timedelta(days=8)
    return anchor - timedelta(days=wd + 2)


_W = r"(?:%s)" % "|".join(WEEKDAYS)
_MON_FULL = r"(?:%s)" % "|".join(MONTHS)
_MON = r"(?:%s)" % "|".join(sorted(MONTH_NUM, key=len, reverse=True))
_NUM = r"(?:\d{1,3}|%s)" % "|".join(sorted(NUMWORDS, key=len, reverse=True))
_UNIT = r"(?:days?|weeks?|months?|years?)"
_VAGUE = r"(?:a few|few|a couple of|couple of|a couple|couple|several|a number of)"

# Alternatives are tried left to right at each position; longer, more specific phrases first.
_PATTERN = re.compile(
    r"(?P<dby>\bthe day before yesterday\b)"
    r"|(?P<dat>\bthe day after tomorrow\b)"
    r"|(?P<yday>\byesterday\b)"
    r"|(?P<tmrw>\btomorrow\b)"
    r"|(?P<lnight>\blast night\b)"
    r"|(?P<lwd>\b(?:last|this past) (?P<lwd_name>" + _W + r")\b)"
    r"|(?P<lwe>\blast weekend\b)"
    r"|(?P<twe>\bthis weekend\b)"
    r"|(?P<lweek>\b(?:last|next) week\b(?!\s+of\b)(?!['’]s\b))"
    r"|(?P<lmonth>\b(?:last|next) month\b(?!\s+of\b))"
    r"|(?P<lyear>\b(?:last|next) year\b)"
    r"|(?P<lmon>\blast (?P<lmon_name>" + _MON_FULL + r")\b(?!\s+\d))"
    r"|(?P<lseason>\blast (?P<lseason_name>summer|spring|fall|autumn)\b)"
    r"|(?P<vague>\b" + _VAGUE + r" (?P<vague_unit>days|weeks|months|years) ago\b)"
    r"|(?P<nago>\b(?P<nago_n>" + _NUM + r") (?P<nago_unit>" + _UNIT + r") ago\b)"
    r"|(?P<md>\b(?P<md_mon>" + _MON + r")\.? (?P<md_day>\d{1,2})(?:st|nd|rd|th)?\b(?!\s*(?:,\s*)?(?:19|20)\d{2}\b))"
    r"|(?P<dm>\b(?:the )?(?P<dm_day>\d{1,2})(?:st|nd|rd|th)?(?: of)? (?P<dm_mon>" + _MON + r")\b(?!\s*(?:,\s*)?(?:19|20)\d{2}\b))",
    re.IGNORECASE)


def _nearest_year(month: int, day: int, anchor: date) -> Optional[date]:
    best = None
    for y in (anchor.year - 1, anchor.year, anchor.year + 1):
        try:
            d = date(y, month, day)
        except ValueError:
            continue
        if best is None or abs((d - anchor).days) < abs((best - anchor).days):
            best = d
    return best


def _mk(m, kind, precision, a, b, label) -> Resolution:
    return Resolution(m.start(), m.end(), m.group(0), kind, precision, a, b, label)


def resolve(text: str, anchor: date) -> list[Resolution]:
    """Every resolvable relative expression of `text`, as seen on `anchor` (the message's own session date)."""
    out: list[Resolution] = []
    for m in _PATTERN.finditer(text):
        names = {k for k, v in m.groupdict().items() if v is not None}
        r: Optional[Resolution] = None
        if "dby" in names:
            d = anchor - timedelta(days=2)
            r = _mk(m, "day_before_yesterday", "day", d, d, fmt_day(d))
        elif "dat" in names:
            d = anchor + timedelta(days=2)
            r = _mk(m, "day_after_tomorrow", "day", d, d, fmt_day(d))
        elif "yday" in names:
            d = anchor - timedelta(days=1)
            r = _mk(m, "yesterday", "day", d, d, fmt_day(d))
        elif "tmrw" in names:
            d = anchor + timedelta(days=1)
            r = _mk(m, "tomorrow", "day", d, d, fmt_day(d))
        elif "lnight" in names:
            d = anchor - timedelta(days=1)
            r = _mk(m, "last_night", "day", d, d, fmt_day(d))
        elif "lwd" in names:
            wd = WEEKDAY_NUM[m.group("lwd_name").lower()]
            d = _last_weekday(anchor, wd)
            r = _mk(m, "last_weekday", "day", d, d, "%s %s" % (calendar.day_name[d.weekday()], fmt_day(d)))
        elif "lwe" in names:
            sat = _weekend_before(anchor)
            r = _mk(m, "last_weekend", "week", sat, sat + timedelta(days=1),
                    "the weekend before %s, %s" % (fmt_day(anchor), fmt_range(sat, sat + timedelta(days=1))))
        elif "twe" in names:
            sat = _weekend_on_or_after(anchor)
            r = _mk(m, "this_weekend", "week", sat, sat + timedelta(days=1),
                    "the weekend of %s" % fmt_range(sat, sat + timedelta(days=1)))
        elif "lweek" in names:
            nxt = m.group(0).lower().startswith("next")
            a, b = _week_of(anchor + timedelta(days=7 if nxt else -7))
            word = "after" if nxt else "before"
            r = _mk(m, "next_week" if nxt else "last_week", "week", a, b,
                    "the week %s %s, %s" % (word, fmt_day(anchor), fmt_range(a, b)))
        elif "lmonth" in names:
            nxt = m.group(0).lower().startswith("next")
            y, mo = _add_months(anchor.year, anchor.month, 1 if nxt else -1)
            a, b = _month_span(y, mo)
            r = _mk(m, "next_month" if nxt else "last_month", "month", a, b, fmt_month(y, mo))
        elif "lyear" in names:
            nxt = m.group(0).lower().startswith("next")
            y = anchor.year + (1 if nxt else -1)
            r = _mk(m, "next_year" if nxt else "last_year", "year", date(y, 1, 1), date(y, 12, 31), str(y))
        elif "lmon" in names:
            mo = MONTH_NUM[m.group("lmon_name").lower()]
            y = anchor.year if mo < anchor.month else anchor.year - 1
            a, b = _month_span(y, mo)
            r = _mk(m, "last_month_name", "month", a, b, fmt_month(y, mo))
        elif "lseason" in names:
            season = m.group("lseason_name").lower()
            season = "fall" if season == "autumn" else season
            start_m = {"spring": 3, "summer": 6, "fall": 9}[season]
            end_m = start_m + 2
            y = anchor.year if anchor.month > end_m else anchor.year - 1
            r = _mk(m, "last_season", "season", date(y, start_m, 1), _month_span(y, end_m)[1], "%s %d" % (season, y))
        elif "vague" in names:
            unit = m.group("vague_unit").lower()
            if unit in ("days", "weeks"):
                where = fmt_day(anchor)
            elif unit == "months":
                where = fmt_month(anchor.year, anchor.month)
            else:
                where = str(anchor.year)
            r = _mk(m, "vague_ago", "approx", anchor, anchor, "%s before %s" % (_vague_words(m.group(0)), where))
        elif "nago" in names:
            n = _num(m.group("nago_n"))
            unit = m.group("nago_unit").lower().rstrip("s")
            if n is None or n < 1 or n > 100:
                continue
            if unit == "day":
                if n > 60:
                    continue
                d = anchor - timedelta(days=n)
                r = _mk(m, "n_days_ago", "day", d, d, fmt_day(d))
            elif unit == "week":
                if n > 26:
                    continue
                a, b = _week_of(anchor - timedelta(days=7 * n))
                r = _mk(m, "n_weeks_ago", "week", a, b,
                        "%s before %s, the week of %s" % (_plural(n, "week"), fmt_day(anchor), fmt_range(a, b)))
            elif unit == "month":
                if n > 36:
                    continue
                y, mo = _add_months(anchor.year, anchor.month, -n)
                a, b = _month_span(y, mo)
                r = _mk(m, "n_months_ago", "month", a, b, fmt_month(y, mo))
            else:
                y = anchor.year - n
                r = _mk(m, "n_years_ago", "year", date(y, 1, 1), date(y, 12, 31), str(y))
        elif "md" in names:
            mo = MONTH_NUM[m.group("md_mon").lower().rstrip(".")]
            day = int(m.group("md_day"))
            if not 1 <= day <= 31:
                continue
            if not m.group("md_mon")[0].isupper():
                continue
            d = _nearest_year(mo, day, anchor)
            if d is not None:
                r = _mk(m, "completion", "day", d, d, fmt_day(d))
        elif "dm" in names:
            if not m.group("dm_mon")[0].isupper():
                continue
            mo = MONTH_NUM[m.group("dm_mon").lower()]
            day = int(m.group("dm_day"))
            if not 1 <= day <= 31:
                continue
            d = _nearest_year(mo, day, anchor)
            if d is not None:
                r = _mk(m, "completion", "day", d, d, fmt_day(d))
        if r is not None:
            out.append(r)
    return out


def _vague_words(phrase: str) -> str:
    """'a few days ago' -> 'a few days' (the annotation reads '<that> before <anchor>')."""
    return re.sub(r"\s+ago$", "", phrase.strip(), flags=re.IGNORECASE).lower()


def _plural(n: int, unit: str) -> str:
    return "%d %s%s" % (n, unit, "" if n == 1 else "s")


# annotation ---------------------------------------------------------------------------------------------------------


def annotate(text: str, anchor: Optional[date], *, kinds: Optional[set[str]] = None) -> tuple[str, list[Resolution]]:
    """`text` with " [= <resolved>]" inserted after each resolvable expression. Returns (new text, resolutions).
    Idempotent: an expression already followed by " [=" is left alone. `kinds` limits the rules (ablations)."""
    if anchor is None:
        return text, []
    rs = [r for r in resolve(text, anchor) if kinds is None or r.kind in kinds]
    rs = [r for r in rs if not text.startswith(" [=", r.end)]
    if not rs:
        return text, []
    parts, pos = [], 0
    for r in rs:
        parts.append(text[pos:r.end])
        parts.append(r.annotation)
        pos = r.end
    parts.append(text[pos:])
    return "".join(parts), rs


_PREFIX = re.compile(r"^\[(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})\] ")


def annotate_item(content: str, *, kinds: Optional[set[str]] = None) -> tuple[str, list[Resolution]]:
    """Annotate a rendered Search item (service format: the "[YYYY-MM-DD HH:MM] " prefix on the first line and again
    whenever the day changes; every line after a prefix belongs to that date). Lines before any prefix are left alone."""
    anchor: Optional[date] = None
    out_lines, found = [], []
    for line in content.split("\n"):
        m = _PREFIX.match(line)
        body = line
        head = ""
        if m:
            anchor = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            head, body = line[:m.end()], line[m.end():]
        new, rs = annotate(body, anchor, kinds=kinds)
        found.extend(rs)
        out_lines.append(head + new)
    return "\n".join(out_lines), found


# anchor dates -------------------------------------------------------------------------------------------------------
from datetime import datetime, timezone  # noqa: E402

_DAY_MS = 86_400_000
_UTC8_MIDNIGHT_MS = 16 * 3_600_000      # 16:00:00 UTC = 00:00 of the next day at UTC+8


def date_only_shifted(timestamps_ms) -> bool:
    """True when a user's timestamps all sit at exactly 16:00:00 UTC: the signature of date-only sources (BEAM's
    `time_anchor`) read at UTC+8 instead of UTC. Midnight read at UTC+8 lands on 16:00 of the day before, so the
    wall-clock date is the next day. Sources with a time of day (LoCoMo, LongMemEval) carry no such signature."""
    ts = [t for t in timestamps_ms if t is not None]
    return bool(ts) and all(t % _DAY_MS == _UTC8_MIDNIGHT_MS for t in ts)


def anchor_date(ts_ms: int, *, shifted: bool = False) -> date:
    """The calendar date a message's timestamp denotes: the UTC date, as the loaders store wall-clock source times,
    plus one day when `shifted` (see date_only_shifted). No other zone arithmetic is ever applied."""
    d = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    if shifted:
        d = d + timedelta(hours=8)
    return d.date()
