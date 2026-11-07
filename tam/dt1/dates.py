"""DT1: dates in text, and dates in gold answers. Used by the zero-model check and the tests, never by the service.

`text_dates(text)` lists the dates a reader can read in a piece of text: full dates (day, month, year all written, or a
service "[YYYY-MM-DD HH:MM]" prefix), month-and-year mentions, bare month-day mentions (no year) and years.

`parse_gold(answer)` turns a dataset's gold answer (a string, or a list of alternative strings as LoCoMo-Refined
gives it) into alternatives, each with a kind:
  day        one calendar day, full date                       "7 May 2023", "May 7, 2023", "2023-05-07"
  range      two days in full                                  "From July 31, 2023 to August 6, 2023", "November 5-6, 2022"
  md         a day without a year                              "13 August", "on the night of October 30"
  month      month and year                                    "June 2023", "March, 2023"
  year       a year alone                                      "2022", "in summer 2022", "10 years ago" is NOT a year
  anchored   a relative phrase around a stated date            "The week before 9 June 2023", "Friday before 27 July 2023"
  other      anything else (a duration, a name, yes/no)
Anchored alternatives carry the anchor date but are scored separately: their anchor is nearly always the session date,
which every returned message already shows, so they would make presence trivially true.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Iterable, Optional

from tam.dt1.resolver import MONTH_NUM

_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_MON_ABBR = "jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
_MON = r"(?:%s|%s)\.?" % (_MONTHS, _MON_ABBR)
_YEAR = r"((?:19|20)\d{2})"
_ORD = r"(?:st|nd|rd|th)?"

_ISO = re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")
_DMY = re.compile(r"\b(\d{1,2})%s\s*(?:of\s+)?(%s)\s*,?\s*%s\b" % (_ORD, _MON, _YEAR), re.IGNORECASE)
_MDY = re.compile(r"\b(%s)\s*(\d{1,2})%s\s*,?\s*%s\b" % (_MON, _ORD, _YEAR), re.IGNORECASE)
_MY = re.compile(r"\b(%s)\s*,?\s*%s\b" % (_MON, _YEAR), re.IGNORECASE)
_MD = re.compile(r"\b(%s)\s*(\d{1,2})%s\b(?!\s*(?:,\s*)?(?:19|20)\d{2})" % (_MON, _ORD), re.IGNORECASE)
_DM = re.compile(r"\b(\d{1,2})%s\s*(?:of\s+)?(%s)\b(?!\s*,?\s*(?:19|20)\d{2})" % (_ORD, _MON), re.IGNORECASE)
_YR = re.compile(r"(?<![\d-])((?:19|20)\d{2})(?![\d-])")
_RANGE_MDY = re.compile(r"\b(%s)\s*(\d{1,2})\s*[-–]\s*(\d{1,2})\s*,?\s*%s\b" % (_MON, _YEAR), re.IGNORECASE)


def _mon(tok: str) -> int:
    return MONTH_NUM[tok.lower().rstrip(".")]


def _mk(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


@dataclass
class TextDates:
    days: set = field(default_factory=set)       # date
    months: set = field(default_factory=set)     # (year, month)
    md: set = field(default_factory=set)         # (month, day) written without a year
    years: set = field(default_factory=set)      # int


def _mask(s: str, span: tuple[int, int]) -> str:
    return s[:span[0]] + " " * (span[1] - span[0]) + s[span[1]:]


def text_dates(text: str) -> TextDates:
    out = TextDates()
    work = text
    for m in _ISO.finditer(work):
        d = _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            out.days.add(d)
    for m in _RANGE_MDY.finditer(work):
        mo = _mon(m.group(1))
        y = int(m.group(4))
        for dd in (m.group(2), m.group(3)):
            d = _mk(y, mo, int(dd))
            if d:
                out.days.add(d)
    for rx, order in ((_DMY, "dmy"), (_MDY, "mdy")):
        for m in rx.finditer(work):
            if order == "dmy":
                d, mo, y = int(m.group(1)), _mon(m.group(2)), int(m.group(3))
            else:
                mo, d, y = _mon(m.group(1)), int(m.group(2)), int(m.group(3))
            dd = _mk(y, mo, d)
            if dd:
                out.days.add(dd)
                out.months.add((y, mo))
    # "Month YYYY" mentions (also the month of every full date above)
    for m in _MY.finditer(work):
        out.months.add((int(m.group(2)), _mon(m.group(1))))
    # bare month-day: blank out full dates first so "May 7, 2023" does not also count as "May 7"
    masked = work
    for rx in (_DMY, _MDY, _RANGE_MDY):
        for m in rx.finditer(masked):
            masked = _mask(masked, m.span())
    for rx, order in ((_MD, "md"), (_DM, "dm")):
        for m in rx.finditer(masked):
            if order == "md":
                mo, d = _mon(m.group(1)), int(m.group(2))
            else:
                d, mo = int(m.group(1)), _mon(m.group(2))
            if 1 <= d <= 31 and (mo, d) not in out.md:
                if _mk(2000, mo, d) is not None or (mo == 2 and d == 29):
                    out.md.add((mo, d))
    for m in _YR.finditer(work):
        out.years.add(int(m.group(1)))
    for d in out.days:
        out.months.add((d.year, d.month))
        out.years.add(d.year)
    for y, _ in list(out.months):
        out.years.add(y)
    return out


# gold ----------------------------------------------------------------------------------------------------------------

_ANCHOR_WORDS = re.compile(
    r"\b(?:before|after|following|prior to)\s+(?:the\s+)?(?:\d{1,2}(?:st|nd|rd|th)?\s*(?:of\s+)?%s|%s\s*\d{1,2})|\b(?:week|weekend)\s+of\b" % (_MON, _MON),
    re.IGNORECASE)
_RANGE_FROM = re.compile(r"\bfrom\b.+\bto\b", re.IGNORECASE)
_ROUGH = re.compile(r"\b(end|beginning|middle|early|late|mid|around|about|few|summer|spring|fall|autumn|winter)\b", re.IGNORECASE)


@dataclass
class GoldAlt:
    kind: str                           # day | range | md | month | year | anchored | other
    days: tuple = ()                    # date, full dates (day: 1, range: 2, anchored: the anchor)
    md: tuple = ()                      # (month, day)
    month: Optional[tuple] = None       # (year, month)
    year: Optional[int] = None
    text: str = ""


def parse_alt(s: str) -> GoldAlt:
    t = text_dates(s)
    low = s.lower()
    rel = bool(_ANCHOR_WORDS.search(s))
    if _RANGE_FROM.search(s) or re.search(_RANGE_MDY, s):
        if len(t.days) >= 2:
            ds = tuple(sorted(t.days))
            return GoldAlt("range", days=(ds[0], ds[-1]), text=s)
    if t.days and rel:
        return GoldAlt("anchored", days=tuple(sorted(t.days)), text=s)
    if len(t.days) == 1:
        return GoldAlt("day", days=tuple(t.days), text=s)
    if len(t.days) > 1:
        return GoldAlt("range", days=(min(t.days), max(t.days)), text=s)
    if t.md and not t.days and re.search(r"\b\d{1,2}\b|%s" % _MONTHS, low):
        if rel:
            return GoldAlt("other", text=s)
        return GoldAlt("md", md=tuple(sorted(t.md)), text=s)
    if len(t.months) == 1 and not t.days and not rel:
        return GoldAlt("month", month=next(iter(t.months)), text=s)
    if len(t.years) == 1 and not t.months and not rel:
        # "in 2022", "summer 2022", "2022."; not "10 years ago" or a count
        y = next(iter(t.years))
        if re.fullmatch(r"\W*(?:(?:in|on|during|around|about) )?(?:the )?(?:(?:summer|spring|fall|winter)(?: of)? )?%d\W*" % y, low):
            return GoldAlt("year", year=y, text=s)
    return GoldAlt("other", text=s)


def parse_gold(answer) -> list[GoldAlt]:
    alts = answer if isinstance(answer, (list, tuple)) else [answer]
    return [parse_alt(str(a)) for a in alts if str(a).strip()]


def alt_present(alt: GoldAlt, td: TextDates) -> bool:
    """Does the text show everything the alternative needs? Anchored and other alternatives are never scored here."""
    if alt.kind == "day":
        return alt.days[0] in td.days
    if alt.kind == "range":
        return all(d in td.days for d in alt.days)
    if alt.kind == "md":
        return all(md in td.md or any((d.month, d.day) == md for d in td.days) for md in alt.md)
    if alt.kind == "month":
        return alt.month in td.months
    if alt.kind == "year":
        return alt.year in td.years
    return False


ABSOLUTE = ("day", "range", "md", "month", "year")


def date_gold(alts: Iterable[GoldAlt]) -> list[GoldAlt]:
    return [a for a in alts if a.kind in ABSOLUTE]


def gold_present(alts: list[GoldAlt], td: TextDates, kinds: tuple = ABSOLUTE) -> Optional[bool]:
    """None when the gold has no alternative of the requested kinds; else whether any such alternative is present."""
    sel = [a for a in alts if a.kind in kinds]
    if not sel:
        return None
    return any(alt_present(a, td) for a in sel)


def gold_summary_kind(alts: list[GoldAlt]) -> str:
    """One label per question for the format survey: the most specific absolute kind, with 'anchored' noted."""
    kinds = {a.kind for a in alts}
    for k in ("day", "range", "md", "month", "year"):
        if k in kinds:
            return k + ("+anchored" if "anchored" in kinds else "")
    if "anchored" in kinds:
        return "anchored-only"
    return "other"
